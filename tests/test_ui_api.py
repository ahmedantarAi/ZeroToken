"""Offline API and CLI tests for Milestone 7 (`zt ui`)."""

from __future__ import annotations

import asyncio
import json
import re
import shutil
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
import yaml
from typer.testing import CliRunner

from zerotoken import __version__
from zerotoken.benchmark import (
    BenchmarkReport,
    TaskModeResult,
    compute_summaries,
    render_benchmark_markdown,
    write_benchmark_csv,
)
from zerotoken.config import ZeroTokenConfig
from zerotoken.local.ollama_client import OllamaHealthStatus, OllamaModelDetails
from zerotoken.local.patcher import SafePatcher, save_run_snapshot
from zerotoken.local.worker import SubTaskExecutionResult
from zerotoken.main import app as cli_app
from zerotoken.orchestrator import OrchestratorResult
from zerotoken.review.evidence_review import IssueResponse, ReviewOutcome
from zerotoken.schemas import (
    CapabilityTag,
    CheckStatus,
    CLICallMetrics,
    ComplexityDecision,
    ComplexityTier,
    DiagnosticItem,
    DoctorReport,
    ExecutionPlan,
    ReviewIssue,
    RunSummary,
    SearchReplaceBlock,
    SubTask,
    VerificationResult,
)
from zerotoken.telemetry.db import TelemetryDB


def test_ui_cli_missing_dependencies_shows_panel_and_exits_1(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`zt ui` prints an actionable Rich panel and exits 1 when `[ui]` deps are absent."""
    monkeypatch.setattr("zerotoken.main._has_ui_dependencies", lambda: False)
    runner = CliRunner()
    res = runner.invoke(cli_app, ["ui", "--repo", str(tmp_path)])
    assert res.exit_code == 1
    assert 'pip install -e ".[ui]"' in res.output
    assert "Missing UI Dependencies" in res.output


fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from zerotoken.ui.server import UIServerState, create_app  # noqa: E402


def _make_client(
    app: Any, *, authenticated: bool = True, base_url: str = "http://127.0.0.1"
) -> TestClient:
    headers = {"X-ZeroToken-Token": app.state.zerotoken.auth_token} if authenticated else {}
    return TestClient(app, base_url=base_url, headers=headers)


class _FakeOllamaClient:
    def __init__(
        self,
        *,
        reachable: bool = True,
        tags: list[dict[str, Any]] | None = None,
        details: dict[str, OllamaModelDetails] | None = None,
        **_: Any,
    ) -> None:
        self._reachable = reachable
        self._tags = tags or [
            {
                "name": "qwen2.5-coder:7b",
                "size": 4_500_000_000,
                "details": {"parameter_size": "7B", "quantization_level": "Q4_K_M"},
            }
        ]
        self._details = details or {
            "qwen2.5-coder:7b": OllamaModelDetails(
                context_length=32768,
                parameter_size="7B",
                quantization_level="Q4_K_M",
                capabilities=["completion"],
            )
        }

    async def check_health(self) -> OllamaHealthStatus:
        return OllamaHealthStatus(
            binary_path="ollama" if self._reachable else None,
            server_reachable=self._reachable,
            base_url="http://localhost:11434",
            error=None if self._reachable else "connection refused",
        )

    async def list_tags(self) -> list[dict[str, Any]]:
        return list(self._tags)

    async def get_model_details(self, model_name: str) -> OllamaModelDetails:
        return self._details.get(model_name, OllamaModelDetails())


def test_get_root_serves_self_contained_html_meeting_design_contract(tmp_path: Path) -> None:
    """`GET /` returns offline self-contained HTML with injected token and security headers."""
    app = create_app(repo_path=tmp_path)
    client = _make_client(app, authenticated=False)

    resp = client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    assert resp.headers["x-frame-options"] == "DENY"
    assert resp.headers["cache-control"] == "no-store"
    assert "frame-ancestors 'none'" in resp.headers["content-security-policy"]
    html = resp.text
    assert f'<meta name="zt-auth-token" content="{app.state.zerotoken.auth_token}">' in html
    assert "__ZEROTOKEN_AUTH_TOKEN__" not in html

    for section in (
        "Run Task",
        "History &amp; Rollback",
        "Benchmarks",
        "Telemetry &amp; Stats",
        "Local Models",
        "System Doctor",
        "Configuration",
    ):
        assert section in html

    # Must be 100% offline self-contained (no external CDN script/link tags)
    assert not re.search(r"<(?:script|link)[^>]+https?://", html, flags=re.IGNORECASE)

    # Strict UI design contract prohibitions
    lowered = html.lower()
    assert "linear-gradient" not in lowered
    assert "radial-gradient" not in lowered
    assert "conic-gradient" not in lowered
    assert "backdrop-filter" not in lowered
    assert "window.alert(" not in lowered
    assert "window.confirm(" not in lowered


def test_api_meta_reports_repo_dirty_files_and_ollama_summary(tmp_path: Path) -> None:
    """`GET /api/meta` surfaces repo path, dirty git files, version, and Ollama summary."""
    git_exe = shutil.which("git")
    assert git_exe is not None
    subprocess.run([git_exe, "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(
        [
            git_exe,
            "-c",
            "user.email=test@example.com",
            "-c",
            "user.name=Test",
            "commit",
            "--allow-empty",
            "-q",
            "-m",
            "init",
        ],
        cwd=tmp_path,
        check=True,
    )
    (tmp_path / "dirty_file.py").write_text("x = 1\n", encoding="utf-8")

    state = UIServerState(
        repo_path=tmp_path,
        ollama_client_factory=lambda **kw: _FakeOllamaClient(reachable=True),
    )
    client = _make_client(create_app(state=state))

    resp = client.get("/api/meta")
    assert resp.status_code == 200
    data = resp.json()
    assert data["version"] == __version__
    assert Path(data["repo_path"]) == tmp_path.resolve()
    assert data["dirty_count"] >= 1
    assert any("dirty_file.py" in entry for entry in data["dirty_files"])
    assert data["ollama"]["reachable"] is True
    assert data["ollama"]["model_count"] == 1
    assert data["ollama"]["models"] == ["qwen2.5-coder:7b"]


def test_api_run_success_and_exit_code_3_review_conflict(tmp_path: Path) -> None:
    """`POST /api/run` returns diffs/verifier/markdown on pass and exit_code 3 on conflict."""
    sample_diff = (
        "--- a/src/calc.py\n"
        "+++ b/src/calc.py\n"
        "@@ -1,2 +1,2 @@\n"
        "-def add(a, b): return a - b\n"
        "+def add(a, b): return a + b\n"
    )

    class _FakeOrchestrator:
        def __init__(self, *, mode: str) -> None:
            self.mode = mode

        async def run(self, task: str, **kwargs: Any) -> OrchestratorResult:
            decision = ComplexityDecision(
                tier=ComplexityTier.SINGLE_CLI_HYBRID,
                confidence=0.9,
                rationale="Multi-step test rationale",
                candidate_files=["src/calc.py"],
            )
            plan = ExecutionPlan(
                summary="Fix add",
                subtasks=[
                    SubTask(
                        id="t1",
                        title="Fix add",
                        target_files=["src/calc.py"],
                        capability=CapabilityTag.CODING,
                        instructions="Fix subtraction to addition",
                    )
                ],
            )
            sub_res = SubTaskExecutionResult(
                subtask_id="t1",
                assigned_model="qwen2.5-coder:7b",
                passed=True,
                passed_first_try=True,
                retries=0,
                attempts=1,
                local_calls=1,
                prompt_tokens=100,
                completion_tokens=40,
                duration_sec=0.5,
                last_verification=VerificationResult(
                    passed=True,
                    syntax_ok=True,
                    lint_ok=True,
                    tests_ok=True,
                    raw_output_tail="1 passed in 0.02s",
                    duration_sec=0.05,
                ),
                modified_files=["src/calc.py"],
                verified_diff=sample_diff,
            )
            metric = CLICallMetrics(
                cli_name="gemini",
                latency_sec=0.8,
                est_input_tokens=120,
                est_output_tokens=30,
                return_code=0,
                token_source="cli_reported",
            )
            if self.mode == "conflict":
                review = ReviewOutcome(
                    status="conflict",
                    reviewer_cli="gemini",
                    conflicts=[
                        IssueResponse(
                            round=1,
                            issue_index=0,
                            issue=ReviewIssue(
                                severity="blocking",
                                file_path="src/calc.py",
                                line_hint="L1",
                                problem="Type hint missing",
                                suggested_fix="Add int annotations",
                            ),
                            verdict="rebuttal_rejected",
                            rejection_reason="Quote mismatch",
                        )
                    ],
                )
                return OrchestratorResult(
                    run_id="run_conflict_1",
                    decision=decision,
                    plan=plan,
                    subtask_results=[sub_res],
                    review=review,
                    cloud_metrics=[metric],
                    summary=RunSummary(
                        run_id="run_conflict_1",
                        tier=ComplexityTier.SINGLE_CLI_HYBRID,
                        passed=False,
                        cloud_calls=1,
                        local_calls=1,
                        est_cloud_tokens=150,
                        local_tokens=140,
                        est_cloud_savings_pct=0.0,
                        vram_swaps=0,
                        duration_sec=1.3,
                        review_outcome="conflict",
                    ),
                    error_message="Unresolved review conflict; human review required.",
                )

            return OrchestratorResult(
                run_id="run_pass_1",
                decision=decision,
                plan=plan,
                subtask_results=[sub_res],
                review=ReviewOutcome(status="approved", reviewer_cli="gemini"),
                cloud_metrics=[metric],
                summary=RunSummary(
                    run_id="run_pass_1",
                    tier=ComplexityTier.SINGLE_CLI_HYBRID,
                    passed=True,
                    cloud_calls=1,
                    local_calls=1,
                    est_cloud_tokens=150,
                    local_tokens=140,
                    est_cloud_savings_pct=0.0,
                    vram_swaps=0,
                    duration_sec=1.1,
                    review_outcome="approved",
                ),
            )

    current_mode = {"value": "pass"}
    state = UIServerState(
        repo_path=tmp_path,
        orchestrator_factory=lambda **kw: _FakeOrchestrator(mode=current_mode["value"]),
    )
    client = _make_client(create_app(state=state))

    pass_resp = client.post(
        "/api/run",
        json={"task": "Fix add bug", "tier": "2", "markdown_export": ".zerotoken/out.md"},
    )
    assert pass_resp.status_code == 200
    pass_data = pass_resp.json()
    assert pass_data["status"] == "passed"
    assert pass_data["exit_code"] == 0
    assert pass_data["run_id"] == "run_pass_1"
    assert pass_data["token_source"] == "cli-reported"
    assert len(pass_data["diffs"]) == 1
    assert pass_data["diffs"][0]["file_path"] == "src/calc.py"
    assert pass_data["diffs"][0]["additions"] == 1
    assert pass_data["diffs"][0]["deletions"] == 1
    assert len(pass_data["verifier_output"]) == 1
    assert (tmp_path / ".zerotoken" / "out.md").is_file()

    current_mode["value"] = "conflict"
    conflict_resp = client.post("/api/run", json={"task": "Fix add bug", "review": True})
    assert conflict_resp.status_code == 200
    conflict_data = conflict_resp.json()
    assert conflict_data["status"] == "conflict"
    assert conflict_data["exit_code"] == 3
    assert len(conflict_data["review"]["conflicts"]) == 1


def test_api_runs_and_stats_with_real_telemetry_db(tmp_path: Path) -> None:
    """`/api/runs` and `/api/stats` read real SQLite telemetry and snapshot availability."""
    db_path = tmp_path / ".zerotoken" / "telemetry.db"

    async def _seed_db() -> None:
        db = TelemetryDB(db_path)
        async with db.session():
            await db.init_db()
            await db.record_run_start(
                "run_db_1", "Fix pricing", str(tmp_path), ComplexityTier.LOCAL_ONLY
            )
            await db.finalize_run(
                RunSummary(
                    run_id="run_db_1",
                    tier=ComplexityTier.LOCAL_ONLY,
                    passed=True,
                    cloud_calls=0,
                    local_calls=2,
                    est_cloud_tokens=0,
                    local_tokens=320,
                    est_cloud_savings_pct=100.0,
                    vram_swaps=0,
                    duration_sec=1.75,
                )
            )

    asyncio.run(_seed_db())

    snap_dir = tmp_path / ".zerotoken" / "snapshots" / "run_db_1"
    snap_dir.mkdir(parents=True, exist_ok=True)
    (snap_dir / "manifest.json").write_text(
        json.dumps({"run_id": "run_db_1", "originals": {"src/a.py": True}, "post_run_hashes": {}}),
        encoding="utf-8",
    )

    client = _make_client(create_app(repo_path=tmp_path))

    runs_resp = client.get("/api/runs?last=10")
    assert runs_resp.status_code == 200
    runs_data = runs_resp.json()
    assert runs_data["db_exists"] is True
    assert len(runs_data["runs"]) == 1
    assert runs_data["runs"][0]["run_id"] == "run_db_1"
    assert runs_data["runs"][0]["has_snapshot"] is True
    assert runs_data["runs"][0]["snapshot_file_count"] == 1

    stats_resp = client.get("/api/stats?last=10")
    assert stats_resp.status_code == 200
    stats_data = stats_resp.json()
    assert stats_data["aggregate"]["total_runs"] == 1
    assert "# ZeroToken Telemetry Stats" in stats_data["markdown"]
    assert "run_db_1" in stats_data["markdown"]


def test_api_snapshot_sha256_mismatch_and_rollback_force_guard(tmp_path: Path) -> None:
    """`/api/snapshots/{id}` flags live SHA-256 drift; `/api/rollback/{id}` enforces `--force`."""
    target = tmp_path / "src" / "app.py"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("VALUE = 1\n", encoding="utf-8")

    patcher = SafePatcher(tmp_path, run_id="run_snap_1")
    tx = patcher.apply_edits(
        [
            SearchReplaceBlock(
                file_path="src/app.py",
                action="edit",
                search="VALUE = 1",
                replace="VALUE = 2",
            )
        ],
        persist_snapshots=False,
    )
    tx.commit()
    save_run_snapshot(
        tmp_path,
        "run_snap_1",
        [tx],
        state_dir=tmp_path / ".zerotoken",
    )

    client = _make_client(create_app(repo_path=tmp_path))

    snap1 = client.get("/api/snapshots/run_snap_1")
    assert snap1.status_code == 200
    s1_data = snap1.json()
    assert s1_data["any_modified_on_disk"] is False
    assert s1_data["files"][0]["file_path"] == "src/app.py"
    assert s1_data["files"][0]["modified_on_disk"] is False

    # Mutate file on disk after run
    target.write_text("VALUE = 999\n", encoding="utf-8")

    snap2 = client.get("/api/snapshots/run_snap_1")
    assert snap2.status_code == 200
    s2_data = snap2.json()
    assert s2_data["any_modified_on_disk"] is True
    assert s2_data["files"][0]["modified_on_disk"] is True
    assert s2_data["files"][0]["current_sha256"] != s2_data["files"][0]["expected_sha256"]

    # Rollback without force must return 409 Conflict
    rb_blocked = client.post("/api/rollback/run_snap_1", json={"force": False})
    assert rb_blocked.status_code == 409
    assert "--force" in rb_blocked.json()["detail"]

    # Rollback with force=True must succeed and restore pre-run bytes
    rb_forced = client.post("/api/rollback/run_snap_1", json={"force": True})
    assert rb_forced.status_code == 200
    assert rb_forced.json()["restored_files"] == ["src/app.py"]
    assert target.read_text(encoding="utf-8") == "VALUE = 1\n"


def test_api_rejects_path_traversal_on_run_id_and_config(tmp_path: Path) -> None:
    """Path traversal and restricted target paths fail with HTTP 400."""
    client = _make_client(create_app(repo_path=tmp_path))

    assert client.get("/api/snapshots/CON").status_code == 400
    assert client.post("/api/rollback/bad..id", json={"force": False}).status_code == 400
    assert client.get("/api/config?path=../escape.yaml").status_code == 400
    assert (
        client.put("/api/config", json={"path": ".git/evil.yaml", "yaml_text": "{}"}).status_code
        == 400
    )
    assert (
        client.put(
            "/api/config", json={"path": ".github/workflows/ci.yml", "yaml_text": "{}"}
        ).status_code
        == 400
    )
    assert (
        client.put(
            "/api/config", json={"path": "benchmarks/tasks.yaml", "yaml_text": "{}"}
        ).status_code
        == 400
    )
    assert (
        client.put("/api/config", json={"path": "notes.txt", "yaml_text": "{}"}).status_code == 400
    )
    assert (
        client.post(
            "/api/run", json={"task": "hello", "markdown_export": "../outside.md"}
        ).status_code
        == 400
    )
    assert (
        client.post(
            "/api/run", json={"task": "hello", "markdown_export": "src/overwrite.py"}
        ).status_code
        == 400
    )
    assert (
        client.post(
            "/api/run", json={"task": "hello", "markdown_export": ".github/workflows/evil.md"}
        ).status_code
        == 400
    )


def test_api_models_and_doctor(tmp_path: Path) -> None:
    """`/api/models` and `/api/doctor` expose local model capabilities and strict diagnostics."""
    fake_client = _FakeOllamaClient(
        reachable=True,
        tags=[
            {
                "name": "qwen2.5-coder:7b",
                "size": 4_200_000_000,
                "details": {"parameter_size": "7B", "quantization_level": "Q4_K_M"},
            },
            {"name": "nomic-embed-text:latest", "size": 300_000_000},
        ],
        details={
            "qwen2.5-coder:7b": OllamaModelDetails(
                context_length=32768,
                parameter_size="7B",
                quantization_level="Q4_K_M",
                capabilities=["completion"],
            ),
            "nomic-embed-text:latest": OllamaModelDetails(capabilities=["embedding"]),
        },
    )

    async def _fake_doctor(**_: Any) -> DoctorReport:
        return DoctorReport(
            items=[
                DiagnosticItem(
                    category="Runtime",
                    name="Python",
                    status=CheckStatus.PASS,
                    detail="Python 3.13",
                    required=True,
                ),
                DiagnosticItem(
                    category="Local LLM",
                    name="Ollama",
                    status=CheckStatus.WARN,
                    detail="0 chat models",
                    remediation="Pull a model",
                    required=True,
                ),
            ]
        )

    state = UIServerState(
        repo_path=tmp_path,
        ollama_client_factory=lambda **kw: fake_client,
        doctor_collector=_fake_doctor,
    )
    client = _make_client(create_app(state=state))

    models_resp = client.get("/api/models")
    assert models_resp.status_code == 200
    m_data = models_resp.json()
    assert m_data["health"]["server_reachable"] is True
    assert len(m_data["models"]) == 1
    assert m_data["models"][0]["name"] == "qwen2.5-coder:7b"
    assert "nomic-embed-text:latest" in m_data["skipped_embedding"]

    doc_resp = client.get("/api/doctor?strict=true&deep=false")
    assert doc_resp.status_code == 200
    d_data = doc_resp.json()
    assert d_data["strict_passed"] is False
    assert d_data["exit_code"] == 1
    assert len(d_data["items"]) == 2


def test_api_bench_tasks_latest_and_background_run(tmp_path: Path) -> None:
    """Benchmark endpoints parse tasks, load latest CSV/MD, and run background jobs."""
    suite_dir = tmp_path / "benchmarks"
    suite_dir.mkdir(parents=True, exist_ok=True)
    (suite_dir / "tasks.yaml").write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "name": "test-suite",
                "description": "Tiny suite",
                "tasks": [
                    {
                        "id": "t1_sample",
                        "title": "Sample task",
                        "expected_tier": 1,
                        "task": "Fix foo",
                        "verification_cmd": "pytest -q",
                        "files": {
                            "src/foo.py": "def foo(): return 1\n",
                            "tests/test_foo.py": (
                                "from src.foo import foo\ndef test_foo(): assert foo() == 2\n"
                            ),
                        },
                    }
                ],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    bench_out = tmp_path / ".zerotoken" / "benchmarks"
    bench_out.mkdir(parents=True, exist_ok=True)
    sample_row = TaskModeResult(
        task_id="t1_sample",
        task_title="Sample task",
        expected_tier=ComplexityTier.LOCAL_ONLY,
        routed_tier=1,
        mode="local",
        repeat=1,
        passed=True,
        orchestrator_passed=True,
        ground_truth_passed=True,
        local_calls=1,
        local_tokens=80,
        duration_sec=0.4,
    )
    ms, ts = compute_summaries([sample_row], ["local"], repeats=1)
    seeded_report = BenchmarkReport(
        run_id="seed123",
        created_at=datetime.now(tz=UTC).isoformat(),
        suite_name="test-suite",
        suite_path=str(suite_dir / "tasks.yaml"),
        modes=["local"],
        task_ids=["t1_sample"],
        repeats=1,
        results=[sample_row],
        mode_summaries=ms,
        tier_summaries=ts,
    )
    write_benchmark_csv(seeded_report, bench_out / "benchmark_seed123.csv")
    (bench_out / "benchmark_seed123.md").write_text(
        render_benchmark_markdown(seeded_report), encoding="utf-8"
    )

    class _FakeBenchmarkRunner:
        def __init__(self, **_: Any) -> None:
            pass

        async def run(self, suite: Any, **kwargs: Any) -> BenchmarkReport:
            out_dir = Path(kwargs["output_dir"])
            csv_p = out_dir / "benchmark_live999.csv"
            md_p = out_dir / "benchmark_live999.md"
            rep = BenchmarkReport(
                run_id="live999",
                created_at=datetime.now(tz=UTC).isoformat(),
                suite_name=suite.name,
                suite_path=str(kwargs["suite_path"]),
                modes=["local"],
                task_ids=["t1_sample"],
                repeats=1,
                results=[sample_row],
                mode_summaries=ms,
                tier_summaries=ts,
                csv_path=str(csv_p),
                markdown_path=str(md_p),
            )
            write_benchmark_csv(rep, csv_p)
            md_p.write_text(render_benchmark_markdown(rep), encoding="utf-8")
            return rep

    state = UIServerState(
        repo_path=tmp_path,
        benchmark_runner_factory=lambda **kw: _FakeBenchmarkRunner(**kw),
    )
    client = _make_client(create_app(state=state))

    tasks_resp = client.get("/api/bench/tasks")
    assert tasks_resp.status_code == 200
    assert tasks_resp.json()["tasks"][0]["id"] == "t1_sample"

    est_resp = client.post(
        "/api/bench/estimate",
        json={"modes": ["local", "hybrid"], "tasks": ["t1_sample"], "repeats": 1},
    )
    assert est_resp.status_code == 200
    assert est_resp.json()["total_runs"] == 2

    latest_resp = client.get("/api/bench/latest")
    assert latest_resp.status_code == 200
    assert latest_resp.json()["found"] is True
    assert latest_resp.json()["report"]["run_id"] == "seed123"

    run_resp = client.post(
        "/api/bench/run",
        json={"modes": ["local"], "tasks": ["t1_sample"], "repeats": 1},
    )
    assert run_resp.status_code == 202

    deadline = time.monotonic() + 3.0
    status_data: dict[str, Any] = {}
    while time.monotonic() < deadline:
        st_resp = client.get("/api/bench/status")
        assert st_resp.status_code == 200
        status_data = st_resp.json()
        if status_data["status"] == "completed":
            break
        time.sleep(0.05)

    assert status_data["status"] == "completed"
    assert status_data["report"]["run_id"] == "live999"


def test_api_config_get_and_put_pydantic_validation(tmp_path: Path) -> None:
    """`/api/config` validates via `ZeroTokenConfig` (rejecting 422) and saves atomically."""
    client = _make_client(create_app(repo_path=tmp_path))

    get_resp = client.get("/api/config")
    assert get_resp.status_code == 200
    cfg_data = get_resp.json()
    assert cfg_data["path"] == "zerotoken.yaml"
    assert cfg_data["exists"] is False

    # Reject guardrail violation (max_debate_rounds <= 2)
    bad_cfg = ZeroTokenConfig().model_dump(mode="json")
    bad_cfg["limits"]["max_debate_rounds"] = 99
    bad_resp = client.put("/api/config", json={"path": "zerotoken.yaml", "config": bad_cfg})
    assert bad_resp.status_code == 422
    assert len(bad_resp.json()["errors"]) >= 1

    # Reject unknown top-level key (extra="forbid")
    bad_yaml_resp = client.put(
        "/api/config",
        json={"path": "zerotoken.yaml", "yaml_text": "unknown_key: 123\n"},
    )
    assert bad_yaml_resp.status_code == 422

    # Reject escaping telemetry.state_dir
    escape_cfg = ZeroTokenConfig().model_dump(mode="json")
    escape_cfg["telemetry"]["state_dir"] = "../outside"
    assert (
        client.put("/api/config", json={"path": "zerotoken.yaml", "config": escape_cfg}).status_code
        == 422
    )

    # Reject arbitrary executable injection in supervisor_clis[].command
    rce_cfg = ZeroTokenConfig().model_dump(mode="json")
    rce_cfg["supervisor_clis"][0]["command"] = ["cmd.exe", "/c", "calc"]
    rce_resp = client.put("/api/config", json={"path": "zerotoken.yaml", "config": rce_cfg})
    assert rce_resp.status_code == 422
    assert rce_resp.json()["errors"][0]["loc"][0] == "supervisor_clis"

    py_rce_cfg = ZeroTokenConfig().model_dump(mode="json")
    py_rce_cfg["supervisor_clis"][0]["command"] = ["python", "-c", "import os"]
    assert (
        client.put("/api/config", json={"path": "zerotoken.yaml", "config": py_rce_cfg}).status_code
        == 422
    )

    # Save valid configuration (including model override on allowlisted CLI)
    good_cfg = ZeroTokenConfig().model_dump(mode="json")
    good_cfg["limits"]["max_debate_rounds"] = 2
    good_cfg["supervisor_clis"][0]["model"] = "gemini-2.5-pro"
    good_resp = client.put("/api/config", json={"path": "zerotoken.yaml", "config": good_cfg})
    assert good_resp.status_code == 200
    assert good_resp.json()["exists"] is True
    assert good_resp.json()["config"]["limits"]["max_debate_rounds"] == 2
    assert (tmp_path / "zerotoken.yaml").is_file()


def test_ui_security_enforces_token_host_origin_and_remote_binding_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Web UI enforces per-launch token, loopback Host/Origin, and `--allow-remote-unsafe`."""
    app = create_app(repo_path=tmp_path)

    # 1. Missing or invalid token on /api/* returns 401
    unauth_client = _make_client(app, authenticated=False)
    assert unauth_client.get("/api/meta").status_code == 401
    assert unauth_client.get("/api/doctor").status_code == 401
    assert unauth_client.get("/api/config").status_code == 401
    assert unauth_client.put("/api/config", json={"yaml_text": "{}"}).status_code == 401
    assert unauth_client.post("/api/run", json={"task": "hello"}).status_code == 401
    assert (
        unauth_client.get("/api/config", headers={"X-ZeroToken-Token": "wrong-token"}).status_code
        == 401
    )

    # 2. Non-loopback Host (DNS rebinding) rejected with 403
    evil_host_client = TestClient(
        app,
        base_url="http://evil.example",
        headers={"X-ZeroToken-Token": app.state.zerotoken.auth_token},
    )
    assert evil_host_client.get("/").status_code == 403
    assert evil_host_client.get("/api/config").status_code == 403

    # 3. Cross-origin / mismatched Origin rejected with 403 even with valid token
    auth_client = _make_client(app, base_url="http://127.0.0.1:8765")
    assert (
        auth_client.get("/api/config", headers={"Origin": "https://attacker.example"}).status_code
        == 403
    )
    assert (
        auth_client.get("/api/config", headers={"Origin": "http://localhost:3000"}).status_code
        == 403
    )
    assert auth_client.get("/api/config", headers={"Origin": "null"}).status_code == 403
    assert (
        auth_client.get("/api/config", headers={"Origin": "http://127.0.0.1:8765"}).status_code
        == 200
    )

    # 4. Remote mode does not leak auth token on unauthenticated GET / and still enforces token
    remote_app = create_app(repo_path=tmp_path, allow_remote=True)
    remote_unauth = TestClient(remote_app, base_url="http://192.168.1.50:8765")
    root_unauth = remote_unauth.get("/")
    assert root_unauth.status_code == 200
    assert remote_app.state.zerotoken.auth_token not in root_unauth.text
    assert remote_unauth.get("/api/config").status_code == 401

    root_auth = remote_unauth.get(f"/?token={remote_app.state.zerotoken.auth_token}")
    assert root_auth.status_code == 200
    assert remote_app.state.zerotoken.auth_token in root_auth.text
    assert (
        remote_unauth.get(
            "/api/config",
            headers={"X-ZeroToken-Token": remote_app.state.zerotoken.auth_token},
        ).status_code
        == 200
    )

    # 5. CLI blocks non-loopback `--host` unless `--allow-remote-unsafe` is explicitly passed
    monkeypatch.setattr("zerotoken.main._has_ui_dependencies", lambda: True)
    cli_runner = CliRunner()
    blocked = cli_runner.invoke(cli_app, ["ui", "--repo", str(tmp_path), "--host", "0.0.0.0"])
    assert blocked.exit_code == 1
    assert "Remote UI Binding Blocked" in blocked.output
    assert "--allow-remote-unsafe" in blocked.output
