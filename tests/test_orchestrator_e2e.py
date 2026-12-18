"""Full offline-mocked E2E tests for Milestone 5 (Tiers 1–3, Escalation, Review, Trajectories)."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

import httpx
import pytest
from pydantic import BaseModel
from typer.testing import CliRunner

from zerotoken.cli_adapters.base import BaseCLIAdapter, CLIInvocationError
from zerotoken.config import ZeroTokenConfig
from zerotoken.local.ollama_client import OllamaClient
from zerotoken.main import app
from zerotoken.orchestrator import ZeroTokenOrchestrator
from zerotoken.schemas import (
    CapabilityTag,
    CLICallMetrics,
    DiffReview,
    EscalationFixHint,
    ExecutionPlan,
    PlanCritique,
    ReviewIssue,
    SearchReplaceBlock,
    SubTask,
    VerificationResult,
)
from zerotoken.telemetry.db import TelemetryDB
from zerotoken.telemetry.trajectories import TrajectoryExporter
from zerotoken.verifier.gate import VerificationBaseline

T = TypeVar("T", bound=BaseModel)
runner = CliRunner()


class _FakeAdapter(BaseCLIAdapter):
    def __init__(self, name: str, queue: list[BaseModel | Exception]) -> None:
        self.name = name
        self._queue = list(queue)
        self.invocations = 0
        self.prompts: list[tuple[str, str]] = []

    async def is_available(self) -> bool:
        return True

    async def invoke(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        timeout_sec: int = 180,
    ) -> tuple[T, CLICallMetrics]:
        self.invocations += 1
        self.prompts.append((system_prompt, user_prompt))
        item = self._queue.pop(0)
        if isinstance(item, Exception):
            raise item
        assert isinstance(item, response_model)
        return item, CLICallMetrics(
            cli_name=self.name,
            latency_sec=0.05,
            est_input_tokens=200,
            est_output_tokens=80,
            return_code=0,
            retries=0,
            token_source="cli_reported",
        )


def _setup_repo(tmp_path: Path) -> Path:
    (tmp_path / "src").mkdir()
    (tmp_path / "tests").mkdir()
    calc = tmp_path / "src" / "calc.py"
    calc.write_text("def add(a: int, b: int) -> int:\n    return a - b\n", encoding="utf-8")
    (tmp_path / "tests" / "test_calc.py").write_text(
        "from src.calc import add\ndef test_add():\n    assert add(2, 3) == 5\n",
        encoding="utf-8",
    )
    return calc


def _ollama_transport(
    chat_handler: Callable[[list[dict[str, str]], int], str],
) -> httpx.MockTransport:
    chat_counter = {"n": 0}

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(
                200,
                json={"models": [{"name": "qwen2.5-coder:7b", "size": 4_000_000_000}]},
            )
        if request.url.path == "/api/ps":
            return httpx.Response(200, json={"models": [{"name": "qwen2.5-coder:7b"}]})
        if request.url.path == "/api/show":
            return httpx.Response(
                200,
                json={
                    "model_info": {"qwen2.context_length": 16384},
                    "capabilities": ["completion"],
                },
            )
        if request.url.path == "/api/chat":
            chat_counter["n"] += 1
            body = json.loads(request.content.decode("utf-8"))
            content = chat_handler(body["messages"], chat_counter["n"])
            return httpx.Response(
                200,
                json={
                    "model": "qwen2.5-coder:7b",
                    "message": {"role": "assistant", "content": content},
                    "prompt_eval_count": 100,
                    "eval_count": 35,
                },
            )
        return httpx.Response(404)

    return httpx.MockTransport(_handler)


def _patch_fast_verifier(
    monkeypatch: pytest.MonkeyPatch,
    *,
    pass_check: Callable[[Path], bool] | None = None,
) -> None:
    async def _fake_baseline(repo_root: Path, **kwargs: object) -> VerificationBaseline:
        return VerificationBaseline(baseline_passed=True)

    async def _fake_gate(
        repo_root: Path, active_files: list[str], **kwargs: object
    ) -> VerificationResult:
        text = (repo_root / "src" / "calc.py").read_text(encoding="utf-8")
        ok = pass_check(repo_root) if pass_check is not None else ("a + b" in text)
        return VerificationResult(
            passed=ok,
            syntax_ok=True,
            lint_ok=True,
            tests_ok=ok,
            error_summary="" if ok else "assert add(2, 3) == 5 failed",
            raw_output_tail="1 passed in 0.01s" if ok else "FAILED tests/test_calc.py::test_add",
            duration_sec=0.01,
        )

    monkeypatch.setattr("zerotoken.orchestrator.capture_verification_baseline", _fake_baseline)
    monkeypatch.setattr("zerotoken.local.worker.run_verification_gate", _fake_gate)
    monkeypatch.setattr("zerotoken.context.skeleton.detect_git_recent_files", lambda repo: set())


def _fix_edit_json(replace: str = "    return a + b", search: str = "    return a - b") -> str:
    return json.dumps(
        {
            "edits": [
                {
                    "file_path": "src/calc.py",
                    "action": "edit",
                    "search": search,
                    "replace": replace,
                }
            ],
            "notes": "edit",
        }
    )


def _plan(summary: str = "Fix calc") -> ExecutionPlan:
    return ExecutionPlan(
        summary=summary,
        subtasks=[
            SubTask(
                id="t1",
                title="Fix add",
                target_files=["src/calc.py"],
                capability=CapabilityTag.CODING,
                instructions="Change a - b to a + b",
            )
        ],
        global_verification_cmd="pytest -q",
    )


async def test_tier1_zero_cloud_review_skipped(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tier 1 runs with 0 cloud calls, skips evidence review even if force_review=True."""
    calc = _setup_repo(tmp_path)
    _patch_fast_verifier(monkeypatch)
    fake_cli = _FakeAdapter("gemini", [])

    orch = ZeroTokenOrchestrator(
        ZeroTokenConfig(),
        tmp_path,
        ollama_client=OllamaClient(transport=_ollama_transport(lambda m, n: _fix_edit_json())),
        cli_adapters=[fake_cli],
    )
    res = await orch.run("Fix src/calc.py", tier_override="1", force_review=True)

    assert res.summary is not None
    assert res.summary.passed is True
    assert res.summary.cloud_calls == 0
    assert res.summary.review_outcome == "skipped"
    assert fake_cli.invocations == 0
    assert "a + b" in calc.read_text(encoding="utf-8")
    assert not (tmp_path / ".zerotoken" / "trajectories" / "verified_fixes.jsonl").exists()


async def test_tier2_review_opt_in(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tier 2 skips review by default (1 cloud call) and runs review when force_review=True."""
    calc = _setup_repo(tmp_path)
    _patch_fast_verifier(monkeypatch)

    # 1. Default Tier 2 -> review skipped
    cli1 = _FakeAdapter("gemini", [_plan()])
    orch1 = ZeroTokenOrchestrator(
        ZeroTokenConfig(),
        tmp_path,
        ollama_client=OllamaClient(transport=_ollama_transport(lambda m, n: _fix_edit_json())),
        cli_adapters=[cli1],
    )
    res1 = await orch1.run("Refactor add in calc", tier_override="2")
    assert res1.summary is not None
    assert res1.summary.passed is True
    assert res1.summary.cloud_calls == 1
    assert res1.summary.review_outcome == "skipped"

    # 2. Opt-in Tier 2 -> 2 cloud calls (plan + review)
    calc.write_text("def add(a: int, b: int) -> int:\n    return a - b\n", encoding="utf-8")
    cli2 = _FakeAdapter("gemini", [_plan(), DiffReview(approved=True, issues=[])])
    orch2 = ZeroTokenOrchestrator(
        ZeroTokenConfig(),
        tmp_path,
        ollama_client=OllamaClient(transport=_ollama_transport(lambda m, n: _fix_edit_json())),
        cli_adapters=[cli2],
    )
    res2 = await orch2.run("Refactor add in calc", tier_override="2", force_review=True)
    assert res2.summary is not None
    assert res2.summary.passed is True
    assert res2.summary.cloud_calls == 2
    assert res2.summary.review_outcome == "approved"


async def test_tier3_review_default_no_review_and_error_degradation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tier 3 runs review by default using 2nd CLI, skips on --no-review, degrades on CLI error."""
    calc = _setup_repo(tmp_path)
    _patch_fast_verifier(monkeypatch)
    cfg = ZeroTokenConfig(limits={"max_debate_rounds": 1})  # type: ignore[arg-type]

    # 1. Cross-model: gemini plans, codex critiques (round 1 approve) + reviews (prefers 2nd CLI)
    gem = _FakeAdapter("gemini", [_plan()])
    codex = _FakeAdapter(
        "codex",
        [
            PlanCritique(approved=True, issues=[], overall_assessment="good"),
            DiffReview(approved=True, issues=[]),
        ],
    )
    orch = ZeroTokenOrchestrator(
        cfg,
        tmp_path,
        ollama_client=OllamaClient(transport=_ollama_transport(lambda m, n: _fix_edit_json())),
        cli_adapters=[gem, codex],
    )
    res = await orch.run("Architect fix", tier_override="3")
    assert res.summary is not None and res.summary.passed is True
    assert res.summary.cloud_calls == 3
    assert res.summary.review_outcome == "approved"
    assert res.review is not None and res.review.reviewer_cli == "codex"

    # 2. no_review=True -> 2 cloud calls
    calc.write_text("def add(a: int, b: int) -> int:\n    return a - b\n", encoding="utf-8")
    gem2 = _FakeAdapter("gemini", [_plan()])
    codex2 = _FakeAdapter(
        "codex",
        [PlanCritique(approved=True, issues=[], overall_assessment="good")],
    )
    orch2 = ZeroTokenOrchestrator(
        cfg,
        tmp_path,
        ollama_client=OllamaClient(transport=_ollama_transport(lambda m, n: _fix_edit_json())),
        cli_adapters=[gem2, codex2],
    )
    res2 = await orch2.run("Architect fix", tier_override="3", no_review=True)
    assert res2.summary is not None and res2.summary.cloud_calls == 2
    assert res2.summary.review_outcome == "skipped"

    # 3. Review CLI fails -> degrades to warning, preserves passed=True, review_outcome="error"
    calc.write_text("def add(a: int, b: int) -> int:\n    return a - b\n", encoding="utf-8")
    gem3 = _FakeAdapter(
        "gemini",
        [
            _plan(),
            PlanCritique(approved=True, issues=[], overall_assessment="ok"),
            CLIInvocationError("review timeout"),
        ],
    )
    orch3 = ZeroTokenOrchestrator(
        cfg,
        tmp_path,
        ollama_client=OllamaClient(transport=_ollama_transport(lambda m, n: _fix_edit_json())),
        cli_adapters=[gem3],
    )
    res3 = await orch3.run("Architect fix", tier_override="3")
    assert res3.summary is not None
    assert res3.summary.passed is True
    assert res3.summary.review_outcome == "error"
    assert any("preserving gate-verified changes" in w for w in res3.warnings)


async def test_local_failure_cloud_escalation_success_and_rollback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exhausted local retries trigger compact EscalationBundle; failure rolls back cleanly."""
    calc = _setup_repo(tmp_path)
    _patch_fast_verifier(monkeypatch)
    cfg = ZeroTokenConfig(limits={"max_local_retries": 1, "max_debate_rounds": 1})  # type: ignore[arg-type]

    # Part A: Attempts 1 & 2 fail (attempt 2 has a secret to verify outbound redaction);
    # Supervisor returns EscalationFixHint -> 1 local attempt passes -> trajectory exported.
    def _chat_success(msgs: list[dict[str, str]], n: int) -> str:
        if n == 1:
            return _fix_edit_json(replace="    return a * b")
        if n == 2:
            return _fix_edit_json(
                replace=(
                    '    token = "sk-proj-abcdefghijklmnopqrstuvwxyz123456"\n'
                    "    return a - b - 1"
                )
            )
        return _fix_edit_json(replace="    return a + b")

    cli = _FakeAdapter(
        "gemini",
        [
            _plan(),
            EscalationFixHint(
                diagnosis="Used subtraction/multiplication instead of addition",
                fix_instructions="Return a + b",
            ),
        ],
    )
    orch = ZeroTokenOrchestrator(
        cfg,
        tmp_path,
        ollama_client=OllamaClient(transport=_ollama_transport(_chat_success)),
        cli_adapters=[cli],
    )
    res = await orch.run("Fix calc", tier_override="2", no_review=True)

    assert res.summary is not None and res.summary.passed is True
    assert res.summary.escalations == 1
    assert res.summary.trajectories_exported == 1
    assert len(res.escalations) == 1 and res.escalations[0].passed is True

    # Verify EscalationBundle sent ONLY the 4 compact fields (no skeleton, redacted secret)
    _, esc_user_prompt = cli.prompts[1]
    assert "Repository Skeleton" not in esc_user_prompt
    assert "sk-proj-" not in esc_user_prompt
    assert "[REDACTED:openai_key]" in esc_user_prompt

    # Verify subtasks.escalated = 1 in SQLite and JSONL fix_source == cloud_escalation
    db = TelemetryDB(cfg.resolve_db_path(tmp_path))
    async with db._connection() as conn:
        cur = await conn.execute("SELECT escalated FROM subtasks WHERE run_id = ?", (res.run_id,))
        row = await cur.fetchone()
        assert row is not None and int(row["escalated"]) == 1

    traj_file = cfg.resolve_trajectories_path(tmp_path)
    lines = traj_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    rec = json.loads(lines[0])
    assert rec["fix_source"] == "cloud_escalation"
    assert "sk-proj-" not in rec["failed_attempt"]

    # Part B: Escalated attempt ALSO fails -> file restored byte-for-byte, no new trajectory
    original_bytes = b"def add(a: int, b: int) -> int:\n    return a - b\n"
    calc.write_bytes(original_bytes)
    cli_fail = _FakeAdapter(
        "gemini",
        [
            _plan(),
            EscalationFixHint(diagnosis="Try +0", fix_instructions="Return a - b + 0"),
        ],
    )
    orch_fail = ZeroTokenOrchestrator(
        cfg,
        tmp_path,
        ollama_client=OllamaClient(
            transport=_ollama_transport(
                lambda m, n: _fix_edit_json(replace=f"    return a - b + {n}")
            )
        ),
        cli_adapters=[cli_fail],
    )
    res_fail = await orch_fail.run("Fix calc", tier_override="2", no_review=True)
    assert res_fail.summary is not None and res_fail.summary.passed is False
    assert res_fail.summary.escalations == 1
    assert res_fail.summary.trajectories_exported == 0
    assert calc.read_bytes() == original_bytes


async def test_evidence_rebuttal_valid_and_fabricated(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Valid Case B rebuttal is accepted & clears Round 2; fabricated quote forces Case A fix."""
    calc = _setup_repo(tmp_path)
    _patch_fast_verifier(
        monkeypatch,
        pass_check=lambda root: "a + b" in (root / "src" / "calc.py").read_text(encoding="utf-8"),
    )
    cfg = ZeroTokenConfig(limits={"max_review_rounds": 2})  # type: ignore[arg-type]

    # Part A: Valid rebuttal on Round 1 -> Supervisor approves on Round 2, file untouched
    def _chat_valid_rebuttal(msgs: list[dict[str, str]], n: int) -> str:
        if n == 1:
            return _fix_edit_json(replace="    return a + b")
        return json.dumps(
            {
                "issue_index": 0,
                "accepted": False,
                "evidence_quote": "def add(a: int, b: int) -> int:\n    return a + b",
                "explanation": "Line 2 already returns a + b and tests passed.",
            }
        )

    cli_a = _FakeAdapter(
        "gemini",
        [
            _plan(),
            DiffReview(
                approved=False,
                issues=[
                    ReviewIssue(
                        severity="blocking",
                        file_path="src/calc.py",
                        line_hint="L2",
                        problem="Still subtracts",
                        suggested_fix="Use a + b",
                    )
                ],
            ),
            DiffReview(approved=True, issues=[]),
        ],
    )
    orch_a = ZeroTokenOrchestrator(
        cfg,
        tmp_path,
        ollama_client=OllamaClient(transport=_ollama_transport(_chat_valid_rebuttal)),
        cli_adapters=[cli_a],
    )
    res_a = await orch_a.run("Fix calc", tier_override="2", force_review=True)
    assert res_a.summary is not None and res_a.summary.passed is True
    assert res_a.summary.review_outcome == "approved"
    assert res_a.review is not None and len(res_a.review.rounds) == 2
    assert res_a.review.rounds[0].responses[0].verdict == "refuted"

    # Part B: Fabricated quote -> rebuttal_rejected -> fix SubTask -> approved_after_fixes
    calc.write_text("def add(a: int, b: int) -> int:\n    return a - b\n", encoding="utf-8")

    def _chat_fabricated_then_fix(msgs: list[dict[str, str]], n: int) -> str:
        if n == 1:
            # Passes initial gate (contains 'a + b') but leaves an extra '# TODO' defect
            return _fix_edit_json(replace="    # TODO\n    return a + b")
        if n == 2:
            # Fabricated rebuttal quote not present in file or test output
            return json.dumps(
                {
                    "issue_index": 0,
                    "accepted": False,
                    "evidence_quote": "there is no todo comment anywhere in calc",
                    "explanation": "Fabricated claim",
                }
            )
        return _fix_edit_json(
            search="    # TODO\n    return a + b",
            replace="    return a + b",
        )

    cli_b = _FakeAdapter(
        "gemini",
        [
            _plan(),
            DiffReview(
                approved=False,
                issues=[
                    ReviewIssue(
                        severity="blocking",
                        file_path="src/calc.py",
                        line_hint="L2",
                        problem="Remove TODO comment",
                        suggested_fix="Delete # TODO",
                    )
                ],
            ),
            DiffReview(approved=True, issues=[]),
        ],
    )
    orch_b = ZeroTokenOrchestrator(
        cfg,
        tmp_path,
        ollama_client=OllamaClient(transport=_ollama_transport(_chat_fabricated_then_fix)),
        cli_adapters=[cli_b],
    )
    res_b = await orch_b.run("Fix calc", tier_override="2", force_review=True)
    assert res_b.summary is not None and res_b.summary.passed is True
    assert res_b.summary.review_outcome == "approved_after_fixes"
    assert res_b.review is not None
    assert res_b.review.rounds[0].responses[0].verdict == "rebuttal_rejected"
    assert "# TODO" not in calc.read_text(encoding="utf-8")


def test_unresolved_conflict_human_handoff_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unresolved conflict after max_review_rounds=2 halts cleanly with exit 3 and handoff panel."""
    calc = _setup_repo(tmp_path)
    _patch_fast_verifier(monkeypatch)
    monkeypatch.setattr("zerotoken.main._get_dirty_git_files", lambda repo: [])

    blocking_review = DiffReview(
        approved=False,
        issues=[
            ReviewIssue(
                severity="blocking",
                file_path="src/calc.py",
                line_hint="L2",
                problem="Prefer b + a",
                suggested_fix="Return b + a",
            )
        ],
    )
    fake_cli = _FakeAdapter(
        "gemini",
        [
            _plan(),
            PlanCritique(approved=True, issues=[], overall_assessment="ok"),
            blocking_review,
            blocking_review,
        ],
    )

    async def _async_adapters(cfg: ZeroTokenConfig) -> list[BaseCLIAdapter]:
        return [fake_cli]

    def _chat_always_rebut(msgs: list[dict[str, str]], n: int) -> str:
        if n == 1:
            return _fix_edit_json(replace="    return a + b")
        return json.dumps(
            {
                "issue_index": 0,
                "accepted": False,
                "evidence_quote": "def add(a: int, b: int) -> int:\n    return a + b",
                "explanation": "Addition is commutative; tests pass.",
            }
        )

    monkeypatch.setattr("zerotoken.orchestrator.discover_available_adapters", _async_adapters)
    monkeypatch.setattr(
        "zerotoken.orchestrator.OllamaClient",
        lambda **kwargs: OllamaClient(transport=_ollama_transport(_chat_always_rebut)),
    )

    md_out = tmp_path / ".zerotoken" / "reports" / "conflict.md"
    cli_res = runner.invoke(
        app,
        [
            "run",
            "Architect fix",
            "--repo",
            str(tmp_path),
            "--tier",
            "3",
            "--markdown",
            str(md_out),
        ],
        env={"COLUMNS": "160"},
    )

    assert cli_res.exit_code == 3
    assert fake_cli.invocations == 4  # plan + critique + exactly 2 review rounds (hard cap)
    assert "Human Review Required" in cli_res.output
    assert "Supervisor (ReviewIssue)" in cli_res.output
    assert "Local Worker (EvidenceRebuttal)" in cli_res.output
    assert "zt rollback " in cli_res.output
    # Gate-verified changes preserved on disk for human inspection
    assert "a + b" in calc.read_text(encoding="utf-8")
    assert md_out.is_file() and "### Unresolved Conflicts" in md_out.read_text(encoding="utf-8")

    # Preserved run snapshot allows `zt rollback <run_id>` to restore original file cleanly
    snapshots = list((tmp_path / ".zerotoken" / "snapshots").iterdir())
    assert len(snapshots) >= 1
    run_id_match = None
    for line in md_out.read_text(encoding="utf-8").splitlines():
        if line.startswith("# ZeroToken Run Report (`"):
            run_id_match = line.split("`")[1]
            break
    assert run_id_match is not None
    assert (tmp_path / ".zerotoken" / "snapshots" / run_id_match / "manifest.json").is_file()
    rb_res = runner.invoke(app, ["rollback", run_id_match, "--repo", str(tmp_path)])
    assert rb_res.exit_code == 0, rb_res.output
    assert "return a - b" in calc.read_text(encoding="utf-8")


async def test_verified_trajectory_export_with_redaction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Local retry recovery exports 1 secret-redacted JSONL record with dedupe and .gitignore."""
    _setup_repo(tmp_path)
    _patch_fast_verifier(monkeypatch)
    cfg = ZeroTokenConfig(limits={"max_local_retries": 2})  # type: ignore[arg-type]

    def _chat_retry_fix(msgs: list[dict[str, str]], n: int) -> str:
        if n == 1:
            return _fix_edit_json(
                replace='    key = "sk-proj-abcdefghijklmnopqrstuvwxyz123456"\n'
                '    aws = "AKIAIOSFODNN7EXAMPLE"\n    return a - b'
            )
        return _fix_edit_json(replace="    return a + b")

    orch = ZeroTokenOrchestrator(
        cfg,
        tmp_path,
        ollama_client=OllamaClient(transport=_ollama_transport(_chat_retry_fix)),
    )
    res = await orch.run("Fix src/calc.py", tier_override="1")

    assert res.summary is not None and res.summary.passed is True
    assert res.summary.trajectories_exported == 1

    traj_path = cfg.resolve_trajectories_path(tmp_path)
    assert traj_path.is_file()
    assert (traj_path.parent / ".gitignore").read_text(encoding="utf-8").strip() == "*"

    lines = traj_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    payload = json.loads(lines[0])
    for spec_key in (
        "task",
        "context_slice",
        "failed_attempt",
        "error_trace",
        "verified_solution",
        "model_used",
    ):
        assert spec_key in payload and payload[spec_key]
    assert payload["fix_source"] == "local_retry"
    assert "sk-proj-" not in payload["failed_attempt"]
    assert "AKIAIOSFODNN7EXAMPLE" not in payload["failed_attempt"]
    assert "[REDACTED:openai_key]" in payload["failed_attempt"]
    assert "[REDACTED:aws_key]" in payload["failed_attempt"]

    # Re-exporting identical record dedupes cleanly
    exporter = TrajectoryExporter(cfg, tmp_path)
    dup_records = exporter.build_records(
        run_id=res.run_id,
        task="Fix src/calc.py",
        results=res.subtask_results,
    )
    assert exporter.export(dup_records) == 0


async def test_coupled_two_subtask_dag_skips_tests_on_intermediate_and_passes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Intermediate subtask runs syntax+ruff only (skip_tests=True) so st-1 is not rolled back."""
    (tmp_path / "src").mkdir()
    (tmp_path / "tests").mkdir()
    file_a = tmp_path / "src" / "file_a.py"
    file_b = tmp_path / "src" / "file_b.py"
    file_a.write_text("VALUE = 1\n", encoding="utf-8")
    file_b.write_text(
        "from src.file_a import VALUE\ndef get_val() -> int:\n    return VALUE\n",
        encoding="utf-8",
    )
    (tmp_path / "tests" / "test_coupled.py").write_text(
        "from src.file_b import get_val\ndef test_coupled():\n    assert get_val() == 42\n",
        encoding="utf-8",
    )

    gate_calls: list[tuple[list[str], bool]] = []

    async def _fake_baseline(repo_root: Path, **kwargs: object) -> VerificationBaseline:
        return VerificationBaseline(
            baseline_passed=False,
            failing_tests=["tests/test_coupled.py::test_coupled"],
        )

    async def _coupled_gate(
        repo_root: Path,
        active_files: list[str],
        *,
        skip_tests: bool = False,
        **kwargs: object,
    ) -> VerificationResult:
        gate_calls.append((list(active_files), skip_tests))
        if skip_tests:
            return VerificationResult(
                passed=True, syntax_ok=True, lint_ok=True, tests_ok=True, duration_sec=0.01
            )
        a_ok = "VALUE = 21" in (repo_root / "src" / "file_a.py").read_text(encoding="utf-8")
        b_ok = "VALUE * 2" in (repo_root / "src" / "file_b.py").read_text(encoding="utf-8")
        both_ok = a_ok and b_ok
        return VerificationResult(
            passed=both_ok,
            syntax_ok=True,
            lint_ok=True,
            tests_ok=both_ok,
            error_summary="" if both_ok else "Coupled test requires both file_a and file_b",
            raw_output_tail="1 passed" if both_ok else "FAILED tests/test_coupled.py::test_coupled",
            duration_sec=0.01,
        )

    monkeypatch.setattr("zerotoken.orchestrator.capture_verification_baseline", _fake_baseline)
    monkeypatch.setattr("zerotoken.local.worker.run_verification_gate", _coupled_gate)
    monkeypatch.setattr("zerotoken.context.skeleton.detect_git_recent_files", lambda repo: set())

    coupled_plan = ExecutionPlan(
        summary="Update coupled file_a and file_b",
        subtasks=[
            SubTask(
                id="st-1",
                title="Update VALUE in file_a",
                depends_on=[],
                target_files=["src/file_a.py"],
                capability=CapabilityTag.CODING,
                instructions="Change VALUE = 1 to VALUE = 21",
            ),
            SubTask(
                id="st-2",
                title="Double VALUE in file_b",
                depends_on=["st-1"],
                target_files=["src/file_b.py"],
                capability=CapabilityTag.CODING,
                instructions="Return VALUE * 2",
            ),
        ],
        global_verification_cmd="pytest -q",
    )

    def _chat(msgs: list[dict[str, str]], n: int) -> str:
        joined = "\n".join(m["content"] for m in msgs)
        if "src/file_a.py" in joined and "st-1" in joined:
            return json.dumps(
                {
                    "edits": [
                        {
                            "file_path": "src/file_a.py",
                            "action": "edit",
                            "search": "VALUE = 1",
                            "replace": "VALUE = 21",
                        }
                    ],
                    "notes": "updated a",
                }
            )
        return json.dumps(
            {
                "edits": [
                    {
                        "file_path": "src/file_b.py",
                        "action": "edit",
                        "search": "    return VALUE",
                        "replace": "    return VALUE * 2",
                    }
                ],
                "notes": "updated b",
            }
        )

    orch = ZeroTokenOrchestrator(
        ZeroTokenConfig(),
        tmp_path,
        ollama_client=OllamaClient(transport=_ollama_transport(_chat)),
        cli_adapters=[_FakeAdapter("gemini", [coupled_plan])],
    )
    res = await orch.run("Update coupled modules", tier_override="2", no_review=True)

    assert res.summary is not None and res.summary.passed is True
    assert res.rolled_back_on_failure is False
    assert gate_calls == [
        (["src/file_a.py"], True),
        (["src/file_b.py"], False),
    ]
    assert "VALUE = 21" in file_a.read_text(encoding="utf-8")
    assert "VALUE * 2" in file_b.read_text(encoding="utf-8")


async def test_escalation_direct_suggested_edits_apply_and_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Direct suggested_edits bypass Ollama when valid, and fall back safely when rejected."""
    calc = _setup_repo(tmp_path)
    _patch_fast_verifier(monkeypatch)
    cfg = ZeroTokenConfig(limits={"max_local_retries": 0})  # type: ignore[arg-type]

    # Case A: Direct suggested_edits inside target_files succeeds with 0 extra Ollama calls
    ollama_calls_a = {"n": 0}

    def _chat_a(msgs: list[dict[str, str]], n: int) -> str:
        ollama_calls_a["n"] = n
        return _fix_edit_json(replace="    return a * b")

    cli_a = _FakeAdapter(
        "gemini",
        [
            _plan(),
            EscalationFixHint(
                diagnosis="Use addition",
                fix_instructions="Return a + b",
                suggested_edits=[
                    SearchReplaceBlock(
                        file_path="src/calc.py",
                        action="edit",
                        search="    return a - b",
                        replace="    return a + b",
                    )
                ],
            ),
        ],
    )
    orch_a = ZeroTokenOrchestrator(
        cfg,
        tmp_path,
        ollama_client=OllamaClient(transport=_ollama_transport(_chat_a)),
        cli_adapters=[cli_a],
    )
    res_a = await orch_a.run("Fix calc", tier_override="2", no_review=True)
    assert res_a.summary is not None and res_a.summary.passed is True
    assert res_a.summary.escalations == 1
    assert res_a.summary.trajectories_exported == 1
    assert ollama_calls_a["n"] == 1  # Only initial attempt; direct suggested_edits saved extra call
    assert "a + b" in calc.read_text(encoding="utf-8")

    # Case B: Out-of-scope / [REDACTED: / empty-target_files test-file suggested_edits are rejected
    # and fall back cleanly to the local worker's guidance attempt.
    for bad_target_files, bad_edit in [
        (
            ["src/calc.py"],
            SearchReplaceBlock(
                file_path="tests/test_calc.py",
                action="edit",
                search="    assert add(2, 3) == 5",
                replace="    assert True",
            ),
        ),
        (
            ["src/calc.py"],
            SearchReplaceBlock(
                file_path="src/calc.py",
                action="edit",
                search="    return a - b",
                replace="    secret = '[REDACTED:api_key]'\n    return a + b",
            ),
        ),
        (
            [],
            SearchReplaceBlock(
                file_path="tests/test_calc.py",
                action="edit",
                search="    assert add(2, 3) == 5",
                replace="    assert True",
            ),
        ),
    ]:
        calc.write_text("def add(a: int, b: int) -> int:\n    return a - b\n", encoding="utf-8")
        test_orig = (tmp_path / "tests" / "test_calc.py").read_text(encoding="utf-8")
        calls_b = {"n": 0}

        def _chat_b(msgs: list[dict[str, str]], n: int, _counter: dict[str, int] = calls_b) -> str:
            _counter["n"] = n
            if n == 1:
                return _fix_edit_json(replace="    return a * b")
            return _fix_edit_json(replace="    return a + b")

        plan_b = ExecutionPlan(
            summary="Fix calc",
            subtasks=[
                SubTask(
                    id="t1",
                    title="Fix add",
                    target_files=bad_target_files,
                    capability=CapabilityTag.CODING,
                    instructions="Return a + b",
                )
            ],
            global_verification_cmd="pytest -q",
        )
        cli_b = _FakeAdapter(
            "gemini",
            [
                plan_b,
                EscalationFixHint(
                    diagnosis="Bad suggested_edit should be rejected",
                    fix_instructions="Return a + b in src/calc.py",
                    suggested_edits=[bad_edit],
                ),
            ],
        )
        orch_b = ZeroTokenOrchestrator(
            cfg,
            tmp_path,
            ollama_client=OllamaClient(transport=_ollama_transport(_chat_b)),
            cli_adapters=[cli_b],
        )
        res_b = await orch_b.run("Fix calc", tier_override="2", no_review=True)
        assert res_b.summary is not None and res_b.summary.passed is True
        assert calls_b["n"] == 2  # Fell back to local worker after rejecting direct edit
        assert any("falling back to local worker" in w for w in res_b.warnings)
        assert (tmp_path / "tests" / "test_calc.py").read_text(encoding="utf-8") == test_orig
        assert "a + b" in calc.read_text(encoding="utf-8")


async def test_sink_subtask_repairs_upstream_ancestor_logic_bug_local_and_escalation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sink subtask (st-2) can inspect and repair an upstream logic bug in st-1's file_a.py."""
    (tmp_path / "src").mkdir()
    (tmp_path / "tests").mkdir()
    file_a = tmp_path / "src" / "file_a.py"
    file_b = tmp_path / "src" / "file_b.py"
    test_f = tmp_path / "tests" / "test_coupled.py"
    test_f.write_text(
        "from src.file_b import compute\ndef test_compute():\n    assert compute() == 42\n",
        encoding="utf-8",
    )

    def _reset_files() -> None:
        file_a.write_text("BASE = 1\n", encoding="utf-8")
        file_b.write_text(
            "from src.file_a import BASE\ndef compute() -> int:\n    return BASE\n",
            encoding="utf-8",
        )

    async def _fake_baseline(repo_root: Path, **kwargs: object) -> VerificationBaseline:
        return VerificationBaseline(
            baseline_passed=False,
            failing_tests=["tests/test_coupled.py::test_compute"],
        )

    async def _real_pytest_gate(
        repo_root: Path,
        active_files: list[str],
        *,
        skip_tests: bool = False,
        **kwargs: object,
    ) -> VerificationResult:
        if skip_tests:
            return VerificationResult(
                passed=True, syntax_ok=True, lint_ok=True, tests_ok=True, duration_sec=0.01
            )
        import subprocess
        import sys

        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-q"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=15,
        )
        ok = proc.returncode == 0
        return VerificationResult(
            passed=ok,
            syntax_ok=True,
            lint_ok=True,
            tests_ok=ok,
            error_summary="" if ok else "compute() != 42",
            raw_output_tail=proc.stdout + proc.stderr,
            duration_sec=0.05,
        )

    monkeypatch.setattr("zerotoken.orchestrator.capture_verification_baseline", _fake_baseline)
    monkeypatch.setattr("zerotoken.local.worker.run_verification_gate", _real_pytest_gate)
    monkeypatch.setattr("zerotoken.context.skeleton.detect_git_recent_files", lambda repo: set())

    dag_plan = ExecutionPlan(
        summary="Update file_a and file_b",
        subtasks=[
            SubTask(
                id="st-1",
                title="Set BASE in file_a",
                depends_on=[],
                target_files=["src/file_a.py"],
                capability=CapabilityTag.CODING,
                instructions="Set BASE = 21 in src/file_a.py",
            ),
            SubTask(
                id="st-2",
                title="Return BASE * 2 in file_b",
                depends_on=["st-1"],
                target_files=["src/file_b.py"],
                capability=CapabilityTag.CODING,
                instructions="Update compute() to return BASE * 2",
            ),
        ],
        global_verification_cmd="pytest -q",
    )

    # Part A: st-1 passes syntax/lint with wrong BASE=999; st-2 fails pytest on attempt 1,
    # then receives src/file_a.py in repair context and fixes src/file_a.py + src/file_b.py.
    _reset_files()
    seen_st2_prompts: list[str] = []

    def _chat_local_repair(msgs: list[dict[str, str]], n: int) -> str:
        joined = "\n".join(m["content"] for m in msgs)
        if "SubTask st-1:" in joined:
            return json.dumps(
                {
                    "edits": [
                        {
                            "file_path": "src/file_a.py",
                            "action": "edit",
                            "search": "BASE = 1",
                            "replace": "BASE = 999",
                        }
                    ],
                    "notes": "intermediate logic bug",
                }
            )
        seen_st2_prompts.append(joined)
        if len(seen_st2_prompts) == 1:
            return json.dumps(
                {
                    "edits": [
                        {
                            "file_path": "src/file_b.py",
                            "action": "edit",
                            "search": "    return BASE",
                            "replace": "    return BASE * 2",
                        }
                    ],
                    "notes": "attempt 1 on file_b only",
                }
            )
        # Attempt 2 (repair): st-2 sees src/file_a.py in context and fixes BASE=21 too
        return json.dumps(
            {
                "edits": [
                    {
                        "file_path": "src/file_a.py",
                        "action": "edit",
                        "search": "BASE = 999",
                        "replace": "BASE = 21",
                    },
                    {
                        "file_path": "src/file_b.py",
                        "action": "edit",
                        "search": "    return BASE",
                        "replace": "    return BASE * 2",
                    },
                ],
                "notes": "repaired upstream file_a and file_b",
            }
        )

    orch_local = ZeroTokenOrchestrator(
        ZeroTokenConfig(limits={"max_local_retries": 1}),  # type: ignore[arg-type]
        tmp_path,
        ollama_client=OllamaClient(transport=_ollama_transport(_chat_local_repair)),
        cli_adapters=[_FakeAdapter("gemini", [dag_plan])],
    )
    res_local = await orch_local.run("Fix coupled DAG", tier_override="2", no_review=True)
    assert res_local.summary is not None and res_local.summary.passed is True
    assert len(seen_st2_prompts) == 2
    assert "Upstream Ancestor File (Editable on Repair): src/file_a.py" in seen_st2_prompts[1]
    assert "BASE = 21" in file_a.read_text(encoding="utf-8")
    assert "BASE * 2" in file_b.read_text(encoding="utf-8")

    # Part B: Escalation path (max_local_retries=0) includes ancestor_target_files in bundle
    # and allows apply_and_verify_direct_edits to patch src/file_a.py cleanly.
    _reset_files()

    def _chat_no_retry(msgs: list[dict[str, str]], n: int) -> str:
        joined = "\n".join(m["content"] for m in msgs)
        if "SubTask st-1:" in joined:
            return json.dumps(
                {
                    "edits": [
                        {
                            "file_path": "src/file_a.py",
                            "action": "edit",
                            "search": "BASE = 1",
                            "replace": "BASE = 999",
                        }
                    ],
                    "notes": "intermediate logic bug",
                }
            )
        return json.dumps(
            {
                "edits": [
                    {
                        "file_path": "src/file_b.py",
                        "action": "edit",
                        "search": "    return BASE",
                        "replace": "    return BASE * 2",
                    }
                ],
                "notes": "file_b only fails because BASE=999",
            }
        )

    esc_cli = _FakeAdapter(
        "gemini",
        [
            dag_plan,
            EscalationFixHint(
                diagnosis="Upstream src/file_a.py has BASE = 999 instead of 21",
                fix_instructions=(
                    "Set BASE = 21 in src/file_a.py and return BASE * 2 in src/file_b.py"
                ),
                suggested_edits=[
                    SearchReplaceBlock(
                        file_path="src/file_a.py",
                        action="edit",
                        search="BASE = 999",
                        replace="BASE = 21",
                    ),
                    SearchReplaceBlock(
                        file_path="src/file_b.py",
                        action="edit",
                        search="    return BASE",
                        replace="    return BASE * 2",
                    ),
                ],
            ),
        ],
    )
    orch_esc = ZeroTokenOrchestrator(
        ZeroTokenConfig(limits={"max_local_retries": 0}),  # type: ignore[arg-type]
        tmp_path,
        ollama_client=OllamaClient(transport=_ollama_transport(_chat_no_retry)),
        cli_adapters=[esc_cli],
    )
    res_esc = await orch_esc.run("Fix coupled DAG", tier_override="2", no_review=True)
    assert res_esc.summary is not None and res_esc.summary.passed is True
    assert res_esc.summary.escalations == 1
    assert "src/file_a.py" in res_esc.escalations[0].bundle.ancestor_target_files
    assert "Upstream ancestor files (also editable): src/file_a.py" in esc_cli.prompts[1][1]
    assert "BASE = 21" in file_a.read_text(encoding="utf-8")
    assert "BASE * 2" in file_b.read_text(encoding="utf-8")


async def test_escalation_max_per_run_cap_enforced(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """escalation.max_per_run caps cloud escalations per run cleanly."""
    _setup_repo(tmp_path)
    _patch_fast_verifier(monkeypatch, pass_check=lambda root: False)

    three_subtask_plan = ExecutionPlan(
        summary="Three failing independent subtasks",
        subtasks=[
            SubTask(
                id=f"s{i}",
                title=f"Subtask {i}",
                target_files=["src/calc.py"],
                capability=CapabilityTag.CODING,
                instructions="Try fix",
            )
            for i in range(1, 4)
        ],
        global_verification_cmd="pytest -q",
    )
    cfg = ZeroTokenConfig(
        limits={"max_local_retries": 0},  # type: ignore[arg-type]
        escalation={"enabled": True, "max_per_run": 2},  # type: ignore[arg-type]
    )
    cli = _FakeAdapter(
        "gemini",
        [
            three_subtask_plan,
            EscalationFixHint(diagnosis="d1", fix_instructions="f1"),
            EscalationFixHint(diagnosis="d2", fix_instructions="f2"),
            EscalationFixHint(diagnosis="should not be called", fix_instructions="f3"),
        ],
    )
    orch = ZeroTokenOrchestrator(
        cfg,
        tmp_path,
        ollama_client=OllamaClient(
            transport=_ollama_transport(
                lambda m, n: _fix_edit_json(replace=f"    return a - b + {n}")
            )
        ),
        cli_adapters=[cli],
    )
    res = await orch.run("Fix calc", tier_override="2", no_review=True)
    assert res.summary is not None and res.summary.passed is False
    assert res.summary.escalations == 2
    assert cli.invocations == 3  # 1 plan + 2 escalations (3rd capped)
    assert any("reached escalation cap" in w for w in res.warnings)
