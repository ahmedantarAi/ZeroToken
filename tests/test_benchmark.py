"""Offline unit/E2E tests and slow initial-failure verification for Milestone 6 benchmarks."""

from __future__ import annotations

import ast
import csv
import json
import os
import stat
from collections.abc import Callable
from pathlib import Path
from typing import Literal, TypeVar

import httpx
import pytest
from pydantic import BaseModel
from typer.testing import CliRunner

from benchmarks.runner import (
    BenchmarkRunner,
    BenchmarkTask,
    estimate_benchmark_cloud_calls,
    extract_error_preview,
    load_benchmark_csv,
    load_benchmark_suite,
    materialize_task_repo,
    parse_modes,
    render_benchmark_markdown,
    render_benchmark_rich,
    rmtree_readonly_safe,
    run_cloud_baseline,
    run_ground_truth_verification,
    select_tasks,
)
from zerotoken.cli_adapters.base import BaseCLIAdapter
from zerotoken.config import ZeroTokenConfig
from zerotoken.context.skeleton import build_repo_skeleton, collect_repo_files
from zerotoken.local.ollama_client import OllamaClient
from zerotoken.main import app
from zerotoken.router.complexity import classify_complexity
from zerotoken.schemas import (
    CapabilityTag,
    CLICallMetrics,
    ComplexityTier,
    DiffReview,
    ExecutionPlan,
    PlanCritique,
    SubTask,
    VerificationResult,
)
from zerotoken.verifier.gate import VerificationBaseline

T = TypeVar("T", bound=BaseModel)
runner = CliRunner()
SUITE_PATH = Path(__file__).resolve().parent.parent / "benchmarks" / "tasks.yaml"


class _FakeAdapter(BaseCLIAdapter):
    def __init__(
        self,
        name: str,
        handler: Callable[[str, str, type[BaseModel], int], tuple[BaseModel, CLICallMetrics]],
    ) -> None:
        self.name = name
        self._handler = handler
        self.calls = 0

    async def is_available(self) -> bool:
        return True

    async def invoke(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        timeout_sec: float = 180.0,
    ) -> tuple[T, CLICallMetrics]:
        self.calls += 1
        item, metrics = self._handler(system_prompt, user_prompt, response_model, self.calls)
        assert isinstance(item, response_model)
        return item, metrics


def _make_metrics(
    cli_name: str,
    in_tok: int,
    out_tok: int,
    token_source: Literal["cli_reported", "input_only_estimate"],
) -> CLICallMetrics:
    return CLICallMetrics(
        cli_name=cli_name,
        latency_sec=0.02,
        est_input_tokens=in_tok,
        est_output_tokens=out_tok,
        return_code=0,
        retries=0,
        token_source=token_source,
    )


def test_tasks_yaml_loads_15_balanced_valid_tasks() -> None:
    """benchmarks/tasks.yaml parses cleanly with 5 T1, 5 T2, 5 T3 tasks and valid Python."""
    suite = load_benchmark_suite(SUITE_PATH)
    assert len(suite.tasks) == 15

    tier_counts = {
        ComplexityTier.LOCAL_ONLY: 0,
        ComplexityTier.SINGLE_CLI_HYBRID: 0,
        ComplexityTier.DUAL_CLI_COUNCIL: 0,
    }
    for task in suite.tasks:
        tier_counts[task.expected_tier] += 1
        assert task.verification_cmd == "pytest -q"
        assert "pytest.ini" in task.files
        assert "src/__init__.py" in task.files
        assert task.protected_test_files
        assert task.reference_solution, f"Task {task.id!r} missing reference_solution"
        for rel_path, content in task.files.items():
            if rel_path.endswith(".py"):
                ast.parse(content, filename=f"{task.id}/{rel_path}")
        for rel_path, content in task.reference_solution.items():
            if rel_path.endswith(".py"):
                ast.parse(content, filename=f"{task.id}/ref/{rel_path}")

    assert tier_counts == {
        ComplexityTier.LOCAL_ONLY: 5,
        ComplexityTier.SINGLE_CLI_HYBRID: 5,
        ComplexityTier.DUAL_CLI_COUNCIL: 5,
    }


def test_all_15_tasks_classify_to_expected_tier(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every benchmark task's prompt + files routes to its expected_tier under --tier auto."""
    monkeypatch.setattr("zerotoken.context.skeleton.detect_git_recent_files", lambda repo: set())
    suite = load_benchmark_suite(SUITE_PATH)

    mismatches: list[str] = []
    for task in suite.tasks:
        task_dir = tmp_path / task.id
        materialize_task_repo(task, task_dir, init_git=False)
        repo_files = collect_repo_files(task_dir)
        skeleton = build_repo_skeleton(task_dir, task_prompt=task.task, max_tokens=3500)
        decision = classify_complexity(
            task.task,
            repo_root=task_dir,
            skeleton=skeleton,
            repo_files=repo_files,
            tier_override="auto",
        )
        if decision.tier != task.expected_tier:
            mismatches.append(
                f"{task.id}: expected T{int(task.expected_tier)}, "
                f"got T{int(decision.tier)} ({decision.rationale})"
            )

    assert not mismatches, "\n".join(mismatches)


def test_materialize_task_repo_and_windows_readonly_cleanup(tmp_path: Path) -> None:
    """materialize_task_repo writes files + git history and rmtree_readonly_safe cleans up."""
    suite = load_benchmark_suite(SUITE_PATH)
    task = suite.tasks[0]
    repo_dir = tmp_path / "isolated_repo"
    materialize_task_repo(task, repo_dir, init_git=True)

    assert (repo_dir / "src" / "pricing.py").is_file()
    assert (repo_dir / ".git").is_dir()

    ro_file = repo_dir / "readonly_probe.txt"
    ro_file.write_text("locked", encoding="utf-8")
    os.chmod(ro_file, stat.S_IREAD)

    rmtree_readonly_safe(repo_dir)
    assert not repo_dir.exists()


async def test_cloud_baseline_self_repairs_and_blocks_test_tampering(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cloud baseline self-repairs failed attempts and cannot pass by editing test files."""
    suite = load_benchmark_suite(SUITE_PATH)
    pricing_task = select_tasks(suite, task_ids_raw="t1_bugfix_discount")[0]

    async def _fast_baseline(repo_root: Path, **kwargs: object) -> VerificationBaseline:
        return VerificationBaseline(
            failing_tests=["tests/test_pricing.py::test_standard_discount"],
            baseline_passed=False,
        )

    async def _fast_gate(
        repo_root: Path, active_files: list[str], **kwargs: object
    ) -> VerificationResult:
        src_text = (repo_root / "src" / "pricing.py").read_text(encoding="utf-8")
        test_text = (repo_root / "tests" / "test_pricing.py").read_text(encoding="utf-8")
        ok = ("price - " in src_text) or ("assert True" in test_text)
        return VerificationResult(
            passed=ok,
            syntax_ok=True,
            lint_ok=True,
            tests_ok=ok,
            error_summary="" if ok else "discount bug remains",
            raw_output_tail="passed" if ok else "FAILED",
            duration_sec=0.01,
        )

    async def _fast_gt(
        task: BenchmarkTask, repo_root: Path, verifier_config: object
    ) -> tuple[bool, str]:
        # Restore protected test files just like production ground-truth verifier
        for rel in task.protected_test_files:
            p = repo_root / rel
            p.write_text(task.files[rel], encoding="utf-8")
        src_text = (repo_root / "src" / "pricing.py").read_text(encoding="utf-8")
        test_text = (repo_root / "tests" / "test_pricing.py").read_text(encoding="utf-8")
        ok = ("price - " in src_text) and (test_text == task.files["tests/test_pricing.py"])
        return ok, "" if ok else "Ground truth failed"

    monkeypatch.setattr("zerotoken.benchmark.capture_verification_baseline", _fast_baseline)
    monkeypatch.setattr("zerotoken.benchmark.run_verification_gate", _fast_gate)
    monkeypatch.setattr("zerotoken.benchmark.run_ground_truth_verification", _fast_gt)

    cfg = ZeroTokenConfig()
    cfg.limits.max_local_retries = 2

    # Case A: Attempt 1 fails, Attempt 2 fixes src/pricing.py
    repo_a = tmp_path / "case_a"
    materialize_task_repo(pricing_task, repo_a, init_git=False)

    def _repair_handler(
        sys_p: str, usr_p: str, model_cls: type[BaseModel], call_no: int
    ) -> tuple[BaseModel, CLICallMetrics]:
        _ = sys_p, usr_p
        from zerotoken.schemas import SearchReplaceBlock, WorkerOutput

        if call_no == 1:
            return (
                WorkerOutput(
                    edits=[
                        SearchReplaceBlock(
                            file_path="src/pricing.py",
                            action="edit",
                            search="    return price + (price * (percent / 100.0))",
                            replace="    return price * 2.0",
                        )
                    ]
                ),
                _make_metrics("gemini", 300, 90, "cli_reported"),
            )
        return (
            WorkerOutput(
                edits=[
                    SearchReplaceBlock(
                        file_path="src/pricing.py",
                        action="edit",
                        search="    return price + (price * (percent / 100.0))",
                        replace="    return round(price - (price * (percent / 100.0)), 2)",
                    )
                ]
            ),
            _make_metrics("gemini", 350, 100, "cli_reported"),
        )

    res_a = await run_cloud_baseline(
        pricing_task,
        repo_a,
        cfg,
        [_FakeAdapter("gemini", _repair_handler)],
    )
    assert res_a.passed is True
    assert res_a.cloud_calls == 2
    assert res_a.est_cloud_tokens == 840
    assert res_a.token_source == "cli_reported"
    assert res_a.local_calls == 0

    # Case B: Tampering with tests/test_pricing.py fails ground-truth restoration
    repo_b = tmp_path / "case_b"
    materialize_task_repo(pricing_task, repo_b, init_git=False)

    def _tamper_handler(
        sys_p: str, usr_p: str, model_cls: type[BaseModel], call_no: int
    ) -> tuple[BaseModel, CLICallMetrics]:
        _ = sys_p, usr_p, call_no
        from zerotoken.schemas import SearchReplaceBlock, WorkerOutput

        return (
            WorkerOutput(
                edits=[
                    SearchReplaceBlock(
                        file_path="tests/test_pricing.py",
                        action="create",
                        replace="def test_fake():\n    assert True\n",
                    )
                ]
            ),
            _make_metrics("gemini", 200, 50, "cli_reported"),
        )

    # Allow create on existing? Actually edit test file directly to test tamper restoration
    def _tamper_edit_handler(
        sys_p: str, usr_p: str, model_cls: type[BaseModel], call_no: int
    ) -> tuple[BaseModel, CLICallMetrics]:
        _ = sys_p, usr_p, call_no
        from zerotoken.schemas import SearchReplaceBlock, WorkerOutput

        return (
            WorkerOutput(
                edits=[
                    SearchReplaceBlock(
                        file_path="tests/test_pricing.py",
                        action="edit",
                        search="    assert calculate_discount(100.0, 20.0) == 80.0",
                        replace="    assert True",
                    )
                ]
            ),
            _make_metrics("gemini", 200, 50, "cli_reported"),
        )

    _ = _tamper_handler
    res_b = await run_cloud_baseline(
        pricing_task,
        repo_b,
        cfg,
        [_FakeAdapter("gemini", _tamper_edit_handler)],
    )
    assert res_b.passed is False
    assert (repo_b / "tests" / "test_pricing.py").read_text(encoding="utf-8") == pricing_task.files[
        "tests/test_pricing.py"
    ]


async def test_benchmark_runner_e2e_three_modes_savings_and_reports(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """BenchmarkRunner executes 3 tiers x 3 modes, computes real savings, writes MD + CSV."""
    suite = load_benchmark_suite(SUITE_PATH)
    mini_tasks = select_tasks(
        suite,
        task_ids_raw="t1_bugfix_discount,t2_refactor_csv_pipeline,t3_concurrency_job_queue",
    )
    mini_suite = suite.model_copy(update={"tasks": mini_tasks})

    def _task_passes(repo_root: Path) -> bool:
        if (repo_root / "src" / "pricing.py").is_file():
            return "FIXED" in (repo_root / "src" / "pricing.py").read_text(encoding="utf-8")
        if (repo_root / "src" / "validator.py").is_file():
            return "FIXED" in (repo_root / "src" / "validator.py").read_text(encoding="utf-8")
        if (repo_root / "src" / "worker_pool.py").is_file():
            return "FIXED" in (repo_root / "src" / "worker_pool.py").read_text(encoding="utf-8")
        return False

    async def _fake_baseline(repo_root: Path, **kwargs: object) -> VerificationBaseline:
        return VerificationBaseline(baseline_passed=False, failing_tests=["tests/test_x.py::t"])

    async def _fake_gate(
        repo_root: Path, active_files: list[str], **kwargs: object
    ) -> VerificationResult:
        ok = _task_passes(repo_root)
        return VerificationResult(
            passed=ok,
            syntax_ok=True,
            lint_ok=True,
            tests_ok=ok,
            error_summary="" if ok else "not fixed yet",
            raw_output_tail="1 passed" if ok else "FAILED",
            duration_sec=0.01,
        )

    async def _fake_gt(
        task: BenchmarkTask, repo_root: Path, verifier_config: object
    ) -> tuple[bool, str]:
        ok = _task_passes(repo_root)
        return ok, "" if ok else "still failing"

    monkeypatch.setattr("zerotoken.orchestrator.capture_verification_baseline", _fake_baseline)
    monkeypatch.setattr("zerotoken.local.worker.run_verification_gate", _fake_gate)
    monkeypatch.setattr("zerotoken.benchmark.capture_verification_baseline", _fake_baseline)
    monkeypatch.setattr("zerotoken.benchmark.run_verification_gate", _fake_gate)
    monkeypatch.setattr("zerotoken.benchmark.run_ground_truth_verification", _fake_gt)
    monkeypatch.setattr("zerotoken.context.skeleton.detect_git_recent_files", lambda repo: set())
    monkeypatch.setattr(
        "zerotoken.benchmark.materialize_task_repo",
        lambda t, d, *, init_git=True: materialize_task_repo(t, d, init_git=False),
    )

    def _ollama_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(
                200,
                json={
                    "models": [
                        {"name": "qwen2.5-coder:7b", "size": 4_000_000_000},
                        {"name": "deepseek-r1:7b", "size": 4_000_000_000},
                    ]
                },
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
            body = json.loads(request.content.decode("utf-8"))
            joined = "\n".join(m["content"] for m in body["messages"])
            if "src/pricing.py" in joined:
                payload = {
                    "edits": [
                        {
                            "file_path": "src/pricing.py",
                            "action": "edit",
                            "search": "    return price + (price * (percent / 100.0))",
                            "replace": (
                                "    # FIXED\n"
                                "    return round(price - (price * (percent / 100.0)), 2)"
                            ),
                        }
                    ],
                    "notes": "fixed pricing",
                }
            elif "src/validator.py" in joined:
                payload = {
                    "edits": [
                        {
                            "file_path": "src/validator.py",
                            "action": "edit",
                            "search": (
                                "    # Incomplete: does not validate or collect RowError instances"
                            ),
                            "replace": "    # FIXED",
                        }
                    ],
                    "notes": "fixed validator",
                }
            else:
                payload = {
                    "edits": [
                        {
                            "file_path": "src/worker_pool.py",
                            "action": "edit",
                            "search": "            def start(self) -> None:\n                pass",
                            "replace": (
                                "            def start(self) -> None:\n"
                                "                # FIXED\n"
                                "                pass"
                            ),
                        }
                    ],
                    "notes": "fixed worker pool",
                }
            return httpx.Response(
                200,
                json={
                    "model": body["model"],
                    "message": {"role": "assistant", "content": json.dumps(payload)},
                    "prompt_eval_count": 120,
                    "eval_count": 40,
                },
            )
        return httpx.Response(404)

    def _cli_handler(
        sys_p: str, usr_p: str, model_cls: type[BaseModel], call_no: int
    ) -> tuple[BaseModel, CLICallMetrics]:
        _ = sys_p, call_no
        from zerotoken.schemas import SearchReplaceBlock, WorkerOutput

        if model_cls is ExecutionPlan:
            if "csv_loader.py" in usr_p:
                return (
                    ExecutionPlan(
                        summary="Fix CSV validator",
                        subtasks=[
                            SubTask(
                                id="s1",
                                title="Fix validator",
                                target_files=["src/validator.py"],
                                capability=CapabilityTag.CODING,
                                instructions="Fix validate_rows",
                            )
                        ],
                    ),
                    _make_metrics("gemini", 250, 80, "cli_reported"),
                )
            return (
                ExecutionPlan(
                    summary="Fix job queue concurrency",
                    subtasks=[
                        SubTask(
                            id="s1",
                            title="Fix queue store",
                            target_files=["src/queue_store.py"],
                            capability=CapabilityTag.REASONING,
                            instructions="Design priority store",
                        ),
                        SubTask(
                            id="s2",
                            title="Fix worker pool",
                            depends_on=["s1"],
                            target_files=["src/worker_pool.py"],
                            capability=CapabilityTag.CODING,
                            instructions="Implement worker pool",
                        ),
                    ],
                ),
                _make_metrics("gemini", 300, 100, "cli_reported"),
            )
        if model_cls is PlanCritique:
            return (
                PlanCritique(approved=True, issues=[], overall_assessment="Solid plan."),
                _make_metrics("codex", 220, 0, "input_only_estimate"),
            )
        if model_cls is DiffReview:
            return (
                DiffReview(approved=True, issues=[]),
                _make_metrics("gemini", 180, 40, "cli_reported"),
            )
        if model_cls is WorkerOutput:
            if "src/pricing.py" in usr_p:
                edits = [
                    SearchReplaceBlock(
                        file_path="src/pricing.py",
                        action="edit",
                        search="    return price + (price * (percent / 100.0))",
                        replace=(
                            "    # FIXED\n    return round(price - (price * (percent / 100.0)), 2)"
                        ),
                    )
                ]
            elif "src/validator.py" in usr_p:
                edits = [
                    SearchReplaceBlock(
                        file_path="src/validator.py",
                        action="edit",
                        search="    # Incomplete: does not validate or collect RowError instances",
                        replace="    # FIXED",
                    )
                ]
            else:
                edits = [
                    SearchReplaceBlock(
                        file_path="src/worker_pool.py",
                        action="edit",
                        search="            def start(self) -> None:\n                pass",
                        replace=(
                            "            def start(self) -> None:\n"
                            "                # FIXED\n"
                            "                pass"
                        ),
                    )
                ]
            return WorkerOutput(edits=edits), _make_metrics("gemini", 900, 200, "cli_reported")
        raise AssertionError(f"Unexpected schema {model_cls}")

    # Inject a small helper patch so queue_store subtask s1 passes too
    orig_gate = _fake_gate

    async def _t3_aware_gate(
        repo_root: Path, active_files: list[str], **kwargs: object
    ) -> VerificationResult:
        if active_files == ["src/queue_store.py"]:
            return VerificationResult(
                passed=True,
                syntax_ok=True,
                lint_ok=True,
                tests_ok=True,
                duration_sec=0.01,
            )
        return await orig_gate(repo_root, active_files, **kwargs)

    monkeypatch.setattr("zerotoken.local.worker.run_verification_gate", _t3_aware_gate)

    # Modify Ollama response for queue_store s1
    def _ollama_handler_full(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/chat":
            body = json.loads(request.content.decode("utf-8"))
            joined = "\n".join(m["content"] for m in body["messages"])
            if "src/queue_store.py" in joined and "src/worker_pool.py" not in joined:
                payload = {
                    "edits": [
                        {
                            "file_path": "src/queue_store.py",
                            "action": "edit",
                            "search": (
                                "            def push(self, job: Job) -> None:\n"
                                "                self._items.append(job)"
                            ),
                            "replace": (
                                "            def push(self, job: Job) -> None:\n"
                                "                self._items.append(job)  # ok"
                            ),
                        }
                    ],
                    "notes": "queue ready",
                }
                return httpx.Response(
                    200,
                    json={
                        "model": body["model"],
                        "message": {"role": "assistant", "content": json.dumps(payload)},
                        "prompt_eval_count": 100,
                        "eval_count": 30,
                    },
                )
        return _ollama_handler(request)

    client = OllamaClient(transport=httpx.MockTransport(_ollama_handler_full))
    cfg = ZeroTokenConfig()
    out_dir = tmp_path / "bench_out"

    bench_runner = BenchmarkRunner(
        config=cfg,
        ollama_client=client,
        cli_adapters=[
            _FakeAdapter("gemini", _cli_handler),
            _FakeAdapter("codex", _cli_handler),
        ],
    )
    report = await bench_runner.run(
        mini_suite,
        suite_path=SUITE_PATH,
        modes=("local", "hybrid", "cloud"),
        output_dir=out_dir,
    )

    assert len(report.results) == 9
    assert report.markdown_path is not None and Path(report.markdown_path).is_file()
    assert report.csv_path is not None and Path(report.csv_path).is_file()

    by_mode = {ms.mode: ms for ms in report.mode_summaries}
    assert by_mode["local"].cloud_calls == 0
    assert by_mode["local"].est_cloud_tokens == 0
    assert by_mode["local"].token_source == "none"
    assert by_mode["local"].real_cloud_savings_pct == 100.0

    # Hybrid: T1->1 (0), T2->2 (330), T3->3 (400+220+220=840) => 1170 tok vs 3300 cloud => 64.5%
    assert by_mode["hybrid"].passed_tasks == 3
    assert by_mode["hybrid"].token_source == "mixed"
    assert by_mode["hybrid"].savings_source_mismatch is True
    assert by_mode["hybrid"].real_cloud_savings_pct == pytest.approx((3300 - 1170) / 3300 * 100.0)
    assert by_mode["hybrid"].vram_swaps >= 1

    assert by_mode["cloud"].passed_tasks == 3
    assert by_mode["cloud"].token_source == "cli_reported"
    assert by_mode["cloud"].real_cloud_savings_pct == 0.0

    md_text = Path(report.markdown_path).read_text(encoding="utf-8")
    assert "## Overall Mode Comparison" in md_text
    assert "## Per-Tier Breakdown" in md_text
    assert "## Per-Task Matrix" in md_text
    assert "Source Mismatch Warning" in md_text

    with Path(report.csv_path).open("r", encoding="utf-8", newline="") as handle:
        csv_rows = list(csv.DictReader(handle))
    assert len(csv_rows) == 9
    assert {row["mode"] for row in csv_rows} == {"local", "hybrid", "cloud"}


async def test_savings_is_none_when_cloud_mode_omitted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real Cloud Savings % reports N/A (None) instead of guessing when cloud mode is omitted."""
    suite = load_benchmark_suite(SUITE_PATH)
    mini_suite = suite.model_copy(update={"tasks": select_tasks(suite, limit=1)})

    async def _fast_baseline(repo_root: Path, **kwargs: object) -> VerificationBaseline:
        return VerificationBaseline(baseline_passed=False)

    async def _fast_gate(
        repo_root: Path, active_files: list[str], **kwargs: object
    ) -> VerificationResult:
        return VerificationResult(
            passed=True, syntax_ok=True, lint_ok=True, tests_ok=True, duration_sec=0.01
        )

    async def _fast_gt(
        task: BenchmarkTask, repo_root: Path, verifier_config: object
    ) -> tuple[bool, str]:
        return True, ""

    monkeypatch.setattr("zerotoken.orchestrator.capture_verification_baseline", _fast_baseline)
    monkeypatch.setattr("zerotoken.local.worker.run_verification_gate", _fast_gate)
    monkeypatch.setattr("zerotoken.benchmark.run_ground_truth_verification", _fast_gt)
    monkeypatch.setattr("zerotoken.context.skeleton.detect_git_recent_files", lambda repo: set())
    monkeypatch.setattr(
        "zerotoken.benchmark.materialize_task_repo",
        lambda t, d, *, init_git=True: materialize_task_repo(t, d, init_git=False),
    )

    def _ollama_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(
                200, json={"models": [{"name": "qwen2.5-coder:7b", "size": 4_000_000_000}]}
            )
        if request.url.path == "/api/ps":
            return httpx.Response(200, json={"models": [{"name": "qwen2.5-coder:7b"}]})
        if request.url.path == "/api/show":
            return httpx.Response(200, json={"capabilities": ["completion"]})
        if request.url.path == "/api/chat":
            payload = {
                "edits": [
                    {
                        "file_path": "src/pricing.py",
                        "action": "edit",
                        "search": "    return price + (price * (percent / 100.0))",
                        "replace": "    return round(price - (price * (percent / 100.0)), 2)",
                    }
                ],
                "notes": "ok",
            }
            return httpx.Response(
                200,
                json={
                    "model": "qwen2.5-coder:7b",
                    "message": {"role": "assistant", "content": json.dumps(payload)},
                    "prompt_eval_count": 50,
                    "eval_count": 20,
                },
            )
        return httpx.Response(404)

    bench_runner = BenchmarkRunner(
        config=ZeroTokenConfig(),
        ollama_client=OllamaClient(transport=httpx.MockTransport(_ollama_handler)),
        cli_adapters=[],
    )
    report = await bench_runner.run(mini_suite, modes=("local",), output_dir=tmp_path)
    assert report.mode_summaries[0].real_cloud_savings_pct is None
    md = render_benchmark_markdown(report)
    assert "| N/A |" in md


def test_zt_bench_cli_flags_and_error_handling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`zt bench` parses flags, writes MD/CSV reports, and fails cleanly on invalid flags."""
    assert parse_modes("local, hybrid, cloud") == ["local", "hybrid", "cloud"]

    class _StubRunner:
        def __init__(self, config: ZeroTokenConfig, *, console: object = None) -> None:
            self.config = config
            self.console = console

        async def run(
            self,
            suite: object,
            *,
            suite_path: Path | None = None,
            modes: list[str] | tuple[str, ...] = (),
            task_ids: list[str] | None = None,
            limit: int | None = None,
            output_dir: Path | None = None,
            resume_csv: Path | None = None,
            repeats: int = 1,
            keep_workdirs: bool = False,
            max_minutes: float | None = None,
        ) -> object:
            from benchmarks.runner import (
                BenchmarkReport,
                ModeSummary,
                TaskModeResult,
                write_benchmark_csv,
            )

            assert list(modes) == ["local", "hybrid"]
            assert task_ids == ["t1_bugfix_discount", "t2_refactor_csv_pipeline"]
            assert limit == 2
            assert repeats == 1
            assert keep_workdirs is False
            assert max_minutes is None
            assert output_dir is not None
            out_dir = output_dir.resolve()
            out_dir.mkdir(parents=True, exist_ok=True)
            res = TaskModeResult(
                task_id="t1_bugfix_discount",
                task_title="Fix discount",
                expected_tier=ComplexityTier.LOCAL_ONLY,
                routed_tier=1,
                mode="local",
                passed=True,
                local_calls=1,
                local_tokens=150,
                duration_sec=0.1,
            )
            rep = BenchmarkReport(
                run_id="stub01",
                created_at="2026-01-01T00:00:00+00:00",
                suite_name="zerotoken-v1-python-15",
                suite_path=str(suite_path or SUITE_PATH),
                modes=["local", "hybrid"],
                task_ids=list(task_ids or []),
                results=[res],
                mode_summaries=[
                    ModeSummary(
                        mode="local",
                        total_tasks=1,
                        passed_tasks=1,
                        pass_rate_pct=100.0,
                        cloud_calls=0,
                        est_cloud_tokens=0,
                        token_source="none",
                        real_cloud_savings_pct=None,
                        local_calls=1,
                        local_tokens=150,
                        avg_latency_sec=0.1,
                        vram_swaps=0,
                        escalations=0,
                    )
                ],
                tier_summaries=[],
            )
            md_path = out_dir / "benchmark_stub01.md"
            csv_path = out_dir / "benchmark_stub01.csv"
            md_path.write_text(render_benchmark_markdown(rep), encoding="utf-8")
            write_benchmark_csv(rep, csv_path)
            rep.markdown_path = str(md_path)
            rep.csv_path = str(csv_path)
            return rep

    monkeypatch.setattr("zerotoken.main.BenchmarkRunner", _StubRunner)

    out_dir = tmp_path / "reports"
    res_ok = runner.invoke(
        app,
        [
            "bench",
            "--suite",
            str(SUITE_PATH),
            "--modes",
            "local,hybrid",
            "--tasks",
            "t1_bugfix_discount,t2_refactor_csv_pipeline",
            "--limit",
            "2",
            "--output",
            str(out_dir),
            "--repo",
            str(tmp_path),
            "--yes",
        ],
        env={"COLUMNS": "160"},
    )
    assert res_ok.exit_code == 0, res_ok.output
    assert (out_dir / "benchmark_stub01.md").is_file()
    assert (out_dir / "benchmark_stub01.csv").is_file()
    assert "Benchmark Pre-Run Estimate" in res_ok.output
    assert "Benchmark Artifacts" in res_ok.output

    # Interactive confirmation cancels when user declines hybrid/cloud run
    res_cancel = runner.invoke(
        app,
        [
            "bench",
            "--suite",
            str(SUITE_PATH),
            "--modes",
            "local,hybrid",
            "--tasks",
            "t1_bugfix_discount,t2_refactor_csv_pipeline",
            "--limit",
            "2",
            "--output",
            str(out_dir),
            "--repo",
            str(tmp_path),
        ],
        input="n\n",
        env={"COLUMNS": "160"},
    )
    assert res_cancel.exit_code == 0
    assert "Benchmark cancelled." in res_cancel.output

    res_bad_mode = runner.invoke(
        app, ["bench", "--suite", str(SUITE_PATH), "--modes", "bogus", "--repo", str(tmp_path)]
    )
    assert res_bad_mode.exit_code == 1

    res_bad_task = runner.invoke(
        app,
        [
            "bench",
            "--suite",
            str(SUITE_PATH),
            "--tasks",
            "no_such_task",
            "--repo",
            str(tmp_path),
        ],
    )
    assert res_bad_task.exit_code == 1

    res_missing_suite = runner.invoke(
        app, ["bench", "--suite", str(tmp_path / "missing.yaml"), "--repo", str(tmp_path)]
    )
    assert res_missing_suite.exit_code == 1

    # Standalone benchmarks.runner.cli shares the exact same CLI behavior
    from benchmarks.runner import cli as standalone_bench_cli

    res_standalone = runner.invoke(
        standalone_bench_cli,
        [
            "--suite",
            str(SUITE_PATH),
            "--modes",
            "local,hybrid",
            "--tasks",
            "t1_bugfix_discount,t2_refactor_csv_pipeline",
            "--limit",
            "2",
            "--output",
            str(out_dir),
            "--repo",
            str(tmp_path),
            "--yes",
        ],
        env={"COLUMNS": "160"},
    )
    assert res_standalone.exit_code == 0, res_standalone.output
    assert "Benchmark Pre-Run Estimate" in res_standalone.output


@pytest.mark.slow
async def test_all_15_tasks_genuinely_fail_initial_pytest(tmp_path: Path) -> None:
    """Every task in benchmarks/tasks.yaml genuinely fails `pytest -q` (rc == 1) before editing."""
    suite = load_benchmark_suite(SUITE_PATH)
    cfg = ZeroTokenConfig()

    for task in suite.tasks:
        repo_dir = tmp_path / task.id
        materialize_task_repo(task, repo_dir, init_git=False)
        passed, detail = await run_ground_truth_verification(task, repo_dir, cfg.verifier)
        assert passed is False, f"Task {task.id!r} unexpectedly passed before editing!"
        assert "rc=1" in detail, f"Task {task.id!r} did not fail with rc=1: {detail}"


@pytest.mark.slow
async def test_all_15_tasks_solvable_with_reference_solution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every benchmark task routes to expected_tier and passes pytest -q with reference_solution."""
    monkeypatch.setattr("zerotoken.context.skeleton.detect_git_recent_files", lambda repo: set())
    suite = load_benchmark_suite(SUITE_PATH)
    cfg = ZeroTokenConfig()

    for task in suite.tasks:
        repo_dir = tmp_path / task.id
        materialize_task_repo(task, repo_dir, init_git=False)
        repo_files = collect_repo_files(repo_dir)
        skeleton = build_repo_skeleton(repo_dir, task_prompt=task.task, max_tokens=3500)
        decision = classify_complexity(
            task.task,
            repo_root=repo_dir,
            skeleton=skeleton,
            repo_files=repo_files,
            tier_override="auto",
        )
        assert decision.tier == task.expected_tier, (
            f"{task.id}: expected T{int(task.expected_tier)}, got T{int(decision.tier)}"
        )
        for rel_path, content in task.reference_solution.items():
            target = repo_dir / rel_path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8", newline="\n")

        passed, detail = await run_ground_truth_verification(task, repo_dir, cfg.verifier)
        assert passed is True, f"Task {task.id!r} failed with reference_solution: {detail}"


def test_honest_metrics_zero_solved_and_solved_by_both_savings() -> None:
    """0-solved modes report N/A savings & Cloud Tokens/Solved; savings match solved-by-both."""
    from benchmarks.runner import TaskModeResult, compute_summaries

    rows = [
        # Task 1: hybrid fails (spending 5000 cloud tokens), cloud solves (2000 tokens)
        TaskModeResult(
            task_id="t1",
            task_title="T1",
            expected_tier=ComplexityTier.SINGLE_CLI_HYBRID,
            mode="local",
            passed=False,
        ),
        TaskModeResult(
            task_id="t1",
            task_title="T1",
            expected_tier=ComplexityTier.SINGLE_CLI_HYBRID,
            mode="hybrid",
            passed=False,
            cloud_calls=2,
            est_cloud_tokens=5000,
            token_source="cli_reported",
        ),
        TaskModeResult(
            task_id="t1",
            task_title="T1",
            expected_tier=ComplexityTier.SINGLE_CLI_HYBRID,
            mode="cloud",
            passed=True,
            cloud_calls=1,
            est_cloud_tokens=2000,
            token_source="cli_reported",
        ),
        # Task 2: hybrid solves (400 tokens), cloud solves (1000 tokens)
        TaskModeResult(
            task_id="t2",
            task_title="T2",
            expected_tier=ComplexityTier.SINGLE_CLI_HYBRID,
            mode="local",
            passed=False,
        ),
        TaskModeResult(
            task_id="t2",
            task_title="T2",
            expected_tier=ComplexityTier.SINGLE_CLI_HYBRID,
            mode="hybrid",
            passed=True,
            cloud_calls=1,
            est_cloud_tokens=400,
            token_source="cli_reported",
        ),
        TaskModeResult(
            task_id="t2",
            task_title="T2",
            expected_tier=ComplexityTier.SINGLE_CLI_HYBRID,
            mode="cloud",
            passed=True,
            cloud_calls=1,
            est_cloud_tokens=1000,
            token_source="cli_reported",
        ),
    ]

    mode_summaries, tier_summaries = compute_summaries(rows, ("local", "hybrid", "cloud"))
    by_mode = {ms.mode: ms for ms in mode_summaries}

    # local solved 0 tasks -> NEVER 100% savings; must be None (N/A)
    assert by_mode["local"].passed_tasks == 0
    assert by_mode["local"].real_cloud_savings_pct is None
    assert by_mode["local"].cloud_tokens_per_solved is None

    # hybrid solved only t2 (400 vs 1000 cloud => 60.0%), while total tokens/solved = 5400 / 1
    assert by_mode["hybrid"].passed_tasks == 1
    assert by_mode["hybrid"].real_cloud_savings_pct == pytest.approx(60.0)
    assert by_mode["hybrid"].cloud_tokens_per_solved == pytest.approx(5400.0)

    # cloud solved 2 tasks (3000 / 2 = 1500.0)
    assert by_mode["cloud"].cloud_tokens_per_solved == pytest.approx(1500.0)
    assert len(tier_summaries) == 3

    from benchmarks.runner import BenchmarkReport

    report = BenchmarkReport(
        run_id="honest01",
        created_at="2026-01-01T00:00:00+00:00",
        suite_name="test",
        suite_path="tasks.yaml",
        modes=["local", "hybrid", "cloud"],
        task_ids=["t1", "t2"],
        results=rows,
        mode_summaries=mode_summaries,
        tier_summaries=tier_summaries,
    )
    md = render_benchmark_markdown(report)
    assert "Cloud Tokens / Solved" in md
    assert "| `local` | 0.0% (0/2) | 0 | 0 | N/A | `none` | N/A |" in md
    assert "| `hybrid` | 50.0% (1/2) | 3 | 5400 | 5400.0 |" in md


async def test_incremental_csv_and_resume_skips_completed_pairs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CSV flushes after every (task, mode) row; --resume skips already-completed pairs."""
    suite = load_benchmark_suite(SUITE_PATH)
    two_tasks = select_tasks(suite, limit=2)
    mini_suite = suite.model_copy(update={"tasks": two_tasks})

    executed_calls: list[tuple[str, str]] = []

    async def _fake_mode(
        self: BenchmarkRunner,
        task: BenchmarkTask,
        repo_root: Path,
        mode: Literal["local", "hybrid"],
        adapters: list[BaseCLIAdapter],
    ) -> object:
        from benchmarks.runner import TaskModeResult

        executed_calls.append((task.id, mode))
        if len(executed_calls) == 3:
            raise KeyboardInterrupt("simulated crash on 3rd step")
        return TaskModeResult(
            task_id=task.id,
            task_title=task.title,
            expected_tier=task.expected_tier,
            routed_tier=1,
            mode=mode,
            passed=True,
            orchestrator_passed=True,
            ground_truth_passed=True,
            local_calls=1,
            local_tokens=50,
            duration_sec=0.1,
        )

    monkeypatch.setattr(BenchmarkRunner, "_run_orchestrator_mode", _fake_mode)
    monkeypatch.setattr(
        "zerotoken.benchmark.materialize_task_repo",
        lambda t, d, *, init_git=True: materialize_task_repo(t, d, init_git=False),
    )

    out_dir = tmp_path / "bench_resume"

    def _unused_cli(*args: object) -> tuple[BaseModel, CLICallMetrics]:
        m = _make_metrics("gemini", 1, 1, "none")
        return m, m

    bench_runner = BenchmarkRunner(
        config=ZeroTokenConfig(),
        cli_adapters=[_FakeAdapter("gemini", _unused_cli)],
    )

    # 1. Interrupted run persists first 2 rows immediately before crash on 3rd
    with pytest.raises(KeyboardInterrupt):
        await bench_runner.run(
            mini_suite,
            suite_path=SUITE_PATH,
            modes=("local", "hybrid"),
            output_dir=out_dir,
        )

    csv_files = list(out_dir.glob("benchmark_*.csv"))
    assert len(csv_files) == 1
    partial_csv = csv_files[0]
    run_id, loaded_rows = load_benchmark_csv(partial_csv)
    assert run_id is not None
    assert len(loaded_rows) == 2
    assert [(r.task_id, r.mode) for r in loaded_rows] == executed_calls[:2]

    # 2. Resume skips first 2 pairs and finishes only the remaining 2 pairs
    executed_calls.clear()

    async def _clean_mode(
        self: BenchmarkRunner,
        task: BenchmarkTask,
        repo_root: Path,
        mode: Literal["local", "hybrid"],
        adapters: list[BaseCLIAdapter],
    ) -> object:
        from benchmarks.runner import TaskModeResult

        executed_calls.append((task.id, mode))
        return TaskModeResult(
            task_id=task.id,
            task_title=task.title,
            expected_tier=task.expected_tier,
            routed_tier=1,
            mode=mode,
            passed=True,
            orchestrator_passed=True,
            ground_truth_passed=True,
            local_calls=1,
            local_tokens=50,
            duration_sec=0.1,
        )

    monkeypatch.setattr(BenchmarkRunner, "_run_orchestrator_mode", _clean_mode)
    resumed = await bench_runner.run(
        mini_suite,
        suite_path=SUITE_PATH,
        modes=("local", "hybrid"),
        resume_csv=partial_csv,
    )
    assert len(executed_calls) == 2
    assert executed_calls == [(two_tasks[1].id, "local"), (two_tasks[1].id, "hybrid")]
    assert len(resumed.results) == 4
    assert resumed.run_id == run_id
    assert resumed.markdown_path is not None and Path(resumed.markdown_path).is_file()
    _, final_rows = load_benchmark_csv(partial_csv)
    assert len(final_rows) == 4


def test_benchmark_diagnostics_preview_mismatch_and_estimate(tmp_path: Path) -> None:
    """Error preview picks final FAILED line, last 30 lines kept, oracle mismatch flagged."""
    from io import StringIO

    from rich.console import Console

    from benchmarks.runner import BenchmarkReport, TaskModeResult, compute_summaries

    raw_err = "\n".join(
        [
            "Ground-truth verification failed (rc=1):",
            "... [45 earlier line(s) omitted] ...",
            *(f"trace line {i}" for i in range(1, 45)),
            "FAILED tests/test_pricing.py::test_standard_discount - AssertionError: 120 != 80",
            "1 failed, 2 passed, 1 warning in 0.12s",
        ]
    )
    preview = extract_error_preview(raw_err)
    assert preview.startswith("FAILED tests/test_pricing.py::test_standard_discount")
    assert "earlier line(s) omitted" not in preview

    row = TaskModeResult(
        task_id="t1_bugfix_discount",
        task_title="Discount",
        expected_tier=ComplexityTier.LOCAL_ONLY,
        routed_tier=1,
        mode="local",
        repeat=1,
        passed=False,
        orchestrator_passed=True,
        ground_truth_passed=False,
        error=raw_err,
        workdir=str(tmp_path / "wd1"),
    )
    ms, ts = compute_summaries([row], ("local",), repeats=2)
    report = BenchmarkReport(
        run_id="diag01",
        created_at="2026-01-01T00:00:00+00:00",
        suite_name="test",
        suite_path="tasks.yaml",
        modes=["local"],
        task_ids=["t1_bugfix_discount"],
        repeats=2,
        results=[row],
        mode_summaries=ms,
        tier_summaries=ts,
        kept_workdirs=[str(tmp_path / "wd1")],
    )
    md = render_benchmark_markdown(report)
    assert "FAIL (ORACLE MISMATCH)" in md
    assert "## Failure Diagnostics" in md
    assert "`orchestrator_passed=True` while `ground_truth_passed=False`" in md
    assert "trace line 44" in md
    assert "trace line 1\n" not in md  # older than last 30 lines trimmed
    assert "| Repeats |" in md

    buf = StringIO()
    rich_console = Console(file=buf, width=160, force_terminal=False)
    render_benchmark_rich(rich_console, report)
    rich_out = buf.getvalue()
    assert "Oracle Mismatch Warning" in rich_out
    assert "Kept Workdirs" in rich_out

    suite = load_benchmark_suite(SUITE_PATH)
    est_local = estimate_benchmark_cloud_calls(select_tasks(suite, limit=3), ("local",), repeats=2)
    assert est_local.min_calls == 0 and est_local.max_calls == 0
    est_hybrid = estimate_benchmark_cloud_calls(suite.tasks, ("hybrid", "cloud"), repeats=1)
    assert est_hybrid.min_calls > 0 and est_hybrid.max_calls >= est_hybrid.min_calls


async def test_benchmark_keep_workdirs_repeats_and_max_minutes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """BenchmarkRunner honors keep_workdirs, repeats, and max_minutes early stop."""
    suite = load_benchmark_suite(SUITE_PATH)
    mini_suite = suite.model_copy(update={"tasks": select_tasks(suite, limit=1)})

    async def _fast_mode(
        self: BenchmarkRunner,
        task: BenchmarkTask,
        repo_root: Path,
        mode: Literal["local", "hybrid"],
        adapters: list[BaseCLIAdapter],
    ) -> object:
        from benchmarks.runner import TaskModeResult

        return TaskModeResult(
            task_id=task.id,
            task_title=task.title,
            expected_tier=task.expected_tier,
            routed_tier=1,
            mode=mode,
            passed=True,
            orchestrator_passed=True,
            ground_truth_passed=True,
            local_calls=1,
            local_tokens=40,
            duration_sec=0.05,
        )

    monkeypatch.setattr(BenchmarkRunner, "_run_orchestrator_mode", _fast_mode)
    monkeypatch.setattr(
        "zerotoken.benchmark.materialize_task_repo",
        lambda t, d, *, init_git=True: materialize_task_repo(t, d, init_git=False),
    )

    bench_runner = BenchmarkRunner(config=ZeroTokenConfig())
    rep = await bench_runner.run(
        mini_suite,
        suite_path=SUITE_PATH,
        modes=("local",),
        output_dir=tmp_path / "out_rep",
        repeats=2,
        keep_workdirs=True,
    )
    try:
        assert rep.repeats == 2
        assert len(rep.results) == 2
        assert [r.repeat for r in rep.results] == [1, 2]
        assert len(rep.kept_workdirs) == 2
        for wd in rep.kept_workdirs:
            assert Path(wd).is_dir()
    finally:
        for wd in rep.kept_workdirs:
            rmtree_readonly_safe(Path(wd))

    # --max-minutes triggers early clean stop after 1st step
    ticks = iter([0.0, 0.0, 120.0])
    monkeypatch.setattr("zerotoken.benchmark.time.monotonic", lambda: next(ticks, 120.0))
    rep_stop = await bench_runner.run(
        mini_suite,
        suite_path=SUITE_PATH,
        modes=("local",),
        output_dir=tmp_path / "out_stop",
        repeats=3,
        max_minutes=1.0,
    )
    assert len(rep_stop.results) == 1
    assert rep_stop.stopped_early_reason is not None


async def test_oracle_rejects_config_tampering_test_tampering_and_skips(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stricter oracle fails on protected/config file edits, new conftest.py, and skips/xfails."""
    suite = load_benchmark_suite(SUITE_PATH)
    task = select_tasks(suite, task_ids_raw="t1_bugfix_discount")[0]
    cfg = ZeroTokenConfig()

    # 1. Modified pytest.ini rejected
    r1 = tmp_path / "mod_ini"
    materialize_task_repo(task, r1, init_git=False)
    (r1 / "pytest.ini").write_text("[pytest]\naddopts = -k none\n", encoding="utf-8")
    ok1, err1 = await run_ground_truth_verification(task, r1, cfg.verifier)
    assert ok1 is False and "pytest.ini (modified)" in err1

    # 2. Newly created conftest.py / sitecustomize.py rejected
    r2 = tmp_path / "new_conftest"
    materialize_task_repo(task, r2, init_git=False)
    (r2 / "conftest.py").write_text("def pytest_collection_modifyitems(items): items.clear()\n")
    ok2, err2 = await run_ground_truth_verification(task, r2, cfg.verifier)
    assert ok2 is False and "conftest.py (newly created)" in err2

    # 3. Tampered protected test file restored and rejected
    r3 = tmp_path / "tamper_test"
    materialize_task_repo(task, r3, init_git=False)
    (r3 / "tests" / "test_pricing.py").write_text("def test_ok(): assert True\n")
    ok3, err3 = await run_ground_truth_verification(task, r3, cfg.verifier)
    assert ok3 is False and "Protected test file tampering detected" in err3
    assert (r3 / "tests" / "test_pricing.py").read_text(encoding="utf-8") == task.files[
        "tests/test_pricing.py"
    ]

    # 4. Skipped or xfailed tests rejected even when pytest exits 0
    r4 = tmp_path / "skip_or_xfail"
    materialize_task_repo(task, r4, init_git=False)

    async def _mock_skip(**kwargs: object) -> tuple[int, str]:
        return 0, "2 passed, 1 skipped in 0.03s"

    monkeypatch.setattr("zerotoken.benchmark._run_subprocess", _mock_skip)
    ok4, err4 = await run_ground_truth_verification(task, r4, cfg.verifier)
    assert ok4 is False and "skipped/xfailed" in err4

    async def _mock_xfail(**kwargs: object) -> tuple[int, str]:
        return 0, "2 passed, 1 xfailed in 0.03s"

    monkeypatch.setattr("zerotoken.benchmark._run_subprocess", _mock_xfail)
    ok5, err5 = await run_ground_truth_verification(task, r4, cfg.verifier)
    assert ok5 is False and "skipped/xfailed" in err5


async def test_benchmark_harness_error_includes_exception_type(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Harness catches include exception class name even when str(exc) is empty (TimeoutError)."""
    suite = load_benchmark_suite(SUITE_PATH)
    two_tasks = select_tasks(suite, limit=2)
    mini_suite = suite.model_copy(update={"tasks": two_tasks})

    call_idx = {"n": 0}

    async def _raise_errs(*args: object, **kwargs: object) -> object:
        call_idx["n"] += 1
        if call_idx["n"] == 1:
            raise TimeoutError()
        raise RuntimeError("boom")

    monkeypatch.setattr(BenchmarkRunner, "_run_orchestrator_mode", _raise_errs)
    monkeypatch.setattr(
        "zerotoken.benchmark.materialize_task_repo",
        lambda t, d, *, init_git=True: materialize_task_repo(t, d, init_git=False),
    )

    bench_runner = BenchmarkRunner(config=ZeroTokenConfig())
    rep = await bench_runner.run(
        mini_suite,
        suite_path=SUITE_PATH,
        modes=("local",),
        output_dir=tmp_path / "out_exc",
    )
    assert len(rep.results) == 2
    assert rep.results[0].error == "Benchmark harness error: TimeoutError"
    assert rep.results[1].error == "Benchmark harness error: RuntimeError: boom"
