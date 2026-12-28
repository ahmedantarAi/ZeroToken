"""Offline mocked E2E tests for Tier 1 pipeline (`orchestrator.py` and `zt run`)."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from zerotoken.config import ZeroTokenConfig
from zerotoken.local.ollama_client import OllamaClient
from zerotoken.main import app
from zerotoken.orchestrator import ZeroTokenOrchestrator
from zerotoken.schemas import (
    CapabilityTag,
    ExecutionPlan,
    SubTask,
    VerificationResult,
)
from zerotoken.telemetry.db import TelemetryDB
from zerotoken.verifier.gate import VerificationBaseline

runner = CliRunner()


def test_cli_zt_run_tier1_e2e_self_repair_and_tier2_exit2(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`zt run --tier 1` self-repairs offline with 0 cloud calls; Tier 2/3 exits with code 2."""
    src_dir = tmp_path / "src"
    tests_dir = tmp_path / "tests"
    src_dir.mkdir()
    tests_dir.mkdir()
    calc = src_dir / "calc.py"
    calc.write_text("def add(a: int, b: int) -> int:\n    return a - b\n", encoding="utf-8")
    (tests_dir / "test_calc.py").write_text(
        "from src.calc import add\ndef test_add():\n    assert add(2, 3) == 5\n",
        encoding="utf-8",
    )

    chat_count = 0

    def _ollama_handler(request: httpx.Request) -> httpx.Response:
        nonlocal chat_count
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
                    "model_info": {"qwen2.context_length": 32768},
                    "capabilities": ["completion"],
                },
            )
        if request.url.path == "/api/chat":
            chat_count += 1
            if chat_count == 1:
                # Deliberate syntax error on attempt 1
                payload = {
                    "edits": [
                        {
                            "file_path": "src/calc.py",
                            "action": "edit",
                            "search": "    return a - b",
                            "replace": "    return a +",
                        }
                    ],
                    "notes": "oops",
                }
            else:
                payload = {
                    "edits": [
                        {
                            "file_path": "src/calc.py",
                            "action": "edit",
                            "search": "    return a - b",
                            "replace": "    return a + b",
                        }
                    ],
                    "notes": "fixed",
                }
            return httpx.Response(
                200,
                json={
                    "model": "qwen2.5-coder:7b",
                    "message": {"role": "assistant", "content": json.dumps(payload)},
                    "prompt_eval_count": 150,
                    "eval_count": 60,
                },
            )
        return httpx.Response(404)

    monkeypatch.setattr(
        "zerotoken.orchestrator.OllamaClient",
        lambda **kwargs: OllamaClient(transport=httpx.MockTransport(_ollama_handler)),
    )

    async def _fake_baseline(repo_root: Path, **kwargs: object) -> VerificationBaseline:
        return VerificationBaseline(
            baseline_passed=False,
            failing_tests=["tests/test_calc.py::test_add"],
        )

    async def _fake_gate(
        repo_root: Path, active_files: list[str], **kwargs: object
    ) -> VerificationResult:
        source = (repo_root / "src" / "calc.py").read_text(encoding="utf-8")
        try:
            compile(source, "src/calc.py", "exec")
        except SyntaxError as exc:
            return VerificationResult(
                passed=False,
                syntax_ok=False,
                lint_ok=False,
                tests_ok=False,
                error_summary=f"SyntaxError: {exc.msg}",
                raw_output_tail=f"SyntaxError: {exc.msg}",
                duration_sec=0.01,
            )
        if "a + b" in source:
            return VerificationResult(
                passed=True,
                syntax_ok=True,
                lint_ok=True,
                tests_ok=True,
                duration_sec=0.02,
            )
        return VerificationResult(
            passed=False,
            syntax_ok=True,
            lint_ok=True,
            tests_ok=False,
            error_summary="test failed",
            duration_sec=0.02,
        )

    monkeypatch.setattr("zerotoken.orchestrator.capture_verification_baseline", _fake_baseline)
    monkeypatch.setattr("zerotoken.local.worker.run_verification_gate", _fake_gate)
    monkeypatch.setattr("zerotoken.main._get_dirty_git_files", lambda repo: [])
    monkeypatch.setattr("zerotoken.context.skeleton.detect_git_recent_files", lambda repo: set())

    # Dry-run leaves files and telemetry.db untouched
    dry_res = runner.invoke(
        app,
        ["run", "Fix calc.py", "--repo", str(tmp_path), "--tier", "1", "--dry-run"],
        env={"COLUMNS": "140"},
    )
    assert dry_res.exit_code == 0
    assert "Dry-Run ExecutionPlan" in dry_res.output
    assert "return a - b" in calc.read_text(encoding="utf-8")
    assert not (tmp_path / ".zerotoken" / "telemetry.db").exists()

    # Live Tier 1 run repairs deliberate syntax bug and finishes with 0 cloud calls
    live_res = runner.invoke(
        app,
        ["run", "Fix calc.py", "--repo", str(tmp_path), "--tier", "1"],
        env={"COLUMNS": "140"},
    )
    assert live_res.exit_code == 0
    assert "return a + b" in calc.read_text(encoding="utf-8")
    assert "no cloud used" in live_res.output
    assert "Cloud Calls: 0" in live_res.output

    # Stats shows the recorded finalized Tier 1 run
    stats_res = runner.invoke(app, ["stats", "--repo", str(tmp_path)], env={"COLUMNS": "140"})
    assert stats_res.exit_code == 0
    assert "T1" in stats_res.output

    # Tier 2/3 without any Supervisor CLI exits 1 cleanly and suggests --tier 1 / --fallback-local
    monkeypatch.setattr(
        "zerotoken.orchestrator.discover_available_adapters",
        lambda cfg: _async_empty(),
    )
    t2_res = runner.invoke(
        app,
        ["run", "Architect new subsystem", "--repo", str(tmp_path)],
        env={"COLUMNS": "140"},
    )
    assert t2_res.exit_code == 1
    assert "--tier 1" in t2_res.output


async def _async_empty() -> list[object]:
    return []


def test_zt_run_warns_on_dirty_git_tree(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`zt run` warns with git diff/checkout hints on dirty tree (skipped on --dry-run)."""
    (tmp_path / "app.py").write_text("x = 1\n", encoding="utf-8")
    monkeypatch.setattr(
        "zerotoken.main._get_dirty_git_files",
        lambda repo: ["M app.py"],
    )
    monkeypatch.setattr(
        "zerotoken.orchestrator.ZeroTokenOrchestrator.run",
        lambda self, *args, **kwargs: (
            pytest.fail("should not execute live run in test") if False else None
        ),
    )

    from unittest.mock import AsyncMock

    from zerotoken.orchestrator import OrchestratorResult
    from zerotoken.schemas import ComplexityDecision

    fake_result = OrchestratorResult(
        run_id="dry-1",
        decision=ComplexityDecision(
            tier=1,  # type: ignore[arg-type]
            confidence=1.0,
            rationale="dry",
            candidate_files=["app.py"],
        ),
        dry_run=True,
    )
    monkeypatch.setattr(
        "zerotoken.orchestrator.ZeroTokenOrchestrator.run",
        AsyncMock(return_value=fake_result),
    )

    dry_res = runner.invoke(
        app,
        ["run", "Edit app.py", "--repo", str(tmp_path), "--dry-run"],
        env={"COLUMNS": "140"},
    )
    assert dry_res.exit_code == 0
    assert "Dirty Working Tree" not in dry_res.output

    live_res = runner.invoke(
        app,
        ["run", "Edit app.py", "--repo", str(tmp_path)],
        env={"COLUMNS": "140"},
    )
    assert live_res.exit_code == 0
    assert "Dirty Working Tree" in live_res.output
    assert "git diff" in live_res.output
    assert "git checkout" in live_res.output


async def test_orchestrator_run_level_rollback_and_dependent_skip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When subtask 2 fails, dependent subtask 3 is skipped and subtask 1 is rolled back."""
    bom_crlf_original = b"\xef\xbb\xbfa = 1\r\n"
    (tmp_path / "a.py").write_bytes(bom_crlf_original)
    (tmp_path / "b.py").write_text("b = 1\n", encoding="utf-8")
    (tmp_path / "c.py").write_text("c = 1\n", encoding="utf-8")

    plan = ExecutionPlan(
        summary="3-step plan",
        subtasks=[
            SubTask(
                id="s1",
                title="Update a",
                depends_on=[],
                target_files=["a.py"],
                capability=CapabilityTag.CODING,
                instructions="Change a = 2",
            ),
            SubTask(
                id="s2",
                title="Update b",
                depends_on=["s1"],
                target_files=["b.py"],
                capability=CapabilityTag.CODING,
                instructions="Change b = 2",
            ),
            SubTask(
                id="s3",
                title="Update c",
                depends_on=["s2"],
                target_files=["c.py"],
                capability=CapabilityTag.CODING,
                instructions="Change c = 2",
            ),
        ],
    )

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen2.5-coder:7b", "size": 100}]})
        if request.url.path == "/api/ps":
            return httpx.Response(200, json={"models": []})
        if request.url.path == "/api/show":
            return httpx.Response(
                200,
                json={"model_info": {"qwen2.context_length": 8192}, "capabilities": ["completion"]},
            )
        if request.url.path == "/api/chat":
            body = json.loads(request.content.decode("utf-8"))
            user_prompt = body["messages"][1]["content"]
            if "SubTask s1:" in user_prompt:
                content = json.dumps(
                    {
                        "edits": [
                            {
                                "file_path": "a.py",
                                "action": "edit",
                                "search": "a = 1",
                                "replace": "a = 2",
                            }
                        ]
                    }
                )
            elif "SubTask s2:" in user_prompt:
                content = json.dumps(
                    {
                        "edits": [
                            {
                                "file_path": "b.py",
                                "action": "edit",
                                "search": "b = 1",
                                "replace": "b = 999",
                            }
                        ]
                    }
                )
            else:
                content = plan.model_dump_json()
            return httpx.Response(
                200,
                json={
                    "model": "qwen2.5-coder:7b",
                    "message": {"role": "assistant", "content": content},
                    "prompt_eval_count": 50,
                    "eval_count": 20,
                },
            )
        return httpx.Response(404)

    async def _fake_baseline(repo_root: Path, **kwargs: object) -> VerificationBaseline:
        return VerificationBaseline(baseline_passed=True)

    async def _fake_gate(
        repo_root: Path, active_files: list[str], **kwargs: object
    ) -> VerificationResult:
        if "b.py" in active_files:
            return VerificationResult(
                passed=False,
                syntax_ok=True,
                lint_ok=True,
                tests_ok=False,
                error_summary="b failed",
                duration_sec=0.01,
            )
        return VerificationResult(
            passed=True,
            syntax_ok=True,
            lint_ok=True,
            tests_ok=True,
            duration_sec=0.01,
        )

    monkeypatch.setattr("zerotoken.orchestrator.capture_verification_baseline", _fake_baseline)
    monkeypatch.setattr("zerotoken.local.worker.run_verification_gate", _fake_gate)
    monkeypatch.setattr("zerotoken.main._get_dirty_git_files", lambda repo: [])
    monkeypatch.setattr("zerotoken.context.skeleton.detect_git_recent_files", lambda repo: set())

    cfg = ZeroTokenConfig()
    orch = ZeroTokenOrchestrator(
        cfg,
        tmp_path,
        ollama_client=OllamaClient(transport=httpx.MockTransport(_handler)),
    )
    res = await orch.run("Update everything", tier_override="1", rollback_on_failure=True)

    assert res.summary is not None and res.summary.passed is False
    assert res.skipped_subtask_ids == ["s3"]
    assert res.rolled_back_on_failure is True
    # Subtask 1's committed edit MUST be rolled back byte-for-byte (BOM + CRLF preserved)
    assert (tmp_path / "a.py").read_bytes() == bom_crlf_original
    assert (tmp_path / "b.py").read_text(encoding="utf-8") == "b = 1\n"
    assert list((tmp_path / ".zerotoken" / "snapshots").rglob("a.py")) != []
    # Failed run is finalized in TelemetryDB
    db = TelemetryDB(cfg.resolve_db_path(tmp_path))
    recent = await db.get_recent_runs(limit=5)
    assert len(recent) == 1 and recent[0].passed is False
