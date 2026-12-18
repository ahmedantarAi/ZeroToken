"""Offline mocked E2E tests for Tier 2 and Tier 3 orchestration, caching, and fallback."""

from __future__ import annotations

import json
import re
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
    CritiqueIssue,
    ExecutionPlan,
    PlanCritique,
    SubTask,
    VerificationResult,
)
from zerotoken.telemetry.db import TelemetryDB
from zerotoken.verifier.gate import VerificationBaseline

T = TypeVar("T", bound=BaseModel)
runner = CliRunner()


class _FakeAdapter(BaseCLIAdapter):
    def __init__(self, name: str, queue: list[BaseModel | Exception]) -> None:
        self.name = name
        self._queue = list(queue)
        self.invocations = 0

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
        item = self._queue.pop(0)
        if isinstance(item, Exception):
            raise item
        assert isinstance(item, response_model)
        return item, CLICallMetrics(
            cli_name=self.name,
            latency_sec=0.15,
            est_input_tokens=300,
            est_output_tokens=110,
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


def _mock_ollama_transport() -> httpx.MockTransport:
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
            body = json.loads(request.content.decode("utf-8"))
            user_text = body["messages"][-1]["content"]
            sys_text = body["messages"][0]["content"]
            if "ExecutionPlan" in sys_text or "planning assistant" in sys_text:
                plan_json = ExecutionPlan(
                    summary="Local fallback plan",
                    subtasks=[
                        SubTask(
                            id="t1",
                            title="Fix add locally",
                            target_files=["src/calc.py"],
                            capability=CapabilityTag.CODING,
                            instructions="Change a - b to a + b",
                        )
                    ],
                ).model_dump_json()
                content = plan_json
            else:
                _ = user_text
                content = json.dumps(
                    {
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
                )
            return httpx.Response(
                200,
                json={
                    "model": "qwen2.5-coder:7b",
                    "message": {"role": "assistant", "content": content},
                    "prompt_eval_count": 120,
                    "eval_count": 40,
                },
            )
        return httpx.Response(404)

    return httpx.MockTransport(_handler)


async def test_tier2_and_tier3_e2e_with_cli_and_local_telemetry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tier 2 & Tier 3 execute Council -> LocalWorker -> Verifier and persist telemetry."""
    calc = _setup_repo(tmp_path)

    async def _fake_baseline(repo_root: Path, **kwargs: object) -> VerificationBaseline:
        return VerificationBaseline(baseline_passed=True)

    async def _fake_gate(
        repo_root: Path, active_files: list[str], **kwargs: object
    ) -> VerificationResult:
        ok = "a + b" in (repo_root / "src" / "calc.py").read_text(encoding="utf-8")
        return VerificationResult(
            passed=ok,
            syntax_ok=True,
            lint_ok=True,
            tests_ok=ok,
            duration_sec=0.01,
        )

    monkeypatch.setattr("zerotoken.orchestrator.capture_verification_baseline", _fake_baseline)
    monkeypatch.setattr("zerotoken.local.worker.run_verification_gate", _fake_gate)
    monkeypatch.setattr("zerotoken.main._get_dirty_git_files", lambda repo: [])
    monkeypatch.setattr("zerotoken.context.skeleton.detect_git_recent_files", lambda repo: set())

    plan_v1 = ExecutionPlan(
        summary="V1",
        subtasks=[
            SubTask(
                id="t1",
                title="Fix add",
                target_files=["src/calc.py"],
                capability=CapabilityTag.CODING,
                instructions="Fix a + b",
            )
        ],
    )
    plan_v2 = ExecutionPlan(
        summary="V2 revised",
        subtasks=[
            SubTask(
                id="t1",
                title="Fix add properly",
                target_files=["src/calc.py"],
                capability=CapabilityTag.CODING,
                instructions="Return a + b",
            )
        ],
    )

    gemini = _FakeAdapter("gemini", [plan_v1, plan_v2])
    codex = _FakeAdapter(
        "codex",
        [
            PlanCritique(
                approved=False,
                issues=[
                    CritiqueIssue(
                        severity="blocking",
                        target_subtask_id="t1",
                        description="Clarify instruction",
                        evidence_or_risk="Ambiguous",
                        suggested_fix="Specify return a + b",
                    )
                ],
                overall_assessment="Revise",
            )
        ],
    )

    cfg = ZeroTokenConfig(limits={"max_debate_rounds": 1})  # type: ignore[arg-type]
    orch = ZeroTokenOrchestrator(
        cfg,
        tmp_path,
        ollama_client=OllamaClient(transport=_mock_ollama_transport()),
        cli_adapters=[gemini, codex],
    )
    res3 = await orch.run("Architect fix for calc", tier_override="3", no_review=True)

    assert res3.summary is not None and res3.summary.passed is True
    assert res3.summary.cloud_calls == 3  # Architect + Critic + Architect Revision
    assert res3.summary.local_calls == 1
    assert "a + b" in calc.read_text(encoding="utf-8")

    db = TelemetryDB(cfg.resolve_db_path(tmp_path))
    recent = await db.get_recent_runs(limit=5)
    assert len(recent) == 1 and recent[0].cloud_calls == 3


def test_cli_dry_run_caches_plan_reuse_plan_and_fallback_local(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`--dry-run` caches plan; `--reuse-plan` uses 0 cloud calls; `--fallback-local` works."""
    calc = _setup_repo(tmp_path)
    plan = ExecutionPlan(
        summary="Cached plan",
        subtasks=[
            SubTask(
                id="t1",
                title="Fix add",
                target_files=["src/calc.py"],
                capability=CapabilityTag.CODING,
                instructions="Fix a + b",
            )
        ],
    )
    gemini = _FakeAdapter(
        "gemini",
        [
            plan,
            PlanCritique(approved=True, issues=[], overall_assessment="ok"),
        ],
    )

    monkeypatch.setattr(
        "zerotoken.orchestrator.discover_available_adapters",
        lambda cfg: _async_list([gemini]),
    )
    monkeypatch.setattr(
        "zerotoken.orchestrator.OllamaClient",
        lambda **kwargs: OllamaClient(transport=_mock_ollama_transport()),
    )

    async def _fake_baseline(repo_root: Path, **kwargs: object) -> VerificationBaseline:
        return VerificationBaseline(baseline_passed=True)

    async def _fake_gate(
        repo_root: Path, active_files: list[str], **kwargs: object
    ) -> VerificationResult:
        return VerificationResult(
            passed=True, syntax_ok=True, lint_ok=True, tests_ok=True, duration_sec=0.01
        )

    monkeypatch.setattr("zerotoken.orchestrator.capture_verification_baseline", _fake_baseline)
    monkeypatch.setattr("zerotoken.local.worker.run_verification_gate", _fake_gate)
    monkeypatch.setattr("zerotoken.main._get_dirty_git_files", lambda repo: [])
    monkeypatch.setattr("zerotoken.context.skeleton.detect_git_recent_files", lambda repo: set())

    # 1. --tier 3 --dry-run warns that dry-run still invokes CLI, and caches the plan
    dry_res = runner.invoke(
        app,
        ["run", "Architect fix", "--repo", str(tmp_path), "--tier", "3", "--dry-run"],
        env={"COLUMNS": "140"},
    )
    assert dry_res.exit_code == 0
    assert "still invokes the Supervisor CLI" in dry_res.output
    assert "Dry-Run ExecutionPlan" in dry_res.output
    assert gemini.invocations == 2
    assert len(list((tmp_path / ".zerotoken" / "plans").glob("*.json"))) == 1
    assert "a - b" in calc.read_text(encoding="utf-8")

    # 2. --tier 3 --reuse-plan executes cached plan with 0 extra CLI calls!
    reuse_res = runner.invoke(
        app,
        [
            "run",
            "Architect fix",
            "--repo",
            str(tmp_path),
            "--tier",
            "3",
            "--reuse-plan",
            "--no-review",
        ],
        env={"COLUMNS": "140"},
    )
    assert reuse_res.exit_code == 0
    assert gemini.invocations == 2
    assert "cached_plan (0 cloud calls)" in reuse_res.output
    assert "a + b" in calc.read_text(encoding="utf-8")

    # 3. Broken CLI + --fallback-local succeeds using Ollama local planning
    calc.write_text("def add(a: int, b: int) -> int:\n    return a - b\n", encoding="utf-8")
    broken = _FakeAdapter("gemini", [CLIInvocationError("offline")])
    monkeypatch.setattr(
        "zerotoken.orchestrator.discover_available_adapters",
        lambda cfg: _async_list([broken]),
    )
    fb_res = runner.invoke(
        app,
        ["run", "Fix calc locally", "--repo", str(tmp_path), "--tier", "2", "--fallback-local"],
        env={"COLUMNS": "140"},
    )
    assert fb_res.exit_code == 0
    fb_normalized = re.sub(r"\s+", " ", fb_res.output.replace("│", " "))
    assert "falling back to local Ollama planning" in fb_normalized

    # 4. Tier 3 Critic failover displays clearly in the Supervisor Council Rich panel
    gem_fo = _FakeAdapter(
        "gemini",
        [plan, PlanCritique(approved=True, issues=[], overall_assessment="ok")],
    )
    codex_fo = _FakeAdapter("codex", [CLIInvocationError("429 quota exceeded")])
    monkeypatch.setattr(
        "zerotoken.orchestrator.discover_available_adapters",
        lambda cfg: _async_list([gem_fo, codex_fo]),
    )
    fo_res = runner.invoke(
        app,
        ["run", "Critique calc refactor", "--repo", str(tmp_path), "--tier", "3", "--dry-run"],
        env={"COLUMNS": "140"},
    )
    assert fo_res.exit_code == 0
    assert "Failover (critic):" in fo_res.output
    assert "codex -> gemini" in fo_res.output
    assert "[quota]" in fo_res.output


async def _async_list(items: list[BaseCLIAdapter]) -> list[BaseCLIAdapter]:
    return items
