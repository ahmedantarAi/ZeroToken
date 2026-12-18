"""Offline unit tests for Supervisor Council, Bounded Debate, and Plan Security."""

from __future__ import annotations

from pathlib import Path
from typing import TypeVar

import pytest
from pydantic import BaseModel

from zerotoken.cli_adapters.base import BaseCLIAdapter, CLIInvocationError
from zerotoken.config import ZeroTokenConfig
from zerotoken.context.skeleton import RepoSkeleton
from zerotoken.council.debate import (
    PlanSecurityError,
    SupervisorCouncil,
    validate_execution_plan_security,
)
from zerotoken.schemas import (
    CapabilityTag,
    CLICallMetrics,
    ComplexityTier,
    CritiqueIssue,
    ExecutionPlan,
    PlanCritique,
    SubTask,
)
from zerotoken.telemetry.db import TelemetryDB

T = TypeVar("T", bound=BaseModel)


class _ScriptedCLIAdapter(BaseCLIAdapter):
    def __init__(self, name: str, responses: list[BaseModel | Exception]) -> None:
        self.name = name
        self._responses = list(responses)
        self.calls: list[tuple[str, str, type[BaseModel]]] = []

    async def is_available(self) -> bool:
        return True

    async def invoke(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        timeout_sec: int = 180,
    ) -> tuple[T, CLICallMetrics]:
        self.calls.append((system_prompt, user_prompt, response_model))
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        assert isinstance(item, response_model)
        metrics = CLICallMetrics(
            cli_name=self.name,
            latency_sec=0.1,
            est_input_tokens=200,
            est_output_tokens=80,
            return_code=0,
            retries=0,
            token_source="cli_reported",
        )
        return item, metrics


def _valid_plan(title: str = "Fix calc") -> ExecutionPlan:
    return ExecutionPlan(
        summary=title,
        subtasks=[
            SubTask(
                id="t1",
                title=title,
                target_files=["src/calc.py"],
                capability=CapabilityTag.CODING,
                instructions="Fix add(a, b)",
                verification_cmd="pytest -q",
            )
        ],
    )


def _skeleton() -> RepoSkeleton:
    return RepoSkeleton(
        rendered="# Repository Skeleton\n## src/calc.py\ndef add(a, b):",
        budget_tokens=3500,
    )


async def test_single_cli_adversarial_early_exit_and_db_logging(tmp_path: Path) -> None:
    """Single-CLI mode isolates Architect/Critic calls and exits early on Round-1 approval."""
    db = TelemetryDB(tmp_path / ".zerotoken" / "telemetry.db")
    await db.init_db()
    await db.record_run_start("run-c1", "Fix calc", str(tmp_path), ComplexityTier.DUAL_CLI_COUNCIL)

    gemini = _ScriptedCLIAdapter(
        "gemini",
        [
            _valid_plan("Initial"),
            PlanCritique(
                approved=False,
                issues=[
                    CritiqueIssue(
                        severity="warning",
                        target_subtask_id="t1",
                        description="Minor style nit",
                        evidence_or_risk="Low risk",
                        suggested_fix="None required",
                    )
                ],
                overall_assessment="Warning-only critique",
            ),
        ],
    )

    cfg = ZeroTokenConfig(limits={"max_debate_rounds": 2})  # type: ignore[arg-type]
    council = SupervisorCouncil(cfg, [gemini], tmp_path, telemetry_db=db)
    res = await council.run_tier3_debate(
        task="Fix calc",
        skeleton=_skeleton(),
        available_capabilities=[CapabilityTag.CODING],
        repo_files=["src/calc.py"],
        run_id="run-c1",
    )

    assert res.mode == "single_cli_adversarial"
    assert res.architect_cli == "gemini"
    assert res.critic_cli == "gemini"
    assert res.rounds_completed == 1
    assert res.converged is True
    assert len(gemini.calls) == 2
    # Critic prompt has independent adversarial persona
    assert "Adversarial Plan Critic" in gemini.calls[1][0]


async def test_cross_model_hard_cap_at_round_2_and_critic_failover(tmp_path: Path) -> None:
    """Cross-model debate hard-stops at Round 2 and falls back if Critic CLI fails."""
    blocking = PlanCritique(
        approved=False,
        issues=[
            CritiqueIssue(
                severity="blocking",
                target_subtask_id="t1",
                description="Missing edge case",
                evidence_or_risk="Fails on negative input",
                suggested_fix="Handle negatives",
            )
        ],
        overall_assessment="Blocking",
    )
    gemini = _ScriptedCLIAdapter(
        "gemini",
        [_valid_plan("V1"), _valid_plan("V2"), _valid_plan("V3")],
    )
    codex = _ScriptedCLIAdapter("codex", [blocking, blocking, blocking])

    cfg = ZeroTokenConfig(limits={"max_debate_rounds": 2})  # type: ignore[arg-type]
    council = SupervisorCouncil(cfg, [gemini, codex], tmp_path)
    res = await council.run_tier3_debate(
        task="Fix calc",
        skeleton=_skeleton(),
        available_capabilities=[CapabilityTag.CODING],
        repo_files=["src/calc.py"],
    )

    assert res.mode == "cross_model_council"
    assert res.rounds_completed == 2
    assert res.converged is False
    assert res.plan.summary == "V3"
    assert len(gemini.calls) == 3  # V1 + Rev1 + Rev2
    assert len(codex.calls) == 2   # Round 1 + Round 2

    # Critic failure in Cross-Model Mode falls back cleanly to Single-CLI Adversarial Mode
    db_fb = TelemetryDB(tmp_path / ".zerotoken" / "failover.db")
    await db_fb.init_db()
    await db_fb.record_run_start(
        "run-fb", "Fix calc", str(tmp_path), ComplexityTier.DUAL_CLI_COUNCIL
    )
    gemini_fb = _ScriptedCLIAdapter(
        "gemini",
        [
            _valid_plan("V1"),
            PlanCritique(approved=True, issues=[], overall_assessment="Approved by fallback"),
        ],
    )
    codex_broken = _ScriptedCLIAdapter("codex", [CLIInvocationError("429 quota exceeded")])
    council_fb = SupervisorCouncil(cfg, [gemini_fb, codex_broken], tmp_path, telemetry_db=db_fb)
    res_fb = await council_fb.run_tier3_debate(
        task="Fix calc",
        skeleton=_skeleton(),
        available_capabilities=[CapabilityTag.CODING],
        repo_files=["src/calc.py"],
        run_id="run-fb",
    )
    assert res_fb.mode == "single_cli_adversarial"
    assert res_fb.converged is True
    assert any("falling back" in w.lower() for w in res_fb.warnings)
    assert len(res_fb.failovers) == 1
    assert res_fb.failovers[0].role == "critic"
    assert res_fb.failovers[0].from_cli == "codex"
    assert res_fb.failovers[0].to_cli == "gemini"
    assert res_fb.failovers[0].error_category == "quota"
    events = await db_fb.get_council_events("run-fb")
    assert len(events) == 1
    assert events[0]["role"] == "critic"
    assert events[0]["from_cli"] == "codex"
    assert events[0]["error_category"] == "quota"


async def test_plan_security_validator_repairs_and_blocks_unsafe_plans(tmp_path: Path) -> None:
    """Validator catches unsafe paths/commands on initial & revised plans with 1 repair cap."""
    unsafe_plan = ExecutionPlan(
        summary="Unsafe",
        subtasks=[
            SubTask(
                id="t1",
                title="Touch git",
                target_files=[".git/config", "../outside.py"],
                capability=CapabilityTag.CODING,
                instructions="Bad",
                verification_cmd="pytest && rm -rf .",
            )
        ],
    )
    assert len(validate_execution_plan_security(unsafe_plan, tmp_path)) >= 3

    # Initial unsafe plan repaired in 1 bounded call -> succeeds
    gemini_ok = _ScriptedCLIAdapter("gemini", [unsafe_plan, _valid_plan("Repaired")])
    cfg = ZeroTokenConfig(limits={"max_debate_rounds": 1})  # type: ignore[arg-type]
    council_ok = SupervisorCouncil(cfg, [gemini_ok], tmp_path)
    res_ok = await council_ok.plan_tier2(
        task="Fix calc",
        skeleton=_skeleton(),
        available_capabilities=[CapabilityTag.CODING],
        repo_files=["src/calc.py"],
    )
    assert res_ok.plan.summary == "Repaired"
    assert len(gemini_ok.calls) == 2

    # Revised plan still unsafe after 1 repair -> PlanSecurityError
    gemini_bad_rev = _ScriptedCLIAdapter(
        "gemini",
        [
            _valid_plan("Initial"),
            PlanCritique(
                approved=False,
                issues=[
                    CritiqueIssue(
                        severity="blocking",
                        description="Need test",
                        evidence_or_risk="Risk",
                        suggested_fix="Add test",
                    )
                ],
                overall_assessment="Fix",
            ),
            unsafe_plan,
            unsafe_plan,
        ],
    )
    council_bad = SupervisorCouncil(cfg, [gemini_bad_rev], tmp_path)
    with pytest.raises(PlanSecurityError):
        await council_bad.run_tier3_debate(
            task="Fix calc",
            skeleton=_skeleton(),
            available_capabilities=[CapabilityTag.CODING],
            repo_files=["src/calc.py"],
        )
