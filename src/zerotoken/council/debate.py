"""Supervisor Council and Bounded Adversarial Debate engine (Tier 2 & Tier 3)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from zerotoken.cli_adapters.base import (
    BaseCLIAdapter,
    CLIAdapterError,
    CLIInvocationError,
    CLIParseError,
    CLITimeoutError,
)
from zerotoken.config import ZeroTokenConfig
from zerotoken.context.skeleton import RepoSkeleton
from zerotoken.council.prompts import (
    build_architect_prompts,
    build_critic_prompts,
    build_plan_security_repair_prompts,
    build_revision_prompts,
)
from zerotoken.local.patcher import PathContainmentError, resolve_safe_repo_path
from zerotoken.schemas import (
    CapabilityTag,
    CLICallMetrics,
    ExecutionPlan,
    PlanCritique,
)
from zerotoken.telemetry.db import TelemetryDB
from zerotoken.verifier.gate import (
    VerificationCommandError,
    validate_verification_command_syntax,
)

T = TypeVar("T", bound=BaseModel)


class PlanSecurityError(RuntimeError):
    """Raised when a supervisor ExecutionPlan fails security validation after repair."""

    def __init__(self, violations: list[str]) -> None:
        self.violations = violations
        super().__init__(
            "ExecutionPlan failed security validation: " + "; ".join(violations)
        )


class FailoverEvent(BaseModel):
    """Structured record of an automatic Supervisor CLI failover during planning/debate."""

    model_config = ConfigDict(extra="forbid")

    role: Literal["architect", "critic"]
    from_cli: str
    to_cli: str
    error_category: str
    reason: str


class CouncilResult(BaseModel):
    """Structured output of Tier 2 planning or Tier 3 adversarial debate."""

    model_config = ConfigDict(extra="forbid")

    plan: ExecutionPlan
    mode: Literal["single_cli_planner", "single_cli_adversarial", "cross_model_council"]
    architect_cli: str
    critic_cli: str | None = None
    rounds_completed: int = Field(default=0, ge=0, le=2)
    converged: bool = True
    critiques: list[PlanCritique] = Field(default_factory=list)
    cli_metrics: list[CLICallMetrics] = Field(default_factory=list)
    failovers: list[FailoverEvent] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


def validate_execution_plan_security(plan: ExecutionPlan, repo_root: Path) -> list[str]:
    """Validate DAG integrity, target_files containment, commands, and capabilities."""
    violations: list[str] = []
    if not plan.subtasks:
        violations.append("ExecutionPlan must contain at least one SubTask.")
        return violations

    try:
        ExecutionPlan.model_validate(plan.model_dump())
    except ValidationError as exc:
        violations.append(f"DAG/schema validation failed: {exc}")

    if plan.global_verification_cmd:
        try:
            validate_verification_command_syntax(plan.global_verification_cmd)
        except VerificationCommandError as exc:
            violations.append(f"global_verification_cmd rejected: {exc}")

    for subtask in plan.subtasks:
        if subtask.capability not in CapabilityTag:
            violations.append(
                f"SubTask {subtask.id!r} has invalid capability {subtask.capability!r}"
            )
        for target in subtask.target_files:
            try:
                resolve_safe_repo_path(repo_root, target)
            except PathContainmentError as exc:
                violations.append(
                    f"SubTask {subtask.id!r} target_file {target!r} rejected: {exc}"
                )
        if subtask.verification_cmd:
            try:
                validate_verification_command_syntax(subtask.verification_cmd)
            except VerificationCommandError as exc:
                violations.append(
                    f"SubTask {subtask.id!r} verification_cmd rejected: {exc}"
                )

    return violations


async def invoke_and_record_cli(
    adapter: BaseCLIAdapter,
    *,
    role: str,
    system_prompt: str,
    user_prompt: str,
    response_model: type[T],
    timeout_sec: int,
    telemetry_db: TelemetryDB | None,
    run_id: str | None,
    cli_metrics: list[CLICallMetrics],
) -> T:
    """Invoke a Supervisor CLI adapter and record call metrics in telemetry."""
    try:
        parsed, metrics = await adapter.invoke(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_model=response_model,
            timeout_sec=timeout_sec,
        )
    except (CLIParseError, CLIInvocationError, CLITimeoutError) as exc:
        err_metrics = exc.metrics or CLICallMetrics(
            cli_name=adapter.name,
            latency_sec=0.0,
            est_input_tokens=0,
            est_output_tokens=0,
            return_code=-1,
            retries=0,
            token_source="input_only_estimate",
        )
        cli_metrics.append(err_metrics)
        if telemetry_db is not None and run_id is not None:
            await telemetry_db.record_cli_call(run_id, role, err_metrics)
        raise

    cli_metrics.append(metrics)
    if telemetry_db is not None and run_id is not None:
        await telemetry_db.record_cli_call(run_id, role, metrics)
    return parsed


def _adapter_timeout(config: ZeroTokenConfig, adapter_name: str) -> int:
    for cli_cfg in config.supervisor_clis:
        if cli_cfg.name == adapter_name:
            return cli_cfg.timeout_sec
    return 180


async def invoke_with_failover(
    adapters: Sequence[BaseCLIAdapter],
    *,
    config: ZeroTokenConfig,
    prefer_index: int,
    role: str,
    system_prompt: str,
    user_prompt: str,
    response_model: type[T],
    telemetry_db: TelemetryDB | None,
    run_id: str | None,
    cli_metrics: list[CLICallMetrics],
    warnings: list[str] | None = None,
) -> tuple[T, str]:
    """Invoke preferred adapter, failing over to remaining adapters on invocation/timeout error."""
    if not adapters:
        raise ValueError("invoke_with_failover requires at least one CLI adapter.")

    idx = prefer_index % len(adapters)
    primary = adapters[idx]
    try:
        parsed = await invoke_and_record_cli(
            primary,
            role=role,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_model=response_model,
            timeout_sec=_adapter_timeout(config, primary.name),
            telemetry_db=telemetry_db,
            run_id=run_id,
            cli_metrics=cli_metrics,
        )
        return parsed, primary.name
    except (CLIInvocationError, CLITimeoutError) as exc:
        fallbacks = [a for i, a in enumerate(adapters) if i != idx]
        if not fallbacks:
            raise
        last_exc: CLIInvocationError | CLITimeoutError = exc
        for fb in fallbacks:
            if warnings is not None:
                warnings.append(
                    f"CLI {primary.name!r} failed for {role} ({last_exc}); "
                    f"failing over to {fb.name!r}."
                )
            try:
                parsed = await invoke_and_record_cli(
                    fb,
                    role=f"{role}_failover",
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    response_model=response_model,
                    timeout_sec=_adapter_timeout(config, fb.name),
                    telemetry_db=telemetry_db,
                    run_id=run_id,
                    cli_metrics=cli_metrics,
                )
                return parsed, fb.name
            except (CLIInvocationError, CLITimeoutError) as fb_exc:
                last_exc = fb_exc
        raise last_exc from None


class SupervisorCouncil:
    """Orchestrates Tier-2 single-CLI planning and Tier-3 bounded adversarial debate."""

    def __init__(
        self,
        config: ZeroTokenConfig,
        adapters: list[BaseCLIAdapter],
        repo_root: Path,
        telemetry_db: TelemetryDB | None = None,
    ) -> None:
        if not adapters:
            raise ValueError("SupervisorCouncil requires at least one available CLI adapter.")
        self.config = config
        self.adapters = list(adapters)
        self.repo_root = repo_root.resolve()
        self.telemetry_db = telemetry_db

    def _timeout_for_adapter(self, adapter_name: str) -> int:
        return _adapter_timeout(self.config, adapter_name)

    async def _invoke_and_record(
        self,
        adapter: BaseCLIAdapter,
        role: str,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        run_id: str | None,
        cli_metrics: list[CLICallMetrics],
    ) -> T:
        return await invoke_and_record_cli(
            adapter,
            role=role,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_model=response_model,
            timeout_sec=self._timeout_for_adapter(adapter.name),
            telemetry_db=self.telemetry_db,
            run_id=run_id,
            cli_metrics=cli_metrics,
        )

    async def _validate_or_repair_plan(
        self,
        plan: ExecutionPlan,
        architect: BaseCLIAdapter,
        task: str,
        skeleton: RepoSkeleton,
        available_capabilities: list[CapabilityTag],
        run_id: str | None,
        cli_metrics: list[CLICallMetrics],
    ) -> ExecutionPlan:
        violations = validate_execution_plan_security(plan, self.repo_root)
        if not violations:
            return plan

        sys_p, usr_p = build_plan_security_repair_prompts(
            task=task,
            skeleton=skeleton,
            invalid_plan=plan,
            violations=violations,
            available_capabilities=available_capabilities,
        )
        repaired = await self._invoke_and_record(
            adapter=architect,
            role="architect_security_repair",
            system_prompt=sys_p,
            user_prompt=usr_p,
            response_model=ExecutionPlan,
            run_id=run_id,
            cli_metrics=cli_metrics,
        )
        remaining = validate_execution_plan_security(repaired, self.repo_root)
        if remaining:
            raise PlanSecurityError(remaining)
        return repaired

    async def _record_failover(
        self,
        *,
        run_id: str | None,
        role: Literal["architect", "critic"],
        from_cli: str,
        to_cli: str,
        exc: CLIInvocationError | CLITimeoutError,
        failovers: list[FailoverEvent],
        warnings: list[str],
        warning_text: str,
    ) -> None:
        warnings.append(warning_text)
        failovers.append(
            FailoverEvent(
                role=role,
                from_cli=from_cli,
                to_cli=to_cli,
                error_category=exc.error_category,
                reason=str(exc),
            )
        )
        if self.telemetry_db is not None and run_id is not None:
            await self.telemetry_db.record_council_failover(
                run_id=run_id,
                role=role,
                from_cli=from_cli,
                to_cli=to_cli,
                error_category=exc.error_category,
                reason=str(exc),
            )

    async def plan_tier2(
        self,
        task: str,
        skeleton: RepoSkeleton,
        available_capabilities: list[CapabilityTag],
        repo_files: list[str],
        *,
        run_id: str | None = None,
    ) -> CouncilResult:
        """Execute Tier-2 single-CLI planning with automatic failover if a 2nd CLI exists."""
        cli_metrics: list[CLICallMetrics] = []
        failovers: list[FailoverEvent] = []
        warnings: list[str] = []
        sys_p, usr_p = build_architect_prompts(
            task=task,
            skeleton=skeleton,
            available_capabilities=available_capabilities,
            repo_files=repo_files,
        )

        architect = self.adapters[0]
        try:
            plan = await self._invoke_and_record(
                adapter=architect,
                role="architect",
                system_prompt=sys_p,
                user_prompt=usr_p,
                response_model=ExecutionPlan,
                run_id=run_id,
                cli_metrics=cli_metrics,
            )
        except (CLIInvocationError, CLITimeoutError) as exc:
            if len(self.adapters) < 2:
                raise
            failed_name = architect.name
            architect = self.adapters[1]
            await self._record_failover(
                run_id=run_id,
                role="architect",
                from_cli=failed_name,
                to_cli=architect.name,
                exc=exc,
                failovers=failovers,
                warnings=warnings,
                warning_text=(
                    f"Primary planner CLI {failed_name!r} failed ({exc}); "
                    f"failing over to {architect.name!r}."
                ),
            )
            plan = await self._invoke_and_record(
                adapter=architect,
                role="architect_failover",
                system_prompt=sys_p,
                user_prompt=usr_p,
                response_model=ExecutionPlan,
                run_id=run_id,
                cli_metrics=cli_metrics,
            )

        validated = await self._validate_or_repair_plan(
            plan=plan,
            architect=architect,
            task=task,
            skeleton=skeleton,
            available_capabilities=available_capabilities,
            run_id=run_id,
            cli_metrics=cli_metrics,
        )
        return CouncilResult(
            plan=validated,
            mode="single_cli_planner",
            architect_cli=architect.name,
            critic_cli=None,
            rounds_completed=0,
            converged=True,
            critiques=[],
            cli_metrics=cli_metrics,
            failovers=failovers,
            warnings=warnings,
        )

    async def run_tier3_debate(
        self,
        task: str,
        skeleton: RepoSkeleton,
        available_capabilities: list[CapabilityTag],
        repo_files: list[str],
        *,
        run_id: str | None = None,
    ) -> CouncilResult:
        """Run bounded Tier-3 Adversarial Debate (Cross-Model or Single-CLI Adversarial)."""
        cli_metrics: list[CLICallMetrics] = []
        critiques: list[PlanCritique] = []
        failovers: list[FailoverEvent] = []
        warnings: list[str] = []

        architect = self.adapters[0]
        if len(self.adapters) >= 2:
            mode: Literal["single_cli_adversarial", "cross_model_council"] = (
                "cross_model_council"
            )
            critic = self.adapters[1]
        else:
            mode = "single_cli_adversarial"
            critic = self.adapters[0]

        sys_p, usr_p = build_architect_prompts(
            task=task,
            skeleton=skeleton,
            available_capabilities=available_capabilities,
            repo_files=repo_files,
        )
        try:
            plan = await self._invoke_and_record(
                adapter=architect,
                role="architect",
                system_prompt=sys_p,
                user_prompt=usr_p,
                response_model=ExecutionPlan,
                run_id=run_id,
                cli_metrics=cli_metrics,
            )
        except (CLIInvocationError, CLITimeoutError) as exc:
            if len(self.adapters) < 2:
                raise
            failed_arch = architect.name
            architect = self.adapters[1]
            critic = self.adapters[1]
            mode = "single_cli_adversarial"
            await self._record_failover(
                run_id=run_id,
                role="architect",
                from_cli=failed_arch,
                to_cli=architect.name,
                exc=exc,
                failovers=failovers,
                warnings=warnings,
                warning_text=(
                    f"Primary Architect CLI {failed_arch!r} failed ({exc}); "
                    f"falling back to Single-CLI Adversarial Mode on {architect.name!r}."
                ),
            )
            plan = await self._invoke_and_record(
                adapter=architect,
                role="architect_failover",
                system_prompt=sys_p,
                user_prompt=usr_p,
                response_model=ExecutionPlan,
                run_id=run_id,
                cli_metrics=cli_metrics,
            )

        plan = await self._validate_or_repair_plan(
            plan=plan,
            architect=architect,
            task=task,
            skeleton=skeleton,
            available_capabilities=available_capabilities,
            run_id=run_id,
            cli_metrics=cli_metrics,
        )

        max_rounds = min(self.config.limits.max_debate_rounds, 2)
        if max_rounds == 0:
            return CouncilResult(
                plan=plan,
                mode=mode,
                architect_cli=architect.name,
                critic_cli=critic.name,
                rounds_completed=0,
                converged=True,
                critiques=[],
                cli_metrics=cli_metrics,
                failovers=failovers,
                warnings=warnings,
            )

        converged = False
        rounds_completed = 0

        for round_idx in range(1, max_rounds + 1):
            rounds_completed = round_idx
            c_sys, c_usr = build_critic_prompts(
                task=task,
                skeleton=skeleton,
                plan=plan,
                available_capabilities=available_capabilities,
            )
            try:
                critique = await self._invoke_and_record(
                    adapter=critic,
                    role="critic",
                    system_prompt=c_sys,
                    user_prompt=c_usr,
                    response_model=PlanCritique,
                    run_id=run_id,
                    cli_metrics=cli_metrics,
                )
            except (CLIInvocationError, CLITimeoutError) as exc:
                if mode == "cross_model_council" and critic.name != architect.name:
                    failed_critic = critic.name
                    mode = "single_cli_adversarial"
                    critic = architect
                    await self._record_failover(
                        run_id=run_id,
                        role="critic",
                        from_cli=failed_critic,
                        to_cli=architect.name,
                        exc=exc,
                        failovers=failovers,
                        warnings=warnings,
                        warning_text=(
                            f"Critic CLI {failed_critic!r} failed ({exc}); "
                            f"falling back to Single-CLI Adversarial Mode on {architect.name!r}."
                        ),
                    )
                    critique = await self._invoke_and_record(
                        adapter=critic,
                        role="critic_failover",
                        system_prompt=c_sys,
                        user_prompt=c_usr,
                        response_model=PlanCritique,
                        run_id=run_id,
                        cli_metrics=cli_metrics,
                    )
                else:
                    raise

            critiques.append(critique)
            has_blocking = any(issue.severity == "blocking" for issue in critique.issues)
            if critique.approved or not has_blocking:
                converged = True
                break

            rev_sys, rev_usr = build_revision_prompts(
                task=task,
                skeleton=skeleton,
                previous_plan=plan,
                critique=critique,
                available_capabilities=available_capabilities,
            )
            try:
                revised_plan = await self._invoke_and_record(
                    adapter=architect,
                    role="architect_revision",
                    system_prompt=rev_sys,
                    user_prompt=rev_usr,
                    response_model=ExecutionPlan,
                    run_id=run_id,
                    cli_metrics=cli_metrics,
                )
                plan = await self._validate_or_repair_plan(
                    plan=revised_plan,
                    architect=architect,
                    task=task,
                    skeleton=skeleton,
                    available_capabilities=available_capabilities,
                    run_id=run_id,
                    cli_metrics=cli_metrics,
                )
            except CLIAdapterError:
                raise

        return CouncilResult(
            plan=plan,
            mode=mode,
            architect_cli=architect.name,
            critic_cli=critic.name,
            rounds_completed=rounds_completed,
            converged=converged,
            critiques=critiques,
            cli_metrics=cli_metrics,
            failovers=failovers,
            warnings=warnings,
        )
