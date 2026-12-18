"""Master 3-Tier hybrid coding orchestrator (Tier 1, Tier 2, and Tier 3)."""

from __future__ import annotations

import hashlib
import time
import uuid
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from zerotoken.cli_adapters import discover_available_adapters
from zerotoken.cli_adapters.base import BaseCLIAdapter, CLIAdapterError
from zerotoken.config import ZeroTokenConfig
from zerotoken.context.skeleton import (
    RepoSkeleton,
    build_repo_skeleton,
    collect_repo_files,
    is_secret_file,
)
from zerotoken.council.debate import (
    CouncilResult,
    SupervisorCouncil,
    invoke_with_failover,
    validate_execution_plan_security,
)
from zerotoken.local.ollama_client import OllamaClient, OllamaParseError
from zerotoken.local.patcher import (
    PatchTransaction,
    PathContainmentError,
    compact_diff_for_transactions,
    resolve_safe_repo_path,
    save_run_snapshot,
)
from zerotoken.local.registry import LocalModelRegistry
from zerotoken.local.scheduler import (
    ScheduleResult,
    detect_initial_loaded_model,
    schedule_plan,
)
from zerotoken.local.worker import LocalWorker, SubTaskExecutionResult
from zerotoken.review.evidence_review import (
    EvidenceReviewer,
    ReviewOutcome,
    should_run_review,
)
from zerotoken.review.prompts import build_escalation_prompts
from zerotoken.router.complexity import classify_complexity
from zerotoken.schemas import (
    CapabilityTag,
    CLICallMetrics,
    ComplexityDecision,
    ComplexityTier,
    EscalationBundle,
    EscalationFixHint,
    ExecutionPlan,
    LocalModelInfo,
    RunSummary,
    SubTask,
    VerificationResult,
)
from zerotoken.telemetry.db import TelemetryDB
from zerotoken.telemetry.trajectories import TrajectoryExporter, redact_secrets
from zerotoken.verifier.gate import (
    VerificationBaseline,
    capture_verification_baseline,
    trim_output_tail,
)


class EscalationRecord(BaseModel):
    """Audit record of a compact cloud escalation handoff for one failing subtask."""

    model_config = ConfigDict(extra="forbid")

    subtask_id: str
    cli_name: str
    bundle: EscalationBundle
    hint: EscalationFixHint | None = None
    passed: bool = False
    error: str | None = None


class OrchestratorResult(BaseModel):
    """Complete result returned by `ZeroTokenOrchestrator.run()`."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    decision: ComplexityDecision
    plan: ExecutionPlan | None = None
    schedule: ScheduleResult | None = None
    council: CouncilResult | None = None
    subtask_results: list[SubTaskExecutionResult] = Field(default_factory=list)
    skipped_subtask_ids: list[str] = Field(default_factory=list)
    escalations: list[EscalationRecord] = Field(default_factory=list)
    review: ReviewOutcome | None = None
    cloud_metrics: list[CLICallMetrics] = Field(default_factory=list)
    trajectories_path: str | None = None
    trajectories_exported: int = 0
    summary: RunSummary | None = None
    dry_run: bool = False
    reused_cached_plan: bool = False
    plan_cache_path: str | None = None
    rolled_back_on_failure: bool = False
    warnings: list[str] = Field(default_factory=list)
    unsupported_tier_message: str | None = None
    error_message: str | None = None


def _cap_lines(text: str, max_lines: int) -> str:
    lines = text.splitlines()
    if len(lines) <= max_lines:
        return text
    return "\n".join(lines[:max_lines] + ["... [diff truncated] ..."])


def _collect_ancestor_target_files(plan: ExecutionPlan, subtask: SubTask) -> list[str]:
    """Return deduplicated target_files from transitive upstream `depends_on` subtasks."""
    by_id = {st.id: st for st in plan.subtasks}
    own_targets = set(subtask.target_files)
    visited: set[str] = set()
    queue = list(subtask.depends_on)
    collected: list[str] = []
    seen_files: set[str] = set()

    while queue:
        dep_id = queue.pop(0)
        if dep_id in visited:
            continue
        visited.add(dep_id)
        dep_subtask = by_id.get(dep_id)
        if dep_subtask is None:
            continue
        for rel in dep_subtask.target_files:
            if rel not in own_targets and rel not in seen_files:
                seen_files.add(rel)
                collected.append(rel)
        for upstream_id in dep_subtask.depends_on:
            if upstream_id not in visited:
                queue.append(upstream_id)
    return collected


def _build_ancestor_context(
    repo_root: Path,
    ancestor_target_files: Sequence[str],
    committed_txs: Sequence[PatchTransaction],
    max_lines: int,
) -> str:
    """Build a compact, line-numbered upstream context block for escalation."""
    root = repo_root.resolve()
    parts: list[str] = []
    ancestor_set = {p.replace("\\", "/") for p in ancestor_target_files}

    if committed_txs:
        ancestor_txs = [
            tx
            for tx in committed_txs
            if not tx.rolled_back
            and any(
                p.replace("\\", "/") in ancestor_set
                for p in (
                    tx.result.modified_files + tx.result.created_files + tx.result.deleted_files
                )
            )
        ]
        if ancestor_txs:
            diff_text = compact_diff_for_transactions(root, ancestor_txs, max_lines=max_lines)
            if diff_text:
                parts.append(f"### Committed Upstream Diff\n```diff\n{diff_text}\n```")

    for raw_rel in ancestor_target_files:
        try:
            target = resolve_safe_repo_path(root, raw_rel)
        except PathContainmentError:
            continue
        if is_secret_file(target) or not target.is_file():
            continue
        rel_posix = target.relative_to(root).as_posix()
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        numbered = "\n".join(f"L{idx}: {line}" for idx, line in enumerate(lines, start=1))
        parts.append(f"### {rel_posix}\n{numbered}")

    return _cap_lines("\n\n".join(parts), max_lines) if parts else ""


def build_escalation_bundle(
    subtask: SubTask,
    result: SubTaskExecutionResult,
    config: ZeroTokenConfig,
    *,
    redact: bool = True,
    ancestor_target_files: Sequence[str] = (),
    repo_root: Path | None = None,
    committed_txs: Sequence[PatchTransaction] = (),
) -> EscalationBundle:
    """Construct a compact EscalationBundle containing ONLY the allowed compact fields."""
    diff = _cap_lines(result.last_failed_attempt, config.escalation.max_diff_lines)
    trace = trim_output_tail(
        result.last_failed_error_trace or result.last_error,
        config.verifier.max_output_tail_lines,
    )
    summary = [s[:200] for s in result.attempt_summaries]
    ancestor_list = list(dict.fromkeys(ancestor_target_files))
    ancestor_ctx = (
        _build_ancestor_context(
            repo_root,
            ancestor_list,
            committed_txs,
            config.escalation.max_diff_lines,
        )
        if ancestor_list and repo_root is not None
        else ""
    )
    if redact:
        diff = redact_secrets(diff)
        trace = redact_secrets(trace)
        summary = [redact_secrets(s) for s in summary]
        ancestor_ctx = redact_secrets(ancestor_ctx)
    return EscalationBundle(
        subtask=subtask,
        compact_diff=diff,
        last_error_trace=trace,
        local_attempts_summary=summary,
        ancestor_target_files=ancestor_list,
        ancestor_context=ancestor_ctx,
    )


def _render_escalation_guidance(hint: EscalationFixHint) -> str:
    parts = [
        "Cloud Supervisor Escalation Diagnosis & Targeted Fix Hint:",
        f"Diagnosis: {hint.diagnosis}",
        f"Fix instructions: {hint.fix_instructions}",
    ]
    if hint.suggested_edits:
        edits_preview = "\n".join(
            f"- {e.file_path} ({e.action}): replace={e.replace!r}"
            for e in hint.suggested_edits[:5]
        )
        parts.append(f"Suggested edits:\n{edits_preview}")
    parts.append(
        "Apply this fix cleanly against the original file contents shown above and return "
        "a complete WorkerOutput JSON object."
    )
    return "\n\n".join(parts)


def _merge_escalation_result(
    initial: SubTaskExecutionResult,
    esc: SubTaskExecutionResult,
    hint: EscalationFixHint,
) -> SubTaskExecutionResult:
    return SubTaskExecutionResult(
        subtask_id=initial.subtask_id,
        assigned_model=initial.assigned_model,
        passed=esc.passed,
        passed_first_try=False,
        retries=initial.retries,
        attempts=initial.attempts + esc.attempts,
        local_calls=initial.local_calls + esc.local_calls,
        prompt_tokens=initial.prompt_tokens + esc.prompt_tokens,
        completion_tokens=initial.completion_tokens + esc.completion_tokens,
        duration_sec=initial.duration_sec + esc.duration_sec,
        last_verification=esc.last_verification or initial.last_verification,
        last_error="" if esc.passed else (esc.last_error or initial.last_error),
        modified_files=list(esc.modified_files),
        created_files=list(esc.created_files),
        deleted_files=list(esc.deleted_files),
        aborted_reason=esc.aborted_reason,
        escalated=True,
        attempt_summaries=initial.attempt_summaries
        + [f"esc: {s}" for s in esc.attempt_summaries],
        last_failed_attempt=initial.last_failed_attempt or esc.last_failed_attempt,
        last_failed_error_trace=(
            initial.last_failed_error_trace or esc.last_failed_error_trace
        ),
        verified_diff=esc.verified_diff,
        context_slice=esc.context_slice or initial.context_slice,
        escalation_hint=f"{hint.diagnosis}\n{hint.fix_instructions}".strip(),
        environment_error=esc.environment_error,
    )


def _build_fast_path_plan(task: str, candidate_files: list[str]) -> ExecutionPlan:
    all_tests = bool(candidate_files) and all(
        "test" in Path(p).name.lower() for p in candidate_files
    )
    capability = CapabilityTag.TESTS if all_tests else CapabilityTag.CODING
    return ExecutionPlan(
        summary=f"Tier 1 direct execution for: {task[:100]}",
        subtasks=[
            SubTask(
                id="t1",
                title=task[:80] or "Execute coding task",
                depends_on=[],
                target_files=candidate_files,
                capability=capability,
                instructions=task,
                acceptance_criteria=["Changes satisfy task and pass deterministic verification"],
                verification_cmd=None,
            )
        ],
        global_verification_cmd=None,
    )


async def _build_local_llm_plan(
    task: str,
    skeleton: RepoSkeleton,
    models: list[LocalModelInfo],
    client: OllamaClient,
    initial_model: str | None,
) -> tuple[ExecutionPlan, int, int]:
    """Use 1 local Ollama chat() call with RepoSkeleton when no target files were named."""
    planner = LocalModelRegistry.select_model(
        models, CapabilityTag.REASONING, loaded_model=initial_model
    ) or LocalModelRegistry.select_model(
        models, CapabilityTag.CODING, loaded_model=initial_model
    )
    if planner is None:
        raise RuntimeError("No local Ollama model available for local planning.")

    messages = [
        {
            "role": "system",
            "content": (
                "You are a local planning assistant. Break the user task into a minimal, "
                "ordered ExecutionPlan DAG JSON targeting only relevant repository files."
            ),
        },
        {
            "role": "user",
            "content": f"Task: {task}\n\n{skeleton.rendered}",
        },
    ]
    res = await client.chat(
        model=planner.name,
        messages=messages,
        response_model=ExecutionPlan,
        model_ctx_limit=planner.context_length,
        temperature=0.2,
    )
    if res.parsed is None:
        raise OllamaParseError(raw_content=res.content, validation_error="Empty ExecutionPlan")
    tokens = res.prompt_eval_count + res.eval_count
    return res.parsed, 1, tokens


class ZeroTokenOrchestrator:
    """Master pipeline controller routing tasks across Tiers 1, 2, and 3."""

    def __init__(
        self,
        config: ZeroTokenConfig,
        repo_root: Path,
        ollama_client: OllamaClient | None = None,
        telemetry_db: TelemetryDB | None = None,
        cli_adapters: list[BaseCLIAdapter] | None = None,
    ) -> None:
        self.config = config
        self.repo_root = repo_root.resolve()
        self.ollama_client = ollama_client
        self.telemetry_db = telemetry_db
        self.cli_adapters = cli_adapters

    def _get_ollama_client(self) -> OllamaClient:
        if self.ollama_client is not None:
            return self.ollama_client
        return OllamaClient(
            base_url=self.config.ollama.base_url,
            timeout_sec=self.config.ollama.request_timeout_sec,
            chat_timeout_sec=self.config.ollama.chat_timeout_sec,
            default_num_ctx=self.config.ollama.default_num_ctx,
            max_num_ctx=self.config.ollama.max_num_ctx,
            output_headroom_tokens=self.config.ollama.output_headroom_tokens,
        )

    def _plan_cache_path(self, tier: ComplexityTier, task: str, skeleton: RepoSkeleton) -> Path:
        digest = hashlib.sha256(
            f"t{int(tier)}:{task}:{skeleton.rendered}".encode()
        ).hexdigest()[:16]
        return self.config.resolve_state_dir(self.repo_root) / "plans" / f"{digest}.json"

    def _try_load_cached_plan(self, cache_path: Path) -> ExecutionPlan | None:
        if not cache_path.is_file():
            return None
        try:
            cached = ExecutionPlan.model_validate_json(cache_path.read_text(encoding="utf-8"))
        except (OSError, ValidationError):
            return None
        if validate_execution_plan_security(cached, self.repo_root):
            return None
        return cached

    def _save_cached_plan(self, cache_path: Path, plan: ExecutionPlan) -> None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(plan.model_dump_json(indent=2), encoding="utf-8")

    async def _discover_local_models(
        self,
        client: OllamaClient,
        *,
        allow_offline_dry_run: bool,
        warnings: list[str],
    ) -> list[LocalModelInfo]:
        health = await client.check_health()
        if not health.server_reachable:
            if allow_offline_dry_run:
                warnings.append(
                    f"Ollama daemon offline at {client.base_url} during --dry-run; "
                    "planning with default local capability set."
                )
                return [
                    LocalModelInfo(
                        name="offline-placeholder",
                        capabilities=list(CapabilityTag),
                        is_fallback=True,
                    )
                ]
            raise RuntimeError(
                f"Ollama daemon is unreachable at {client.base_url}. "
                "Start Ollama with 'ollama serve' before running."
            )

        registry = LocalModelRegistry(client=client, rules=self.config.capability_profiles)
        discovery = await registry.discover_with_report(fetch_details=True)
        if not discovery.models:
            if allow_offline_dry_run:
                warnings.append(
                    "No local chat models pulled; planning with default local capability set."
                )
                return [
                    LocalModelInfo(
                        name="offline-placeholder",
                        capabilities=list(CapabilityTag),
                        is_fallback=True,
                    )
                ]
            raise RuntimeError(
                "No local chat-capable Ollama models installed. "
                "Run: ollama pull qwen2.5-coder:7b"
            )
        return discovery.models

    async def _plan_tier2_or_tier3(
        self,
        *,
        decision: ComplexityDecision,
        task: str,
        skeleton: RepoSkeleton,
        repo_files: list[str],
        models: list[LocalModelInfo],
        client: OllamaClient,
        initial_model: str | None,
        adapters: list[BaseCLIAdapter],
        db: TelemetryDB | None,
        run_id: str,
        fallback_local: bool,
        warnings: list[str],
    ) -> tuple[ExecutionPlan, CouncilResult | None, int, int]:
        available_caps = sorted(
            {cap for m in models for cap in m.capabilities},
            key=str,
        )
        if not adapters:
            if fallback_local:
                warnings.append(
                    "No Supervisor CLI available; falling back to local Ollama planning."
                )
                local_plan, l_calls, l_tokens = await _build_local_llm_plan(
                    task=task,
                    skeleton=skeleton,
                    models=models,
                    client=client,
                    initial_model=initial_model,
                )
                return local_plan, None, l_calls, l_tokens
            raise RuntimeError(
                f"Tier {int(decision.tier)} requires at least one Supervisor CLI "
                "(e.g. gemini or codex). Re-run with '--tier 1' or '--fallback-local'."
            )

        council = SupervisorCouncil(
            config=self.config,
            adapters=adapters,
            repo_root=self.repo_root,
            telemetry_db=db,
        )
        try:
            if decision.tier == ComplexityTier.SINGLE_CLI_HYBRID:
                c_res = await council.plan_tier2(
                    task=task,
                    skeleton=skeleton,
                    available_capabilities=available_caps,
                    repo_files=repo_files,
                    run_id=run_id if db is not None else None,
                )
            else:
                c_res = await council.run_tier3_debate(
                    task=task,
                    skeleton=skeleton,
                    available_capabilities=available_caps,
                    repo_files=repo_files,
                    run_id=run_id if db is not None else None,
                )
            warnings.extend(c_res.warnings)
            return c_res.plan, c_res, 0, 0
        except CLIAdapterError as exc:
            if fallback_local:
                warnings.append(
                    f"Supervisor CLI(s) failed ({exc}); falling back to local Ollama planning."
                )
                local_plan, l_calls, l_tokens = await _build_local_llm_plan(
                    task=task,
                    skeleton=skeleton,
                    models=models,
                    client=client,
                    initial_model=initial_model,
                )
                return local_plan, None, l_calls, l_tokens
            raise RuntimeError(
                f"Supervisor planning failed: {exc}. Re-run with '--tier 1' or '--fallback-local'."
            ) from exc

    async def _maybe_escalate(
        self,
        *,
        decision: ComplexityDecision,
        subtask: SubTask,
        assigned_model: str,
        model_ctx_limit: int | None,
        initial_res: SubTaskExecutionResult,
        worker: LocalWorker,
        baseline: VerificationBaseline,
        committed_txs: list[PatchTransaction],
        adapters_loader: Callable[[], Awaitable[list[BaseCLIAdapter]]],
        db: TelemetryDB,
        run_id: str,
        cloud_metrics: list[CLICallMetrics],
        escalation_records: list[EscalationRecord],
        warnings: list[str],
        skip_tests: bool = False,
        ancestor_target_files: Sequence[str] = (),
    ) -> SubTaskExecutionResult:
        if decision.tier == ComplexityTier.LOCAL_ONLY:
            return initial_res
        if not self.config.escalation.enabled or initial_res.environment_error:
            return initial_res
        if len(escalation_records) >= self.config.escalation.max_per_run:
            warnings.append(
                f"Skipping cloud escalation for {subtask.id!r}: reached escalation cap "
                f"(max_per_run={self.config.escalation.max_per_run})."
            )
            return initial_res
        adapters = await adapters_loader()
        if not adapters:
            return initial_res

        bundle = build_escalation_bundle(
            subtask,
            initial_res,
            self.config,
            redact=self.config.telemetry.redact_outbound_payloads,
            ancestor_target_files=ancestor_target_files,
            repo_root=self.repo_root,
            committed_txs=committed_txs,
        )
        sys_p, usr_p = build_escalation_prompts(bundle)
        try:
            hint, used_cli = await invoke_with_failover(
                adapters,
                config=self.config,
                prefer_index=0,
                role="escalation",
                system_prompt=sys_p,
                user_prompt=usr_p,
                response_model=EscalationFixHint,
                telemetry_db=db,
                run_id=run_id,
                cli_metrics=cloud_metrics,
                warnings=warnings,
            )
        except CLIAdapterError as exc:
            err_text = f"Cloud escalation for {subtask.id!r} failed: {exc}"
            warnings.append(err_text)
            escalation_records.append(
                EscalationRecord(
                    subtask_id=subtask.id,
                    cli_name=adapters[0].name,
                    bundle=bundle,
                    passed=False,
                    error=str(exc),
                )
            )
            return initial_res

        if hint.suggested_edits:
            direct_res = await worker.apply_and_verify_direct_edits(
                subtask,
                hint.suggested_edits,
                assigned_model=assigned_model,
                run_id=run_id,
                baseline=baseline,
                committed_transactions=committed_txs,
                skip_tests=skip_tests,
                attempt_number=initial_res.attempts + 1,
                ancestor_target_files=ancestor_target_files,
            )
            if direct_res.passed or direct_res.environment_error:
                merged = _merge_escalation_result(initial_res, direct_res, hint)
                escalation_records.append(
                    EscalationRecord(
                        subtask_id=subtask.id,
                        cli_name=used_cli,
                        bundle=bundle,
                        hint=hint,
                        passed=merged.passed,
                        error=None if merged.passed else merged.last_error,
                    )
                )
                return merged
            warnings.append(
                f"Direct suggested_edits for {subtask.id!r} failed "
                f"({direct_res.last_error}); falling back to local worker."
            )

        esc_res = await worker.execute_subtask(
            subtask,
            assigned_model,
            model_ctx_limit=model_ctx_limit,
            run_id=run_id,
            baseline=baseline,
            committed_transactions=committed_txs,
            max_attempts_override=1,
            extra_guidance=_render_escalation_guidance(hint),
            escalated=True,
            record_subtask_telemetry=False,
            skip_tests=skip_tests,
            ancestor_target_files=ancestor_target_files,
        )
        merged = _merge_escalation_result(initial_res, esc_res, hint)
        escalation_records.append(
            EscalationRecord(
                subtask_id=subtask.id,
                cli_name=used_cli,
                bundle=bundle,
                hint=hint,
                passed=merged.passed,
                error=None if merged.passed else merged.last_error,
            )
        )
        return merged

    async def run(
        self,
        task: str,
        *,
        tier_override: str = "auto",
        dry_run: bool = False,
        no_review: bool = False,
        force_review: bool = False,
        rollback_on_failure: bool = True,
        reuse_plan: bool = False,
        fallback_local: bool = False,
    ) -> OrchestratorResult:
        """Execute a coding task through Context Compiler -> Gate -> Council -> Worker."""
        started = time.perf_counter()
        run_id = uuid.uuid4().hex[:12]
        warnings: list[str] = []

        resolved_adapters: list[BaseCLIAdapter] | None = None

        async def _get_adapters() -> list[BaseCLIAdapter]:
            nonlocal resolved_adapters
            if resolved_adapters is None:
                resolved_adapters = (
                    list(self.cli_adapters)
                    if self.cli_adapters is not None
                    else await discover_available_adapters(self.config)
                )
            return resolved_adapters

        repo_files = collect_repo_files(self.repo_root)
        skeleton = build_repo_skeleton(
            self.repo_root,
            task_prompt=task,
            max_tokens=self.config.context.max_skeleton_tokens,
        )
        decision = classify_complexity(
            task,
            repo_root=self.repo_root,
            skeleton=skeleton,
            repo_files=repo_files,
            tier_override=tier_override,
        )

        client = self._get_ollama_client()
        models = await self._discover_local_models(
            client,
            allow_offline_dry_run=(dry_run and decision.tier != ComplexityTier.LOCAL_ONLY),
            warnings=warnings,
        )
        initial_model = (
            await detect_initial_loaded_model(client)
            if models and models[0].name != "offline-placeholder"
            else None
        )

        plan: ExecutionPlan | None = None
        schedule: ScheduleResult | None = None
        council_res: CouncilResult | None = None
        reused_cached = False
        cache_path_str: str | None = None

        if dry_run:
            if decision.tier == ComplexityTier.LOCAL_ONLY:
                if decision.candidate_files:
                    plan = _build_fast_path_plan(task, decision.candidate_files)
                else:
                    plan, _, _ = await _build_local_llm_plan(
                        task=task,
                        skeleton=skeleton,
                        models=models,
                        client=client,
                        initial_model=initial_model,
                    )
            else:
                cache_path = self._plan_cache_path(decision.tier, task, skeleton)
                cached = self._try_load_cached_plan(cache_path) if reuse_plan else None
                if cached is not None:
                    plan = cached
                    reused_cached = True
                    cache_path_str = str(cache_path)
                else:
                    plan, council_res, _, _ = await self._plan_tier2_or_tier3(
                        decision=decision,
                        task=task,
                        skeleton=skeleton,
                        repo_files=repo_files,
                        models=models,
                        client=client,
                        initial_model=initial_model,
                        adapters=await _get_adapters(),
                        db=None,
                        run_id=run_id,
                        fallback_local=fallback_local,
                        warnings=warnings,
                    )
                    self._save_cached_plan(cache_path, plan)
                    cache_path_str = str(cache_path)

            schedule = schedule_plan(plan, models, initial_loaded_model=initial_model)
            return OrchestratorResult(
                run_id=run_id,
                decision=decision,
                plan=plan,
                schedule=schedule,
                council=council_res,
                cloud_metrics=list(council_res.cli_metrics) if council_res is not None else [],
                dry_run=True,
                reused_cached_plan=reused_cached,
                plan_cache_path=cache_path_str,
                warnings=warnings,
            )

        # Live execution path
        db = self.telemetry_db or TelemetryDB(self.config.resolve_db_path(self.repo_root))
        plan = None
        schedule = None
        council_res = None
        reused_cached = False
        cache_path_str = None
        plan_local_calls = 0
        plan_local_tokens = 0
        subtask_results: list[SubTaskExecutionResult] = []
        skipped_subtask_ids: list[str] = []
        committed_txs: list[PatchTransaction] = []
        escalation_records: list[EscalationRecord] = []
        cloud_metrics: list[CLICallMetrics] = []
        review_outcome: ReviewOutcome | None = None
        trajectories_exported = 0
        trajectories_path_str: str | None = None
        rolled_back_on_failure = False
        error_message: str | None = None
        passed = False
        summary: RunSummary | None = None
        local_first_pass_rate = 0.0

        async with db.session():
            await db.init_db()
            await db.record_run_start(
                run_id=run_id,
                task=task,
                repo_path=str(self.repo_root),
                tier=decision.tier,
            )

            try:
                if decision.tier == ComplexityTier.LOCAL_ONLY:
                    if decision.candidate_files:
                        plan = _build_fast_path_plan(task, decision.candidate_files)
                    else:
                        plan, plan_local_calls, plan_local_tokens = await _build_local_llm_plan(
                            task=task,
                            skeleton=skeleton,
                            models=models,
                            client=client,
                            initial_model=initial_model,
                        )
                else:
                    cache_path = self._plan_cache_path(decision.tier, task, skeleton)
                    cached = self._try_load_cached_plan(cache_path) if reuse_plan else None
                    if cached is not None:
                        plan = cached
                        reused_cached = True
                        cache_path_str = str(cache_path)
                    else:
                        plan, council_res, plan_local_calls, plan_local_tokens = (
                            await self._plan_tier2_or_tier3(
                                decision=decision,
                                task=task,
                                skeleton=skeleton,
                                repo_files=repo_files,
                                models=models,
                                client=client,
                                initial_model=initial_model,
                                adapters=await _get_adapters(),
                                db=db,
                                run_id=run_id,
                                fallback_local=fallback_local,
                                warnings=warnings,
                            )
                        )
                        if council_res is not None:
                            cloud_metrics.extend(council_res.cli_metrics)
                        self._save_cached_plan(cache_path, plan)
                        cache_path_str = str(cache_path)

                schedule = schedule_plan(plan, models, initial_loaded_model=initial_model)

                baseline = await capture_verification_baseline(
                    self.repo_root,
                    verification_cmd=plan.global_verification_cmd,
                    config=self.config.verifier,
                )
                if baseline.environment_error is not None:
                    error_message = baseline.environment_error
                else:
                    model_by_name = {m.name: m for m in models}
                    worker = LocalWorker(
                        repo_root=self.repo_root,
                        config=self.config,
                        ollama_client=client,
                        telemetry_db=db,
                    )
                    failed_or_skipped: set[str] = set()
                    intermediate_subtask_ids: set[str] = {
                        dep_id
                        for item in schedule.ordered
                        for dep_id in item.subtask.depends_on
                    }

                    for scheduled in schedule.ordered:
                        st = scheduled.subtask
                        if any(dep in failed_or_skipped for dep in st.depends_on):
                            skipped_subtask_ids.append(st.id)
                            failed_or_skipped.add(st.id)
                            continue

                        is_intermediate = st.id in intermediate_subtask_ids
                        ancestor_target_files = (
                            _collect_ancestor_target_files(plan, st)
                            if (not is_intermediate and st.depends_on)
                            else []
                        )
                        model_info = model_by_name.get(scheduled.assigned_model)
                        ctx_limit = model_info.context_length if model_info is not None else None
                        res = await worker.execute_subtask(
                            st,
                            scheduled.assigned_model,
                            model_ctx_limit=ctx_limit,
                            run_id=run_id,
                            baseline=baseline,
                            committed_transactions=committed_txs,
                            record_subtask_telemetry=False,
                            skip_tests=is_intermediate,
                            ancestor_target_files=ancestor_target_files,
                        )
                        if not res.passed:
                            res = await self._maybe_escalate(
                                decision=decision,
                                subtask=st,
                                assigned_model=scheduled.assigned_model,
                                model_ctx_limit=ctx_limit,
                                initial_res=res,
                                worker=worker,
                                baseline=baseline,
                                committed_txs=committed_txs,
                                adapters_loader=_get_adapters,
                                db=db,
                                run_id=run_id,
                                cloud_metrics=cloud_metrics,
                                escalation_records=escalation_records,
                                warnings=warnings,
                                skip_tests=is_intermediate,
                                ancestor_target_files=ancestor_target_files,
                            )

                        await db.record_subtask(
                            run_id=run_id,
                            subtask_id=st.id,
                            capability=st.capability,
                            assigned_model=res.assigned_model,
                            passed_first_try=res.passed_first_try,
                            retries=res.retries,
                            escalated=res.escalated,
                            duration_sec=res.duration_sec,
                        )
                        subtask_results.append(res)
                        if not res.passed:
                            failed_or_skipped.add(st.id)
                            if not error_message:
                                error_message = res.aborted_reason or res.last_error

                    passed = (
                        not failed_or_skipped
                        and len(subtask_results) == len(schedule.ordered)
                        and all(r.passed for r in subtask_results)
                    )

                    if not passed and rollback_on_failure and committed_txs:
                        for tx in reversed(committed_txs):
                            tx.rollback()
                        rolled_back_on_failure = True
                    elif passed:
                        run_rev, skip_reason = should_run_review(
                            decision.tier,
                            no_review=no_review,
                            force_review=force_review,
                            config=self.config.review,
                        )
                        if not run_rev:
                            review_outcome = ReviewOutcome(
                                status="skipped", skip_reason=skip_reason
                            )
                        else:
                            rev_adapters = await _get_adapters()
                            if not rev_adapters:
                                msg = "Evidence review skipped: no Supervisor CLI available."
                                warnings.append(msg)
                                review_outcome = ReviewOutcome(status="error", warnings=[msg])
                            else:
                                verdict_model = (
                                    LocalModelRegistry.select_model(
                                        models,
                                        CapabilityTag.REASONING,
                                        loaded_model=initial_model,
                                    )
                                    or LocalModelRegistry.select_model(
                                        models,
                                        CapabilityTag.CODING,
                                        loaded_model=initial_model,
                                    )
                                    or models[0]
                                )
                                fix_model = (
                                    LocalModelRegistry.select_model(
                                        models,
                                        CapabilityTag.CODING,
                                        loaded_model=initial_model,
                                    )
                                    or verdict_model
                                )
                                latest_verif = next(
                                    (
                                        r.last_verification
                                        for r in reversed(subtask_results)
                                        if r.last_verification is not None
                                    ),
                                    VerificationResult(
                                        passed=True,
                                        syntax_ok=True,
                                        lint_ok=True,
                                        tests_ok=True,
                                        duration_sec=0.0,
                                    ),
                                )
                                reviewer = EvidenceReviewer(
                                    config=self.config,
                                    repo_root=self.repo_root,
                                    adapters=rev_adapters,
                                    ollama_client=client,
                                    verdict_model=verdict_model,
                                    fix_model=fix_model,
                                    worker=worker,
                                    telemetry_db=db,
                                )
                                review_outcome = await reviewer.run(
                                    task=task,
                                    plan=plan,
                                    committed_txs=committed_txs,
                                    verification=latest_verif,
                                    baseline=baseline,
                                    run_id=run_id,
                                )
                                cloud_metrics.extend(review_outcome.cli_metrics)
                                warnings.extend(review_outcome.warnings)
                                if review_outcome.status == "conflict":
                                    passed = False
                                    error_message = (
                                        "Unresolved review conflict; human review required."
                                    )

                if not rolled_back_on_failure and committed_txs:
                    save_run_snapshot(
                        self.repo_root,
                        run_id,
                        committed_txs,
                        state_dir=self.config.resolve_state_dir(self.repo_root),
                    )

                if not rolled_back_on_failure and self.config.telemetry.export_trajectories:
                    exporter = TrajectoryExporter(self.config, self.repo_root)
                    traj_records = exporter.build_records(
                        run_id=run_id,
                        task=task,
                        results=subtask_results,
                    )
                    trajectories_exported = exporter.export(traj_records)
                    if trajectories_exported > 0:
                        trajectories_path_str = str(exporter.path)

                cloud_calls = len(cloud_metrics)
                est_cloud_tokens = sum(
                    m.est_input_tokens + m.est_output_tokens for m in cloud_metrics
                )
                rev_local_calls = review_outcome.local_calls if review_outcome is not None else 0
                rev_local_tokens = review_outcome.local_tokens if review_outcome is not None else 0
                total_local_calls = (
                    plan_local_calls
                    + sum(r.local_calls for r in subtask_results)
                    + rev_local_calls
                )
                total_local_tokens = (
                    plan_local_tokens
                    + sum(r.prompt_tokens + r.completion_tokens for r in subtask_results)
                    + rev_local_tokens
                )
                if subtask_results:
                    local_first_pass_rate = sum(
                        1 for r in subtask_results if r.passed_first_try
                    ) / len(subtask_results)

                savings_pct = (100.0 if passed else 0.0) if cloud_calls == 0 else 0.0
                summary = RunSummary(
                    run_id=run_id,
                    tier=decision.tier,
                    passed=passed,
                    cloud_calls=cloud_calls,
                    local_calls=total_local_calls,
                    est_cloud_tokens=est_cloud_tokens,
                    local_tokens=total_local_tokens,
                    est_cloud_savings_pct=savings_pct,
                    vram_swaps=schedule.vram_swaps,
                    duration_sec=time.perf_counter() - started,
                    escalations=len(escalation_records),
                    review_outcome=(
                        review_outcome.status if review_outcome is not None else "skipped"
                    ),
                    trajectories_exported=trajectories_exported,
                )
            finally:
                if summary is None:
                    cloud_calls_f = len(cloud_metrics)
                    cloud_tok_f = sum(
                        m.est_input_tokens + m.est_output_tokens for m in cloud_metrics
                    )
                    rev_lc_f = review_outcome.local_calls if review_outcome is not None else 0
                    rev_lt_f = review_outcome.local_tokens if review_outcome is not None else 0
                    summary = RunSummary(
                        run_id=run_id,
                        tier=decision.tier,
                        passed=False,
                        cloud_calls=cloud_calls_f,
                        local_calls=(
                            plan_local_calls
                            + sum(r.local_calls for r in subtask_results)
                            + rev_lc_f
                        ),
                        est_cloud_tokens=cloud_tok_f,
                        local_tokens=(
                            plan_local_tokens
                            + sum(r.prompt_tokens + r.completion_tokens for r in subtask_results)
                            + rev_lt_f
                        ),
                        est_cloud_savings_pct=0.0,
                        vram_swaps=schedule.vram_swaps if schedule is not None else 0,
                        duration_sec=time.perf_counter() - started,
                        escalations=len(escalation_records),
                        review_outcome=(
                            review_outcome.status if review_outcome is not None else "skipped"
                        ),
                        trajectories_exported=trajectories_exported,
                    )
                await db.finalize_run(summary, local_first_pass_rate=local_first_pass_rate)

        return OrchestratorResult(
            run_id=run_id,
            decision=decision,
            plan=plan,
            schedule=schedule,
            council=council_res,
            subtask_results=subtask_results,
            skipped_subtask_ids=skipped_subtask_ids,
            escalations=escalation_records,
            review=review_outcome,
            cloud_metrics=cloud_metrics,
            trajectories_path=trajectories_path_str,
            trajectories_exported=trajectories_exported,
            summary=summary,
            dry_run=False,
            reused_cached_plan=reused_cached,
            plan_cache_path=cache_path_str,
            rolled_back_on_failure=rolled_back_on_failure,
            warnings=warnings,
            error_message=error_message,
        )
