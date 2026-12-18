"""Local subtask execution and bounded self-repair loop."""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from pathlib import Path, PurePosixPath

from pydantic import BaseModel, ConfigDict, Field

from zerotoken.config import ZeroTokenConfig
from zerotoken.context.slicer import build_context_slice
from zerotoken.local.ollama_client import OllamaClient, OllamaParseError
from zerotoken.local.patcher import (
    PatchError,
    PatchTransaction,
    PathContainmentError,
    SafePatcher,
    compact_diff_for_transactions,
    resolve_safe_repo_path,
)
from zerotoken.schemas import SearchReplaceBlock, SubTask, VerificationResult, WorkerOutput
from zerotoken.telemetry.db import TelemetryDB
from zerotoken.verifier.gate import (
    VerificationBaseline,
    VerificationCommandError,
    VerificationEnvironmentError,
    run_verification_gate,
)

_RETRY_TEMPERATURES: tuple[float, ...] = (0.2, 0.35, 0.5, 0.6)
_SYSTEM_PROMPT = (
    "You are a precise local coding specialist. Respond ONLY with valid JSON matching the "
    "WorkerOutput schema. When action is 'edit', provide both a non-empty 'search' block "
    "(exact verbatim code lines WITHOUT 'L<num>: ' prefixes) and 'replace' lines "
    "(WITHOUT 'L<num>: ' prefixes)."
)


class SubTaskExecutionResult(BaseModel):
    """Execution outcome and metrics for a single local SubTask."""

    model_config = ConfigDict(extra="forbid")

    subtask_id: str
    assigned_model: str
    passed: bool
    passed_first_try: bool
    retries: int = Field(ge=0)
    attempts: int = Field(ge=0)
    local_calls: int = Field(ge=0)
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    duration_sec: float = Field(default=0.0, ge=0.0)
    last_verification: VerificationResult | None = None
    last_error: str = ""
    modified_files: list[str] = Field(default_factory=list)
    created_files: list[str] = Field(default_factory=list)
    deleted_files: list[str] = Field(default_factory=list)
    aborted_reason: str | None = None
    escalated: bool = False
    attempt_summaries: list[str] = Field(default_factory=list)
    last_failed_attempt: str = ""
    last_failed_error_trace: str = ""
    verified_diff: str = ""
    context_slice: str = Field(default="", repr=False)
    escalation_hint: str | None = None
    environment_error: bool = False


_REDACTED_MARKER = "[REDACTED:"


def _is_test_rel_path(rel_path: str) -> bool:
    norm = rel_path.replace("\\", "/")
    posix = PurePosixPath(norm)
    name = posix.name.lower()
    if not name.endswith(".py"):
        return False
    return (
        norm.lower().startswith("tests/")
        or name.startswith("test_")
        or name.endswith("_test.py")
    )


def _build_compact_diff(
    repo_root: Path,
    tx: PatchTransaction,
    max_lines: int = 120,
) -> str:
    """Build a compact unified diff from a PatchTransaction before rollback."""
    return compact_diff_for_transactions(repo_root, [tx], max_lines=max_lines)


def _trim_summary_line(attempt: int, message: str) -> str:
    one_line = " ".join(message.split())
    text = f"a{attempt}: {one_line}"
    return text[:197] + "..." if len(text) > 200 else text


def _format_failure_feedback(
    error_summary: str,
    raw_output_tail: str = "",
    compact_diff: str = "",
    ancestor_target_files: Sequence[str] = (),
) -> str:
    parts = [
        "Your previous attempt failed. The workspace has been restored to its clean state.",
        f"Failure summary: {error_summary}",
    ]
    if ancestor_target_files:
        parts.append(
            "Upstream ancestor file(s) from prior subtasks are also shown in the context above "
            f"and may be edited if the root cause is there: {', '.join(ancestor_target_files)}"
        )
    if compact_diff:
        parts.append(f"Attempted diff:\n```diff\n{compact_diff}\n```")
    if raw_output_tail:
        parts.append(f"Verification output tail:\n```\n{raw_output_tail}\n```")
    parts.append(
        "Fix the root cause and return a complete WorkerOutput JSON object against the "
        "original file contents shown above."
    )
    return "\n\n".join(parts)


class LocalWorker:
    """Executes local subtasks with deterministic verification and clean-slate self-repair."""

    def __init__(
        self,
        repo_root: Path,
        config: ZeroTokenConfig,
        ollama_client: OllamaClient,
        telemetry_db: TelemetryDB | None = None,
    ) -> None:
        self.repo_root = repo_root.resolve()
        self.config = config
        self.ollama_client = ollama_client
        self.telemetry_db = telemetry_db

    async def _record_subtask_row(
        self,
        run_id: str | None,
        subtask: SubTask,
        assigned_model: str,
        passed_first_try: bool,
        retries: int,
        duration_sec: float,
        *,
        escalated: bool = False,
        record_telemetry: bool = True,
    ) -> None:
        if record_telemetry and self.telemetry_db is not None and run_id is not None:
            await self.telemetry_db.record_subtask(
                run_id=run_id,
                subtask_id=subtask.id,
                capability=subtask.capability,
                assigned_model=assigned_model,
                passed_first_try=passed_first_try,
                retries=retries,
                escalated=escalated,
                duration_sec=duration_sec,
            )

    async def apply_and_verify_direct_edits(
        self,
        subtask: SubTask,
        edits: list[SearchReplaceBlock],
        assigned_model: str,
        *,
        run_id: str | None = None,
        baseline: VerificationBaseline | None = None,
        committed_transactions: list[PatchTransaction] | None = None,
        skip_tests: bool = False,
        attempt_number: int = 1,
        ancestor_target_files: Sequence[str] | None = None,
    ) -> SubTaskExecutionResult:
        """Validate, apply, and verify Supervisor `suggested_edits` directly before local LLM."""
        started = time.perf_counter()

        def _fail(
            msg: str,
            *,
            verif: VerificationResult | None = None,
            env_err: bool = False,
            aborted: str | None = None,
        ) -> SubTaskExecutionResult:
            return SubTaskExecutionResult(
                subtask_id=subtask.id,
                assigned_model=assigned_model,
                passed=False,
                passed_first_try=False,
                retries=0,
                attempts=1,
                local_calls=0,
                duration_sec=time.perf_counter() - started,
                last_verification=verif,
                last_error=msg,
                aborted_reason=aborted,
                escalated=True,
                attempt_summaries=[_trim_summary_line(attempt_number, f"direct: {msg}")],
                last_failed_error_trace=msg,
                environment_error=env_err,
            )

        if not edits:
            return _fail("Direct suggested_edits list is empty.")

        combined_targets = list(
            dict.fromkeys([*subtask.target_files, *(ancestor_target_files or ())])
        )
        allowed_targets: set[str] = set()
        for raw_target in combined_targets:
            try:
                safe_t = resolve_safe_repo_path(self.repo_root, raw_target)
            except PathContainmentError as exc:
                return _fail(f"Invalid subtask target_file {raw_target!r}: {exc}")
            allowed_targets.add(safe_t.relative_to(self.repo_root).as_posix())

        for edit in edits:
            if _REDACTED_MARKER in edit.replace:
                return _fail(
                    f"Direct suggested_edit for {edit.file_path!r} rejected: "
                    f"contains {_REDACTED_MARKER!r}."
                )
            try:
                safe_p = resolve_safe_repo_path(self.repo_root, edit.file_path)
            except PathContainmentError as exc:
                return _fail(f"Direct suggested_edit path rejected: {exc}")
            rel_posix = safe_p.relative_to(self.repo_root).as_posix()
            if allowed_targets:
                if rel_posix not in allowed_targets:
                    return _fail(
                        f"Direct suggested_edit path {rel_posix!r} is outside "
                        f"allowed target files ({sorted(allowed_targets)})."
                    )
            elif _is_test_rel_path(rel_posix):
                return _fail(
                    f"Direct suggested_edit path {rel_posix!r} targets a test file "
                    "while subtask.target_files is empty."
                )

        patcher = SafePatcher(
            self.repo_root,
            run_id=f"{run_id or 'esc'}-{subtask.id}-direct",
        )
        try:
            tx = patcher.apply_edits(edits)
        except PatchError as exc:
            return _fail(f"Direct patch application failed: {exc}")

        try:
            compact_diff = _build_compact_diff(
                self.repo_root,
                tx,
                max_lines=self.config.escalation.max_diff_lines,
            )
            active_files = tx.result.modified_files + tx.result.created_files
            verif = await run_verification_gate(
                self.repo_root,
                active_files=active_files,
                verification_cmd=subtask.verification_cmd,
                config=self.config.verifier,
                baseline=baseline,
                task_text=f"{subtask.title}\n{subtask.instructions}",
                target_files=combined_targets,
                skip_tests=skip_tests,
            )
            if self.telemetry_db is not None and run_id is not None:
                await self.telemetry_db.record_verification_event(
                    run_id=run_id,
                    subtask_id=subtask.id,
                    attempt=attempt_number,
                    result=verif,
                )
            if verif.passed:
                tx.commit()
                if committed_transactions is not None:
                    committed_transactions.append(tx)
                return SubTaskExecutionResult(
                    subtask_id=subtask.id,
                    assigned_model=assigned_model,
                    passed=True,
                    passed_first_try=False,
                    retries=0,
                    attempts=1,
                    local_calls=0,
                    duration_sec=time.perf_counter() - started,
                    last_verification=verif,
                    last_error="",
                    modified_files=list(tx.result.modified_files),
                    created_files=list(tx.result.created_files),
                    deleted_files=list(tx.result.deleted_files),
                    escalated=True,
                    attempt_summaries=[
                        _trim_summary_line(attempt_number, "direct suggested_edits passed")
                    ],
                    verified_diff=compact_diff,
                )

            tx.rollback()
            err = verif.error_summary or "Verification failed"
            return _fail(err, verif=verif)
        except VerificationEnvironmentError as exc:
            tx.rollback()
            return _fail(str(exc), env_err=True, aborted=str(exc))
        except VerificationCommandError as exc:
            tx.rollback()
            return _fail(f"Invalid verification command: {exc}")
        except BaseException:
            tx.rollback()
            raise

    async def execute_subtask(
        self,
        subtask: SubTask,
        assigned_model: str,
        *,
        model_ctx_limit: int | None = None,
        run_id: str | None = None,
        baseline: VerificationBaseline | None = None,
        committed_transactions: list[PatchTransaction] | None = None,
        max_attempts_override: int | None = None,
        extra_guidance: str | None = None,
        escalated: bool = False,
        record_subtask_telemetry: bool = True,
        skip_tests: bool = False,
        ancestor_target_files: Sequence[str] | None = None,
    ) -> SubTaskExecutionResult:
        """Execute `subtask` locally with up to `config.limits.max_local_retries` repairs."""
        started = time.perf_counter()
        target_set = set(subtask.target_files)
        ancestors = list(
            dict.fromkeys(p for p in (ancestor_target_files or ()) if p not in target_set)
        )
        combined_targets = [*subtask.target_files, *ancestors]
        initial_extra = ancestors if escalated else ()
        ctx_slice = build_context_slice(
            self.repo_root,
            subtask,
            max_tokens=self.config.context.max_slice_tokens,
            extra_target_files=initial_extra,
        )
        active_ctx_slice = ctx_slice
        repair_ctx_slice = ctx_slice if escalated else None

        system_msg = {"role": "system", "content": _SYSTEM_PROMPT}
        context_msg = {"role": "user", "content": active_ctx_slice.rendered}

        base_max_attempts = 1 + self.config.limits.max_local_retries
        if max_attempts_override is not None and max_attempts_override >= 1:
            max_attempts = min(base_max_attempts, max_attempts_override)
        else:
            max_attempts = base_max_attempts

        seen_edit_fingerprints: set[str] = set()
        latest_failure_msg: str | None = None
        last_verification: VerificationResult | None = None
        last_error = ""
        aborted_reason: str | None = None
        environment_error = False
        attempt_summaries: list[str] = []
        last_failed_attempt = ""
        last_failed_error_trace = ""

        attempts = 0
        local_calls = 0
        prompt_tokens = 0
        completion_tokens = 0

        for attempt_idx in range(max_attempts):
            attempts = attempt_idx + 1
            temperature = _RETRY_TEMPERATURES[min(attempt_idx, len(_RETRY_TEMPERATURES) - 1)]

            in_repair_with_ancestors = bool(ancestors) and (attempt_idx > 0 or escalated)
            if in_repair_with_ancestors:
                if repair_ctx_slice is None:
                    repair_ctx_slice = build_context_slice(
                        self.repo_root,
                        subtask,
                        max_tokens=self.config.context.max_slice_tokens,
                        extra_target_files=ancestors,
                    )
                active_ctx_slice = repair_ctx_slice
                context_msg = {"role": "user", "content": active_ctx_slice.rendered}

            messages: list[dict[str, str]] = [system_msg, context_msg]
            if extra_guidance:
                messages.append({"role": "user", "content": extra_guidance})
            if latest_failure_msg is not None:
                messages.append({"role": "user", "content": latest_failure_msg})

            try:
                chat_res = await self.ollama_client.chat(
                    model=assigned_model,
                    messages=messages,
                    response_model=WorkerOutput,
                    model_ctx_limit=model_ctx_limit,
                    temperature=temperature,
                )
            except OllamaParseError as exc:
                local_calls += 1
                prompt_tokens += exc.prompt_eval_count
                completion_tokens += exc.eval_count
                if self.telemetry_db is not None and run_id is not None:
                    await self.telemetry_db.record_local_call(
                        run_id=run_id,
                        subtask_id=subtask.id,
                        model_name=assigned_model,
                        prompt_tokens=exc.prompt_eval_count,
                        completion_tokens=exc.eval_count,
                        latency_sec=exc.latency_sec,
                    )
                last_error = f"Ollama JSON parse failure: {exc.validation_error}"
                last_failed_attempt = exc.raw_content[:1200]
                last_failed_error_trace = last_error
                attempt_summaries.append(_trim_summary_line(attempts, last_error))
                latest_failure_msg = _format_failure_feedback(
                    last_error,
                    ancestor_target_files=ancestors,
                )
                continue

            local_calls += 1
            prompt_tokens += chat_res.prompt_eval_count
            completion_tokens += chat_res.eval_count
            if self.telemetry_db is not None and run_id is not None:
                await self.telemetry_db.record_local_call(
                    run_id=run_id,
                    subtask_id=subtask.id,
                    model_name=assigned_model,
                    prompt_tokens=chat_res.prompt_eval_count,
                    completion_tokens=chat_res.eval_count,
                    latency_sec=chat_res.latency_sec,
                )

            worker_output = chat_res.parsed
            if worker_output is None or not worker_output.edits:
                last_error = "Model returned empty edits list."
                last_failed_error_trace = last_error
                attempt_summaries.append(_trim_summary_line(attempts, last_error))
                latest_failure_msg = _format_failure_feedback(
                    last_error,
                    ancestor_target_files=ancestors,
                )
                continue

            fingerprint = json.dumps(
                [edit.model_dump() for edit in worker_output.edits],
                sort_keys=True,
            )
            if fingerprint in seen_edit_fingerprints:
                aborted_reason = "Repeated identical edits across attempts"
                last_error = aborted_reason
                last_failed_attempt = fingerprint[:1500]
                last_failed_error_trace = last_error
                attempt_summaries.append(_trim_summary_line(attempts, aborted_reason))
                break
            seen_edit_fingerprints.add(fingerprint)

            if any(_REDACTED_MARKER in edit.replace for edit in worker_output.edits):
                last_error = (
                    f"Rejected edit containing redaction placeholder {_REDACTED_MARKER!r}."
                )
                last_failed_attempt = fingerprint[:1500]
                last_failed_error_trace = last_error
                attempt_summaries.append(_trim_summary_line(attempts, last_error))
                latest_failure_msg = _format_failure_feedback(
                    last_error,
                    ancestor_target_files=ancestors,
                )
                continue

            patcher = SafePatcher(
                self.repo_root,
                run_id=f"{run_id or 'local'}-{subtask.id}-a{attempts}",
            )
            try:
                tx = patcher.apply_edits(worker_output.edits)
            except PatchError as exc:
                last_error = f"Patch application failed: {exc}"
                last_failed_attempt = fingerprint[:1500]
                last_failed_error_trace = last_error
                attempt_summaries.append(_trim_summary_line(attempts, last_error))
                latest_failure_msg = _format_failure_feedback(
                    last_error,
                    ancestor_target_files=ancestors,
                )
                continue

            try:
                compact_diff = _build_compact_diff(
                    self.repo_root,
                    tx,
                    max_lines=self.config.escalation.max_diff_lines,
                )
                active_files = tx.result.modified_files + tx.result.created_files
                gate_targets = (
                    combined_targets
                    if (ancestors and (attempt_idx > 0 or escalated))
                    else subtask.target_files
                )
                verif = await run_verification_gate(
                    self.repo_root,
                    active_files=active_files,
                    verification_cmd=subtask.verification_cmd,
                    config=self.config.verifier,
                    baseline=baseline,
                    task_text=f"{subtask.title}\n{subtask.instructions}",
                    target_files=gate_targets,
                    skip_tests=skip_tests,
                )
                last_verification = verif
                if self.telemetry_db is not None and run_id is not None:
                    await self.telemetry_db.record_verification_event(
                        run_id=run_id,
                        subtask_id=subtask.id,
                        attempt=attempts,
                        result=verif,
                    )

                if verif.passed:
                    tx.commit()
                    if committed_transactions is not None:
                        committed_transactions.append(tx)
                    duration = time.perf_counter() - started
                    retries_used = attempts - 1
                    attempt_summaries.append(_trim_summary_line(attempts, "passed verification"))
                    await self._record_subtask_row(
                        run_id=run_id,
                        subtask=subtask,
                        assigned_model=assigned_model,
                        passed_first_try=(attempts == 1 and not escalated),
                        retries=retries_used,
                        duration_sec=duration,
                        escalated=escalated,
                        record_telemetry=record_subtask_telemetry,
                    )
                    return SubTaskExecutionResult(
                        subtask_id=subtask.id,
                        assigned_model=assigned_model,
                        passed=True,
                        passed_first_try=(attempts == 1 and not escalated),
                        retries=retries_used,
                        attempts=attempts,
                        local_calls=local_calls,
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        duration_sec=duration,
                        last_verification=verif,
                        last_error="",
                        modified_files=list(tx.result.modified_files),
                        created_files=list(tx.result.created_files),
                        deleted_files=list(tx.result.deleted_files),
                        escalated=escalated,
                        attempt_summaries=attempt_summaries,
                        last_failed_attempt=last_failed_attempt,
                        last_failed_error_trace=last_failed_error_trace,
                        verified_diff=compact_diff,
                        context_slice=active_ctx_slice.rendered,
                    )

                tx.rollback()
                last_error = verif.error_summary or "Verification failed"
                last_failed_attempt = compact_diff or fingerprint[:1500]
                last_failed_error_trace = "\n".join(
                    p for p in (last_error, verif.raw_output_tail) if p
                )
                attempt_summaries.append(_trim_summary_line(attempts, last_error))
                latest_failure_msg = _format_failure_feedback(
                    error_summary=last_error,
                    raw_output_tail=verif.raw_output_tail,
                    compact_diff=compact_diff,
                    ancestor_target_files=ancestors,
                )
            except VerificationEnvironmentError as exc:
                tx.rollback()
                aborted_reason = str(exc)
                last_error = aborted_reason
                environment_error = True
                last_failed_attempt = compact_diff if "compact_diff" in locals() else ""
                last_failed_error_trace = aborted_reason
                attempt_summaries.append(_trim_summary_line(attempts, aborted_reason))
                break
            except VerificationCommandError as exc:
                tx.rollback()
                last_error = f"Invalid verification command: {exc}"
                last_failed_attempt = compact_diff if "compact_diff" in locals() else ""
                last_failed_error_trace = last_error
                attempt_summaries.append(_trim_summary_line(attempts, last_error))
                latest_failure_msg = _format_failure_feedback(
                    last_error,
                    ancestor_target_files=ancestors,
                )
            except BaseException:
                tx.rollback()
                raise

        duration = time.perf_counter() - started
        retries_used = max(0, attempts - 1)
        await self._record_subtask_row(
            run_id=run_id,
            subtask=subtask,
            assigned_model=assigned_model,
            passed_first_try=False,
            retries=retries_used,
            duration_sec=duration,
            escalated=escalated,
            record_telemetry=record_subtask_telemetry,
        )
        return SubTaskExecutionResult(
            subtask_id=subtask.id,
            assigned_model=assigned_model,
            passed=False,
            passed_first_try=False,
            retries=retries_used,
            attempts=attempts,
            local_calls=local_calls,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            duration_sec=duration,
            last_verification=last_verification,
            last_error=last_error,
            aborted_reason=aborted_reason,
            escalated=escalated,
            attempt_summaries=attempt_summaries,
            last_failed_attempt=last_failed_attempt,
            last_failed_error_trace=last_failed_error_trace,
            context_slice=active_ctx_slice.rendered,
            environment_error=environment_error,
        )
