"""Evidence-based final diff review and Anti-Sycophancy Pushback Protocol."""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from zerotoken.cli_adapters.base import BaseCLIAdapter, CLIAdapterError
from zerotoken.config import ReviewConfig, ZeroTokenConfig
from zerotoken.council.debate import invoke_with_failover
from zerotoken.local.ollama_client import OllamaClient, OllamaParseError
from zerotoken.local.patcher import (
    PatchTransaction,
    PathContainmentError,
    changed_files_for_transactions,
    compact_diff_for_transactions,
    resolve_safe_repo_path,
)
from zerotoken.local.worker import LocalWorker, SubTaskExecutionResult
from zerotoken.review.prompts import (
    build_local_verdict_messages,
    build_review_fix_guidance,
    build_review_prompts,
)
from zerotoken.schemas import (
    CapabilityTag,
    CLICallMetrics,
    ComplexityTier,
    DiffReview,
    EvidenceRebuttal,
    ExecutionPlan,
    LocalModelInfo,
    ReviewIssue,
    ReviewStatus,
    SubTask,
    VerificationResult,
)
from zerotoken.telemetry.db import TelemetryDB
from zerotoken.telemetry.trajectories import redact_secrets
from zerotoken.verifier.gate import VerificationBaseline

_LINE_HINT_RE = re.compile(r"L?(\d+)(?:\s*[-–]\s*L?(\d+))?", flags=re.IGNORECASE)
_LINE_PREFIX_RE = re.compile(r"^L\d+:\s*")


class IssueResponse(BaseModel):
    """Adjudication record for a single blocking ReviewIssue."""

    model_config = ConfigDict(extra="forbid")

    round: int = Field(ge=1)
    issue_index: int = Field(ge=0)
    issue: ReviewIssue
    verdict: Literal["confirmed", "refuted", "rebuttal_rejected", "deferred"]
    rebuttal: EvidenceRebuttal | None = None
    rejection_reason: str | None = None
    fix_passed: bool | None = None


class ReviewRound(BaseModel):
    """Single Supervisor diff review round and local evidence responses."""

    model_config = ConfigDict(extra="forbid")

    round: int = Field(ge=1)
    review: DiffReview
    responses: list[IssueResponse] = Field(default_factory=list)


class ReviewOutcome(BaseModel):
    """Complete result of the bounded Evidence-Based Review stage."""

    model_config = ConfigDict(extra="forbid")

    status: ReviewStatus
    skip_reason: str | None = None
    reviewer_cli: str | None = None
    rounds: list[ReviewRound] = Field(default_factory=list)
    conflicts: list[IssueResponse] = Field(default_factory=list)
    fix_results: list[SubTaskExecutionResult] = Field(default_factory=list)
    cli_metrics: list[CLICallMetrics] = Field(default_factory=list)
    local_calls: int = Field(default=0, ge=0)
    local_tokens: int = Field(default=0, ge=0)
    warnings: list[str] = Field(default_factory=list)


def should_run_review(
    tier: ComplexityTier,
    *,
    no_review: bool,
    force_review: bool,
    config: ReviewConfig,
) -> tuple[bool, str | None]:
    """Determine whether Evidence-Based Review runs for `tier` and flags."""
    if tier == ComplexityTier.LOCAL_ONLY:
        return False, "Tier 1 (local-only)"
    if no_review:
        return False, "disabled via --no-review"
    if tier == ComplexityTier.DUAL_CLI_COUNCIL:
        if config.tier3_enabled:
            return True, None
        return False, "disabled in config for Tier 3"
    if force_review or config.tier2_enabled:
        return True, None
    return False, "opt-in on Tier 2 (pass --review)"


def normalize_repo_rel_path(repo_root: Path, raw_path: str) -> str | None:
    """Resolve `raw_path` safely inside `repo_root` and return POSIX relative path, or None."""
    try:
        resolved = resolve_safe_repo_path(repo_root, raw_path)
    except PathContainmentError:
        return None
    return resolved.relative_to(repo_root.resolve()).as_posix()


def _normalize_lines_for_match(text: str) -> list[str]:
    """Strip `L<n>: ` prefixes and collapse horizontal whitespace per line."""
    normalized: list[str] = []
    for raw_line in text.replace("\r\n", "\n").replace("\r", "\n").splitlines():
        without_prefix = _LINE_PREFIX_RE.sub("", raw_line)
        collapsed = re.sub(r"[ \t]+", " ", without_prefix.strip())
        normalized.append(collapsed)
    while normalized and normalized[0] == "":
        normalized.pop(0)
    while normalized and normalized[-1] == "":
        normalized.pop()
    return normalized


def _extract_issue_evidence_lines(
    repo_root: Path,
    issue: ReviewIssue,
    context_lines: int = 8,
    *,
    require_valid_line_hint: bool = False,
) -> tuple[list[str], int, int, str | None]:
    """Return `(window_lines, start_1, end_1, error_note)` for `issue.line_hint`."""
    try:
        target_path = resolve_safe_repo_path(repo_root, issue.file_path)
    except PathContainmentError as exc:
        return [], 0, 0, f"(Unsafe path rejected: {exc})"

    if not target_path.is_file():
        return [], 0, 0, "(File does not exist in workspace)"

    file_lines = target_path.read_text(encoding="utf-8", errors="replace").splitlines()
    total = len(file_lines)
    if total == 0:
        return [], 0, 0, "(Empty file)"

    hint = (issue.line_hint or "").strip()
    if require_valid_line_hint and not hint:
        return [], 0, 0, "(No line_hint provided)"

    start_1 = 1
    end_1 = min(total, max(1, context_lines * 2))
    match = _LINE_HINT_RE.search(hint) if hint else None
    if match is not None:
        raw_first = int(match.group(1))
        raw_last = int(match.group(2)) if match.group(2) else raw_first
        if require_valid_line_hint and (
            raw_first < 1
            or raw_first > total
            or raw_last < 1
            or raw_last > total
            or raw_last < raw_first
        ):
            return [], 0, 0, "(line_hint out of bounds)"
        first_line = max(1, min(total, raw_first))
        last_line = max(first_line, min(total, raw_last))
        start_1 = max(1, first_line - context_lines)
        end_1 = min(total, last_line + context_lines)
    elif hint:
        matched_hint = False
        for idx, line in enumerate(file_lines, start=1):
            if hint in line:
                start_1 = max(1, idx - context_lines)
                end_1 = min(total, idx + context_lines)
                matched_hint = True
                break
        if require_valid_line_hint and not matched_hint:
            return [], 0, 0, "(line_hint not found in file)"

    return file_lines[start_1 - 1 : end_1], start_1, end_1, None


def gather_issue_evidence(
    repo_root: Path,
    issue: ReviewIssue,
    verification: VerificationResult,
    context_lines: int = 8,
) -> str:
    """Read real numbered workspace lines around `issue.line_hint` plus verification output."""
    parts: list[str] = []
    window_lines, start_1, end_1, note = _extract_issue_evidence_lines(
        repo_root, issue, context_lines=context_lines
    )
    if note is not None:
        parts.append(f"### File: {issue.file_path}\n{note}")
    else:
        numbered = "\n".join(
            f"L{start_1 + offset}: {line}" for offset, line in enumerate(window_lines)
        )
        parts.append(f"### File: {issue.file_path} (L{start_1}-L{end_1})\n{numbered}")

    verif_tail = verification.raw_output_tail.strip() or "(no verification output)"
    parts.append(
        "### Verification Output\n"
        f"passed={verification.passed}, syntax_ok={verification.syntax_ok}, "
        f"lint_ok={verification.lint_ok}, tests_ok={verification.tests_ok}\n"
        f"{verif_tail}"
    )
    return "\n\n".join(parts)


def validate_rebuttal(
    rebuttal: EvidenceRebuttal,
    issue: ReviewIssue,
    repo_root: Path,
    verification: VerificationResult,
    *,
    expected_index: int | None = None,
    min_non_ws_chars: int = 12,
    context_lines: int = 8,
) -> str | None:
    """Validate an EvidenceRebuttal deterministically; return rejection reason or None."""
    if expected_index is not None and rebuttal.issue_index != expected_index:
        return f"issue_index mismatch (expected {expected_index}, got {rebuttal.issue_index})"

    if not rebuttal.explanation.strip():
        return "Rebuttal missing explanation"

    quote_lines = _normalize_lines_for_match(rebuttal.evidence_quote)
    normalized_quote = "\n".join(quote_lines)
    non_ws_len = len(re.sub(r"\s+", "", normalized_quote))
    if non_ws_len < min_non_ws_chars:
        return f"Evidence quote too short (< {min_non_ws_chars} non-whitespace chars)"

    haystacks: list[str] = []
    window_lines, _, _, _ = _extract_issue_evidence_lines(
        repo_root,
        issue,
        context_lines=context_lines,
        require_valid_line_hint=True,
    )
    if window_lines:
        haystacks.append("\n".join(_normalize_lines_for_match("\n".join(window_lines))))

    verif_combined = "\n".join(
        part for part in (verification.error_summary, verification.raw_output_tail) if part
    )
    if verif_combined:
        haystacks.append("\n".join(_normalize_lines_for_match(verif_combined)))

    for haystack in haystacks:
        if normalized_quote in haystack:
            return None

    return "Evidence quote not found verbatim in issue evidence window or verification output"


def _review_fix_subtask(
    round_num: int,
    confirmed: Sequence[IssueResponse],
    run_changed_files: Sequence[str],
    repo_root: Path,
    plan: ExecutionPlan,
) -> SubTask | None:
    """Build a focused fix SubTask intersecting issue files with run-changed POSIX paths."""
    changed_set = {p.replace("\\", "/") for p in run_changed_files}
    target_set: set[str] = set()
    for resp in confirmed:
        norm = normalize_repo_rel_path(repo_root, resp.issue.file_path)
        if norm is not None and norm in changed_set:
            target_set.add(norm)

    if not target_set:
        return None

    return SubTask(
        id=f"review-r{round_num}",
        title=f"Fix blocking review issues (round {round_num})",
        depends_on=[],
        target_files=sorted(target_set),
        capability=CapabilityTag.CODING,
        instructions="Address every confirmed blocking review issue listed below.",
        acceptance_criteria=[
            "All confirmed blocking review issues are resolved",
            "Deterministic verification gate passes",
        ],
        verification_cmd=plan.global_verification_cmd,
    )


def _redact_verification(verification: VerificationResult) -> VerificationResult:
    return verification.model_copy(
        update={
            "error_summary": redact_secrets(verification.error_summary),
            "raw_output_tail": redact_secrets(verification.raw_output_tail),
        }
    )


class EvidenceReviewer:
    """Bounded Evidence-Based Review controller with Anti-Sycophancy Pushback Protocol."""

    def __init__(
        self,
        *,
        config: ZeroTokenConfig,
        repo_root: Path,
        adapters: Sequence[BaseCLIAdapter],
        ollama_client: OllamaClient,
        verdict_model: LocalModelInfo,
        worker: LocalWorker,
        telemetry_db: TelemetryDB | None = None,
        fix_model: LocalModelInfo | None = None,
    ) -> None:
        self.config = config
        self.repo_root = repo_root.resolve()
        self.adapters = list(adapters)
        self.ollama_client = ollama_client
        self.verdict_model = verdict_model
        self.fix_model = fix_model or verdict_model
        self.worker = worker
        self.telemetry_db = telemetry_db

    async def _adjudicate_issue(
        self,
        *,
        round_num: int,
        issue_index: int,
        issue: ReviewIssue,
        verification: VerificationResult,
        run_id: str,
    ) -> tuple[IssueResponse, int, int]:
        evidence = gather_issue_evidence(
            self.repo_root,
            issue,
            verification,
            context_lines=self.config.review.evidence_context_lines,
        )
        messages = build_local_verdict_messages(issue, issue_index, evidence)
        calls = 0
        tokens = 0
        try:
            chat_res = await self.ollama_client.chat(
                model=self.verdict_model.name,
                messages=messages,
                response_model=EvidenceRebuttal,
                model_ctx_limit=self.verdict_model.context_length,
                temperature=0.1,
            )
            calls += 1
            tokens += chat_res.prompt_eval_count + chat_res.eval_count
            if self.telemetry_db is not None:
                await self.telemetry_db.record_local_call(
                    run_id=run_id,
                    subtask_id=f"review-r{round_num}",
                    model_name=self.verdict_model.name,
                    prompt_tokens=chat_res.prompt_eval_count,
                    completion_tokens=chat_res.eval_count,
                    latency_sec=chat_res.latency_sec,
                )
        except OllamaParseError as exc:
            calls += 1
            tokens += exc.prompt_eval_count + exc.eval_count
            if self.telemetry_db is not None:
                await self.telemetry_db.record_local_call(
                    run_id=run_id,
                    subtask_id=f"review-r{round_num}",
                    model_name=self.verdict_model.name,
                    prompt_tokens=exc.prompt_eval_count,
                    completion_tokens=exc.eval_count,
                    latency_sec=exc.latency_sec,
                )
            resp = IssueResponse(
                round=round_num,
                issue_index=issue_index,
                issue=issue,
                verdict="confirmed",
                rejection_reason=f"Local verdict parse error: {exc.validation_error}",
            )
            await self._record_event(run_id, resp)
            return resp, calls, tokens

        rebuttal = chat_res.parsed
        if rebuttal is None:
            resp = IssueResponse(
                round=round_num,
                issue_index=issue_index,
                issue=issue,
                verdict="confirmed",
                rejection_reason="Local model returned empty EvidenceRebuttal",
            )
            await self._record_event(run_id, resp)
            return resp, calls, tokens

        if rebuttal.accepted:
            resp = IssueResponse(
                round=round_num,
                issue_index=issue_index,
                issue=issue,
                verdict="confirmed",
                rebuttal=rebuttal,
            )
            await self._record_event(run_id, resp)
            return resp, calls, tokens

        rejection = validate_rebuttal(
            rebuttal,
            issue,
            self.repo_root,
            verification,
            expected_index=issue_index,
            context_lines=self.config.review.evidence_context_lines,
        )
        if rejection is not None:
            resp = IssueResponse(
                round=round_num,
                issue_index=issue_index,
                issue=issue,
                verdict="rebuttal_rejected",
                rebuttal=rebuttal,
                rejection_reason=rejection,
            )
            await self._record_event(run_id, resp)
            return resp, calls, tokens

        resp = IssueResponse(
            round=round_num,
            issue_index=issue_index,
            issue=issue,
            verdict="refuted",
            rebuttal=rebuttal,
        )
        await self._record_event(run_id, resp)
        return resp, calls, tokens

    async def _record_event(self, run_id: str, resp: IssueResponse) -> None:
        if self.telemetry_db is None:
            return
        await self.telemetry_db.record_review_event(
            run_id=run_id,
            round_num=resp.round,
            issue_index=resp.issue_index,
            severity=resp.issue.severity,
            file_path=resp.issue.file_path,
            line_hint=resp.issue.line_hint,
            verdict=resp.verdict,
        )

    async def run(
        self,
        *,
        task: str,
        plan: ExecutionPlan,
        committed_txs: list[PatchTransaction],
        verification: VerificationResult,
        baseline: VerificationBaseline,
        run_id: str,
    ) -> ReviewOutcome:
        """Run bounded Evidence-Based Review up to `min(max_review_rounds, 2)` rounds."""
        max_rounds = min(self.config.limits.max_review_rounds, 2)
        if max_rounds <= 0:
            return ReviewOutcome(status="skipped", skip_reason="max_review_rounds=0")

        if not self.adapters:
            return ReviewOutcome(
                status="error",
                warnings=["Evidence review skipped: no Supervisor CLI adapter available."],
            )

        initial_diff = compact_diff_for_transactions(
            self.repo_root,
            committed_txs,
            max_lines=self.config.review.max_diff_lines,
        )
        if not initial_diff.strip():
            return ReviewOutcome(status="skipped", skip_reason="no changes to review")

        rounds: list[ReviewRound] = []
        fix_results: list[SubTaskExecutionResult] = []
        cli_metrics: list[CLICallMetrics] = []
        warnings: list[str] = []
        local_calls = 0
        local_tokens = 0
        had_fixes = False
        reviewer_cli: str | None = None
        current_verification = verification
        prefer_index = 1 if len(self.adapters) >= 2 else 0

        for round_num in range(1, max_rounds + 1):
            compact_diff = compact_diff_for_transactions(
                self.repo_root,
                committed_txs,
                max_lines=self.config.review.max_diff_lines,
            )
            outbound_diff = (
                redact_secrets(compact_diff)
                if self.config.telemetry.redact_outbound_payloads
                else compact_diff
            )
            outbound_verif = (
                _redact_verification(current_verification)
                if self.config.telemetry.redact_outbound_payloads
                else current_verification
            )
            sys_p, usr_p = build_review_prompts(
                task=task,
                compact_diff=outbound_diff,
                verification=outbound_verif,
                prior_rounds=rounds,
            )
            try:
                diff_review, used_cli = await invoke_with_failover(
                    self.adapters,
                    config=self.config,
                    prefer_index=prefer_index,
                    role=f"review_r{round_num}",
                    system_prompt=sys_p,
                    user_prompt=usr_p,
                    response_model=DiffReview,
                    telemetry_db=self.telemetry_db,
                    run_id=run_id,
                    cli_metrics=cli_metrics,
                    warnings=warnings,
                )
                reviewer_cli = used_cli
            except CLIAdapterError as exc:
                warnings.append(
                    f"Evidence review round {round_num} failed ({exc}); "
                    "preserving gate-verified changes."
                )
                return ReviewOutcome(
                    status="error",
                    reviewer_cli=reviewer_cli,
                    rounds=rounds,
                    fix_results=fix_results,
                    cli_metrics=cli_metrics,
                    local_calls=local_calls,
                    local_tokens=local_tokens,
                    warnings=warnings,
                )

            blocking = [
                (idx, issue)
                for idx, issue in enumerate(diff_review.issues)
                if issue.severity == "blocking"
            ]
            if diff_review.approved or not blocking:
                rounds.append(ReviewRound(round=round_num, review=diff_review, responses=[]))
                return ReviewOutcome(
                    status="approved_after_fixes" if had_fixes else "approved",
                    reviewer_cli=reviewer_cli,
                    rounds=rounds,
                    fix_results=fix_results,
                    cli_metrics=cli_metrics,
                    local_calls=local_calls,
                    local_tokens=local_tokens,
                    warnings=warnings,
                )

            cap = self.config.review.max_blocking_issues
            responses: list[IssueResponse] = []
            for idx, issue in blocking[:cap]:
                resp, calls_used, toks_used = await self._adjudicate_issue(
                    round_num=round_num,
                    issue_index=idx,
                    issue=issue,
                    verification=current_verification,
                    run_id=run_id,
                )
                local_calls += calls_used
                local_tokens += toks_used
                responses.append(resp)

            for idx, issue in blocking[cap:]:
                deferred = IssueResponse(
                    round=round_num,
                    issue_index=idx,
                    issue=issue,
                    verdict="deferred",
                    rejection_reason=f"Exceeded max_blocking_issues cap ({cap})",
                )
                await self._record_event(run_id, deferred)
                responses.append(deferred)

            confirmed = [
                r for r in responses if r.verdict in ("confirmed", "rebuttal_rejected")
            ]
            if confirmed:
                run_changed = changed_files_for_transactions(self.repo_root, committed_txs)
                fix_subtask = _review_fix_subtask(
                    round_num, confirmed, run_changed, self.repo_root, plan
                )
                if fix_subtask is None:
                    for item in confirmed:
                        item.fix_passed = False
                    warnings.append(
                        f"Review round {round_num} confirmed issues targeted files outside "
                        "run-changed scope; escalating to human conflict handoff."
                    )
                    rounds.append(
                        ReviewRound(round=round_num, review=diff_review, responses=responses)
                    )
                    return ReviewOutcome(
                        status="conflict",
                        reviewer_cli=reviewer_cli,
                        rounds=rounds,
                        conflicts=confirmed,
                        fix_results=fix_results,
                        cli_metrics=cli_metrics,
                        local_calls=local_calls,
                        local_tokens=local_tokens,
                        warnings=warnings,
                    )

                fix_res = await self.worker.execute_subtask(
                    fix_subtask,
                    self.fix_model.name,
                    model_ctx_limit=self.fix_model.context_length,
                    run_id=run_id,
                    baseline=baseline,
                    committed_transactions=committed_txs,
                    extra_guidance=build_review_fix_guidance(confirmed),
                    record_subtask_telemetry=False,
                )
                fix_results.append(fix_res)
                local_calls += fix_res.local_calls
                local_tokens += fix_res.prompt_tokens + fix_res.completion_tokens
                for item in confirmed:
                    item.fix_passed = fix_res.passed
                if fix_res.last_verification is not None:
                    current_verification = fix_res.last_verification
                if fix_res.passed:
                    had_fixes = True
                else:
                    rounds.append(
                        ReviewRound(round=round_num, review=diff_review, responses=responses)
                    )
                    return ReviewOutcome(
                        status="conflict",
                        reviewer_cli=reviewer_cli,
                        rounds=rounds,
                        conflicts=confirmed,
                        fix_results=fix_results,
                        cli_metrics=cli_metrics,
                        local_calls=local_calls,
                        local_tokens=local_tokens,
                        warnings=warnings,
                    )

            rounds.append(ReviewRound(round=round_num, review=diff_review, responses=responses))

            if round_num == max_rounds:
                unresolved = [r for r in responses if r.verdict in ("refuted", "deferred")]
                if unresolved:
                    return ReviewOutcome(
                        status="conflict",
                        reviewer_cli=reviewer_cli,
                        rounds=rounds,
                        conflicts=unresolved,
                        fix_results=fix_results,
                        cli_metrics=cli_metrics,
                        local_calls=local_calls,
                        local_tokens=local_tokens,
                        warnings=warnings,
                    )
                return ReviewOutcome(
                    status="approved_after_fixes" if had_fixes else "approved",
                    reviewer_cli=reviewer_cli,
                    rounds=rounds,
                    fix_results=fix_results,
                    cli_metrics=cli_metrics,
                    local_calls=local_calls,
                    local_tokens=local_tokens,
                    warnings=warnings,
                )

        return ReviewOutcome(
            status="approved_after_fixes" if had_fixes else "approved",
            reviewer_cli=reviewer_cli,
            rounds=rounds,
            fix_results=fix_results,
            cli_metrics=cli_metrics,
            local_calls=local_calls,
            local_tokens=local_tokens,
            warnings=warnings,
        )
