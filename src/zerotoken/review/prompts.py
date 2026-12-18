"""Prompt templates for Evidence-Based Diff Review, Local Rebuttal, and Cloud Escalation."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from zerotoken.schemas import EscalationBundle, ReviewIssue, VerificationResult

if TYPE_CHECKING:
    from zerotoken.review.evidence_review import IssueResponse, ReviewRound


def build_escalation_prompts(bundle: EscalationBundle) -> tuple[str, str]:
    """Build `(system_prompt, user_prompt)` for compact cloud escalation diagnosis."""
    system_prompt = (
        "You are a senior debugging advisor helping a local 7B coding model fix a failing "
        "subtask after local self-repair attempts exhausted.\n"
        "You receive ONLY the subtask specification, compact diff, error trace, and attempt "
        "summary.\n"
        "Rules:\n"
        "1. Diagnose the root cause from the error trace and diff.\n"
        "2. Provide concise, actionable `fix_instructions` targeting only the failing code.\n"
        "3. Optionally include `suggested_edits` (`SearchReplaceBlock`) if exact lines are clear. "
        "Note: the failed local attempt has been rolled back to the clean pre-subtask state, so "
        "`search` must match the original pre-attempt lines (`-` / context lines in the diff), "
        "target only `subtask.target_files` (and any listed upstream `ancestor_target_files`), "
        "and NEVER include `[REDACTED:...]` placeholders.\n"
        "4. Return ONLY valid JSON matching the EscalationFixHint schema."
    )
    attempts_text = (
        "\n".join(f"- {line}" for line in bundle.local_attempts_summary) or "(none recorded)"
    )
    criteria_text = (
        "\n".join(f"- {c}" for c in bundle.subtask.acceptance_criteria) or "(none)"
    )
    ancestor_line = (
        f"Upstream ancestor files (also editable): {', '.join(bundle.ancestor_target_files)}\n"
        if bundle.ancestor_target_files
        else ""
    )
    ancestor_section = (
        f"## Upstream Ancestor Context\n{bundle.ancestor_context}\n\n"
        if bundle.ancestor_context
        else ""
    )
    user_prompt = (
        f"## SubTask ({bundle.subtask.id}: {bundle.subtask.title})\n"
        f"Target files: {', '.join(bundle.subtask.target_files) or '(none)'}\n"
        f"{ancestor_line}"
        f"Verification cmd: {bundle.subtask.verification_cmd or '(auto-detect)'}\n"
        f"Instructions:\n{bundle.subtask.instructions}\n\n"
        f"Acceptance criteria:\n{criteria_text}\n\n"
        f"{ancestor_section}"
        f"## Local Attempts Summary\n{attempts_text}\n\n"
        f"## Last Attempt Compact Diff\n```diff\n{bundle.compact_diff or '(empty)'}\n```\n\n"
        f"## Last Error Trace\n```\n{bundle.last_error_trace or '(empty)'}\n```\n"
    )
    return system_prompt, user_prompt


def build_review_prompts(
    task: str,
    compact_diff: str,
    verification: VerificationResult,
    prior_rounds: Sequence[ReviewRound] = (),
) -> tuple[str, str]:
    """Build `(system_prompt, user_prompt)` for Supervisor DiffReview."""
    system_prompt = (
        "You are an independent, evidence-driven Code Reviewer inspecting ONLY the compact "
        "unified diff and deterministic verification results for a completed task.\n"
        "Rules:\n"
        "1. Flag ONLY concrete defects visible in the diff (bugs, missing edge cases, "
        "broken logic, security flaws) as severity='blocking' with accurate file_path and "
        "line_hint.\n"
        "2. Flag minor style or optional improvements as severity='nit'.\n"
        "3. If a previous round includes a verified EvidenceRebuttal quoting real file lines "
        "or command output that refutes an issue, withdraw that issue; only re-raise it if "
        "you cite contradicting evidence in the diff or test output.\n"
        "4. If zero blocking defects remain, set approved=true.\n"
        "5. Return ONLY valid JSON matching the DiffReview schema."
    )
    verif_block = (
        f"passed={verification.passed}, syntax_ok={verification.syntax_ok}, "
        f"lint_ok={verification.lint_ok}, tests_ok={verification.tests_ok}\n"
        f"error_summary={verification.error_summary or '(none)'}\n"
        f"output_tail:\n{verification.raw_output_tail or '(empty)'}"
    )

    prior_section = ""
    if prior_rounds:
        lines: list[str] = ["## Prior Review Rounds & Local Evidence Responses"]
        for rnd in prior_rounds:
            lines.append(f"### Round {rnd.round}")
            for resp in rnd.responses:
                line_info = f":{resp.issue.line_hint}" if resp.issue.line_hint else ""
                lines.append(
                    f"- Issue #{resp.issue_index} ({resp.issue.file_path}{line_info}) "
                    f"[{resp.verdict}]: {resp.issue.problem}"
                )
                if resp.rebuttal is not None:
                    lines.append(
                        f"  Local quote: {resp.rebuttal.evidence_quote!r} | "
                        f"Explanation: {resp.rebuttal.explanation}"
                    )
                if resp.fix_passed is not None:
                    lines.append(f"  Fix applied & verified: {resp.fix_passed}")
                if resp.rejection_reason:
                    lines.append(f"  Rebuttal rejected: {resp.rejection_reason}")
        prior_section = "\n".join(lines) + "\n\n"

    user_prompt = (
        f"## User Task\n{task.strip()}\n\n"
        f"## Deterministic Verification Gate Result\n{verif_block}\n\n"
        f"{prior_section}"
        f"## Compact Diff\n```diff\n{compact_diff or '(empty)'}\n```\n"
    )
    return system_prompt, user_prompt


def build_local_verdict_messages(
    issue: ReviewIssue,
    issue_index: int,
    evidence: str,
) -> list[dict[str, str]]:
    """Build chat messages for the Local Worker's evidence-backed review verdict."""
    system_prompt = (
        "You are verifying a Supervisor reviewer's blocking ReviewIssue against real "
        "workspace file lines and deterministic verification output.\n"
        "Anti-Sycophancy Rules:\n"
        "1. Do NOT blindly agree or disagree. Check the actual file lines and test output.\n"
        "2. Case A (Confirmed): If the issue is real, set accepted=true and quote the "
        "relevant line(s) in evidence_quote.\n"
        "3. Case B (Refuted): Set accepted=false ONLY if the real file lines or test output "
        "directly disprove the claim. Copy the exact refuting lines VERBATIM into "
        "evidence_quote. Fabricated or paraphrased quotes are automatically rejected.\n"
        f"4. Return ONLY valid JSON matching EvidenceRebuttal with issue_index={issue_index}."
    )
    line_label = f" (line {issue.line_hint})" if issue.line_hint else ""
    user_prompt = (
        f"## Blocking ReviewIssue #{issue_index}\n"
        f"File: {issue.file_path}{line_label}\n"
        f"Problem: {issue.problem}\n"
        f"Suggested fix: {issue.suggested_fix}\n\n"
        f"## Workspace Evidence\n{evidence}\n"
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def build_review_fix_guidance(confirmed: Sequence[IssueResponse]) -> str:
    """Format confirmed/rejected blocking review issues into LocalWorker repair guidance."""
    lines: list[str] = [
        "Address EVERY confirmed blocking issue from the Supervisor diff review below:"
    ]
    for resp in confirmed:
        loc = f"{resp.issue.file_path}"
        if resp.issue.line_hint:
            loc += f":{resp.issue.line_hint}"
        lines.append(
            f"- [{loc}] Problem: {resp.issue.problem} | Suggested fix: {resp.issue.suggested_fix}"
        )
        if resp.rejection_reason:
            lines.append(f"  (Prior rebuttal rejected: {resp.rejection_reason})")
    return "\n".join(lines)
