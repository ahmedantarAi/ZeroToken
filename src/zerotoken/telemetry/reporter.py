"""Rich terminal dashboard and Markdown summary renderer for `zt run` and `zt stats`."""

from __future__ import annotations

from typing import TYPE_CHECKING

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from zerotoken.schemas import CLICallMetrics, RunSummary

if TYPE_CHECKING:
    from zerotoken.orchestrator import OrchestratorResult
    from zerotoken.review.evidence_review import ReviewOutcome


def _token_source_label(metrics: list[CLICallMetrics]) -> str:
    if any(m.token_source == "cli_reported" for m in metrics):
        return "cli-reported"
    return "input-only estimate"


def _all_cloud_metrics(result: OrchestratorResult) -> list[CLICallMetrics]:
    if result.cloud_metrics:
        return list(result.cloud_metrics)
    metrics: list[CLICallMetrics] = []
    if result.council is not None:
        metrics.extend(result.council.cli_metrics)
    if result.review is not None:
        metrics.extend(result.review.cli_metrics)
    return metrics


def render_review_conflict(
    console: Console,
    outcome: ReviewOutcome,
    *,
    run_id: str | None = None,
) -> None:
    """Render side-by-side Supervisor vs Local Worker conflict handoff panel."""
    table = Table(title="Unresolved Review Conflict", show_lines=True)
    table.add_column("Issue", style="cyan", no_wrap=True)
    table.add_column("Supervisor (ReviewIssue)")
    table.add_column("Local Worker (EvidenceRebuttal)")

    for item in outcome.conflicts:
        loc = item.issue.file_path
        if item.issue.line_hint:
            loc += f":{item.issue.line_hint}"
        sup_text = (
            f"[bold]{escape(loc)}[/bold] ({escape(item.issue.severity)})\n"
            f"Problem: {escape(item.issue.problem)}\n"
            f"Suggested fix: {escape(item.issue.suggested_fix)}"
        )
        if item.rebuttal is not None:
            loc_text = (
                f"Verdict: [bold]{escape(item.verdict)}[/bold]\n"
                f"Evidence quote: {escape(item.rebuttal.evidence_quote)}\n"
                f"Explanation: {escape(item.rebuttal.explanation)}"
            )
            if item.rejection_reason:
                loc_text += f"\nNote: {escape(item.rejection_reason)}"
        else:
            loc_text = (
                f"Verdict: [bold]{escape(item.verdict)}[/bold]\n"
                f"Detail: {escape(item.rejection_reason or 'Fix verification failed')}"
            )
        table.add_row(f"R{item.round} #{item.issue_index}", sup_text, loc_text)

    rollback_cmd = f"zt rollback {run_id}" if run_id else "zt rollback <run_id>"
    console.print(table)
    console.print(
        Panel(
            "Evidence-Based Review hit the round cap with unresolved conflict(s).\n"
            "Gate-verified edits and pre-run snapshots were preserved on disk.\n"
            "Next steps:\n"
            "  1. Inspect changes via `git diff` (or your editor diff view).\n"
            f"  2. Keep the edits if the Local Worker's evidence holds, or revert cleanly via "
            f"`{rollback_cmd}` (or `git checkout -- <file>`).",
            title="Human Review Required",
            border_style="yellow",
        )
    )


def render_run_report(console: Console, result: OrchestratorResult) -> None:
    """Render the complete Rich dashboard for a `zt run` invocation."""
    console.print(
        Panel(
            f"Tier {int(result.decision.tier)} ({result.decision.tier.name}) | "
            f"Confidence: {result.decision.confidence:.2f}\n"
            f"Rationale: {escape(result.decision.rationale)}\n"
            f"Candidate files: {', '.join(result.decision.candidate_files) or 'none'}",
            title="Complexity Gate",
            border_style="cyan",
        )
    )

    if result.warnings:
        console.print(
            Panel(
                "\n".join(f"- {escape(w)}" for w in result.warnings),
                title="Warnings",
                border_style="yellow",
            )
        )

    if result.council is not None or result.reused_cached_plan:
        if result.reused_cached_plan:
            council_text = (
                f"Mode: cached_plan (0 cloud calls)\n"
                f"Plan cache: {result.plan_cache_path}"
            )
        else:
            assert result.council is not None
            metrics = result.council.cli_metrics
            tok_total = sum(m.est_input_tokens + m.est_output_tokens for m in metrics)
            tok_label = _token_source_label(metrics)
            council_text = (
                f"Mode: {result.council.mode} | Architect: {result.council.architect_cli} | "
                f"Critic: {result.council.critic_cli or '-'}\n"
                f"Debate Rounds: {result.council.rounds_completed} | "
                f"Converged: {result.council.converged} | "
                f"CLI Calls: {len(metrics)} | Tokens: {tok_total} ({tok_label})"
            )
            for ev in result.council.failovers:
                council_text += (
                    f"\n[yellow]Failover ({ev.role}):[/yellow] "
                    f"{ev.from_cli} -> {ev.to_cli} \\[{ev.error_category}] {escape(ev.reason)}"
                )
            if result.plan_cache_path:
                council_text += f"\nCached Plan: {result.plan_cache_path}"
        console.print(Panel(council_text, title="Supervisor Council", border_style="magenta"))

    if result.dry_run and result.plan is not None and result.schedule is not None:
        table = Table(title=f"Dry-Run ExecutionPlan ({len(result.schedule.ordered)} subtask(s))")
        table.add_column("ID", style="cyan", no_wrap=True)
        table.add_column("Model", style="bold")
        table.add_column("Capability", no_wrap=True)
        table.add_column("Target Files")
        table.add_column("Depends On")
        for item in result.schedule.ordered:
            table.add_row(
                item.subtask.id,
                item.assigned_model,
                str(item.subtask.capability),
                ", ".join(item.subtask.target_files) or "(planned)",
                ", ".join(item.subtask.depends_on) or "-",
            )
        console.print(table)
        return

    if result.subtask_results:
        sub_table = Table(title=f"SubTask Execution ({result.run_id})")
        sub_table.add_column("ID", style="cyan", no_wrap=True)
        sub_table.add_column("Model")
        sub_table.add_column("Result", no_wrap=True)
        sub_table.add_column("Attempts", justify="right")
        sub_table.add_column("Escalated", justify="center", no_wrap=True)
        sub_table.add_column("Tokens", justify="right")
        sub_table.add_column("Details")
        for sub in result.subtask_results:
            sub_table.add_row(
                sub.subtask_id,
                sub.assigned_model,
                "[green]PASS[/green]" if sub.passed else "[red]FAIL[/red]",
                str(sub.attempts),
                "yes" if sub.escalated else "no",
                str(sub.prompt_tokens + sub.completion_tokens),
                escape(
                    sub.last_error or ", ".join(sub.modified_files + sub.created_files) or "ok"
                ),
            )
        console.print(sub_table)

    if result.escalations:
        esc_lines: list[str] = []
        for esc in result.escalations:
            status_tag = "[green]RESOLVED[/green]" if esc.passed else "[red]FAILED[/red]"
            detail = (
                esc.hint.diagnosis
                if esc.hint is not None
                else (esc.error or "No fix hint returned")
            )
            esc_lines.append(
                f"- {esc.subtask_id} via {esc.cli_name} -> {status_tag}: {escape(detail)}"
            )
        console.print(
            Panel("\n".join(esc_lines), title="Cloud Escalations", border_style="blue")
        )

    if result.review is not None and (
        result.review.status != "skipped" or int(result.decision.tier) >= 2
    ):
        rev = result.review
        rev_lines = [
            f"Status: {rev.status} | Reviewer: {rev.reviewer_cli or '-'} | "
            f"Rounds: {len(rev.rounds)}"
        ]
        if rev.skip_reason:
            rev_lines.append(f"Reason: {escape(rev.skip_reason)}")
        if rev.rounds:
            for rnd in rev.rounds:
                blocking_n = sum(1 for i in rnd.review.issues if i.severity == "blocking")
                nits_n = sum(1 for i in rnd.review.issues if i.severity == "nit")
                rev_lines.append(
                    f"Round {rnd.round}: approved={rnd.review.approved}, "
                    f"blocking={blocking_n}, nits={nits_n}"
                )
        border = (
            "green"
            if rev.status in ("approved", "approved_after_fixes")
            else ("yellow" if rev.status in ("conflict", "error") else "blue")
        )
        console.print(Panel("\n".join(rev_lines), title="Evidence Review", border_style=border))
        if rev.status == "conflict" and rev.conflicts:
            render_review_conflict(console, rev, run_id=result.run_id)

    summary = result.summary
    if summary is not None:
        if summary.cloud_calls == 0:
            savings_display = "no cloud used"
            tok_note = ""
        else:
            savings_display = "run 'zt bench' for cloud baseline"
            all_metrics = _all_cloud_metrics(result)
            tok_label = _token_source_label(all_metrics)
            tok_note = f" ({summary.est_cloud_tokens} tok, {tok_label})"
        if result.review is not None and result.review.status == "conflict":
            status_label = "[yellow]CONFLICT (NEEDS HUMAN)[/yellow]"
            border_color = "yellow"
        elif summary.passed:
            status_label = "[green]PASSED[/green]"
            border_color = "green"
        else:
            status_label = "[red]FAILED[/red]"
            border_color = "red"
        lines = [
            f"Run ID: {summary.run_id} | Status: {status_label} | Tier: T{int(summary.tier)}",
            f"Cloud Calls: {summary.cloud_calls}{tok_note} | Cloud Savings: {savings_display}",
            f"Local Calls: {summary.local_calls} | Local Tokens: {summary.local_tokens} | "
            f"VRAM Swaps: {summary.vram_swaps} | Duration: {summary.duration_sec:.2f}s",
            f"Escalations: {summary.escalations} | Review: {summary.review_outcome} | "
            f"Trajectories Exported: {summary.trajectories_exported}",
        ]
        if result.trajectories_path:
            lines.append(f"Trajectories File: {result.trajectories_path}")
        if result.rolled_back_on_failure:
            lines.append("Rollback: Earlier committed subtask edits were rolled back cleanly.")
        if result.error_message:
            lines.append(f"Error: {escape(result.error_message)}")
        console.print(Panel("\n".join(lines), title="Run Summary", border_style=border_color))


def render_stats_report(
    console: Console,
    agg: dict[str, int | float],
    recent_runs: list[RunSummary],
) -> None:
    """Render cumulative telemetry and recent run table for `zt stats`."""
    summary_text = (
        f"Total Runs: {agg['total_runs']} | Passed: {agg['passed_runs']} | "
        f"Avg Cloud Savings: {float(agg['avg_cloud_savings_pct']):.1f}% | "
        f"Cloud Calls: {agg['total_cloud_calls']} | Local Calls: {agg['total_local_calls']} | "
        f"VRAM Swaps: {agg['total_vram_swaps']}\n"
        f"Escalations: {agg.get('total_escalations', 0)} | "
        f"Review Conflicts: {agg.get('review_conflicts', 0)} | "
        f"Trajectories Exported: {agg.get('total_trajectories', 0)}"
    )
    console.print(Panel(summary_text, title="Cumulative Telemetry", border_style="green"))

    table = Table(title=f"Recent Runs (Last {len(recent_runs)})")
    table.add_column("Run ID", style="cyan")
    table.add_column("Tier", justify="center")
    table.add_column("Result")
    table.add_column("Review")
    table.add_column("Cloud Calls", justify="right")
    table.add_column("Local Calls", justify="right")
    table.add_column("Savings %", justify="right")
    table.add_column("VRAM Swaps", justify="right")
    table.add_column("Duration (s)", justify="right")

    for run_item in recent_runs:
        table.add_row(
            run_item.run_id,
            f"T{int(run_item.tier)}",
            "[green]PASS[/green]" if run_item.passed else "[red]FAIL[/red]",
            run_item.review_outcome,
            str(run_item.cloud_calls),
            str(run_item.local_calls),
            f"{run_item.est_cloud_savings_pct:.1f}%",
            str(run_item.vram_swaps),
            f"{run_item.duration_sec:.2f}",
        )
    console.print(table)


def build_run_markdown(result: OrchestratorResult) -> str:
    """Render a clean Markdown report for a `zt run` execution."""
    lines: list[str] = [
        f"# ZeroToken Run Report (`{result.run_id}`)",
        "",
        f"- **Tier:** T{int(result.decision.tier)} (`{result.decision.tier.name}`)",
        f"- **Confidence:** {result.decision.confidence:.2f}",
        f"- **Rationale:** {result.decision.rationale}",
        f"- **Dry Run:** {result.dry_run}",
    ]
    if result.summary is not None:
        s = result.summary
        lines.extend(
            [
                f"- **Passed:** {s.passed}",
                f"- **Cloud Calls:** {s.cloud_calls} ({s.est_cloud_tokens} est. tokens)",
                f"- **Local Calls:** {s.local_calls} ({s.local_tokens} tokens)",
                f"- **Escalations:** {s.escalations}",
                f"- **Review Outcome:** {s.review_outcome}",
                f"- **Trajectories Exported:** {s.trajectories_exported}",
                f"- **Duration:** {s.duration_sec:.2f}s",
            ]
        )

    if result.subtask_results:
        lines.extend(
            [
                "",
                "## SubTasks",
                "",
                "| ID | Model | Passed | Attempts | Escalated | Tokens |",
                "| --- | --- | --- | ---: | :---: | ---: |",
            ]
        )
        for sub in result.subtask_results:
            toks = sub.prompt_tokens + sub.completion_tokens
            lines.append(
                f"| `{sub.subtask_id}` | `{sub.assigned_model}` | {sub.passed} | "
                f"{sub.attempts} | {sub.escalated} | {toks} |"
            )

    if result.escalations:
        lines.extend(["", "## Cloud Escalations", ""])
        for esc in result.escalations:
            diag = esc.hint.diagnosis if esc.hint is not None else (esc.error or "-")
            lines.append(f"- `{esc.subtask_id}` via `{esc.cli_name}` (passed={esc.passed}): {diag}")

    if result.review is not None:
        lines.extend(
            [
                "",
                "## Evidence Review",
                "",
                f"- **Status:** `{result.review.status}`",
                f"- **Reviewer CLI:** `{result.review.reviewer_cli or '-'}`",
                f"- **Rounds:** {len(result.review.rounds)}",
            ]
        )
        if result.review.conflicts:
            lines.extend(
                [
                    "",
                    "### Unresolved Conflicts",
                    "",
                    f"- **Rollback Snapshot:** `zt rollback {result.run_id}`",
                    "",
                    "| Round | Issue | Verdict | Supervisor Problem | Local Evidence |",
                    "| ---: | --- | --- | --- | --- |",
                ]
            )
            for item in result.review.conflicts:
                quote = item.rebuttal.evidence_quote if item.rebuttal else "-"
                lines.append(
                    f"| {item.round} | #{item.issue_index} `{item.issue.file_path}` | "
                    f"`{item.verdict}` | {item.issue.problem} | `{quote}` |"
                )

    return "\n".join(lines) + "\n"


def build_stats_markdown(
    agg: dict[str, int | float],
    recent_runs: list[RunSummary],
) -> str:
    """Render a Markdown telemetry summary for `zt stats`."""
    lines: list[str] = [
        "# ZeroToken Telemetry Stats",
        "",
        f"- **Total Runs:** {agg['total_runs']}",
        f"- **Passed Runs:** {agg['passed_runs']}",
        f"- **Avg Cloud Savings:** {float(agg['avg_cloud_savings_pct']):.1f}%",
        f"- **Cloud Calls:** {agg['total_cloud_calls']}",
        f"- **Local Calls:** {agg['total_local_calls']}",
        f"- **VRAM Swaps:** {agg['total_vram_swaps']}",
        f"- **Escalations:** {agg.get('total_escalations', 0)}",
        f"- **Review Conflicts:** {agg.get('review_conflicts', 0)}",
        f"- **Trajectories Exported:** {agg.get('total_trajectories', 0)}",
        "",
        "## Recent Runs",
        "",
        "| Run ID | Tier | Passed | Review | Cloud Calls | Local Calls "
        "| Savings % | Duration (s) |",
        "| --- | :---: | :---: | --- | ---: | ---: | ---: | ---: |",
    ]
    for r in recent_runs:
        lines.append(
            f"| `{r.run_id}` | T{int(r.tier)} | {r.passed} | `{r.review_outcome}` | "
            f"{r.cloud_calls} | {r.local_calls} | {r.est_cloud_savings_pct:.1f}% | "
            f"{r.duration_sec:.2f} |"
        )
    return "\n".join(lines) + "\n"
