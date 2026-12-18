"""Reproducible benchmark harness entrypoint (`benchmarks/runner.py` & `zt bench`)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.panel import Panel

from zerotoken.benchmark import (
    BenchmarkMode,
    BenchmarkReport,
    BenchmarkRunner,
    BenchmarkSuite,
    BenchmarkTask,
    CloudCallEstimate,
    ModeSummary,
    TaskModeResult,
    TierModeSummary,
    TokenSourceSummary,
    append_benchmark_csv_row,
    compute_summaries,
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
    summarize_token_source,
    write_benchmark_csv,
)
from zerotoken.config import load_config

__all__ = [
    "BenchmarkMode",
    "BenchmarkReport",
    "BenchmarkRunner",
    "BenchmarkSuite",
    "BenchmarkTask",
    "CloudCallEstimate",
    "ModeSummary",
    "TaskModeResult",
    "TierModeSummary",
    "TokenSourceSummary",
    "append_benchmark_csv_row",
    "compute_summaries",
    "estimate_benchmark_cloud_calls",
    "extract_error_preview",
    "load_benchmark_csv",
    "load_benchmark_suite",
    "main",
    "materialize_task_repo",
    "parse_modes",
    "render_benchmark_markdown",
    "render_benchmark_rich",
    "rmtree_readonly_safe",
    "run_cloud_baseline",
    "run_ground_truth_verification",
    "select_tasks",
    "summarize_token_source",
    "write_benchmark_csv",
]

cli = typer.Typer(
    name="zerotoken-bench",
    help="Standalone runner for the ZeroToken reproducible coding benchmark.",
)


@cli.command()
def run_cli(
    suite: Annotated[
        Path,
        typer.Option("--suite", help="Path to benchmark tasks YAML."),
    ] = Path("benchmarks/tasks.yaml"),
    modes: Annotated[
        str,
        typer.Option("--modes", help="Comma-separated modes: local,hybrid,cloud."),
    ] = "local,hybrid,cloud",
    tasks: Annotated[
        str | None,
        typer.Option("--tasks", help="Optional comma-separated task IDs to run."),
    ] = None,
    limit: Annotated[
        int | None,
        typer.Option("--limit", min=1, help="Optional maximum number of tasks to run."),
    ] = None,
    output: Annotated[
        Path,
        typer.Option("--output", help="Directory for Markdown and CSV benchmark reports."),
    ] = Path(".zerotoken/benchmarks"),
    resume: Annotated[
        Path | None,
        typer.Option(
            "--resume",
            help="Existing benchmark CSV path to resume from (skips completed task/mode pairs).",
        ),
    ] = None,
    keep_workdirs: Annotated[
        bool,
        typer.Option(
            "--keep-workdirs",
            help="Preserve temporary benchmark working directories for post-mortem inspection.",
        ),
    ] = False,
    repeats: Annotated[
        int,
        typer.Option("--repeats", min=1, help="Number of times to repeat each (task, mode) pair."),
    ] = 1,
    yes: Annotated[
        bool,
        typer.Option(
            "--yes",
            "-y",
            help="Skip interactive confirmation prompt before hybrid/cloud benchmark runs.",
        ),
    ] = False,
    max_minutes: Annotated[
        float | None,
        typer.Option(
            "--max-minutes",
            help="Optional wall-clock budget in minutes; stops cleanly and writes partial report.",
        ),
    ] = None,
    repo: Annotated[
        Path,
        typer.Option("--repo", help="Repository directory for zerotoken.yaml lookup."),
    ] = Path("."),
    config_file: Annotated[
        Path | None,
        typer.Option("--config", help="Explicit path to zerotoken.yaml."),
    ] = None,
) -> None:
    """Execute the ZeroToken benchmark harness and write Markdown + CSV reports."""
    console = Console()
    repo_path = repo.resolve()
    if max_minutes is not None and max_minutes <= 0:
        console.print(
            Panel(
                "--max-minutes must be greater than 0.",
                title="Benchmark Configuration Error",
                border_style="red",
            )
        )
        raise typer.Exit(code=1)

    try:
        config = load_config(config_path=config_file, repo_root=repo_path)
        loaded_suite = load_benchmark_suite(suite)
        parsed_modes = parse_modes(modes)
        selected = select_tasks(loaded_suite, task_ids_raw=tasks, limit=limit)
    except (FileNotFoundError, ValueError) as exc:
        console.print(Panel(str(exc), title="Benchmark Configuration Error", border_style="red"))
        raise typer.Exit(code=1) from exc

    completed_keys: set[tuple[str, BenchmarkMode, int]] = set()
    if resume is not None and resume.is_file():
        try:
            _, prior = load_benchmark_csv(resume)
            completed_keys = {(r.task_id, r.mode, r.repeat) for r in prior}
        except (OSError, ValueError):
            completed_keys = set()

    est = estimate_benchmark_cloud_calls(
        selected,
        parsed_modes,
        repeats=repeats,
        config=config,
        completed_keys=completed_keys,
    )
    breakdown_str = ", ".join(f"{m}: {lo}-{hi}" for m, (lo, hi) in est.breakdown.items())
    est_lines = [
        f"Tasks: {len(selected)} | Modes: {', '.join(parsed_modes)} | Repeats: {repeats} "
        f"(pending runs: {est.pending_runs}/{est.total_runs})",
        f"Estimated Cloud CLI Calls: {est.min_calls}–{est.max_calls} ({breakdown_str})",
    ]
    console.print(
        Panel("\n".join(est_lines), title="Benchmark Pre-Run Estimate", border_style="blue")
    )

    has_cloud_mode = any(m in ("hybrid", "cloud") for m in parsed_modes)
    if not yes and has_cloud_mode and est.max_calls > 0:
        if not typer.confirm("Proceed with benchmark run?", default=False):
            console.print("Benchmark cancelled.")
            raise typer.Exit(code=0)

    runner = BenchmarkRunner(config=config, console=console)
    try:
        report = asyncio.run(
            runner.run(
                loaded_suite,
                suite_path=suite.resolve(),
                modes=parsed_modes,
                task_ids=[t.id for t in selected],
                limit=limit,
                output_dir=output,
                resume_csv=resume,
                repeats=repeats,
                keep_workdirs=keep_workdirs,
                max_minutes=max_minutes,
            )
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        console.print(Panel(str(exc), title="Benchmark Error", border_style="red"))
        raise typer.Exit(code=1) from exc

    render_benchmark_rich(console, report)


def main() -> None:
    """Invoke the standalone benchmark CLI."""
    cli()


if __name__ == "__main__":
    main()
