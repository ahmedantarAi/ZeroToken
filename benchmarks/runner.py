"""Reproducible benchmark harness entrypoint (`benchmarks/runner.py` & `zt bench`)."""

from __future__ import annotations

import typer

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
    execute_bench_cli,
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
from zerotoken.main import bench as run_cli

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
    "execute_bench_cli",
    "extract_error_preview",
    "load_benchmark_csv",
    "load_benchmark_suite",
    "main",
    "materialize_task_repo",
    "parse_modes",
    "render_benchmark_markdown",
    "render_benchmark_rich",
    "rmtree_readonly_safe",
    "run_cli",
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
cli.command()(run_cli)


def main() -> None:
    """Invoke the standalone benchmark CLI."""
    cli()


if __name__ == "__main__":
    main()
