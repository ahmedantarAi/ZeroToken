"""Live Milestone 4 smoke test for Tier 2 & Tier 3 Supervisor CLIs (excluded from pytest)."""

from __future__ import annotations

import asyncio
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from rich.console import Console
from rich.table import Table

from zerotoken.cli_adapters import deep_probe_cli_adapter, discover_available_adapters
from zerotoken.cli_adapters.base import CLIAdapterError
from zerotoken.config import load_config
from zerotoken.orchestrator import ZeroTokenOrchestrator


def _configure_utf8() -> None:
    for stream in (sys.stdout, sys.stderr):
        if stream is not None and hasattr(stream, "reconfigure"):
            reconfigure = getattr(stream, "reconfigure", None)
            if callable(reconfigure):
                try:
                    reconfigure(encoding="utf-8", errors="replace")
                except (AttributeError, OSError, ValueError):
                    pass


def _init_temp_repo(repo_dir: Path) -> None:
    (repo_dir / "src").mkdir(parents=True, exist_ok=True)
    (repo_dir / "tests").mkdir(parents=True, exist_ok=True)
    (repo_dir / "src" / "__init__.py").write_text("", encoding="utf-8")
    (repo_dir / "src" / "math_ops.py").write_text(
        "def safe_divide(a: float, b: float) -> float:\n"
        "    return a / b\n",
        encoding="utf-8",
    )
    (repo_dir / "tests" / "test_math_ops.py").write_text(
        "from src.math_ops import safe_divide\n\n"
        "def test_safe_divide() -> None:\n"
        "    assert safe_divide(10, 2) == 5.0\n",
        encoding="utf-8",
    )
    git_exe = shutil.which("git")
    if git_exe:
        for cmd in (
            [git_exe, "init", "-q"],
            [git_exe, "config", "user.email", "smoke@zerotoken.local"],
            [git_exe, "config", "user.name", "ZeroToken Smoke"],
            [git_exe, "add", "."],
            [git_exe, "commit", "-q", "-m", "init"],
        ):
            subprocess.run(cmd, cwd=repo_dir, stdin=subprocess.DEVNULL, capture_output=True)


async def _run_smoke() -> int:
    console = Console()
    config = load_config()
    adapters = await discover_available_adapters(config)
    if not adapters:
        console.print("[red]No enabled Supervisor CLIs found on PATH.[/red]")
        console.print("[bold red]SMOKE TEST NOT PASSED[/bold red]")
        return 1

    console.print(
        "Discovered Supervisor CLIs: " + ", ".join(adapter.name for adapter in adapters)
    )

    any_failed = False
    summary_rows: list[tuple[str, str, str, str, str]] = []

    console.rule("Per-CLI Deep Health Probe")
    probe_results = await asyncio.gather(
        *(deep_probe_cli_adapter(adapter, timeout_sec=30.0) for adapter in adapters)
    )
    for res in probe_results:
        if res.ok:
            summary_rows.append(
                (res.cli_name, "[green]PASS[/green]", "ok", f"{res.latency_sec:.2f}", "ok")
            )
        else:
            any_failed = True
            cat = res.error_category or "error"
            msg = res.detail
            if res.fix_hint and res.fix_hint not in msg:
                msg = f"{msg} | Fix hint: {res.fix_hint}"
            summary_rows.append(
                (res.cli_name, "[red]FAIL[/red]", cat, f"{res.latency_sec:.2f}", msg)
            )

    task = (
        "Refactor safe_divide in src/math_ops.py to raise ValueError on division by zero "
        "and add unit tests in tests/test_math_ops.py."
    )

    with tempfile.TemporaryDirectory(prefix="zt_smoke_m4_") as tmp_dir:
        repo_dir = Path(tmp_dir)
        _init_temp_repo(repo_dir)
        orch = ZeroTokenOrchestrator(config=config, repo_root=repo_dir, cli_adapters=adapters)

        for tier in ("2", "3"):
            console.rule(f"Tier {tier} --dry-run")
            try:
                res = await orch.run(task, tier_override=tier, dry_run=True)
            except (RuntimeError, CLIAdapterError) as exc:
                any_failed = True
                cat = exc.error_category if isinstance(exc, CLIAdapterError) else "error"
                console.print(f"[red]Supervisor CLI error on Tier {tier} [{cat}]:[/red] {exc}")
                summary_rows.append(
                    (f"Tier {tier} dry-run", "[red]FAIL[/red]", cat, "-", str(exc))
                )
                continue

            if res.warnings:
                for warn in res.warnings:
                    console.print(f"[yellow]Warning:[/yellow] {warn}")
            if res.council is not None:
                metrics = res.council.cli_metrics
                total_lat = sum(m.latency_sec for m in metrics)
                total_in = sum(m.est_input_tokens for m in metrics)
                total_out = sum(m.est_output_tokens for m in metrics)
                sources = sorted({m.token_source for m in metrics})
                console.print(
                    f"Council mode={res.council.mode} architect={res.council.architect_cli} "
                    f"critic={res.council.critic_cli} rounds={res.council.rounds_completed} "
                    f"converged={res.council.converged} cli_calls={len(metrics)} "
                    f"latency={total_lat:.2f}s in_tok={total_in} out_tok={total_out} "
                    f"token_source={','.join(sources)}"
                )
                if res.council.failovers:
                    any_failed = True
                    for ev in res.council.failovers:
                        console.print(
                            f"[yellow]Failover ({ev.role}):[/yellow] "
                            f"{ev.from_cli} -> {ev.to_cli} [{ev.error_category}] {ev.reason}"
                        )
                    summary_rows.append(
                        (
                            f"Tier {tier} dry-run",
                            "[yellow]DEGRADED[/yellow]",
                            "failover",
                            f"{total_lat:.2f}",
                            "; ".join(
                                f"{ev.from_cli}->{ev.to_cli} [{ev.error_category}]"
                                for ev in res.council.failovers
                            ),
                        )
                    )
                else:
                    summary_rows.append(
                        (
                            f"Tier {tier} dry-run",
                            "[green]PASS[/green]",
                            "ok",
                            f"{total_lat:.2f}",
                            f"{res.council.mode} ({len(metrics)} call(s))",
                        )
                    )
            if res.plan is not None:
                table = Table(title=f"Tier {tier} Generated Plan: {res.plan.summary}")
                table.add_column("ID", style="cyan")
                table.add_column("Capability")
                table.add_column("Target Files")
                table.add_column("Title")
                for st in res.plan.subtasks:
                    table.add_row(
                        st.id,
                        str(st.capability),
                        ", ".join(st.target_files),
                        st.title,
                    )
                console.print(table)

    result_table = Table(title="Milestone 4 Live Smoke Results")
    result_table.add_column("CLI / Check", style="cyan", no_wrap=True)
    result_table.add_column("Status", no_wrap=True)
    result_table.add_column("Category", no_wrap=True)
    result_table.add_column("Latency (s)", justify="right", no_wrap=True)
    result_table.add_column("Details / Fix Hint")
    for row in summary_rows:
        result_table.add_row(*row)
    console.print(result_table)

    if any_failed:
        console.print("[bold red]SMOKE TEST NOT PASSED[/bold red]")
        return 1

    console.print("[bold green]SMOKE TEST PASSED[/bold green]")
    return 0


def main() -> int:
    _configure_utf8()
    return asyncio.run(_run_smoke())


if __name__ == "__main__":
    raise SystemExit(main())
