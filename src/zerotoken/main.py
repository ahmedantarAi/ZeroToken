"""Typer CLI entrypoint for ZeroToken (`zerotoken` / `zt`)."""

from __future__ import annotations

import asyncio
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import webbrowser
from pathlib import Path
from typing import Annotated

import httpx
import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from zerotoken import __version__
from zerotoken.benchmark import (
    BenchmarkRunner,
    estimate_benchmark_cloud_calls,
    load_benchmark_csv,
    load_benchmark_suite,
    parse_modes,
    render_benchmark_rich,
    select_tasks,
)
from zerotoken.cli_adapters import build_cli_adapter, deep_probe_cli_adapter
from zerotoken.cli_adapters.base import CLIDeepProbeResult, probe_cli_executable
from zerotoken.config import ZeroTokenConfig, load_config
from zerotoken.local.ollama_client import OllamaClient
from zerotoken.local.patcher import PatchError, restore_run_snapshot
from zerotoken.local.registry import LocalModelRegistry, ModelDiscoveryReport
from zerotoken.orchestrator import ZeroTokenOrchestrator
from zerotoken.schemas import (
    CheckStatus,
    DiagnosticItem,
    DoctorReport,
    RunSummary,
)
from zerotoken.telemetry.db import TelemetryDB
from zerotoken.telemetry.reporter import (
    build_run_markdown,
    build_stats_markdown,
    render_run_report,
    render_stats_report,
)

app = typer.Typer(
    name="zerotoken",
    help="ZeroToken: Zero-API, Local-First 3-Tier Hybrid Coding Orchestrator.",
    no_args_is_help=True,
)
console = Console()


def _configure_utf8_streams() -> None:
    """Safely reconfigure stdout/stderr to UTF-8 when supported by the stream."""
    for stream in (sys.stdout, sys.stderr):
        if stream is not None and hasattr(stream, "reconfigure"):
            reconfigure = getattr(stream, "reconfigure", None)
            if callable(reconfigure):
                try:
                    reconfigure(encoding="utf-8", errors="replace")
                except (AttributeError, OSError, ValueError):
                    pass


@app.callback()
def _cli_startup() -> None:
    """Ensure UTF-8 console output without breaking non-reconfigurable test streams."""
    _configure_utf8_streams()


def _load_cli_config(config_path: Path | None, repo_path: Path) -> ZeroTokenConfig:
    try:
        return load_config(config_path=config_path, repo_root=repo_path)
    except (FileNotFoundError, ValueError) as exc:
        console.print(Panel(str(exc), title="Configuration Error", border_style="red"))
        raise typer.Exit(code=1) from exc


def _check_storage_writable(config: ZeroTokenConfig, repo_path: Path) -> DiagnosticItem:
    """Verify telemetry path writability without creating `.zerotoken/`."""
    if not repo_path.exists() or not repo_path.is_dir():
        return DiagnosticItem(
            category="Storage",
            name="Telemetry Directory",
            status=CheckStatus.FAIL,
            detail=f"Target repository path does not exist: {repo_path}",
            remediation="Pass an existing directory to --repo.",
            required=True,
        )

    state_dir = config.resolve_state_dir(repo_path)
    probe_dir = state_dir
    while not probe_dir.exists():
        if probe_dir.parent == probe_dir:
            break
        probe_dir = probe_dir.parent

    if not probe_dir.exists() or not probe_dir.is_dir():
        return DiagnosticItem(
            category="Storage",
            name="Telemetry Directory",
            status=CheckStatus.FAIL,
            detail=f"No existing parent directory found for {state_dir}",
            remediation="Pass a valid repository directory to --repo.",
            required=True,
        )

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            prefix=".zt_probe_",
            dir=probe_dir,
            delete=True,
        ) as handle:
            handle.write("ok")
            handle.flush()
    except OSError as exc:
        return DiagnosticItem(
            category="Storage",
            name="Telemetry Directory",
            status=CheckStatus.FAIL,
            detail=f"Cannot write to {probe_dir}: {exc}",
            remediation="Ensure write permissions on the repository directory.",
            required=True,
        )

    return DiagnosticItem(
        category="Storage",
        name="Telemetry Directory",
        status=CheckStatus.PASS,
        detail=f"Ready ({config.resolve_db_path(repo_path)})",
        required=True,
    )


async def collect_doctor_report(
    config: ZeroTokenConfig,
    repo_path: Path,
    ollama_client: OllamaClient | None = None,
    deep: bool = False,
) -> DoctorReport:
    """Collect diagnostic checks for Python, Git, Ollama, Supervisor CLIs, and Storage."""
    items: list[DiagnosticItem] = []

    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    py_ok = sys.version_info >= (3, 11)
    items.append(
        DiagnosticItem(
            category="Runtime",
            name="Python",
            status=CheckStatus.PASS if py_ok else CheckStatus.FAIL,
            detail=f"Python {py_ver} ({sys.executable})",
            remediation=None if py_ok else "Upgrade to Python 3.11 or newer.",
            required=True,
        )
    )

    git_probe = await probe_cli_executable("git", "git", ["--version"], timeout_sec=10.0)
    items.append(
        DiagnosticItem(
            category="Runtime",
            name="Git CLI",
            status=CheckStatus.PASS if git_probe.available else CheckStatus.FAIL,
            detail=(
                f"{git_probe.version or 'available'} ({git_probe.executable_path})"
                if git_probe.available
                else (git_probe.error or "git not found")
            ),
            remediation=None if git_probe.available else "Install Git and ensure it is on PATH.",
            required=True,
        )
    )

    client = ollama_client or OllamaClient(
        base_url=config.ollama.base_url,
        timeout_sec=min(config.ollama.request_timeout_sec, 5.0),
    )
    health = await client.check_health()
    if health.server_reachable:
        registry = LocalModelRegistry(client=client, rules=config.capability_profiles)
        try:
            discovery = await registry.discover_with_report(fetch_details=True)
        except httpx.HTTPError:
            discovery = ModelDiscoveryReport()

        skipped_notes: list[str] = []
        if discovery.skipped_embedding:
            skipped_notes.append(f"{len(discovery.skipped_embedding)} embedding skipped")
        if discovery.skipped_remote:
            skipped_notes.append(f"{len(discovery.skipped_remote)} remote/cloud skipped")
        skipped_suffix = f" ({'; '.join(skipped_notes)})" if skipped_notes else ""

        if discovery.models:
            caps = sorted({str(cap) for model in discovery.models for cap in model.capabilities})
            items.append(
                DiagnosticItem(
                    category="Local LLM",
                    name="Ollama",
                    status=CheckStatus.PASS,
                    detail=(
                        f"Reachable at {health.base_url}; {len(discovery.models)} chat model(s) "
                        f"[{', '.join(caps)}]{skipped_suffix}"
                    ),
                    required=True,
                )
            )
        else:
            items.append(
                DiagnosticItem(
                    category="Local LLM",
                    name="Ollama",
                    status=CheckStatus.WARN,
                    detail=(
                        f"Reachable at {health.base_url}, but 0 local chat models installed"
                        f"{skipped_suffix}"
                    ),
                    remediation="Pull a local coding model: ollama pull qwen2.5-coder:7b",
                    required=True,
                )
            )
    elif health.binary_path is not None:
        items.append(
            DiagnosticItem(
                category="Local LLM",
                name="Ollama",
                status=CheckStatus.WARN,
                detail=(
                    f"Binary at {health.binary_path}, daemon offline at {health.base_url}"
                ),
                remediation="Start Ollama daemon with 'ollama serve' or launch the Ollama app.",
                required=True,
            )
        )
    else:
        items.append(
            DiagnosticItem(
                category="Local LLM",
                name="Ollama",
                status=CheckStatus.FAIL,
                detail="Ollama binary not found on PATH and daemon unreachable",
                remediation="Install Ollama from https://ollama.com and pull a local model.",
                required=True,
            )
        )

    enabled_clis = [cli for cli in config.supervisor_clis if cli.enabled]
    if enabled_clis:
        probes = await asyncio.gather(
            *(
                probe_cli_executable(
                    name=cli.name,
                    command_name=cli.command[0],
                    version_args=cli.version_args,
                    timeout_sec=cli.probe_timeout_sec,
                )
                for cli in enabled_clis
            )
        )
    else:
        probes = []

    available_clis = [
        cli
        for cli, probe in zip(enabled_clis, probes, strict=True)
        if probe.available
    ]
    available_names: list[str] = []

    if deep and available_clis:
        deep_results = await asyncio.gather(
            *(
                deep_probe_cli_adapter(
                    build_cli_adapter(cli),
                    timeout_sec=min(float(cli.timeout_sec), 45.0),
                )
                for cli in available_clis
            )
        )
        deep_by_name: dict[str, CLIDeepProbeResult] = {
            res.cli_name: res for res in deep_results
        }
    else:
        deep_by_name = {}

    verified_names: list[str] = []
    for probe in probes:
        if probe.available:
            available_names.append(probe.name)
            if deep:
                deep_res = deep_by_name.get(probe.name)
                if deep_res is not None and deep_res.ok:
                    verified_names.append(probe.name)
                    items.append(
                        DiagnosticItem(
                            category="Supervisor CLI",
                            name=probe.name,
                            status=CheckStatus.PASS,
                            detail=(
                                f"ready ({probe.version or 'ok'}, {deep_res.latency_sec:.2f}s, "
                                "auth/model verified)"
                            ),
                            required=False,
                        )
                    )
                else:
                    cat = deep_res.error_category if deep_res else "error"
                    detail_msg = deep_res.detail[:180] if deep_res else "Deep probe failed"
                    items.append(
                        DiagnosticItem(
                            category="Supervisor CLI",
                            name=probe.name,
                            status=CheckStatus.FAIL,
                            detail=f"failed [{cat}]: {detail_msg}",
                            remediation=deep_res.fix_hint if deep_res else None,
                            required=False,
                        )
                    )
            else:
                ver_label = probe.version or "version unknown"
                items.append(
                    DiagnosticItem(
                        category="Supervisor CLI",
                        name=probe.name,
                        status=CheckStatus.PASS,
                        detail=(
                            f"installed ({ver_label}, {probe.executable_path}) "
                            "— run 'zt doctor --deep' to verify auth/model"
                        ),
                        required=False,
                    )
                )
        else:
            items.append(
                DiagnosticItem(
                    category="Supervisor CLI",
                    name=probe.name,
                    status=CheckStatus.WARN,
                    detail=probe.error or "Not installed",
                    required=False,
                )
            )

    if deep:
        if len(verified_names) >= 2:
            items.append(
                DiagnosticItem(
                    category="Council",
                    name="Supervisor Mode",
                    status=CheckStatus.PASS,
                    detail=(
                        f"Cross-Model Council ready ({', '.join(verified_names)}; "
                        "auth/model verified)"
                    ),
                    required=False,
                )
            )
        elif len(verified_names) == 1:
            items.append(
                DiagnosticItem(
                    category="Council",
                    name="Supervisor Mode",
                    status=CheckStatus.PASS,
                    detail=(
                        f"Single-CLI Adversarial Council ready ({verified_names[0]}; "
                        "auth/model verified)"
                    ),
                    required=False,
                )
            )
        else:
            items.append(
                DiagnosticItem(
                    category="Council",
                    name="Supervisor Mode",
                    status=CheckStatus.WARN,
                    detail=(
                        "No supervisor CLI passed deep auth/model check "
                        "(Tier 1 Offline Mode only)"
                    ),
                    remediation="Fix auth/model issues above or run with `--tier 1`.",
                    required=False,
                )
            )
    elif len(available_names) >= 2:
        items.append(
            DiagnosticItem(
                category="Council",
                name="Supervisor Mode",
                status=CheckStatus.PASS,
                detail=(
                    f"Cross-Model Council installed ({', '.join(available_names)}; "
                    "run --deep to verify auth/model)"
                ),
                required=False,
            )
        )
    elif len(available_names) == 1:
        items.append(
            DiagnosticItem(
                category="Council",
                name="Supervisor Mode",
                status=CheckStatus.PASS,
                detail=(
                    f"Single-CLI Adversarial Council installed ({available_names[0]}; "
                    "run --deep to verify auth/model)"
                ),
                required=False,
            )
        )
    else:
        items.append(
            DiagnosticItem(
                category="Council",
                name="Supervisor Mode",
                status=CheckStatus.WARN,
                detail="No supervisor CLI installed (Tier 1 Offline Mode only)",
                remediation="Install Gemini CLI or Codex CLI for Tier 2/3 planning.",
                required=False,
            )
        )

    items.append(_check_storage_writable(config=config, repo_path=repo_path))
    return DoctorReport(items=items)


def _status_markup(status: CheckStatus) -> str:
    if status == CheckStatus.PASS:
        return "[green]PASS[/green]"
    if status == CheckStatus.WARN:
        return "[yellow]WARN[/yellow]"
    return "[red]FAIL[/red]"


def _render_doctor_report(report: DoctorReport) -> None:
    table = Table(title=f"ZeroToken Doctor (v{__version__})")
    table.add_column("Category", style="cyan", no_wrap=True)
    table.add_column("Component", style="bold")
    table.add_column("Status", no_wrap=True)
    table.add_column("Details")

    remediations: list[str] = []
    for item in report.items:
        table.add_row(item.category, item.name, _status_markup(item.status), item.detail)
        if item.remediation:
            remediations.append(f"- {item.name}: {item.remediation}")

    console.print(table)
    if remediations:
        console.print(
            Panel(
                "\n".join(remediations),
                title="Remediation Hints",
                border_style="yellow",
            )
        )


@app.command()
def doctor(
    repo: Annotated[
        Path,
        typer.Option("--repo", help="Target repository directory."),
    ] = Path("."),
    config_file: Annotated[
        Path | None,
        typer.Option("--config", help="Explicit path to zerotoken.yaml."),
    ] = None,
    strict: Annotated[
        bool,
        typer.Option("--strict", help="Exit with code 1 if any required dependency is offline."),
    ] = False,
    deep: Annotated[
        bool,
        typer.Option(
            "--deep",
            help=(
                "Send one tiny JSON ping per enabled CLI (uses quota) "
                "to verify auth/model access."
            ),
        ),
    ] = False,
) -> None:
    """Check Python, Git, Ollama, Supervisor CLIs, and local storage readiness."""
    repo_path = repo.resolve()
    config = _load_cli_config(config_file, repo_path)
    if deep:
        console.print(
            Panel(
                'Running --deep check: sending one tiny JSON call ({"ok": true}) per enabled '
                "Supervisor CLI. Note: this consumes a small amount of CLI quota.",
                title="Deep CLI Auth & Model Check (Uses Quota)",
                border_style="blue",
            )
        )
    report = asyncio.run(collect_doctor_report(config=config, repo_path=repo_path, deep=deep))
    _render_doctor_report(report)

    if strict and not report.strict_passed:
        raise typer.Exit(code=1)


@app.command()
def models(
    repo: Annotated[
        Path,
        typer.Option("--repo", help="Repository directory for config lookup."),
    ] = Path("."),
    config_file: Annotated[
        Path | None,
        typer.Option("--config", help="Explicit path to zerotoken.yaml."),
    ] = None,
) -> None:
    """List installed local Ollama models and their assigned capability profiles."""
    repo_path = repo.resolve()
    config = _load_cli_config(config_file, repo_path)

    async def _discover() -> tuple[bool, str | None, ModelDiscoveryReport]:
        client = OllamaClient(
            base_url=config.ollama.base_url,
            timeout_sec=config.ollama.request_timeout_sec,
        )
        health = await client.check_health()
        if not health.server_reachable:
            return False, health.error, ModelDiscoveryReport()
        registry = LocalModelRegistry(client=client, rules=config.capability_profiles)
        report = await registry.discover_with_report(fetch_details=True)
        return True, None, report

    reachable, error_msg, discovery = asyncio.run(_discover())
    if not reachable:
        console.print(
            Panel(
                f"Ollama daemon is unreachable at {config.ollama.base_url}.\n"
                f"Details: {error_msg or 'Connection failed'}\n"
                "Start Ollama with 'ollama serve' or launch the Ollama desktop app.",
                title="Ollama Offline",
                border_style="yellow",
            )
        )
        return

    if not discovery.models:
        skipped_lines: list[str] = []
        if discovery.skipped_embedding:
            skipped_lines.append(
                f"Skipped embedding-only: {', '.join(discovery.skipped_embedding)}"
            )
        if discovery.skipped_remote:
            skipped_lines.append(
                f"Skipped remote/cloud: {', '.join(discovery.skipped_remote)}"
            )
        extra = ("\n" + "\n".join(skipped_lines)) if skipped_lines else ""
        console.print(
            Panel(
                "Ollama is reachable, but no local chat-capable models are installed."
                f"{extra}\nRun: ollama pull qwen2.5-coder:7b",
                title="No Local Chat Models",
                border_style="yellow",
            )
        )
        return

    table = Table(title="Local Ollama Models & Capability Profiles")
    table.add_column("Model", style="bold cyan", no_wrap=True)
    table.add_column("Params", no_wrap=True)
    table.add_column("Quant", no_wrap=True)
    table.add_column("Size (GB)", justify="right", no_wrap=True)
    table.add_column("Context", justify="right", no_wrap=True)
    table.add_column("Capabilities")
    table.add_column("Notes", no_wrap=True)

    for entry in discovery.models:
        size_gb = f"{entry.size_bytes / (1024 ** 3):.2f}" if entry.size_bytes else "-"
        ctx = str(entry.context_length) if entry.context_length else "-"
        caps = ", ".join(str(c) for c in entry.capabilities)
        note = "single-model fallback" if entry.is_fallback else ""
        table.add_row(
            entry.name,
            entry.parameter_size or "-",
            entry.quantization_level or "-",
            size_gb,
            ctx,
            caps,
            note,
        )

    console.print(table)
    if discovery.skipped_embedding or discovery.skipped_remote:
        notes: list[str] = []
        if discovery.skipped_embedding:
            notes.append(
                f"Skipped embedding-only: {', '.join(discovery.skipped_embedding)}"
            )
        if discovery.skipped_remote:
            notes.append(
                f"Skipped remote/cloud: {', '.join(discovery.skipped_remote)}"
            )
        console.print(Panel("\n".join(notes), title="Filtered Models", border_style="blue"))


@app.command()
def stats(
    repo: Annotated[
        Path,
        typer.Option("--repo", help="Target repository directory."),
    ] = Path("."),
    config_file: Annotated[
        Path | None,
        typer.Option("--config", help="Explicit path to zerotoken.yaml."),
    ] = None,
    last: Annotated[
        int,
        typer.Option("--last", min=1, max=100, help="Number of recent runs to display."),
    ] = 10,
    markdown: Annotated[
        Path | None,
        typer.Option("--markdown", help="Write telemetry stats Markdown summary to PATH."),
    ] = None,
) -> None:
    """Display cumulative ZeroToken telemetry and recent run savings."""
    repo_path = repo.resolve()
    config = _load_cli_config(config_file, repo_path)
    db_path = config.resolve_db_path(repo_path)

    if not db_path.is_file():
        console.print(
            Panel(
                f"No telemetry database found at {db_path}.\n"
                "No ZeroToken runs recorded yet.",
                title="ZeroToken Stats",
                border_style="blue",
            )
        )
        return

    async def _fetch() -> tuple[dict[str, int | float], list[RunSummary]]:
        db = TelemetryDB(db_path)
        async with db.session():
            await db.init_db()
            agg = await db.get_aggregate_stats()
            recent = await db.get_recent_runs(limit=last)
            return agg, recent

    agg, recent_runs = asyncio.run(_fetch())
    if int(agg["total_runs"]) == 0:
        console.print(
            Panel(
                "Telemetry database initialized, but no finalized runs have been recorded yet.",
                title="ZeroToken Stats",
                border_style="blue",
            )
        )
        return

    render_stats_report(console, agg, recent_runs)
    if markdown is not None:
        md_path = markdown.resolve()
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(build_stats_markdown(agg, recent_runs), encoding="utf-8")


def _get_dirty_git_files(repo_path: Path) -> list[str]:
    """Return uncommitted `git status --porcelain` lines, or [] outside a git repo."""
    git_exe = shutil.which("git")
    if git_exe is None:
        return []
    try:
        proc = subprocess.run(
            [git_exe, "-c", "core.quotepath=off", "status", "--porcelain"],
            cwd=repo_path,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if proc.returncode != 0:
        return []
    lines = proc.stdout.decode("utf-8", errors="replace").splitlines()
    return [line.strip() for line in lines if line.strip()]


@app.command()
def run(
    task: Annotated[str, typer.Argument(help="Coding task description for ZeroToken.")],
    repo: Annotated[
        Path,
        typer.Option("--repo", help="Target repository directory."),
    ] = Path("."),
    config_file: Annotated[
        Path | None,
        typer.Option("--config", help="Explicit path to zerotoken.yaml."),
    ] = None,
    tier: Annotated[
        str,
        typer.Option("--tier", help="Complexity tier override: auto|1|2|3."),
    ] = "auto",
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Plan only without modifying files."),
    ] = False,
    review: Annotated[
        bool,
        typer.Option("--review", help="Enable opt-in evidence-based diff review on Tier 2."),
    ] = False,
    no_review: Annotated[
        bool,
        typer.Option("--no-review", help="Skip final evidence-based cloud diff review."),
    ] = False,
    reuse_plan: Annotated[
        bool,
        typer.Option("--reuse-plan", help="Reuse cached .zerotoken/plans/<hash>.json if valid."),
    ] = False,
    fallback_local: Annotated[
        bool,
        typer.Option("--fallback-local", help="Fall back to local Ollama planning if CLIs fail."),
    ] = False,
    markdown: Annotated[
        Path | None,
        typer.Option("--markdown", help="Write Markdown run summary to PATH."),
    ] = None,
) -> None:
    """Run the 3-tier hybrid coding orchestrator on a task."""
    repo_path = repo.resolve()
    config = _load_cli_config(config_file, repo_path)
    if dry_run and tier in ("auto", "2", "3") and not reuse_plan:
        console.print(
            Panel(
                "Note: --dry-run on Tier 2/3 still invokes the Supervisor CLI to generate and "
                "cache the plan (use --reuse-plan on subsequent runs to avoid repeat CLI calls).",
                title="Dry-Run Cloud Notice",
                border_style="blue",
            )
        )
    if not dry_run:
        dirty = _get_dirty_git_files(repo_path)
        if dirty:
            preview = "\n".join(dirty[:5])
            extra = f"\n... (+{len(dirty) - 5} more)" if len(dirty) > 5 else ""
            console.print(
                Panel(
                    f"Repository has {len(dirty)} uncommitted change(s):\n{preview}{extra}\n\n"
                    "Use `git diff` to inspect or `git checkout -- <file>` to undo changes.",
                    title="Warning: Dirty Working Tree",
                    border_style="yellow",
                )
            )
    orchestrator = ZeroTokenOrchestrator(config=config, repo_root=repo_path)

    try:
        result = asyncio.run(
            orchestrator.run(
                task,
                tier_override=tier,
                dry_run=dry_run,
                no_review=no_review,
                force_review=review,
                reuse_plan=reuse_plan,
                fallback_local=fallback_local,
            )
        )
    except (ValueError, RuntimeError) as exc:
        console.print(Panel(str(exc), title="ZeroToken Run Error", border_style="red"))
        raise typer.Exit(code=1) from exc

    render_run_report(console, result)
    if markdown is not None:
        md_path = markdown.resolve()
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(build_run_markdown(result), encoding="utf-8")

    if result.dry_run:
        return
    if result.review is not None and result.review.status == "conflict":
        raise typer.Exit(code=3)
    if result.summary is not None and not result.summary.passed:
        raise typer.Exit(code=1)


@app.command()
def rollback(
    run_id: Annotated[
        str,
        typer.Argument(help="Run ID whose `.zerotoken/snapshots/<run_id>` to restore."),
    ],
    repo: Annotated[
        Path,
        typer.Option("--repo", help="Target repository directory."),
    ] = Path("."),
    config_file: Annotated[
        Path | None,
        typer.Option("--config", help="Explicit path to zerotoken.yaml."),
    ] = None,
    force: Annotated[
        bool,
        typer.Option(
            "--force",
            help="Overwrite or remove files even if modified on disk after the run.",
        ),
    ] = False,
) -> None:
    """Restore repository files from a preserved `.zerotoken/snapshots/<run_id>/` snapshot."""
    repo_path = repo.resolve()
    config = _load_cli_config(config_file, repo_path)
    state_dir = config.resolve_state_dir(repo_path)

    try:
        rb = restore_run_snapshot(repo_path, run_id, state_dir=state_dir, force=force)
    except (FileNotFoundError, ValueError, PatchError) as exc:
        console.print(Panel(str(exc), title="Rollback Error", border_style="red"))
        raise typer.Exit(code=1) from exc

    lines: list[str] = [
        f"Run ID: {rb.run_id}",
        f"Snapshot: {rb.snapshot_dir}",
        f"Restored files ({len(rb.restored_files)}): {', '.join(rb.restored_files) or 'none'}",
        f"Removed created files ({len(rb.deleted_files)}): {', '.join(rb.deleted_files) or 'none'}",
    ]
    if rb.errors:
        lines.append(f"Errors: {'; '.join(rb.errors)}")
        console.print(Panel("\n".join(lines), title="Rollback Incomplete", border_style="red"))
        raise typer.Exit(code=1)
    console.print(Panel("\n".join(lines), title="Rollback Complete", border_style="green"))


@app.command()
def bench(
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
    """Run the reproducible coding benchmark harness and write Markdown + CSV reports."""
    repo_path = repo.resolve()
    config = _load_cli_config(config_file, repo_path)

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
        loaded_suite = load_benchmark_suite(suite)
        parsed_modes = parse_modes(modes)
        selected = select_tasks(loaded_suite, task_ids_raw=tasks, limit=limit)
    except (FileNotFoundError, ValueError) as exc:
        console.print(Panel(str(exc), title="Benchmark Configuration Error", border_style="red"))
        raise typer.Exit(code=1) from exc

    completed_keys: set[tuple[str, str, int]] = set()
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
        completed_keys=completed_keys,  # type: ignore[arg-type]
    )
    breakdown_str = ", ".join(
        f"{m}: {lo}-{hi}" for m, (lo, hi) in est.breakdown.items()
    )
    est_lines = [
        f"Tasks: {len(selected)} | Modes: {', '.join(parsed_modes)} | Repeats: {repeats} "
        f"(pending runs: {est.pending_runs}/{est.total_runs})",
        f"Estimated Cloud CLI Calls: {est.min_calls}–{est.max_calls} ({breakdown_str})",
    ]
    if max_minutes is not None:
        est_lines.append(f"Wall-clock budget: {max_minutes:.1f} min")
    if keep_workdirs:
        est_lines.append("Keep workdirs: enabled")
    console.print(
        Panel("\n".join(est_lines), title="Benchmark Pre-Run Estimate", border_style="blue")
    )

    has_cloud_mode = any(m in ("hybrid", "cloud") for m in parsed_modes)
    if not yes and has_cloud_mode and est.max_calls > 0:
        if not typer.confirm("Proceed with benchmark run?", default=False):
            console.print("Benchmark cancelled.")
            raise typer.Exit(code=0)

    bench_runner = BenchmarkRunner(config=config, console=console)
    try:
        report = asyncio.run(
            bench_runner.run(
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


def _has_ui_dependencies() -> bool:
    """Return True when optional `[ui]` packages (`fastapi`, `uvicorn`) are installed."""
    return (
        importlib.util.find_spec("fastapi") is not None
        and importlib.util.find_spec("uvicorn") is not None
    )


@app.command()
def ui(
    repo: Annotated[
        Path,
        typer.Option("--repo", help="Target repository directory."),
    ] = Path("."),
    config_file: Annotated[
        Path | None,
        typer.Option("--config", help="Explicit path to zerotoken.yaml."),
    ] = None,
    host: Annotated[
        str,
        typer.Option("--host", help="Host interface to bind (default 127.0.0.1)."),
    ] = "127.0.0.1",
    port: Annotated[
        int,
        typer.Option("--port", min=1, max=65535, help="Local HTTP port."),
    ] = 8765,
    no_browser: Annotated[
        bool,
        typer.Option("--no-browser", help="Do not auto-open the web browser."),
    ] = False,
) -> None:
    """Launch the local ZeroToken desktop-style web UI server."""
    if not _has_ui_dependencies():
        console.print(
            Panel(
                "ZeroToken Web UI requires optional dependencies (fastapi and uvicorn).\n\n"
                "Install them with:\n"
                '  pip install -e ".\\[ui]"',
                title="Missing UI Dependencies",
                border_style="yellow",
            )
        )
        raise typer.Exit(code=1)

    repo_path = repo.resolve()
    _load_cli_config(config_file, repo_path)

    import uvicorn

    from zerotoken.ui.server import create_app

    fastapi_app = create_app(
        repo_path=repo_path,
        config_path=config_file.resolve() if config_file is not None else None,
    )
    browser_host = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    url = f"http://{browser_host}:{port}"
    console.print(
        Panel(
            f"URL:  {url}\n"
            f"Repo: {repo_path}\n\n"
            "Press Ctrl+C to stop the local server.",
            title=f"ZeroToken Local UI (v{__version__})",
            border_style="green",
        )
    )

    if not no_browser:
        timer = threading.Timer(0.6, webbrowser.open, args=(url,))
        timer.daemon = True
        timer.start()

    uvicorn.run(fastapi_app, host=host, port=port, log_level="warning")


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUTF8", "1")
    _configure_utf8_streams()
    app()
