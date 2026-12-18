"""Live Milestone 2 reliability benchmark against local Ollama (excluded from pytest).

Runs 3 small coding tasks x 5 trials each at temperature=0.2 on the smallest
installed local coding/chat model, applying WorkerOutput edits via SafePatcher
in fresh temp repos and reporting parse/patch/latency statistics.
"""

from __future__ import annotations

import asyncio
import statistics
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from rich.console import Console
from rich.table import Table

from zerotoken.config import load_config
from zerotoken.context.skeleton import build_repo_skeleton
from zerotoken.context.slicer import build_context_slice
from zerotoken.local.ollama_client import OllamaClient, OllamaParseError
from zerotoken.local.patcher import PatchError, SafePatcher
from zerotoken.local.registry import LocalModelRegistry
from zerotoken.schemas import CapabilityTag, LocalModelInfo, SubTask, WorkerOutput

RUNS_PER_TASK = 5
TEMPERATURE = 0.2


@dataclass(frozen=True)
class ReliabilityTask:
    name: str
    rel_path: str
    initial_bytes: bytes
    instructions: str
    acceptance_criteria: list[str]


@dataclass
class TrialResult:
    task_name: str
    trial: int
    parse_success: bool
    patch_status: str  # "exact" | "fuzzy" | "other" | "failed" | "skipped"
    latency_sec: float
    prompt_tokens: int
    eval_tokens: int
    note: str = ""


TASKS: list[ReliabilityTask] = [
    ReliabilityTask(
        name="add_docstring",
        rel_path="src/math_utils.py",
        initial_bytes=(
            b"def multiply(a: int, b: int) -> int:\r\n"
            b"    return a * b\r\n"
        ),
        instructions=(
            "Add a concise one-line docstring to multiply(a, b) in src/math_utils.py. "
            "Keep the function signature and return statement unchanged."
        ),
        acceptance_criteria=["multiply has a docstring and still returns a * b"],
    ),
    ReliabilityTask(
        name="rename_function",
        rel_path="src/billing.py",
        initial_bytes=(
            b"def calc_total(prices: list[float]) -> float:\r\n"
            b"    return sum(prices)\r\n"
            b"\r\n"
            b"def format_invoice(prices: list[float]) -> str:\r\n"
            b"    total = calc_total(prices)\r\n"
            b'    return f"Total: {total:.2f}"\r\n'
        ),
        instructions=(
            "Rename function `calc_total` to `compute_total` in src/billing.py "
            "and update its call inside `format_invoice`."
        ),
        acceptance_criteria=["calc_total is renamed to compute_total everywhere in src/billing.py"],
    ),
    ReliabilityTask(
        name="fix_off_by_one",
        rel_path="src/series.py",
        initial_bytes=(
            b"def sum_up_to(n: int) -> int:\r\n"
            b"    total = 0\r\n"
            b"    for i in range(1, n):\r\n"
            b"        total += i\r\n"
            b"    return total\r\n"
        ),
        instructions=(
            "Fix the off-by-one bug in sum_up_to(n) in src/series.py so it sums "
            "integers from 1 through n inclusive (e.g. sum_up_to(3) == 6)."
        ),
        acceptance_criteria=["sum_up_to(3) returns 6"],
    ),
]


def _configure_utf8() -> None:
    for stream in (sys.stdout, sys.stderr):
        if stream is not None and hasattr(stream, "reconfigure"):
            reconfigure = getattr(stream, "reconfigure", None)
            if callable(reconfigure):
                try:
                    reconfigure(encoding="utf-8", errors="replace")
                except (AttributeError, OSError, ValueError):
                    pass


def _pick_smallest(
    models: list[LocalModelInfo],
    capability: CapabilityTag | None = None,
) -> LocalModelInfo | None:
    pool = (
        [m for m in models if capability in m.capabilities and not m.is_fallback]
        if capability is not None
        else list(models)
    )
    if not pool and capability is not None:
        pool = [m for m in models if capability in m.capabilities]
    if not pool:
        return None
    return min(pool, key=lambda m: (m.size_bytes or sys.maxsize, m.name))


async def _run_trial(
    client: OllamaClient,
    model: LocalModelInfo,
    task: ReliabilityTask,
    trial_num: int,
    max_skeleton_tokens: int,
    max_slice_tokens: int,
) -> TrialResult:
    with tempfile.TemporaryDirectory(prefix=f"zt_rel_{task.name}_") as tmp_dir:
        repo_dir = Path(tmp_dir)
        target_file = repo_dir / task.rel_path
        target_file.parent.mkdir(parents=True, exist_ok=True)
        target_file.write_bytes(task.initial_bytes)

        skeleton = build_repo_skeleton(
            repo_dir,
            task_prompt=task.instructions,
            max_tokens=max_skeleton_tokens,
            recent_files=set(),
        )
        subtask = SubTask(
            id=f"{task.name}-{trial_num}",
            title=task.name,
            target_files=[task.rel_path],
            capability=CapabilityTag.CODING,
            instructions=task.instructions,
            acceptance_criteria=task.acceptance_criteria,
            verification_cmd=None,
        )
        ctx_slice = build_context_slice(repo_dir, subtask, max_tokens=max_slice_tokens)

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a precise coding assistant. Respond ONLY with valid JSON matching "
                    "the WorkerOutput schema. For action='edit', you MUST set 'search' to the "
                    "exact existing code lines to replace (do NOT include 'L<num>: ' prefixes) "
                    "and set 'replace' to the replacement lines."
                ),
            },
            {
                "role": "user",
                "content": f"{skeleton.rendered}\n\n{ctx_slice.rendered}",
            },
        ]

        try:
            res = await client.chat(
                model=model.name,
                messages=messages,
                response_model=WorkerOutput,
                temperature=TEMPERATURE,
                model_ctx_limit=model.context_length,
            )
        except OllamaParseError as exc:
            return TrialResult(
                task_name=task.name,
                trial=trial_num,
                parse_success=False,
                patch_status="skipped",
                latency_sec=exc.latency_sec,
                prompt_tokens=exc.prompt_eval_count,
                eval_tokens=exc.eval_count,
                note=exc.validation_error.splitlines()[0][:80],
            )

        if res.parsed is None or not res.parsed.edits:
            return TrialResult(
                task_name=task.name,
                trial=trial_num,
                parse_success=res.parsed is not None,
                patch_status="failed",
                latency_sec=res.latency_sec,
                prompt_tokens=res.prompt_eval_count,
                eval_tokens=res.eval_count,
                note="no edits returned",
            )

        patcher = SafePatcher(repo_dir, run_id=f"rel-{task.name}-{trial_num}")
        try:
            tx = patcher.apply_edits(res.parsed.edits)
            modes = {rec.match_mode for rec in tx.result.records}
            if modes == {"exact"}:
                patch_status = "exact"
            elif "fuzzy" in modes:
                patch_status = "fuzzy"
            else:
                patch_status = ",".join(sorted(modes))
            tx.rollback()
            return TrialResult(
                task_name=task.name,
                trial=trial_num,
                parse_success=True,
                patch_status=patch_status,
                latency_sec=res.latency_sec,
                prompt_tokens=res.prompt_eval_count,
                eval_tokens=res.eval_count,
            )
        except PatchError as exc:
            return TrialResult(
                task_name=task.name,
                trial=trial_num,
                parse_success=True,
                patch_status="failed",
                latency_sec=res.latency_sec,
                prompt_tokens=res.prompt_eval_count,
                eval_tokens=res.eval_count,
                note=str(exc).splitlines()[0][:80],
            )


async def _run_reliability() -> int:
    console = Console()
    config = load_config()
    client = OllamaClient(
        base_url=config.ollama.base_url,
        timeout_sec=config.ollama.request_timeout_sec,
        chat_timeout_sec=config.ollama.chat_timeout_sec,
        default_num_ctx=config.ollama.default_num_ctx,
        max_num_ctx=config.ollama.max_num_ctx,
        output_headroom_tokens=config.ollama.output_headroom_tokens,
    )
    health = await client.check_health()
    if not health.server_reachable:
        console.print(
            f"[red]RELIABILITY TEST NOT RUN:[/red] Ollama offline at {config.ollama.base_url}: "
            f"{health.error or 'unreachable'}."
        )
        return 1

    registry = LocalModelRegistry(client=client, rules=config.capability_profiles)
    discovery = await registry.discover_with_report(fetch_details=True)
    if not discovery.models:
        console.print(
            "[red]RELIABILITY TEST NOT RUN:[/red] No local chat-capable Ollama models installed."
        )
        return 1

    model = _pick_smallest(discovery.models, CapabilityTag.CODING) or _pick_smallest(
        discovery.models
    )
    assert model is not None
    console.print(
        f"Running {len(TASKS)} tasks x {RUNS_PER_TASK} runs (temp={TEMPERATURE}) "
        f"on [bold cyan]{model.name}[/bold cyan]..."
    )

    results: list[TrialResult] = []
    for task in TASKS:
        for trial_num in range(1, RUNS_PER_TASK + 1):
            r = await _run_trial(
                client=client,
                model=model,
                task=task,
                trial_num=trial_num,
                max_skeleton_tokens=config.context.max_skeleton_tokens,
                max_slice_tokens=config.context.max_slice_tokens,
            )
            results.append(r)

    table = Table(title=f"Milestone 2 Reliability Results ({model.name}, temp={TEMPERATURE})")
    table.add_column("Task", style="cyan")
    table.add_column("Run", justify="right")
    table.add_column("Parse", justify="center")
    table.add_column("Patch", justify="center")
    table.add_column("Latency (s)", justify="right")
    table.add_column("Prompt/Eval Tok", justify="right")
    table.add_column("Note")

    for r in results:
        parse_str = "[green]PASS[/green]" if r.parse_success else "[red]FAIL[/red]"
        if r.patch_status == "exact":
            patch_str = "[green]exact[/green]"
        elif r.patch_status == "fuzzy":
            patch_str = "[yellow]fuzzy[/yellow]"
        else:
            patch_str = f"[red]{r.patch_status}[/red]"
        table.add_row(
            r.task_name,
            str(r.trial),
            parse_str,
            patch_str,
            f"{r.latency_sec:.2f}",
            f"{r.prompt_tokens}/{r.eval_tokens}",
            r.note,
        )
    console.print(table)

    total = len(results)
    parse_ok = sum(1 for r in results if r.parse_success)
    patch_ok = sum(1 for r in results if r.patch_status in {"exact", "fuzzy"})
    exact_ok = sum(1 for r in results if r.patch_status == "exact")
    fuzzy_ok = sum(1 for r in results if r.patch_status == "fuzzy")
    latencies = [r.latency_sec for r in results]
    avg_lat = statistics.mean(latencies)
    med_lat = statistics.median(latencies)

    console.print(
        f"\n[bold]Overall ({total} runs):[/bold] "
        f"parse_success={parse_ok}/{total} ({100 * parse_ok / total:.1f}%) | "
        f"patch_applied={patch_ok}/{total} ({100 * patch_ok / total:.1f}% — "
        f"exact={exact_ok}, fuzzy={fuzzy_ok}) | "
        f"latency avg={avg_lat:.2f}s, median={med_lat:.2f}s"
    )
    return 0 if patch_ok == total else 1


def main() -> int:
    _configure_utf8()
    return asyncio.run(_run_reliability())


if __name__ == "__main__":
    raise SystemExit(main())
