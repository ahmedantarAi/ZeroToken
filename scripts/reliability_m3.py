"""Live Tier-1 reliability benchmark script across 3 tiny Python bugs (excluded from pytest)."""

from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from rich.console import Console
from rich.table import Table

from zerotoken.config import load_config
from zerotoken.local.ollama_client import OllamaClient
from zerotoken.local.registry import LocalModelRegistry
from zerotoken.orchestrator import ZeroTokenOrchestrator
from zerotoken.schemas import CapabilityTag


@dataclass(frozen=True)
class BugScenario:
    """Single self-contained failing repo scenario for Tier-1 reliability testing."""

    name: str
    task_prompt: str
    source_rel_path: str
    source_code: str
    test_rel_path: str
    test_code: str


_SCENARIOS: tuple[BugScenario, ...] = (
    BugScenario(
        name="off-by-one",
        task_prompt="Fix count_inclusive in src/ranges.py so it counts both endpoints.",
        source_rel_path="src/ranges.py",
        source_code=(
            "def count_inclusive(start: int, end: int) -> int:\n"
            "    if end < start:\n"
            "        return 0\n"
            "    return end - start\n"
        ),
        test_rel_path="tests/test_ranges.py",
        test_code=(
            "from src.ranges import count_inclusive\n\n"
            "def test_count_inclusive():\n"
            "    assert count_inclusive(3, 5) == 3\n"
            "    assert count_inclusive(4, 4) == 1\n"
            "    assert count_inclusive(5, 3) == 0\n"
        ),
    ),
    BugScenario(
        name="wrong-operator",
        task_prompt="Fix add in src/calc.py so it returns the sum a + b.",
        source_rel_path="src/calc.py",
        source_code="def add(a: int, b: int) -> int:\n    return a - b\n",
        test_rel_path="tests/test_calc.py",
        test_code=(
            "from src.calc import add\n\n"
            "def test_add():\n"
            "    assert add(2, 3) == 5\n"
            "    assert add(-1, 4) == 3\n"
        ),
    ),
    BugScenario(
        name="missing-return",
        task_prompt="Fix greet in src/greet.py so it returns the greeting string.",
        source_rel_path="src/greet.py",
        source_code=(
            "def greet(name: str) -> str:\n"
            '    msg = f"Hello, {name}!"\n'
        ),
        test_rel_path="tests/test_greet.py",
        test_code=(
            "from src.greet import greet\n\n"
            "def test_greet():\n"
            '    assert greet("Ada") == "Hello, Ada!"\n'
        ),
    ),
)


def _configure_utf8() -> None:
    for stream in (sys.stdout, sys.stderr):
        if stream is not None and hasattr(stream, "reconfigure"):
            reconfigure = getattr(stream, "reconfigure", None)
            if callable(reconfigure):
                try:
                    reconfigure(encoding="utf-8", errors="replace")
                except (AttributeError, OSError, ValueError):
                    pass


def _ensure_venv_scripts_on_path() -> None:
    scripts_dir = str(Path(sys.executable).resolve().parent)
    current_path = os.environ.get("PATH", "")
    if scripts_dir not in current_path.split(os.pathsep):
        os.environ["PATH"] = f"{scripts_dir}{os.pathsep}{current_path}"


def _setup_scenario_repo(repo_dir: Path, scenario: BugScenario) -> None:
    (repo_dir / "pyproject.toml").write_text(
        '[tool.pytest.ini_options]\npythonpath = ["."]\ntestpaths = ["tests"]\n',
        encoding="utf-8",
    )
    src_path = repo_dir / scenario.source_rel_path
    src_path.parent.mkdir(parents=True, exist_ok=True)
    (src_path.parent / "__init__.py").write_text("", encoding="utf-8")
    src_path.write_text(scenario.source_code, encoding="utf-8")

    test_path = repo_dir / scenario.test_rel_path
    test_path.parent.mkdir(parents=True, exist_ok=True)
    test_path.write_text(scenario.test_code, encoding="utf-8")

    git_exe = shutil.which("git")
    if git_exe:
        for cmd in (
            [git_exe, "init", "-q"],
            [git_exe, "config", "user.email", "reliability@zerotoken.local"],
            [git_exe, "config", "user.name", "ZeroToken Reliability"],
            [git_exe, "add", "."],
            [git_exe, "commit", "-q", "-m", "init"],
        ):
            subprocess.run(cmd, cwd=repo_dir, stdin=subprocess.DEVNULL, capture_output=True)


async def _run_reliability(runs_per_bug: int = 5) -> int:
    _ensure_venv_scripts_on_path()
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
            f"Ollama daemon offline at {config.ollama.base_url}: "
            f"{health.error or 'unreachable'}."
        )
        return 0

    registry = LocalModelRegistry(client=client, rules=config.capability_profiles)
    discovery = await registry.discover_with_report(fetch_details=True)
    if not discovery.models:
        console.print("Ollama online, but no local chat-capable models are installed.")
        return 0

    coding_model = LocalModelRegistry.select_model(discovery.models, CapabilityTag.CODING)
    model_name = coding_model.name if coding_model else discovery.models[0].name

    table = Table(title=f"Tier-1 Reliability Check ({runs_per_bug} runs/bug on {model_name})")
    table.add_column("Bug", style="cyan", no_wrap=True)
    table.add_column("Passed / Runs", justify="right")
    table.add_column("Pass Rate", justify="right")
    table.add_column("Avg Attempts", justify="right")
    table.add_column("Avg Latency (s)", justify="right")

    total_passed = 0
    total_runs = 0
    total_attempts = 0
    total_latency = 0.0

    for scenario in _SCENARIOS:
        sc_passed = 0
        sc_attempts = 0
        sc_latency = 0.0
        for _ in range(runs_per_bug):
            with tempfile.TemporaryDirectory(prefix=f"zt_rel_{scenario.name}_") as tmp_dir:
                repo_dir = Path(tmp_dir)
                _setup_scenario_repo(repo_dir, scenario)
                orch = ZeroTokenOrchestrator(
                    config=config,
                    repo_root=repo_dir,
                    ollama_client=client,
                )
                res = await orch.run(
                    scenario.task_prompt,
                    tier_override="1",
                    rollback_on_failure=True,
                )
                passed = bool(res.summary and res.summary.passed)
                attempts = sum(r.attempts for r in res.subtask_results)
                duration = res.summary.duration_sec if res.summary else 0.0

                sc_passed += int(passed)
                sc_attempts += attempts
                sc_latency += duration

        total_passed += sc_passed
        total_runs += runs_per_bug
        total_attempts += sc_attempts
        total_latency += sc_latency

        table.add_row(
            scenario.name,
            f"{sc_passed} / {runs_per_bug}",
            f"{(sc_passed / runs_per_bug) * 100:.0f}%",
            f"{sc_attempts / runs_per_bug:.2f}",
            f"{sc_latency / runs_per_bug:.2f}",
        )

    table.add_section()
    table.add_row(
        "TOTAL",
        f"{total_passed} / {total_runs}",
        f"{(total_passed / total_runs) * 100:.1f}%",
        f"{total_attempts / total_runs:.2f}",
        f"{total_latency / total_runs:.2f}",
    )
    console.print(table)
    return 0


def main() -> int:
    _configure_utf8()
    return asyncio.run(_run_reliability(runs_per_bug=5))


if __name__ == "__main__":
    raise SystemExit(main())
