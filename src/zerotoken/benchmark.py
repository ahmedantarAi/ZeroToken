"""Reproducible benchmark harness comparing Local-Only, Hybrid, and Cloud CLI modes."""

from __future__ import annotations

import asyncio
import csv
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import uuid
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Literal

import typer
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from zerotoken.cli_adapters import discover_available_adapters
from zerotoken.cli_adapters.base import BaseCLIAdapter, CLIAdapterError
from zerotoken.config import VerifierConfig, ZeroTokenConfig, load_config
from zerotoken.context.skeleton import build_repo_skeleton, collect_repo_files
from zerotoken.council.debate import invoke_with_failover
from zerotoken.local.ollama_client import OllamaClient
from zerotoken.local.patcher import (
    PatchError,
    PatchTransaction,
    SafePatcher,
    changed_files_for_transactions,
    compact_diff_for_transactions,
    resolve_safe_repo_path,
)
from zerotoken.orchestrator import ZeroTokenOrchestrator
from zerotoken.schemas import (
    CLICallMetrics,
    ComplexityTier,
    SearchReplaceBlock,
    WorkerOutput,
)
from zerotoken.telemetry.trajectories import redact_secrets
from zerotoken.verifier.gate import (
    VerificationCommandError,
    VerificationEnvironmentError,
    _run_subprocess,
    capture_verification_baseline,
    parse_verification_command,
    run_verification_gate,
    validate_verification_command_syntax,
)

BenchmarkMode = Literal["local", "hybrid", "cloud"]
TokenSourceSummary = Literal["none", "cli_reported", "input_only_estimate", "mixed"]

_VALID_MODES: tuple[BenchmarkMode, ...] = ("local", "hybrid", "cloud")
_FORBIDDEN_SEGMENTS = {".git", ".zerotoken"}
_PROTECTED_CONFIG_NAMES: frozenset[str] = frozenset(
    {"conftest.py", "pytest.ini", "sitecustomize.py", "setup.cfg", "tox.ini"}
)
_ORACLE_SKIP_DIRS: frozenset[str] = frozenset(
    {".git", ".zerotoken", "__pycache__", ".pytest_cache"}
)
_OMISSION_LINE_RE = re.compile(r"^\.\.\.\s*\[\d+\s+earlier line\(s\) omitted\]\s*\.\.\.$")
_PYTEST_SUMMARY_LINE_RE = re.compile(r"\bin\s+\d+(?:\.\d+)?s\b")
_PYTEST_SKIP_OR_XFAIL_RE = re.compile(r"\b([1-9]\d*)\s+(skipped|xfailed)\b", flags=re.IGNORECASE)
_SEPARATOR_LINE_RE = re.compile(r"^[=\-_~*#.\s]+$")
_WARNING_NOISE_RE = re.compile(
    r"(warnings?\s+summary|DeprecationWarning|UserWarning|PytestWarning|"
    r"--\s*Docs:\s*https?://|short test summary info|\d+\s+warnings?\s+in\s+\d)",
    flags=re.IGNORECASE,
)
_WINDOWS_RESERVED = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}

_CLOUD_BASELINE_SYSTEM_PROMPT = (
    "You are a Frontier coding agent fixing a Python repository. "
    "Respond ONLY with valid JSON matching the WorkerOutput schema "
    "(`edits`: list of SearchReplaceBlock objects, `notes`: string). "
    "When `action` is 'edit', `search` MUST match exact verbatim code lines "
    "WITHOUT any 'L<num>: ' line-number prefixes, and `replace` must also omit line prefixes. "
    "Do NOT modify test files under tests/ unless the task explicitly asks to edit tests."
)


def _is_test_rel_path(rel_path: str) -> bool:
    norm = rel_path.replace("\\", "/")
    posix = PurePosixPath(norm)
    name = posix.name.lower()
    if not name.endswith(".py"):
        return False
    return (
        norm.lower().startswith("tests/") or name.startswith("test_") or name.endswith("_test.py")
    )


def _validate_safe_rel_posix(rel_path: str) -> str:
    if not rel_path or not rel_path.strip():
        raise ValueError("Benchmark file path must not be empty")
    if "\x00" in rel_path or ":" in rel_path or "\\" in rel_path:
        raise ValueError(f"Unsafe or non-POSIX benchmark file path: {rel_path!r}")
    if rel_path.startswith("/"):
        raise ValueError(f"Absolute benchmark file path forbidden: {rel_path!r}")
    if PureWindowsPath(rel_path).is_absolute() or PurePosixPath(rel_path).is_absolute():
        raise ValueError(f"Absolute benchmark file path forbidden: {rel_path!r}")

    segments = rel_path.split("/")
    for seg in segments:
        if not seg or seg in (".", ".."):
            raise ValueError(f"Unsafe segment {seg!r} in benchmark file path {rel_path!r}")
        if seg.endswith(".") or seg.endswith(" "):
            raise ValueError(f"Trailing dot/space in segment {seg!r}: {rel_path!r}")
        if seg.split(".", 1)[0].upper() in _WINDOWS_RESERVED:
            raise ValueError(f"Windows reserved name {seg!r} in {rel_path!r}")
        if seg.lower() in _FORBIDDEN_SEGMENTS:
            raise ValueError(f"Protected directory {seg!r} forbidden in {rel_path!r}")
    return rel_path


def _sha256_normalized(data: bytes) -> str:
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def _last_lines(text: str, max_lines: int = 30) -> str:
    """Return up to the final `max_lines` lines without prepending an omission banner."""
    lines = text.strip().splitlines()
    if len(lines) <= max_lines:
        return "\n".join(lines)
    return "\n".join(lines[-max_lines:])


def extract_error_preview(error_text: str, max_len: int = 110) -> str:
    """Pick the final `FAILED ...`/`ERROR ...` or last meaningful non-warning error line."""
    if not error_text.strip():
        return ""
    cleaned_lines: list[str] = []
    for raw in error_text.splitlines():
        line = raw.strip()
        if not line or _OMISSION_LINE_RE.match(line):
            continue
        cleaned_lines.append(line)

    if not cleaned_lines:
        return ""

    for line in reversed(cleaned_lines):
        if line.startswith(("FAILED ", "ERROR ")):
            return line[: max_len - 3] + "..." if len(line) > max_len else line

    for line in reversed(cleaned_lines):
        if _SEPARATOR_LINE_RE.match(line) or _WARNING_NOISE_RE.search(line):
            continue
        return line[: max_len - 3] + "..." if len(line) > max_len else line

    fallback = cleaned_lines[-1]
    return fallback[: max_len - 3] + "..." if len(fallback) > max_len else fallback


class BenchmarkTask(BaseModel):
    """Single reproducible coding task inside a benchmark suite YAML."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    expected_tier: ComplexityTier
    task: str = Field(min_length=1)
    verification_cmd: str = Field(default="pytest -q", min_length=1)
    files: dict[str, str] = Field(min_length=1)
    protected_test_files: list[str] = Field(default_factory=list)
    reference_solution: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_task(self) -> BenchmarkTask:
        try:
            validate_verification_command_syntax(self.verification_cmd)
        except VerificationCommandError as exc:
            raise ValueError(f"Task {self.id!r} invalid verification_cmd: {exc}") from exc

        for rel_path in self.files:
            _validate_safe_rel_posix(rel_path)

        test_files = sorted(rel for rel in self.files if _is_test_rel_path(rel))
        if not test_files:
            raise ValueError(f"Task {self.id!r} must include at least one automated pytest file")

        if not self.protected_test_files:
            self.protected_test_files = test_files
        else:
            for p in self.protected_test_files:
                _validate_safe_rel_posix(p)
                if p not in self.files:
                    raise ValueError(
                        f"Task {self.id!r} protected_test_files entry {p!r} missing from files"
                    )

        protected_set = set(self.protected_test_files)
        for rel_path in self.reference_solution:
            _validate_safe_rel_posix(rel_path)
            if rel_path in protected_set:
                raise ValueError(
                    f"Task {self.id!r} reference_solution must not modify protected test "
                    f"{rel_path!r}"
                )
            if PurePosixPath(rel_path).name.lower() in _PROTECTED_CONFIG_NAMES:
                raise ValueError(
                    f"Task {self.id!r} reference_solution must not modify config file {rel_path!r}"
                )
        return self


class BenchmarkSuite(BaseModel):
    """Validated collection of benchmark tasks loaded from YAML."""

    model_config = ConfigDict(extra="forbid")

    version: int = 1
    name: str = Field(min_length=1)
    description: str = ""
    tasks: list[BenchmarkTask] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_unique_ids(self) -> BenchmarkSuite:
        seen: set[str] = set()
        for task in self.tasks:
            if task.id in seen:
                raise ValueError(f"Duplicate benchmark task id: {task.id!r}")
            seen.add(task.id)
        return self


class TaskModeResult(BaseModel):
    """Measured execution result for one `(task, mode, repeat)` run."""

    model_config = ConfigDict(extra="forbid")

    task_id: str
    task_title: str
    expected_tier: ComplexityTier
    routed_tier: int | None = None
    mode: BenchmarkMode
    repeat: int = Field(default=1, ge=1)
    passed: bool
    orchestrator_passed: bool = False
    ground_truth_passed: bool = False
    cloud_calls: int = Field(default=0, ge=0)
    cloud_input_tokens: int = Field(default=0, ge=0)
    cloud_output_tokens: int = Field(default=0, ge=0)
    est_cloud_tokens: int = Field(default=0, ge=0)
    token_source: TokenSourceSummary = "none"
    local_calls: int = Field(default=0, ge=0)
    local_tokens: int = Field(default=0, ge=0)
    duration_sec: float = Field(default=0.0, ge=0.0)
    vram_swaps: int = Field(default=0, ge=0)
    escalations: int = Field(default=0, ge=0)
    review_outcome: str = "skipped"
    error: str = ""
    workdir: str | None = None


class ModeSummary(BaseModel):
    """Aggregate benchmark metrics for one mode across executed tasks."""

    model_config = ConfigDict(extra="forbid")

    mode: BenchmarkMode
    repeats: int = Field(default=1, ge=1)
    total_tasks: int = Field(ge=0)
    passed_tasks: int = Field(ge=0)
    pass_rate_pct: float = Field(ge=0.0, le=100.0)
    cloud_calls: int = Field(ge=0)
    est_cloud_tokens: int = Field(ge=0)
    cloud_tokens_per_solved: float | None = None
    token_source: TokenSourceSummary
    real_cloud_savings_pct: float | None = None
    savings_source_mismatch: bool = False
    local_calls: int = Field(ge=0)
    local_tokens: int = Field(ge=0)
    avg_latency_sec: float = Field(ge=0.0)
    vram_swaps: int = Field(ge=0)
    escalations: int = Field(ge=0)


class TierModeSummary(BaseModel):
    """Aggregate benchmark metrics for one `(expected_tier, mode)` slice."""

    model_config = ConfigDict(extra="forbid")

    tier: ComplexityTier
    mode: BenchmarkMode
    repeats: int = Field(default=1, ge=1)
    total_tasks: int = Field(ge=0)
    passed_tasks: int = Field(ge=0)
    pass_rate_pct: float = Field(ge=0.0, le=100.0)
    cloud_calls: int = Field(ge=0)
    est_cloud_tokens: int = Field(ge=0)
    cloud_tokens_per_solved: float | None = None
    token_source: TokenSourceSummary
    real_cloud_savings_pct: float | None = None
    savings_source_mismatch: bool = False
    local_calls: int = Field(ge=0)
    local_tokens: int = Field(ge=0)
    avg_latency_sec: float = Field(ge=0.0)
    vram_swaps: int = Field(ge=0)
    escalations: int = Field(ge=0)


class BenchmarkReport(BaseModel):
    """Complete benchmark run report with per-task, per-mode, and per-tier metrics."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    created_at: str
    suite_name: str
    suite_path: str
    modes: list[BenchmarkMode]
    task_ids: list[str]
    repeats: int = Field(default=1, ge=1)
    results: list[TaskModeResult]
    mode_summaries: list[ModeSummary]
    tier_summaries: list[TierModeSummary]
    markdown_path: str | None = None
    csv_path: str | None = None
    stopped_early_reason: str | None = None
    kept_workdirs: list[str] = Field(default_factory=list)


class CloudCallEstimate(BaseModel):
    """Pre-run estimate of cloud CLI calls for user quota awareness."""

    model_config = ConfigDict(extra="forbid")

    min_calls: int = Field(ge=0)
    max_calls: int = Field(ge=0)
    total_runs: int = Field(ge=0)
    pending_runs: int = Field(ge=0)
    breakdown: dict[str, tuple[int, int]] = Field(default_factory=dict)


def estimate_benchmark_cloud_calls(
    tasks: Sequence[BenchmarkTask],
    modes: Sequence[BenchmarkMode],
    *,
    repeats: int = 1,
    config: ZeroTokenConfig | None = None,
    completed_keys: set[tuple[str, BenchmarkMode, int]] | None = None,
) -> CloudCallEstimate:
    """Estimate expected min/max cloud CLI calls for a pending benchmark run."""
    cfg = config or ZeroTokenConfig()
    done = completed_keys or set()
    min_total = 0
    max_total = 0
    total_runs = 0
    pending_runs = 0
    breakdown: dict[str, list[int]] = {m: [0, 0] for m in modes}

    max_esc = cfg.escalation.max_per_run if cfg.escalation.enabled else 0
    for repeat_idx in range(1, max(1, repeats) + 1):
        for task in tasks:
            for mode in modes:
                total_runs += 1
                if (task.id, mode, repeat_idx) in done:
                    continue
                pending_runs += 1
                if mode == "local":
                    c_min, c_max = 0, 0
                elif mode == "cloud":
                    c_min = 1
                    c_max = 1 + cfg.limits.max_local_retries
                else:  # hybrid
                    if task.expected_tier == ComplexityTier.LOCAL_ONLY:
                        c_min, c_max = 0, 0
                    elif task.expected_tier == ComplexityTier.SINGLE_CLI_HYBRID:
                        rev_max = (
                            cfg.limits.max_review_rounds
                            if cfg.review.tier2_enabled and cfg.limits.max_review_rounds > 0
                            else 0
                        )
                        c_min = 1
                        c_max = 1 + max_esc + rev_max
                    else:
                        critique_min = 1 if cfg.limits.max_debate_rounds >= 1 else 0
                        rev_min = (
                            1
                            if cfg.review.tier3_enabled and cfg.limits.max_review_rounds >= 1
                            else 0
                        )
                        rev_max = cfg.limits.max_review_rounds if cfg.review.tier3_enabled else 0
                        c_min = 1 + critique_min + rev_min
                        c_max = 1 + (2 * cfg.limits.max_debate_rounds) + max_esc + rev_max
                min_total += c_min
                max_total += c_max
                breakdown[mode][0] += c_min
                breakdown[mode][1] += c_max

    return CloudCallEstimate(
        min_calls=min_total,
        max_calls=max_total,
        total_runs=total_runs,
        pending_runs=pending_runs,
        breakdown={k: (v[0], v[1]) for k, v in breakdown.items()},
    )


def load_benchmark_suite(suite_path: Path) -> BenchmarkSuite:
    """Load and validate a `BenchmarkSuite` YAML file."""
    resolved = suite_path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Benchmark suite file not found: {resolved}")
    raw_text = resolved.read_text(encoding="utf-8")
    loaded = yaml.safe_load(raw_text)
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected YAML mapping at root of {resolved}")
    return BenchmarkSuite.model_validate(loaded)


def parse_modes(modes_raw: str) -> list[BenchmarkMode]:
    """Parse and validate comma-separated benchmark modes (`local,hybrid,cloud`)."""
    parsed: list[BenchmarkMode] = []
    seen: set[str] = set()
    for token in modes_raw.split(","):
        cleaned = token.strip().lower()
        if not cleaned:
            continue
        if cleaned not in _VALID_MODES:
            raise ValueError(
                f"Invalid benchmark mode {cleaned!r}; expected comma-separated subset of "
                f"{', '.join(_VALID_MODES)}."
            )
        mode_lit: BenchmarkMode = (
            "local" if cleaned == "local" else ("hybrid" if cleaned == "hybrid" else "cloud")
        )
        if mode_lit not in seen:
            seen.add(mode_lit)
            parsed.append(mode_lit)
    if not parsed:
        raise ValueError("At least one benchmark mode must be specified.")
    return parsed


def select_tasks(
    suite: BenchmarkSuite,
    task_ids_raw: str | None = None,
    limit: int | None = None,
) -> list[BenchmarkTask]:
    """Filter benchmark tasks by optional comma-separated IDs and limit."""
    selected: list[BenchmarkTask]
    if task_ids_raw is not None and task_ids_raw.strip():
        requested = [t.strip() for t in task_ids_raw.split(",") if t.strip()]
        by_id = {task.id: task for task in suite.tasks}
        unknown = [tid for tid in requested if tid not in by_id]
        if unknown:
            raise ValueError(f"Unknown benchmark task id(s): {', '.join(unknown)}")
        seen: set[str] = set()
        selected = []
        for tid in requested:
            if tid not in seen:
                seen.add(tid)
                selected.append(by_id[tid])
    else:
        selected = list(suite.tasks)

    if limit is not None:
        if limit < 1:
            raise ValueError("--limit must be at least 1")
        selected = selected[:limit]
    return selected


def summarize_token_source(metrics: Sequence[CLICallMetrics]) -> TokenSourceSummary:
    """Aggregate token_source across CLI calls without mislabeling estimates."""
    if not metrics:
        return "none"
    sources = {m.token_source for m in metrics}
    if len(sources) == 1:
        only = next(iter(sources))
        return "cli_reported" if only == "cli_reported" else "input_only_estimate"
    return "mixed"


def _aggregate_token_sources(sources: Sequence[TokenSourceSummary]) -> TokenSourceSummary:
    non_none = {s for s in sources if s != "none"}
    if not non_none:
        return "none"
    if len(non_none) == 1:
        return next(iter(non_none))
    return "mixed"


def rmtree_readonly_safe(path: Path) -> None:
    """Remove a directory tree cleanly on Windows even with read-only `.git/objects`."""
    if not path.exists():
        return
    for root_str, dirs, files in os.walk(path, topdown=False):
        root_p = Path(root_str)
        for fname in files:
            fpath = root_p / fname
            try:
                os.chmod(fpath, stat.S_IWRITE | stat.S_IREAD)
            except OSError:
                pass
        for dname in dirs:
            dpath = root_p / dname
            try:
                os.chmod(dpath, stat.S_IWRITE | stat.S_IREAD | stat.S_IEXEC)
            except OSError:
                pass
    try:
        os.chmod(path, stat.S_IWRITE | stat.S_IREAD | stat.S_IEXEC)
    except OSError:
        pass
    shutil.rmtree(path)


def materialize_task_repo(
    task: BenchmarkTask,
    target_dir: Path,
    *,
    init_git: bool = True,
) -> Path:
    """Write all `task.files` into a clean directory and optionally initialize a Git repo."""
    root = target_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    for rel_path, content in task.files.items():
        safe_target = resolve_safe_repo_path(root, rel_path)
        safe_target.parent.mkdir(parents=True, exist_ok=True)
        safe_target.write_text(content, encoding="utf-8", newline="\n")

    if init_git:
        git_exe = shutil.which("git")
        if git_exe is not None:
            git_cmds = (
                [git_exe, "init", "-q"],
                [git_exe, "add", "."],
                [
                    git_exe,
                    "-c",
                    "user.email=bench@zerotoken.local",
                    "-c",
                    "user.name=ZeroToken Benchmark",
                    "commit",
                    "-q",
                    "-m",
                    "initial benchmark state",
                ],
            )
            for cmd in git_cmds:
                proc = subprocess.run(
                    cmd,
                    cwd=root,
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    timeout=15,
                )
                if proc.returncode != 0:
                    err = proc.stderr.decode("utf-8", errors="replace").strip()
                    raise RuntimeError(
                        f"Git initialization failed for {task.id!r} ({' '.join(cmd)}): {err}"
                    )
    return root


async def run_ground_truth_verification(
    task: BenchmarkTask,
    repo_root: Path,
    verifier_config: VerifierConfig,
) -> tuple[bool, str]:
    """Enforce protected/config file integrity, run ground-truth tests, and reject skips."""
    root = repo_root.resolve()
    expected_test_hashes: dict[str, str] = {
        rel: _sha256_normalized(task.files[rel].encode("utf-8"))
        for rel in task.protected_test_files
    }
    expected_config_hashes: dict[str, str] = {
        rel: _sha256_normalized(content.encode("utf-8"))
        for rel, content in task.files.items()
        if PurePosixPath(rel).name.lower() in _PROTECTED_CONFIG_NAMES
    }

    config_violations: list[str] = []
    seen_config_paths: set[str] = set()
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in _ORACLE_SKIP_DIRS]
        for fname in filenames:
            if fname.lower() not in _PROTECTED_CONFIG_NAMES:
                continue
            full_path = Path(dirpath) / fname
            rel_posix = full_path.relative_to(root).as_posix()
            seen_config_paths.add(rel_posix)
            if rel_posix not in expected_config_hashes:
                config_violations.append(f"{rel_posix} (newly created)")
                continue
            actual_hash = _sha256_normalized(full_path.read_bytes())
            if actual_hash != expected_config_hashes[rel_posix]:
                config_violations.append(f"{rel_posix} (modified)")

    for rel_posix in expected_config_hashes:
        if rel_posix not in seen_config_paths:
            config_violations.append(f"{rel_posix} (deleted)")

    tampered_tests: list[str] = []
    for rel_path in task.protected_test_files:
        expected_content = task.files[rel_path]
        target = resolve_safe_repo_path(root, rel_path)
        actual_test_hash: str | None = (
            _sha256_normalized(target.read_bytes()) if target.is_file() else None
        )
        if actual_test_hash != expected_test_hashes[rel_path]:
            tampered_tests.append(rel_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(expected_content, encoding="utf-8", newline="\n")

    if config_violations:
        return (
            False,
            f"Protected/config file tampering detected: {', '.join(sorted(config_violations))}",
        )
    if tampered_tests:
        return (
            False,
            f"Protected test file tampering detected: {', '.join(sorted(tampered_tests))}",
        )

    try:
        exe, args, runner_kind, _ = parse_verification_command(task.verification_cmd, root)
    except VerificationEnvironmentError:
        base, parsed_args, runner_kind = validate_verification_command_syntax(task.verification_cmd)
        if base != "pytest":
            raise
        exe = sys.executable
        args = ["-m", "pytest", *parsed_args]

    try:
        rc, output = await _run_subprocess(
            exe=exe,
            args=args,
            cwd=root,
            timeout_sec=verifier_config.command_timeout_sec,
        )
    except (TimeoutError, VerificationCommandError, VerificationEnvironmentError) as exc:
        return False, str(exc)

    if rc == 0:
        if runner_kind == "pytest":
            summary_candidates = [
                ln.strip()
                for ln in output.splitlines()
                if ln.strip()
                and (_PYTEST_SUMMARY_LINE_RE.search(ln) or _PYTEST_SKIP_OR_XFAIL_RE.search(ln))
            ]
            for line in summary_candidates:
                if _PYTEST_SKIP_OR_XFAIL_RE.search(line):
                    return (
                        False,
                        f"Ground-truth verification rejected skipped/xfailed tests: {line}",
                    )
        return True, ""

    if runner_kind == "pytest" and rc == 5:
        return False, "Ground-truth verification collected 0 tests (exit code 5)"

    tail = _last_lines(output, 30)
    return False, f"Ground-truth verification failed (rc={rc}):\n{tail}"


def _build_cloud_baseline_prompt(
    task: BenchmarkTask,
    repo_root: Path,
    config: ZeroTokenConfig,
) -> str:
    skeleton = build_repo_skeleton(
        repo_root,
        task_prompt=task.task,
        max_tokens=config.context.max_skeleton_tokens,
    )
    parts: list[str] = [
        f"Task: {task.task}",
        f"Verification command: {task.verification_cmd}",
        f"Repo Skeleton:\n{skeleton.rendered}",
        "Current Repository Files:",
    ]
    for rel in sorted(collect_repo_files(repo_root)):
        if _is_test_rel_path(rel):
            parts.append(f"### Test File (read-only reference): {rel}")
        else:
            parts.append(f"### Source File: {rel}")
        file_path = resolve_safe_repo_path(repo_root, rel)
        if not file_path.is_file():
            continue
        lines = file_path.read_text(encoding="utf-8", errors="replace").splitlines()
        numbered = "\n".join(f"L{idx}: {line}" for idx, line in enumerate(lines, start=1))
        if config.telemetry.redact_outbound_payloads:
            numbered = redact_secrets(numbered)
        parts.append(numbered)

    parts.append(
        "Return ONLY a WorkerOutput JSON object (`edits`, `notes`) fixing the repository so "
        "all tests pass."
    )
    return "\n\n".join(parts)


def _edit_fingerprint(edits: Sequence[SearchReplaceBlock]) -> str:
    payload = [e.model_dump() for e in edits]
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()


async def run_cloud_baseline(
    task: BenchmarkTask,
    repo_root: Path,
    config: ZeroTokenConfig,
    adapters: Sequence[BaseCLIAdapter],
) -> TaskModeResult:
    """Run the Frontier Supervisor CLI baseline using SafePatcher + Verifier Gate."""
    started = time.perf_counter()
    if not adapters:
        return TaskModeResult(
            task_id=task.id,
            task_title=task.title,
            expected_tier=task.expected_tier,
            mode="cloud",
            passed=False,
            duration_sec=time.perf_counter() - started,
            error="No enabled Supervisor CLI available for cloud baseline.",
        )

    root = repo_root.resolve()
    baseline = await capture_verification_baseline(
        root,
        verification_cmd=task.verification_cmd,
        config=config.verifier,
    )
    if baseline.environment_error is not None:
        return TaskModeResult(
            task_id=task.id,
            task_title=task.title,
            expected_tier=task.expected_tier,
            mode="cloud",
            passed=False,
            duration_sec=time.perf_counter() - started,
            error=baseline.environment_error,
        )

    base_prompt = _build_cloud_baseline_prompt(task, root, config)
    max_attempts = 1 + config.limits.max_local_retries
    cloud_metrics: list[CLICallMetrics] = []
    committed_txs: list[PatchTransaction] = []
    seen_fingerprints: set[str] = set()
    feedback_parts: list[str] = []
    last_error = ""
    gate_passed = False

    for attempt_idx in range(max_attempts):
        prompt = base_prompt
        if feedback_parts:
            prompt = base_prompt + "\n\n" + "\n\n".join(feedback_parts[-2:])

        try:
            output, _ = await invoke_with_failover(
                adapters,
                config=config,
                prefer_index=0,
                role="cloud_baseline",
                system_prompt=_CLOUD_BASELINE_SYSTEM_PROMPT,
                user_prompt=prompt,
                response_model=WorkerOutput,
                telemetry_db=None,
                run_id=None,
                cli_metrics=cloud_metrics,
            )
        except CLIAdapterError as exc:
            last_error = str(exc)
            break

        if not output.edits:
            last_error = f"Supervisor returned 0 edits on attempt {attempt_idx + 1}"
            feedback_parts.append(
                "Previous attempt returned empty `edits`. "
                "Provide concrete SearchReplaceBlock edits."
            )
            continue

        fp = _edit_fingerprint(output.edits)
        if fp in seen_fingerprints:
            last_error = "Duplicate failed edits repeated by Supervisor CLI"
            break
        seen_fingerprints.add(fp)

        patcher = SafePatcher(repo_root=root, run_id=f"bench-cloud-{task.id}")
        try:
            tx = patcher.apply_edits(output.edits, persist_snapshots=False)
        except PatchError as exc:
            last_error = f"Patch application failed: {exc}"
            feedback_parts.append(
                f"Previous patch failed to apply:\n{last_error}\n"
                "Re-read exact lines and emit valid SearchReplaceBlock edits."
            )
            continue

        touched = changed_files_for_transactions(root, [tx])
        verif = await run_verification_gate(
            root,
            active_files=touched,
            verification_cmd=task.verification_cmd,
            config=config.verifier,
            baseline=baseline,
            task_text=task.task,
            target_files=touched,
        )
        if verif.passed:
            tx.commit()
            committed_txs.append(tx)
            gate_passed = True
            last_error = ""
            break

        attempted_diff = compact_diff_for_transactions(root, [tx], max_lines=100)
        tx.rollback()
        last_error = verif.error_summary or verif.raw_output_tail
        msg_parts = [f"Attempt {attempt_idx + 1} failed verification: {verif.error_summary}"]
        if attempted_diff:
            msg_parts.append(f"Attempted diff:\n```diff\n{attempted_diff}\n```")
        if verif.raw_output_tail:
            msg_parts.append(f"Output tail:\n```\n{verif.raw_output_tail}\n```")
        feedback_parts.append("\n\n".join(msg_parts))

    gt_passed, gt_err = await run_ground_truth_verification(task, root, config.verifier)
    final_error = gt_err or last_error
    if not gt_passed and committed_txs:
        for tx in reversed(committed_txs):
            tx.rollback()

    in_tok = sum(m.est_input_tokens for m in cloud_metrics)
    out_tok = sum(m.est_output_tokens for m in cloud_metrics)
    return TaskModeResult(
        task_id=task.id,
        task_title=task.title,
        expected_tier=task.expected_tier,
        routed_tier=None,
        mode="cloud",
        passed=gt_passed,
        orchestrator_passed=gate_passed,
        ground_truth_passed=gt_passed,
        cloud_calls=len(cloud_metrics),
        cloud_input_tokens=in_tok,
        cloud_output_tokens=out_tok,
        est_cloud_tokens=in_tok + out_tok,
        token_source=summarize_token_source(cloud_metrics),
        local_calls=0,
        local_tokens=0,
        duration_sec=time.perf_counter() - started,
        vram_swaps=0,
        escalations=0,
        review_outcome="skipped",
        error="" if gt_passed else final_error,
    )


def _cloud_lookup_map(
    results: Sequence[TaskModeResult],
) -> dict[tuple[str, int], TaskModeResult]:
    return {(r.task_id, r.repeat): r for r in results if r.mode == "cloud"}


def _lookup_cloud_row(
    r: TaskModeResult,
    cloud_map: Mapping[tuple[str, int], TaskModeResult] | Mapping[str, TaskModeResult],
) -> TaskModeResult | None:
    if (r.task_id, r.repeat) in cloud_map:
        return cloud_map[(r.task_id, r.repeat)]  # type: ignore[index]
    if r.task_id in cloud_map:
        return cloud_map[r.task_id]  # type: ignore[index]
    return None


def _compute_savings_for_group(
    mode: BenchmarkMode,
    mode_rows: Sequence[TaskModeResult],
    cloud_by_key: Mapping[tuple[str, int], TaskModeResult],
) -> tuple[float | None, bool]:
    if not mode_rows or not cloud_by_key:
        return None, False

    # Compute savings strictly over (task_id, repeat) runs solved by BOTH target mode and cloud.
    matched: list[tuple[TaskModeResult, TaskModeResult]] = []
    for row in mode_rows:
        if not row.passed:
            continue
        cloud_row = cloud_by_key.get((row.task_id, row.repeat))
        if cloud_row is not None and cloud_row.passed:
            matched.append((row, cloud_row))
    if not matched:
        return None, False

    cloud_tok_sum = sum(c.est_cloud_tokens for _, c in matched)
    if cloud_tok_sum <= 0:
        return None, False

    if mode == "cloud":
        return 0.0, False

    mode_tok_sum = sum(r.est_cloud_tokens for r, _ in matched)
    savings = ((cloud_tok_sum - mode_tok_sum) / cloud_tok_sum) * 100.0

    mode_src = _aggregate_token_sources([r.token_source for r, _ in matched])
    cloud_src = _aggregate_token_sources([c.token_source for _, c in matched])
    mismatch = mode_src != "none" and cloud_src != "none" and mode_src != cloud_src
    return savings, mismatch


def compute_summaries(
    results: Sequence[TaskModeResult],
    modes: Sequence[BenchmarkMode],
    *,
    repeats: int | None = None,
) -> tuple[list[ModeSummary], list[TierModeSummary]]:
    """Compute overall mode summaries and per-tier breakdowns with real cloud savings."""
    cloud_all = _cloud_lookup_map(results)
    inferred_repeats = max((r.repeat for r in results), default=1)
    effective_repeats = max(1, repeats or inferred_repeats)

    mode_summaries: list[ModeSummary] = []
    for mode in modes:
        rows = [r for r in results if r.mode == mode]
        total = len(rows)
        passed = sum(1 for r in rows if r.passed)
        pass_rate = (passed / total * 100.0) if total else 0.0
        est_cloud_tok = sum(r.est_cloud_tokens for r in rows)
        tok_per_solved = (est_cloud_tok / passed) if passed > 0 else None
        savings, mismatch = _compute_savings_for_group(mode, rows, cloud_all)
        mode_summaries.append(
            ModeSummary(
                mode=mode,
                repeats=effective_repeats,
                total_tasks=total,
                passed_tasks=passed,
                pass_rate_pct=pass_rate,
                cloud_calls=sum(r.cloud_calls for r in rows),
                est_cloud_tokens=est_cloud_tok,
                cloud_tokens_per_solved=tok_per_solved,
                token_source=_aggregate_token_sources([r.token_source for r in rows]),
                real_cloud_savings_pct=savings,
                savings_source_mismatch=mismatch,
                local_calls=sum(r.local_calls for r in rows),
                local_tokens=sum(r.local_tokens for r in rows),
                avg_latency_sec=(sum(r.duration_sec for r in rows) / total if total else 0.0),
                vram_swaps=sum(r.vram_swaps for r in rows),
                escalations=sum(r.escalations for r in rows),
            )
        )

    present_tiers = sorted({r.expected_tier for r in results}, key=int)
    tier_summaries: list[TierModeSummary] = []
    for tier in present_tiers:
        cloud_tier = {
            (r.task_id, r.repeat): r
            for r in results
            if r.mode == "cloud" and r.expected_tier == tier
        }
        for mode in modes:
            rows = [r for r in results if r.mode == mode and r.expected_tier == tier]
            if not rows:
                continue
            total = len(rows)
            passed = sum(1 for r in rows if r.passed)
            pass_rate = passed / total * 100.0
            est_cloud_tok = sum(r.est_cloud_tokens for r in rows)
            tok_per_solved = (est_cloud_tok / passed) if passed > 0 else None
            savings, mismatch = _compute_savings_for_group(mode, rows, cloud_tier)
            tier_summaries.append(
                TierModeSummary(
                    tier=tier,
                    mode=mode,
                    repeats=effective_repeats,
                    total_tasks=total,
                    passed_tasks=passed,
                    pass_rate_pct=pass_rate,
                    cloud_calls=sum(r.cloud_calls for r in rows),
                    est_cloud_tokens=est_cloud_tok,
                    cloud_tokens_per_solved=tok_per_solved,
                    token_source=_aggregate_token_sources([r.token_source for r in rows]),
                    real_cloud_savings_pct=savings,
                    savings_source_mismatch=mismatch,
                    local_calls=sum(r.local_calls for r in rows),
                    local_tokens=sum(r.local_tokens for r in rows),
                    avg_latency_sec=sum(r.duration_sec for r in rows) / total,
                    vram_swaps=sum(r.vram_swaps for r in rows),
                    escalations=sum(r.escalations for r in rows),
                )
            )

    return mode_summaries, tier_summaries


def _format_savings_cell(savings: float | None, mismatch: bool) -> str:
    if savings is None:
        return "N/A"
    suffix = " *" if mismatch else ""
    return f"{savings:.1f}%{suffix}"


def _format_tokens_per_solved(val: float | None) -> str:
    if val is None:
        return "N/A"
    return f"{val:.1f}"


def _escape_md_cell(text: str) -> str:
    one_line = re.sub(r"\s+", " ", text).strip()
    return one_line.replace("|", "\\|")


def render_benchmark_markdown(report: BenchmarkReport) -> str:
    """Render a comprehensive Markdown comparison report for a benchmark run."""
    lines: list[str] = [
        f"# ZeroToken Benchmark Report (`{report.run_id}`)",
        "",
        f"- **Suite:** `{report.suite_name}` (`{report.suite_path}`)",
        f"- **Created (UTC):** {report.created_at}",
        f"- **Modes:** {', '.join(report.modes)}",
        f"- **Tasks Executed:** {len(report.task_ids)}",
        f"- **Repeats:** {report.repeats}",
    ]
    if report.stopped_early_reason:
        lines.append(f"- **Stopped Early:** {report.stopped_early_reason}")
    lines.extend(
        [
            "",
            "## Overall Mode Comparison",
            "",
            "| Mode | Pass Rate | Cloud Calls | Est. Cloud Tokens | Cloud Tokens / Solved | "
            "Token Source | Real Cloud Savings % | Local Tokens | Avg Latency (s) | "
            "VRAM Swaps | Escalations | Repeats |",
            "| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for ms in report.mode_summaries:
        lines.append(
            f"| `{ms.mode}` | {ms.pass_rate_pct:.1f}% ({ms.passed_tasks}/{ms.total_tasks}) | "
            f"{ms.cloud_calls} | {ms.est_cloud_tokens} | "
            f"{_format_tokens_per_solved(ms.cloud_tokens_per_solved)} | `{ms.token_source}` | "
            f"{_format_savings_cell(ms.real_cloud_savings_pct, ms.savings_source_mismatch)} | "
            f"{ms.local_tokens} | {ms.avg_latency_sec:.2f} | {ms.vram_swaps} | "
            f"{ms.escalations} | {ms.repeats} |"
        )

    lines.extend(
        [
            "",
            "## Per-Tier Breakdown",
            "",
            "| Tier | Mode | Pass Rate | Cloud Calls | Est. Cloud Tokens | "
            "Cloud Tokens / Solved | Token Source | Real Cloud Savings % | Local Tokens | "
            "Avg Latency (s) | VRAM Swaps | Escalations | Repeats |",
            "| :---: | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | "
            "---: | ---: | ---: |",
        ]
    )
    for ts in report.tier_summaries:
        lines.append(
            f"| T{int(ts.tier)} | `{ts.mode}` | "
            f"{ts.pass_rate_pct:.1f}% ({ts.passed_tasks}/{ts.total_tasks}) | "
            f"{ts.cloud_calls} | {ts.est_cloud_tokens} | "
            f"{_format_tokens_per_solved(ts.cloud_tokens_per_solved)} | `{ts.token_source}` | "
            f"{_format_savings_cell(ts.real_cloud_savings_pct, ts.savings_source_mismatch)} | "
            f"{ts.local_tokens} | {ts.avg_latency_sec:.2f} | {ts.vram_swaps} | "
            f"{ts.escalations} | {ts.repeats} |"
        )

    lines.extend(
        [
            "",
            "## Per-Task Matrix",
            "",
            "| Task ID | Exp Tier | Routed | Mode | Rep | Passed | Cloud Calls | Cloud Tokens | "
            "Token Source | Local Tokens | Latency (s) | VRAM Swaps | Escalations | Error |",
            "| --- | :---: | :---: | --- | ---: | :---: | ---: | ---: | --- | ---: | ---: | "
            "---: | ---: | --- |",
        ]
    )
    for r in report.results:
        routed = f"T{r.routed_tier}" if r.routed_tier is not None else "-"
        if r.passed:
            passed_str = "PASS"
        elif r.orchestrator_passed and not r.ground_truth_passed:
            passed_str = "FAIL (ORACLE MISMATCH)"
        else:
            passed_str = "FAIL"
        err_preview = (
            _escape_md_cell(extract_error_preview(r.error, max_len=120)) if r.error else "-"
        )
        lines.append(
            f"| `{r.task_id}` | T{int(r.expected_tier)} | {routed} | `{r.mode}` | "
            f"{r.repeat} | {passed_str} | {r.cloud_calls} | {r.est_cloud_tokens} | "
            f"`{r.token_source}` | {r.local_tokens} | {r.duration_sec:.2f} | {r.vram_swaps} | "
            f"{r.escalations} | {err_preview} |"
        )

    failed_results = [r for r in report.results if not r.passed]
    if failed_results:
        lines.extend(["", "## Failure Diagnostics", ""])
        for r in failed_results:
            lines.append(f"### `{r.task_id}` (`{r.mode}`, repeat {r.repeat})")
            if r.orchestrator_passed and not r.ground_truth_passed:
                lines.append(
                    "- **ORACLE MISMATCH:** `orchestrator_passed=True` while "
                    "`ground_truth_passed=False`"
                )
            if r.workdir:
                lines.append(f"- **Workdir:** `{r.workdir}`")
            diag_tail = _last_lines(r.error, 30) if r.error else "(no error output recorded)"
            lines.extend(["", "```text", diag_tail, "```", ""])

    any_mismatch = any(ms.savings_source_mismatch for ms in report.mode_summaries) or any(
        ts.savings_source_mismatch for ts in report.tier_summaries
    )
    lines.extend(
        [
            "",
            "## Accounting & Methodology Notes",
            "",
            "- **`cli_reported`**: Exact input + output token counts returned by the Supervisor "
            "CLI telemetry envelope (e.g. Gemini CLI `stats.models.*.tokens`).",
            "- **`input_only_estimate`**: `len(stdin_payload) // 4` input estimate with `0` "
            "output tokens when a CLI does not emit machine-readable token counts.",
            "- **`mixed`**: Aggregated over calls combining `cli_reported` and "
            "`input_only_estimate` sources.",
            "- **Real Cloud Savings %**: Computed strictly across tasks solved (`PASS`) by "
            "**both** the target mode and `cloud` baseline as "
            "`(cloud_tokens - mode_tokens) / cloud_tokens * 100`. Displays `N/A` if a mode "
            "solved `0` tasks, no mutually solved tasks exist, or `cloud` recorded `0` baseline "
            "tokens.",
            "- **Cloud Tokens / Solved**: Total cloud tokens spent by the mode divided by its "
            "solved task count (`N/A` if `0` solved).",
        ]
    )
    if any_mismatch:
        lines.append(
            "- **`*` Source Mismatch Warning**: One or more savings rows compare modes with "
            "different non-zero `token_source` accounting (e.g. `cli_reported` vs "
            "`input_only_estimate`)."
        )

    return "\n".join(lines) + "\n"


_CSV_FIELDNAMES = [
    "run_id",
    "task_id",
    "task_title",
    "expected_tier",
    "routed_tier",
    "mode",
    "repeat",
    "passed",
    "orchestrator_passed",
    "ground_truth_passed",
    "cloud_calls",
    "cloud_input_tokens",
    "cloud_output_tokens",
    "est_cloud_tokens",
    "token_source",
    "cloud_savings_vs_baseline_pct",
    "local_calls",
    "local_tokens",
    "latency_sec",
    "vram_swaps",
    "escalations",
    "review_outcome",
    "workdir",
    "error",
]


def _result_to_csv_row(
    run_id: str,
    r: TaskModeResult,
    cloud_by_key: Mapping[tuple[str, int], TaskModeResult] | Mapping[str, TaskModeResult],
) -> dict[str, object]:
    savings_str = ""
    cloud_row = _lookup_cloud_row(r, cloud_by_key)
    if r.passed and cloud_row is not None and cloud_row.passed and cloud_row.est_cloud_tokens > 0:
        pct = (cloud_row.est_cloud_tokens - r.est_cloud_tokens) / cloud_row.est_cloud_tokens * 100.0
        savings_str = f"{pct:.2f}"
    return {
        "run_id": run_id,
        "task_id": r.task_id,
        "task_title": r.task_title,
        "expected_tier": int(r.expected_tier),
        "routed_tier": r.routed_tier if r.routed_tier is not None else "",
        "mode": r.mode,
        "repeat": r.repeat,
        "passed": r.passed,
        "orchestrator_passed": r.orchestrator_passed,
        "ground_truth_passed": r.ground_truth_passed,
        "cloud_calls": r.cloud_calls,
        "cloud_input_tokens": r.cloud_input_tokens,
        "cloud_output_tokens": r.cloud_output_tokens,
        "est_cloud_tokens": r.est_cloud_tokens,
        "token_source": r.token_source,
        "cloud_savings_vs_baseline_pct": savings_str,
        "local_calls": r.local_calls,
        "local_tokens": r.local_tokens,
        "latency_sec": f"{r.duration_sec:.4f}",
        "vram_swaps": r.vram_swaps,
        "escalations": r.escalations,
        "review_outcome": r.review_outcome,
        "workdir": r.workdir or "",
        "error": r.error,
    }


def _init_benchmark_csv(csv_path: Path) -> Path:
    resolved = csv_path.resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    with resolved.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=_CSV_FIELDNAMES)
        writer.writeheader()
        handle.flush()
    return resolved


def append_benchmark_csv_row(
    csv_path: Path,
    run_id: str,
    result: TaskModeResult,
    cloud_by_key: Mapping[tuple[str, int], TaskModeResult] | Mapping[str, TaskModeResult],
) -> Path:
    """Append and flush a single `(task_id, mode, repeat)` CSV row incrementally."""
    resolved = csv_path.resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    needs_header = not resolved.exists() or resolved.stat().st_size == 0
    with resolved.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=_CSV_FIELDNAMES)
        if needs_header:
            writer.writeheader()
        writer.writerow(_result_to_csv_row(run_id, result, cloud_by_key))
        handle.flush()
    return resolved


def _parse_csv_bool(raw: str | None) -> bool:
    return (raw or "").strip().lower() in ("true", "1", "yes")


def load_benchmark_csv(csv_path: Path) -> tuple[str | None, list[TaskModeResult]]:
    """Load existing `(task_id, mode, repeat)` rows from a benchmark CSV for `--resume`."""
    resolved = csv_path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Resume CSV file not found: {resolved}")

    results: list[TaskModeResult] = []
    run_id: str | None = None
    with resolved.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            return None, []
        for raw_row in reader:
            task_id = (raw_row.get("task_id") or "").strip()
            mode_raw = (raw_row.get("mode") or "").strip().lower()
            if not task_id or mode_raw not in _VALID_MODES:
                continue
            row_run_id = (raw_row.get("run_id") or "").strip()
            if run_id is None and row_run_id:
                run_id = row_run_id

            mode_lit: BenchmarkMode = (
                "local" if mode_raw == "local" else ("hybrid" if mode_raw == "hybrid" else "cloud")
            )
            tok_raw = (raw_row.get("token_source") or "none").strip()
            tok_src: TokenSourceSummary = (
                "cli_reported"
                if tok_raw == "cli_reported"
                else (
                    "input_only_estimate"
                    if tok_raw == "input_only_estimate"
                    else ("mixed" if tok_raw == "mixed" else "none")
                )
            )
            routed_raw = (raw_row.get("routed_tier") or "").strip()
            workdir_raw = (raw_row.get("workdir") or "").strip() or None
            results.append(
                TaskModeResult(
                    task_id=task_id,
                    task_title=raw_row.get("task_title") or task_id,
                    expected_tier=ComplexityTier(int(raw_row.get("expected_tier") or 1)),
                    routed_tier=int(routed_raw) if routed_raw else None,
                    mode=mode_lit,
                    repeat=max(1, int(raw_row.get("repeat") or 1)),
                    passed=_parse_csv_bool(raw_row.get("passed")),
                    orchestrator_passed=_parse_csv_bool(raw_row.get("orchestrator_passed")),
                    ground_truth_passed=_parse_csv_bool(raw_row.get("ground_truth_passed")),
                    cloud_calls=int(raw_row.get("cloud_calls") or 0),
                    cloud_input_tokens=int(raw_row.get("cloud_input_tokens") or 0),
                    cloud_output_tokens=int(raw_row.get("cloud_output_tokens") or 0),
                    est_cloud_tokens=int(raw_row.get("est_cloud_tokens") or 0),
                    token_source=tok_src,
                    local_calls=int(raw_row.get("local_calls") or 0),
                    local_tokens=int(raw_row.get("local_tokens") or 0),
                    duration_sec=float(raw_row.get("latency_sec") or 0.0),
                    vram_swaps=int(raw_row.get("vram_swaps") or 0),
                    escalations=int(raw_row.get("escalations") or 0),
                    review_outcome=(raw_row.get("review_outcome") or "skipped").strip(),
                    workdir=workdir_raw,
                    error=raw_row.get("error") or "",
                )
            )
    return run_id, results


def write_benchmark_csv(report: BenchmarkReport, csv_path: Path) -> Path:
    """Write tidy per-`(task_id, mode, repeat)` CSV metrics for spreadsheet/pandas analysis."""
    resolved = csv_path.resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    cloud_by_key = _cloud_lookup_map(report.results)

    with resolved.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=_CSV_FIELDNAMES)
        writer.writeheader()
        for r in report.results:
            writer.writerow(_result_to_csv_row(report.run_id, r, cloud_by_key))
    return resolved


def render_benchmark_rich(console: Console, report: BenchmarkReport) -> None:
    """Render Rich comparison tables and output file paths for `zt bench`."""
    overall = Table(title=f"ZeroToken Benchmark — Overall ({report.run_id})")
    overall.add_column("Mode", style="bold cyan", no_wrap=True)
    overall.add_column("Pass Rate", justify="right")
    overall.add_column("Cloud Calls", justify="right")
    overall.add_column("Cloud Tokens", justify="right")
    overall.add_column("Cloud Tok/Solved", justify="right")
    overall.add_column("Token Source", no_wrap=True)
    overall.add_column("Real Savings %", justify="right")
    overall.add_column("Local Tokens", justify="right")
    overall.add_column("Avg Latency", justify="right")
    overall.add_column("VRAM Swaps", justify="right")
    overall.add_column("Escalations", justify="right")
    overall.add_column("Repeats", justify="right")

    for ms in report.mode_summaries:
        overall.add_row(
            ms.mode,
            f"{ms.pass_rate_pct:.1f}% ({ms.passed_tasks}/{ms.total_tasks})",
            str(ms.cloud_calls),
            str(ms.est_cloud_tokens),
            _format_tokens_per_solved(ms.cloud_tokens_per_solved),
            ms.token_source,
            _format_savings_cell(ms.real_cloud_savings_pct, ms.savings_source_mismatch),
            str(ms.local_tokens),
            f"{ms.avg_latency_sec:.2f}s",
            str(ms.vram_swaps),
            str(ms.escalations),
            str(ms.repeats),
        )
    console.print(overall)

    if report.tier_summaries:
        tier_table = Table(title="Per-Tier Breakdown")
        tier_table.add_column("Tier", justify="center", no_wrap=True)
        tier_table.add_column("Mode", style="cyan", no_wrap=True)
        tier_table.add_column("Pass Rate", justify="right")
        tier_table.add_column("Cloud Calls", justify="right")
        tier_table.add_column("Cloud Tokens", justify="right")
        tier_table.add_column("Cloud Tok/Solved", justify="right")
        tier_table.add_column("Token Source", no_wrap=True)
        tier_table.add_column("Real Savings %", justify="right")
        tier_table.add_column("Local Tokens", justify="right")
        tier_table.add_column("Avg Latency", justify="right")
        tier_table.add_column("VRAM Swaps", justify="right")
        tier_table.add_column("Escalations", justify="right")
        tier_table.add_column("Repeats", justify="right")
        for ts in report.tier_summaries:
            tier_table.add_row(
                f"T{int(ts.tier)}",
                ts.mode,
                f"{ts.pass_rate_pct:.1f}% ({ts.passed_tasks}/{ts.total_tasks})",
                str(ts.cloud_calls),
                str(ts.est_cloud_tokens),
                _format_tokens_per_solved(ts.cloud_tokens_per_solved),
                ts.token_source,
                _format_savings_cell(ts.real_cloud_savings_pct, ts.savings_source_mismatch),
                str(ts.local_tokens),
                f"{ts.avg_latency_sec:.2f}s",
                str(ts.vram_swaps),
                str(ts.escalations),
                str(ts.repeats),
            )
        console.print(tier_table)

    mismatches = [r for r in report.results if r.orchestrator_passed and not r.ground_truth_passed]
    if mismatches:
        mismatch_lines = [
            f"- {r.task_id} ({r.mode}, repeat {r.repeat}): "
            f"{extract_error_preview(r.error, max_len=90) or 'ground-truth failed'}"
            for r in mismatches
        ]
        console.print(
            Panel(
                "\n".join(mismatch_lines),
                title=(
                    "Oracle Mismatch Warning (orchestrator_passed=True, ground_truth_passed=False)"
                ),
                border_style="yellow",
            )
        )

    artifact_lines: list[str] = [
        f"Suite: {report.suite_name} ({len(report.task_ids)} tasks, repeats={report.repeats})",
    ]
    if report.stopped_early_reason:
        artifact_lines.append(f"Stopped Early:   {report.stopped_early_reason}")
    if report.kept_workdirs:
        artifact_lines.append(f"Kept Workdirs:   {len(report.kept_workdirs)} directory(ies)")
    if report.markdown_path:
        artifact_lines.append(f"Markdown Report: {report.markdown_path}")
    if report.csv_path:
        artifact_lines.append(f"CSV Report:      {report.csv_path}")
    console.print(
        Panel("\n".join(artifact_lines), title="Benchmark Artifacts", border_style="green")
    )


class BenchmarkRunner:
    """Executes benchmark tasks in isolated temporary Git repositories across modes."""

    def __init__(
        self,
        config: ZeroTokenConfig,
        *,
        ollama_client: OllamaClient | None = None,
        cli_adapters: list[BaseCLIAdapter] | None = None,
        console: Console | None = None,
    ) -> None:
        self.config = config
        self.ollama_client = ollama_client
        self.cli_adapters = cli_adapters
        self.console = console

    async def _run_orchestrator_mode(
        self,
        task: BenchmarkTask,
        repo_root: Path,
        mode: Literal["local", "hybrid"],
        adapters: list[BaseCLIAdapter],
    ) -> TaskModeResult:
        started = time.perf_counter()
        tier_override = "1" if mode == "local" else "auto"
        mode_adapters: list[BaseCLIAdapter] = [] if mode == "local" else adapters
        orch = ZeroTokenOrchestrator(
            config=self.config,
            repo_root=repo_root,
            ollama_client=self.ollama_client,
            cli_adapters=mode_adapters,
        )
        try:
            res = await orch.run(
                task.task,
                tier_override=tier_override,
                dry_run=False,
                no_review=(mode == "local"),
                rollback_on_failure=True,
                reuse_plan=False,
                fallback_local=False,
            )
        except (RuntimeError, ValueError, CLIAdapterError) as exc:
            return TaskModeResult(
                task_id=task.id,
                task_title=task.title,
                expected_tier=task.expected_tier,
                routed_tier=1 if mode == "local" else None,
                mode=mode,
                passed=False,
                duration_sec=time.perf_counter() - started,
                error=str(exc),
            )

        gt_passed, gt_err = await run_ground_truth_verification(
            task, repo_root, self.config.verifier
        )
        summary = res.summary
        cloud_in = sum(m.est_input_tokens for m in res.cloud_metrics)
        cloud_out = sum(m.est_output_tokens for m in res.cloud_metrics)
        orch_passed = summary.passed if summary is not None else False
        err = "" if gt_passed else (gt_err or res.error_message or "Verification failed")

        return TaskModeResult(
            task_id=task.id,
            task_title=task.title,
            expected_tier=task.expected_tier,
            routed_tier=int(res.decision.tier),
            mode=mode,
            passed=gt_passed,
            orchestrator_passed=orch_passed,
            ground_truth_passed=gt_passed,
            cloud_calls=summary.cloud_calls if summary is not None else len(res.cloud_metrics),
            cloud_input_tokens=cloud_in,
            cloud_output_tokens=cloud_out,
            est_cloud_tokens=(
                summary.est_cloud_tokens if summary is not None else cloud_in + cloud_out
            ),
            token_source=summarize_token_source(res.cloud_metrics),
            local_calls=summary.local_calls if summary is not None else 0,
            local_tokens=summary.local_tokens if summary is not None else 0,
            duration_sec=summary.duration_sec
            if summary is not None
            else (time.perf_counter() - started),
            vram_swaps=summary.vram_swaps if summary is not None else 0,
            escalations=summary.escalations if summary is not None else 0,
            review_outcome=summary.review_outcome if summary is not None else "skipped",
            error=err,
        )

    async def run(
        self,
        suite: BenchmarkSuite,
        *,
        suite_path: Path | None = None,
        modes: Sequence[BenchmarkMode] = ("local", "hybrid", "cloud"),
        task_ids: Sequence[str] | None = None,
        limit: int | None = None,
        output_dir: Path | None = None,
        resume_csv: Path | None = None,
        repeats: int = 1,
        keep_workdirs: bool = False,
        max_minutes: float | None = None,
    ) -> BenchmarkReport:
        """Execute selected tasks across `modes` and `repeats` with incremental CSV output."""
        if repeats < 1:
            raise ValueError("--repeats must be at least 1.")
        if max_minutes is not None and max_minutes <= 0:
            raise ValueError("--max-minutes must be greater than 0.")

        mode_list = list(dict.fromkeys(modes))
        if not mode_list:
            raise ValueError("BenchmarkRunner.run requires at least one mode.")

        raw_ids = ",".join(task_ids) if task_ids else None
        selected = select_tasks(suite, task_ids_raw=raw_ids, limit=limit)
        if not selected:
            raise ValueError("No benchmark tasks selected.")

        results: list[TaskModeResult] = []
        completed_triples: set[tuple[str, BenchmarkMode, int]] = set()
        csv_path: Path | None = None
        md_path: Path | None = None
        kept_workdirs: list[str] = []
        stopped_early_reason: str | None = None

        if resume_csv is not None:
            existing_run_id, prior_results = load_benchmark_csv(resume_csv)
            run_id = existing_run_id or uuid.uuid4().hex[:10]
            csv_path = resume_csv.resolve()
            md_path = csv_path.with_suffix(".md")
            results.extend(prior_results)
            completed_triples = {(r.task_id, r.mode, r.repeat) for r in prior_results}
            kept_workdirs.extend(r.workdir for r in prior_results if r.workdir)
        else:
            run_id = uuid.uuid4().hex[:10]
            if output_dir is not None:
                out_root = output_dir.resolve()
                out_root.mkdir(parents=True, exist_ok=True)
                md_path = out_root / f"benchmark_{run_id}.md"
                csv_path = _init_benchmark_csv(out_root / f"benchmark_{run_id}.csv")

        pending_cloud_cli = any(
            m in ("hybrid", "cloud") and (task.id, m, rep) not in completed_triples
            for rep in range(1, repeats + 1)
            for task in selected
            for m in mode_list
        )
        resolved_adapters: list[BaseCLIAdapter] = []
        if pending_cloud_cli:
            resolved_adapters = (
                list(self.cli_adapters)
                if self.cli_adapters is not None
                else await discover_available_adapters(self.config)
            )
            if self.cli_adapters is None and not resolved_adapters:
                raise RuntimeError(
                    "No enabled Supervisor CLIs available for hybrid/cloud benchmark modes. "
                    "Install/authenticate Gemini or Codex CLI, or pass '--modes local'."
                )

        total_steps = len(selected) * len(mode_list) * repeats
        step_idx = 0
        bench_started = time.monotonic()

        stop_requested = False
        for repeat_idx in range(1, repeats + 1):
            if stop_requested:
                break
            for task in selected:
                if stop_requested:
                    break
                for mode in mode_list:
                    step_idx += 1
                    if (task.id, mode, repeat_idx) in completed_triples:
                        if self.console is not None:
                            rep_note = f" r{repeat_idx}" if repeats > 1 else ""
                            self.console.print(
                                f"[dim][{step_idx}/{total_steps}] Skipping {task.id} "
                                f"({mode}{rep_note}) — already in resume CSV.[/dim]",
                                highlight=False,
                            )
                        continue

                    if max_minutes is not None:
                        elapsed_min = (time.monotonic() - bench_started) / 60.0
                        if elapsed_min >= max_minutes:
                            stopped_early_reason = (
                                f"Reached --max-minutes budget ({max_minutes:.2f}m; "
                                f"elapsed {elapsed_min:.2f}m)"
                            )
                            if self.console is not None:
                                self.console.print(
                                    f"[yellow]Stopping benchmark early: "
                                    f"{stopped_early_reason}.[/yellow]",
                                    highlight=False,
                                )
                            stop_requested = True
                            break

                    if self.console is not None:
                        rep_label = (
                            f" [dim](repeat {repeat_idx}/{repeats})[/dim]" if repeats > 1 else ""
                        )
                        self.console.print(
                            f"[bold cyan][{step_idx}/{total_steps}][/bold cyan] "
                            f"Running [bold]{task.id}[/bold] (T{int(task.expected_tier)}) "
                            f"in [yellow]{mode}[/yellow] mode{rep_label}...",
                            highlight=False,
                        )
                    tmp_dir = Path(
                        tempfile.mkdtemp(prefix=f"zt_bench_{task.id}_{mode}_r{repeat_idx}_")
                    )
                    try:
                        materialize_task_repo(task, tmp_dir, init_git=True)
                        if mode == "cloud":
                            res = await run_cloud_baseline(
                                task, tmp_dir, self.config, resolved_adapters
                            )
                        else:
                            res = await self._run_orchestrator_mode(
                                task, tmp_dir, mode, resolved_adapters
                            )
                    except Exception as exc:  # noqa: BLE001 - isolate single task/mode failure
                        exc_detail = (
                            f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
                        )
                        res = TaskModeResult(
                            task_id=task.id,
                            task_title=task.title,
                            expected_tier=task.expected_tier,
                            mode=mode,
                            passed=False,
                            error=f"Benchmark harness error: {exc_detail}",
                        )
                    finally:
                        if not keep_workdirs:
                            rmtree_readonly_safe(tmp_dir)

                    update_fields: dict[str, object] = {"repeat": repeat_idx}
                    if keep_workdirs:
                        workdir_str = str(tmp_dir)
                        update_fields["workdir"] = workdir_str
                        kept_workdirs.append(workdir_str)
                    res = res.model_copy(update=update_fields)

                    results.append(res)
                    completed_triples.add((task.id, mode, repeat_idx))
                    if csv_path is not None:
                        cloud_so_far = _cloud_lookup_map(results)
                        append_benchmark_csv_row(csv_path, run_id, res, cloud_so_far)
                    if self.console is not None:
                        status_tag = (
                            "[bold green]PASS[/bold green]"
                            if res.passed
                            else "[bold red]FAIL[/bold red]"
                        )
                        mismatch_tag = (
                            " [bold yellow][ORACLE MISMATCH: orch=PASS, gt=FAIL][/bold yellow]"
                            if (res.orchestrator_passed and not res.ground_truth_passed)
                            else ""
                        )
                        preview = extract_error_preview(res.error, max_len=110) if res.error else ""
                        err_note = f" | {preview}" if preview else ""
                        wd_note = f" | workdir={res.workdir}" if res.workdir else ""
                        self.console.print(
                            f"  -> {status_tag}{mismatch_tag} ({res.duration_sec:.1f}s | "
                            f"cloud={res.cloud_calls} calls / {res.est_cloud_tokens} tok | "
                            f"local={res.local_calls} calls){err_note}{wd_note}",
                            highlight=False,
                        )

        effective_repeats = max(repeats, max((r.repeat for r in results), default=1))
        mode_summaries, tier_summaries = compute_summaries(
            results, mode_list, repeats=effective_repeats
        )
        all_task_ids = list(dict.fromkeys([r.task_id for r in results] + [t.id for t in selected]))
        report = BenchmarkReport(
            run_id=run_id,
            created_at=datetime.now(tz=UTC).isoformat(),
            suite_name=suite.name,
            suite_path=str(suite_path) if suite_path is not None else suite.name,
            modes=mode_list,
            task_ids=all_task_ids,
            repeats=effective_repeats,
            results=results,
            mode_summaries=mode_summaries,
            tier_summaries=tier_summaries,
            stopped_early_reason=stopped_early_reason,
            kept_workdirs=kept_workdirs,
        )

        if csv_path is not None:
            write_benchmark_csv(report, csv_path)
            report.csv_path = str(csv_path)
        if md_path is not None:
            md_path.write_text(render_benchmark_markdown(report), encoding="utf-8")
            report.markdown_path = str(md_path)

        return report


def execute_bench_cli(
    *,
    suite: Path,
    modes: str,
    tasks: str | None,
    limit: int | None,
    output: Path,
    resume: Path | None,
    keep_workdirs: bool,
    repeats: int,
    yes: bool,
    max_minutes: float | None,
    repo: Path,
    config_file: Path | None,
    console: Console | None = None,
    config: ZeroTokenConfig | None = None,
    runner_cls: type[BenchmarkRunner] = BenchmarkRunner,
) -> BenchmarkReport:
    """Shared execution body for both `zt bench` and standalone `benchmarks/runner.py`."""
    active_console = console or Console()
    repo_path = repo.resolve()

    if max_minutes is not None and max_minutes <= 0:
        active_console.print(
            Panel(
                "--max-minutes must be greater than 0.",
                title="Benchmark Configuration Error",
                border_style="red",
            )
        )
        raise typer.Exit(code=1)

    try:
        active_config = (
            config
            if config is not None
            else load_config(config_path=config_file, repo_root=repo_path)
        )
        loaded_suite = load_benchmark_suite(suite)
        parsed_modes = parse_modes(modes)
        selected = select_tasks(loaded_suite, task_ids_raw=tasks, limit=limit)
    except (FileNotFoundError, ValueError) as exc:
        active_console.print(
            Panel(str(exc), title="Benchmark Configuration Error", border_style="red")
        )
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
        config=active_config,
        completed_keys=completed_keys,
    )
    breakdown_str = ", ".join(f"{m}: {lo}-{hi}" for m, (lo, hi) in est.breakdown.items())
    est_lines = [
        f"Tasks: {len(selected)} | Modes: {', '.join(parsed_modes)} | Repeats: {repeats} "
        f"(pending runs: {est.pending_runs}/{est.total_runs})",
        f"Estimated Cloud CLI Calls: {est.min_calls}–{est.max_calls} ({breakdown_str})",
    ]
    if max_minutes is not None:
        est_lines.append(f"Wall-clock budget: {max_minutes:.1f} min")
    if keep_workdirs:
        est_lines.append("Keep workdirs: enabled")
    active_console.print(
        Panel("\n".join(est_lines), title="Benchmark Pre-Run Estimate", border_style="blue")
    )

    has_cloud_mode = any(m in ("hybrid", "cloud") for m in parsed_modes)
    if not yes and has_cloud_mode and est.max_calls > 0:
        if not typer.confirm("Proceed with benchmark run?", default=False):
            active_console.print("Benchmark cancelled.")
            raise typer.Exit(code=0)

    bench_runner = runner_cls(config=active_config, console=active_console)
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
        active_console.print(Panel(str(exc), title="Benchmark Error", border_style="red"))
        raise typer.Exit(code=1) from exc

    render_benchmark_rich(active_console, report)
    return report
