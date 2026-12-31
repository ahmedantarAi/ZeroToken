"""Deterministic local verification gate (syntax, blocking lint, and test runner)."""

from __future__ import annotations

import ast
import asyncio
import importlib.util
import logging
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path, PurePosixPath, PureWindowsPath

from pydantic import BaseModel, ConfigDict, Field

from zerotoken.cli_adapters.base import _CMD_UNSAFE_CHARS, resolve_windows_executable
from zerotoken.config import VerifierConfig
from zerotoken.local.patcher import resolve_safe_repo_path
from zerotoken.schemas import VerificationResult

_SHELL_METACHAR_RE = re.compile(r"(?:&&|\|\||[;&%^|><`\n\r]|\$\()")
_FAILED_NODE_RE = re.compile(r"^FAILED\s+(\S+)", flags=re.MULTILINE)
logger = logging.getLogger(__name__)
_EMITTED_FALLBACK_WARNINGS: set[str] = set()
_ALLOWLISTED_RUNNERS = {"pytest", "python", "python3", "ruff", "mypy", "npm", "mvn"}
_ALLOWLISTED_PY_MODULES = {"pytest", "unittest", "ruff", "mypy"}
_ALLOWLISTED_NPM_SCRIPTS = {"test", "lint", "typecheck"}
_ALLOWLISTED_MVN_GOALS = {"test", "verify", "compile"}
_ALLOWLISTED_MVN_FLAGS = {
    "-q",
    "--quiet",
    "-B",
    "--batch-mode",
    "-o",
    "--offline",
    "-e",
    "--errors",
    "-X",
    "--debug",
    "-ntp",
    "--no-transfer-progress",
}
_ENV_ERROR_SNIPPETS = (
    "no module named pytest",
    "no module named unittest",
    "no module named ruff",
    "no module named mypy",
    "is not recognized as an internal or external command",
    "command not found",
)


class VerificationCommandError(ValueError):
    """Raised when a verification_cmd fails security or allowlist validation."""


class VerificationEnvironmentError(RuntimeError):
    """Raised when a required verification runner is missing or broken."""


class VerificationBaseline(BaseModel):
    """Pre-edit verification snapshot used to distinguish new failures from pre-existing ones."""

    model_config = ConfigDict(extra="forbid")

    failing_tests: list[str] = Field(default_factory=list)
    baseline_passed: bool = True
    baseline_error_summary: str = ""
    environment_error: str | None = None


def _strip_matching_quotes(token: str) -> str:
    if len(token) >= 2 and token[0] == token[-1] and token[0] in ("'", '"'):
        return token[1:-1]
    return token


def trim_output_tail(text: str, max_lines: int = 60) -> str:
    """Return the last `max_lines` lines of combined verification output."""
    lines = text.splitlines()
    if len(lines) <= max_lines:
        return text.strip()
    omitted = len(lines) - max_lines
    tail = "\n".join(lines[-max_lines:])
    return f"... [{omitted} earlier line(s) omitted] ...\n{tail}".strip()


def reset_fallback_warning_cache() -> None:
    """Clear per-process fallback warning cache (primarily for deterministic tests)."""
    _EMITTED_FALLBACK_WARNINGS.clear()


def _current_python_has_pytest() -> bool:
    return importlib.util.find_spec("pytest") is not None


def _emit_fallback_warning_once(runner_kind: str, fallback_desc: str, notes: list[str]) -> None:
    if runner_kind in _EMITTED_FALLBACK_WARNINGS:
        return
    _EMITTED_FALLBACK_WARNINGS.add(runner_kind)
    warn_msg = f"Warning: target repo has no .venv {runner_kind}; falling back to {fallback_desc}"
    logger.warning(warn_msg)
    notes.append(warn_msg)


def resolve_runner_executable(runner_name: str, repo_root: Path) -> tuple[str | None, bool]:
    """Resolve `runner_name`, preferring `<repo_root>/.venv`, then current Python for pytest."""
    root = repo_root.resolve()
    candidates = [
        root / ".venv" / "Scripts" / f"{runner_name}.exe",
        root / ".venv" / "Scripts" / f"{runner_name}.cmd",
        root / ".venv" / "Scripts" / f"{runner_name}.bat",
        root / ".venv" / "Scripts" / runner_name,
        root / ".venv" / "bin" / runner_name,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate), True

    if runner_name == "pytest" and _current_python_has_pytest():
        return sys.executable, False

    resolved = resolve_windows_executable(runner_name)
    return resolved, False


def _validate_verification_cmd_argv(resolved_exe: str, args: list[str]) -> None:
    """Reject Windows `.CMD`/`.BAT` shell metacharacters and quotes in argv."""
    if not resolved_exe.lower().endswith((".cmd", ".bat")):
        return
    for arg in args:
        for ch in _CMD_UNSAFE_CHARS:
            if ch in arg:
                raise VerificationCommandError(
                    f"Unsafe character {ch!r} in Windows .CMD/.BAT verification argument {arg!r}"
                )


def validate_verification_command_syntax(cmd: str) -> tuple[str, list[str], str]:
    """Validate an allowlisted verification command without touching PATH/disk."""
    stripped = cmd.strip()
    if not stripped:
        raise VerificationCommandError("verification_cmd must not be empty")
    if _SHELL_METACHAR_RE.search(stripped):
        raise VerificationCommandError(
            f"Shell operators/redirections are forbidden in verification_cmd: {cmd!r}"
        )

    try:
        raw_tokens = shlex.split(stripped, posix=False)
    except ValueError as exc:
        raise VerificationCommandError(f"Invalid verification_cmd syntax: {exc}") from exc

    tokens = [_strip_matching_quotes(tok) for tok in raw_tokens if tok]
    if not tokens:
        raise VerificationCommandError("verification_cmd produced no executable tokens")

    base = PureWindowsPath(tokens[0]).stem.lower()
    if base not in _ALLOWLISTED_RUNNERS:
        raise VerificationCommandError(
            f"Disallowed verification runner {tokens[0]!r}; allowed: {sorted(_ALLOWLISTED_RUNNERS)}"
        )

    runner_kind = base
    if base in ("python", "python3"):
        if len(tokens) < 3 or tokens[1] != "-m" or tokens[2].lower() not in _ALLOWLISTED_PY_MODULES:
            raise VerificationCommandError(
                "Python verification_cmd must use `python -m <pytest|unittest|ruff|mypy>`"
            )
        runner_kind = tokens[2].lower()
    elif base == "npm":
        if len(tokens) < 2:
            raise VerificationCommandError("npm verification_cmd must specify `test` or `run ...`")
        sub = tokens[1].lower()
        if sub == "test":
            pass
        elif sub == "run" and len(tokens) >= 3 and tokens[2].lower() in _ALLOWLISTED_NPM_SCRIPTS:
            pass
        else:
            raise VerificationCommandError(f"Disallowed npm verification subcommand in {cmd!r}")
    elif base == "mvn":
        mvn_args = tokens[1:]
        if not mvn_args:
            raise VerificationCommandError(
                "mvn verification_cmd must specify an allowlisted goal (test, verify, compile)"
            )
        seen_goal = False
        for tok in mvn_args:
            if ":" in tok or tok.startswith("-D") or tok.startswith("--define"):
                raise VerificationCommandError(
                    f"Disallowed mvn plugin goal or system property in {cmd!r}: {tok!r}"
                )
            if tok.startswith("-"):
                if tok not in _ALLOWLISTED_MVN_FLAGS:
                    raise VerificationCommandError(f"Disallowed mvn flag in {cmd!r}: {tok!r}")
            else:
                if tok.lower() not in _ALLOWLISTED_MVN_GOALS:
                    raise VerificationCommandError(
                        f"Disallowed mvn goal in {cmd!r}: {tok!r}; "
                        f"allowed: {sorted(_ALLOWLISTED_MVN_GOALS)}"
                    )
                seen_goal = True
        if not seen_goal:
            raise VerificationCommandError(
                f"mvn verification_cmd must include at least one allowlisted goal: {cmd!r}"
            )

    return base, tokens[1:], runner_kind


def parse_verification_command(
    cmd: str,
    repo_root: Path,
) -> tuple[str, list[str], str, bool]:
    """Validate an allowlisted verification command and resolve its executable safely."""
    base, args, runner_kind = validate_verification_command_syntax(cmd)
    resolved_exe, from_venv = resolve_runner_executable(base, repo_root)
    if resolved_exe is None:
        raise VerificationEnvironmentError(
            f"Verification runner {base!r} was not found in target repo .venv or PATH."
        )

    if base == "pytest" and not from_venv and resolved_exe == sys.executable:
        args = ["-m", "pytest", *args]

    _validate_verification_cmd_argv(resolved_exe, args)
    return resolved_exe, args, runner_kind, from_venv


async def _terminate_process_tree(proc: asyncio.subprocess.Process) -> None:
    if proc.returncode is not None:
        return
    if os.name == "nt" and proc.pid:
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=5,
            )
        except (OSError, subprocess.SubprocessError):
            pass
    try:
        if proc.returncode is None:
            proc.kill()
        await proc.wait()
    except ProcessLookupError:
        pass


async def _run_subprocess(
    exe: str,
    args: list[str],
    cwd: Path,
    timeout_sec: float,
) -> tuple[int, str]:
    _validate_verification_cmd_argv(exe, args)
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    proc: asyncio.subprocess.Process | None = None
    try:
        proc = await asyncio.create_subprocess_exec(
            exe,
            *args,
            cwd=str(cwd),
            env=env,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout_bytes, stderr_bytes = await asyncio.wait_for(
            proc.communicate(),
            timeout=timeout_sec,
        )
    except TimeoutError as exc:
        if proc is not None:
            await _terminate_process_tree(proc)
        raise TimeoutError(f"Command timed out after {timeout_sec:.1f}s") from exc
    except OSError as exc:
        raise VerificationEnvironmentError(f"Failed to execute {exe!r}: {exc}") from exc

    stdout_text = stdout_bytes.decode("utf-8", errors="replace")
    stderr_text = stderr_bytes.decode("utf-8", errors="replace")
    combined = "\n".join(part for part in (stdout_text.strip(), stderr_text.strip()) if part)

    lowered = combined.lower()
    if proc.returncode != 0:
        for snippet in _ENV_ERROR_SNIPPETS:
            if snippet in lowered:
                raise VerificationEnvironmentError(
                    f"Verification environment error ({snippet}): {trim_output_tail(combined, 15)}"
                )

    return proc.returncode if proc.returncode is not None else 1, combined


def check_python_syntax(repo_root: Path, active_files: list[str]) -> tuple[bool, str]:
    """Check Python syntax on raw bytes (supporting UTF-8 BOM and encoding cookies)."""
    root = repo_root.resolve()
    for rel_path in active_files:
        if not rel_path.lower().endswith(".py"):
            continue
        target = resolve_safe_repo_path(root, rel_path)
        if not target.is_file():
            continue
        raw_bytes = target.read_bytes()
        try:
            ast.parse(raw_bytes, filename=rel_path)
        except SyntaxError as exc:
            line = exc.lineno or 1
            return False, f"SyntaxError in {rel_path}:{line}: {exc.msg}"
    return True, ""


def auto_detect_test_command(repo_root: Path) -> str | None:
    """Detect an appropriate default verification command for `repo_root`."""
    root = repo_root.resolve()
    if (root / "tests").is_dir() or any(root.glob("test_*.py")) or any(root.glob("*_test.py")):
        return "pytest -q"
    if (root / "package.json").is_file():
        return "npm test"
    return None


def _extract_pytest_failed_nodes(output: str) -> list[str]:
    return _FAILED_NODE_RE.findall(output)


async def capture_verification_baseline(
    repo_root: Path,
    verification_cmd: str | None = None,
    config: VerifierConfig | None = None,
) -> VerificationBaseline:
    """Run the test gate once on the untouched repository to record pre-existing failures."""
    cfg = config or VerifierConfig()
    root = repo_root.resolve()
    effective_cmd = verification_cmd or auto_detect_test_command(root)
    if effective_cmd is None:
        return VerificationBaseline(baseline_passed=True)

    try:
        exe, args, runner_kind, _ = parse_verification_command(effective_cmd, root)
        rc, output = await _run_subprocess(
            exe=exe,
            args=args,
            cwd=root,
            timeout_sec=cfg.command_timeout_sec,
        )
    except (VerificationCommandError, VerificationEnvironmentError) as exc:
        return VerificationBaseline(
            baseline_passed=False,
            baseline_error_summary=str(exc),
            environment_error=str(exc),
        )
    except TimeoutError as exc:
        return VerificationBaseline(
            baseline_passed=False,
            baseline_error_summary=str(exc),
        )

    if rc == 0 or (runner_kind == "pytest" and rc == 5):
        return VerificationBaseline(baseline_passed=True)

    failed_nodes = _extract_pytest_failed_nodes(output) if runner_kind == "pytest" else []
    return VerificationBaseline(
        failing_tests=failed_nodes,
        baseline_passed=False,
        baseline_error_summary=trim_output_tail(output, 20),
    )


def _is_target_test_node(
    node_id: str,
    target_files: list[str],
    task_text: str,
    repo_root: Path | None = None,
) -> bool:
    """Return True if a baseline failing test targets the files or symbols being fixed."""
    node_parts = node_id.split("::")
    node_path = node_parts[0].replace("\\", "/")
    node_filename = PurePosixPath(node_path).name.lower()
    node_stem = PurePosixPath(node_path).stem.lower()
    test_symbols = [part for part in node_parts[1:] if part]

    non_test_stems: list[str] = []
    for rel in target_files:
        norm = rel.replace("\\", "/")
        p = PurePosixPath(norm)
        if norm.lower() == node_path.lower() or p.name.lower() == node_filename:
            return True
        stem = p.stem.lower()
        if not (stem.startswith("test_") or stem.endswith("_test")):
            if node_stem in (f"test_{stem}", f"{stem}_test"):
                return True
            if len(stem) >= 3 and stem != "__init__":
                non_test_stems.append(stem)

    if repo_root is not None and non_test_stems:
        test_file = (repo_root / node_path).resolve()
        if test_file.is_file():
            try:
                test_source = test_file.read_text(encoding="utf-8", errors="replace")
            except OSError:
                test_source = ""
            if test_source:
                for stem in non_test_stems:
                    if re.search(rf"\b{re.escape(stem)}\b", test_source):
                        return True

    if task_text:
        lowered_task = task_text.lower()
        if node_id.lower() in lowered_task or node_filename in lowered_task:
            return True
        for sym in test_symbols:
            leaf = sym.split("[", 1)[0]
            if len(leaf) >= 3 and re.search(
                rf"\b{re.escape(leaf)}\b", task_text, flags=re.IGNORECASE
            ):
                return True

    return False


async def run_verification_gate(
    repo_root: Path,
    active_files: list[str],
    verification_cmd: str | None = None,
    config: VerifierConfig | None = None,
    baseline: VerificationBaseline | None = None,
    *,
    task_text: str = "",
    target_files: list[str] | None = None,
    skip_tests: bool = False,
) -> VerificationResult:
    """Run Syntax -> Blocking Ruff -> Test Runner verification on `active_files`."""
    cfg = config or VerifierConfig()
    root = repo_root.resolve()
    started = time.perf_counter()
    notes: list[str] = []
    target_scope = sorted(set(active_files) | set(target_files or []))

    # 1. Syntax gate on active Python files (raw bytes -> BOM & encoding cookie safe)
    syntax_ok, syntax_err = check_python_syntax(root, active_files)
    if not syntax_ok:
        return VerificationResult(
            passed=False,
            syntax_ok=False,
            lint_ok=False,
            tests_ok=False,
            error_summary=syntax_err,
            raw_output_tail=syntax_err,
            duration_sec=time.perf_counter() - started,
        )

    # 2. Blocking ruff lint gate scoped strictly to active Python files
    active_py_files = [
        rel
        for rel in active_files
        if rel.lower().endswith(".py") and resolve_safe_repo_path(root, rel).is_file()
    ]
    if cfg.enable_ruff and active_py_files:
        ruff_exe, ruff_from_venv = resolve_runner_executable("ruff", root)
        if ruff_exe is None:
            notes.append("Note: ruff not found; skipping lint gate.")
        else:
            if not ruff_from_venv:
                _emit_fallback_warning_once("ruff", ruff_exe, notes)
            try:
                ruff_args = ["check", "--select", cfg.ruff_blocking_rules, "--", *active_py_files]
                ruff_rc, ruff_out = await _run_subprocess(
                    exe=ruff_exe,
                    args=ruff_args,
                    cwd=root,
                    timeout_sec=cfg.command_timeout_sec,
                )
            except TimeoutError as exc:
                return VerificationResult(
                    passed=False,
                    syntax_ok=True,
                    lint_ok=False,
                    tests_ok=False,
                    error_summary=str(exc),
                    raw_output_tail=str(exc),
                    duration_sec=time.perf_counter() - started,
                )
            if ruff_rc != 0:
                tail = trim_output_tail(ruff_out, cfg.max_output_tail_lines)
                return VerificationResult(
                    passed=False,
                    syntax_ok=True,
                    lint_ok=False,
                    tests_ok=False,
                    error_summary=f"Ruff blocking lint failed ({cfg.ruff_blocking_rules})",
                    raw_output_tail=tail,
                    duration_sec=time.perf_counter() - started,
                )

    # 2b. Optional mypy type-check gate scoped strictly to active Python files
    if cfg.enable_mypy and active_py_files:
        mypy_exe, mypy_from_venv = resolve_runner_executable("mypy", root)
        if mypy_exe is None:
            notes.append("Note: mypy not found; skipping type-check gate.")
        else:
            if not mypy_from_venv:
                _emit_fallback_warning_once("mypy", mypy_exe, notes)
            try:
                mypy_args = ["--", *active_py_files]
                mypy_rc, mypy_out = await _run_subprocess(
                    exe=mypy_exe,
                    args=mypy_args,
                    cwd=root,
                    timeout_sec=cfg.command_timeout_sec,
                )
            except TimeoutError as exc:
                return VerificationResult(
                    passed=False,
                    syntax_ok=True,
                    lint_ok=False,
                    tests_ok=False,
                    error_summary=str(exc),
                    raw_output_tail=str(exc),
                    duration_sec=time.perf_counter() - started,
                )
            if mypy_rc != 0:
                tail = trim_output_tail(mypy_out, cfg.max_output_tail_lines)
                return VerificationResult(
                    passed=False,
                    syntax_ok=True,
                    lint_ok=False,
                    tests_ok=False,
                    error_summary="Mypy type check failed",
                    raw_output_tail=tail,
                    duration_sec=time.perf_counter() - started,
                )

    if skip_tests:
        notes.append(
            "Note: test runner skipped for intermediate DAG subtask (syntax + lint passed)."
        )
        return VerificationResult(
            passed=True,
            syntax_ok=True,
            lint_ok=True,
            tests_ok=True,
            error_summary="",
            raw_output_tail="\n".join(notes),
            duration_sec=time.perf_counter() - started,
        )

    # 3. Allowlisted test runner gate
    effective_cmd = verification_cmd or auto_detect_test_command(root)
    if effective_cmd is None:
        return VerificationResult(
            passed=True,
            syntax_ok=True,
            lint_ok=True,
            tests_ok=True,
            error_summary="",
            raw_output_tail="\n".join(notes),
            duration_sec=time.perf_counter() - started,
        )

    exe, args, runner_kind, from_venv = parse_verification_command(effective_cmd, root)
    if not from_venv:
        fallback_desc = (
            f"{exe} -m pytest" if exe == sys.executable and args[:2] == ["-m", "pytest"] else exe
        )
        _emit_fallback_warning_once(runner_kind, fallback_desc, notes)

    try:
        test_rc, test_out = await _run_subprocess(
            exe=exe,
            args=args,
            cwd=root,
            timeout_sec=cfg.command_timeout_sec,
        )
    except TimeoutError as exc:
        return VerificationResult(
            passed=False,
            syntax_ok=True,
            lint_ok=True,
            tests_ok=False,
            error_summary=str(exc),
            raw_output_tail=str(exc),
            duration_sec=time.perf_counter() - started,
        )

    if test_rc == 0:
        if baseline is not None and not baseline.baseline_passed:
            notes.append(f"Pre-existing baseline failures noted: {baseline.baseline_error_summary}")
        combined_tail = "\n".join(part for part in (*notes, test_out) if part)
        return VerificationResult(
            passed=True,
            syntax_ok=True,
            lint_ok=True,
            tests_ok=True,
            error_summary="",
            raw_output_tail=trim_output_tail(combined_tail, cfg.max_output_tail_lines),
            duration_sec=time.perf_counter() - started,
        )

    if runner_kind == "pytest" and test_rc == 5:
        notes.append("Warning: pytest collected 0 tests (exit code 5); non-fatal pass.")
        combined_tail = "\n".join(part for part in (*notes, test_out) if part)
        return VerificationResult(
            passed=True,
            syntax_ok=True,
            lint_ok=True,
            tests_ok=True,
            error_summary="",
            raw_output_tail=trim_output_tail(combined_tail, cfg.max_output_tail_lines),
            duration_sec=time.perf_counter() - started,
        )

    # Compare against baseline failing nodes if pytest failed
    new_failures_summary = ""
    if runner_kind == "pytest" and baseline is not None and baseline.failing_tests:
        current_failed = _extract_pytest_failed_nodes(test_out)
        tolerated_baseline = {
            node
            for node in baseline.failing_tests
            if not _is_target_test_node(node, target_scope, task_text, repo_root=root)
        }
        unignored = [node for node in current_failed if node not in tolerated_baseline]
        if current_failed and not unignored:
            notes.append(
                "No NEW or target test failures vs baseline; unrelated pre-existing failures "
                "unchanged: " + ", ".join(current_failed)
            )
            trimmed_out = trim_output_tail(test_out, cfg.max_output_tail_lines)
            combined_tail = "\n".join(part for part in (trimmed_out, *notes) if part)
            return VerificationResult(
                passed=True,
                syntax_ok=True,
                lint_ok=True,
                tests_ok=True,
                error_summary="",
                raw_output_tail=combined_tail,
                duration_sec=time.perf_counter() - started,
            )

        if unignored:
            new_failures_summary = f"Target/new test failures: {', '.join(unignored)}"
            notes.append(new_failures_summary)

    trimmed_fail_out = trim_output_tail(test_out, cfg.max_output_tail_lines)
    combined_fail_tail = "\n".join(part for part in (trimmed_fail_out, *notes) if part)
    err_summary = (
        new_failures_summary
        if new_failures_summary
        else f"Verification command failed (exit code {test_rc}): {effective_cmd}"
    )
    return VerificationResult(
        passed=False,
        syntax_ok=True,
        lint_ok=True,
        tests_ok=False,
        error_summary=err_summary,
        raw_output_tail=combined_fail_tail,
        duration_sec=time.perf_counter() - started,
    )
