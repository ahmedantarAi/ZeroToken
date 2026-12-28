"""Offline unit tests for Deterministic Verification Gate (`verifier/gate.py`)."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest

from zerotoken.config import VerifierConfig
from zerotoken.verifier.gate import (
    VerificationBaseline,
    VerificationCommandError,
    VerificationEnvironmentError,
    capture_verification_baseline,
    check_python_syntax,
    parse_verification_command,
    reset_fallback_warning_cache,
    resolve_runner_executable,
    run_verification_gate,
)


class _FakeSubprocess:
    def __init__(
        self,
        returncode: int | None,
        stdout: bytes,
        stderr: bytes,
        pid: int = 0,
    ) -> None:
        self.returncode: int | None = returncode
        self._stdout = stdout
        self._stderr = stderr
        self.pid = pid
        self.killed = False

    async def communicate(self) -> tuple[bytes, bytes]:
        return self._stdout, self._stderr

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9

    async def wait(self) -> int:
        return -9


def test_syntax_gate_handles_utf8_bom_crlf_and_skips_deleted(tmp_path: Path) -> None:
    """Syntax gate parses raw bytes (BOM + CRLF), catches SyntaxError, and skips deleted files."""
    bom_crlf = tmp_path / "good.py"
    bom_crlf.write_bytes(b"\xef\xbb\xbfdef greet() -> str:\r\n    return 'ok'\r\n")

    ok, err = check_python_syntax(tmp_path, ["good.py", "deleted_file.py"])
    assert ok is True
    assert err == ""

    bad = tmp_path / "broken.py"
    bad.write_bytes(b"\xef\xbb\xbfdef broken(:\r\n    pass\r\n")
    ok2, err2 = check_python_syntax(tmp_path, ["broken.py"])
    assert ok2 is False
    assert "SyntaxError" in err2 and "broken.py" in err2


def test_parse_verification_command_allowlist_and_venv_preference(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Disallows shell injection / python -c, allows python -m pytest, prefers repo .venv."""
    venv_scripts = tmp_path / ".venv" / "Scripts"
    venv_scripts.mkdir(parents=True)
    venv_pytest = venv_scripts / "pytest.exe"
    venv_pytest.write_bytes(b"")
    venv_python = venv_scripts / "python.exe"
    venv_python.write_bytes(b"")

    exe, args, kind, from_venv = parse_verification_command("pytest -q tests\\test_a.py", tmp_path)
    assert exe == str(venv_pytest)
    assert args == ["-q", "tests\\test_a.py"]
    assert kind == "pytest"
    assert from_venv is True

    py_exe, py_args, py_kind, py_venv = parse_verification_command("python -m pytest -q", tmp_path)
    assert py_exe == str(venv_python)
    assert py_args == ["-m", "pytest", "-q"]
    assert py_kind == "pytest"
    assert py_venv is True

    for unsafe in (
        "pytest && rm -rf .",
        "pytest; echo pwn",
        "npm test -- & calc",
        "npm test %COMSPEC%",
        "npm test ^calc",
        "python -c 'import os'",
        "bash -c ls",
        "npm install evil",
        "mvn",
        "mvn -B",
        "mvn exec:exec",
        "mvn test -Dexec.executable=calc",
        "mvn clean install",
        "mvn -f evil.xml test",
    ):
        with pytest.raises(VerificationCommandError):
            parse_verification_command(unsafe, tmp_path)

    # Safe mvn goals are accepted while .cmd/.bat unsafe argv quotes are rejected
    monkeypatch.setattr(
        "zerotoken.verifier.gate.resolve_windows_executable",
        lambda name: r"C:\Tools\mvn.CMD" if name == "mvn" else None,
    )
    mvn_exe, mvn_args, mvn_kind, mvn_venv = parse_verification_command("mvn -B test", tmp_path)
    assert mvn_exe == r"C:\Tools\mvn.CMD"
    assert mvn_args == ["-B", "test"]
    assert mvn_kind == "mvn"
    assert mvn_venv is False

    mvn_exe2, mvn_args2, _, _ = parse_verification_command("mvn -q compile verify", tmp_path)
    assert mvn_exe2 == r"C:\Tools\mvn.CMD"
    assert mvn_args2 == ["-q", "compile", "verify"]

    monkeypatch.setattr(
        "zerotoken.verifier.gate.resolve_windows_executable",
        lambda name: r"C:\Tools\npm.cmd" if name == "npm" else None,
    )
    with pytest.raises(VerificationCommandError, match=r"\.CMD/\.BAT"):
        parse_verification_command('npm test -- --grep=a"b', tmp_path)

    # Fallback outside .venv sets from_venv=False; missing runner raises EnvironmentError
    monkeypatch.setattr(
        "zerotoken.verifier.gate.resolve_windows_executable",
        lambda name: r"C:\Global\ruff.exe" if name == "ruff" else None,
    )
    ruff_exe, ruff_from_venv = resolve_runner_executable("ruff", tmp_path)
    assert ruff_exe == r"C:\Global\ruff.exe"
    assert ruff_from_venv is False

    # Missing pytest in target .venv falls back to [sys.executable, "-m", "pytest", ...] before PATH
    monkeypatch.setattr("zerotoken.verifier.gate._current_python_has_pytest", lambda: True)
    bare_repo = tmp_path / "no_venv"
    bare_repo.mkdir()
    fb_exe, fb_args, fb_kind, fb_venv = parse_verification_command("pytest -q", bare_repo)
    assert fb_exe == sys.executable
    assert fb_args == ["-m", "pytest", "-q"]
    assert fb_kind == "pytest"
    assert fb_venv is False

    with pytest.raises(VerificationEnvironmentError):
        parse_verification_command("mypy src", tmp_path)


async def test_gate_ruff_blocking_rules_pytest_exit5_and_env_encoding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ruff uses blocking select rules only, pytest exit 5 passes, and env sets PYTHONUTF8=1."""
    (tmp_path / "app.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "tests").mkdir()
    captured_calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    monkeypatch.setattr(
        "zerotoken.verifier.gate.resolve_runner_executable",
        lambda name, root: (f"C:\\venv\\{name}.exe", True),
    )

    async def _fake_exec(*args: object, **kwargs: object) -> _FakeSubprocess:
        captured_calls.append((args, kwargs))
        exe = str(args[0])
        if "ruff" in exe:
            return _FakeSubprocess(0, b"", b"")
        return _FakeSubprocess(5, b"no tests ran", b"")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _fake_exec)

    res = await run_verification_gate(
        tmp_path,
        active_files=["app.py"],
        verification_cmd="pytest -q",
        config=VerifierConfig(ruff_blocking_rules="E9,F63,F7,F82"),
    )
    assert res.passed is True
    assert res.lint_ok is True
    assert res.tests_ok is True
    assert "exit code 5" in res.raw_output_tail

    ruff_args = captured_calls[0][0]
    assert "--select" in ruff_args and "E9,F63,F7,F82" in ruff_args
    sep_idx = ruff_args.index("--")
    assert ruff_args[sep_idx + 1 :] == ("app.py",)
    env_passed = captured_calls[0][1]["env"]
    assert isinstance(env_passed, dict)
    assert env_passed["PYTHONUTF8"] == "1"
    assert env_passed["PYTHONIOENCODING"] == "utf-8"

    # Exit code 5 on non-pytest runner (e.g. ruff) MUST fail, NOT pass!
    async def _ruff_exit5(*args: object, **kwargs: object) -> _FakeSubprocess:
        return _FakeSubprocess(5, b"", b"unexpected error")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _ruff_exit5)
    bad_res = await run_verification_gate(
        tmp_path,
        active_files=[],
        verification_cmd="ruff check .",
    )
    assert bad_res.passed is False


async def test_gate_baseline_delta_and_env_error_and_timeout_trim(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Gate compares against baseline failures, flags env errors, and trims timeout tails."""
    (tmp_path / "mod.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "tests").mkdir()

    monkeypatch.setattr(
        "zerotoken.verifier.gate.resolve_runner_executable",
        lambda name, root: (f"C:\\venv\\{name}.exe", True),
    )

    # 1. Baseline captures pre-existing failure
    async def _baseline_exec(*args: object, **kwargs: object) -> _FakeSubprocess:
        return _FakeSubprocess(1, b"FAILED tests/test_old.py::test_legacy\n", b"")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _baseline_exec)
    baseline = await capture_verification_baseline(tmp_path, verification_cmd="pytest -q")
    assert baseline.baseline_passed is False
    assert baseline.failing_tests == ["tests/test_old.py::test_legacy"]

    # Same pre-existing failure only -> gate PASSES (no NEW failures)
    res_same = await run_verification_gate(
        tmp_path,
        active_files=[],
        verification_cmd="pytest -q",
        baseline=baseline,
    )
    assert res_same.passed is True
    assert "No NEW or target test failures" in res_same.raw_output_tail

    # New failure introduced -> gate FAILS
    async def _new_fail_exec(*args: object, **kwargs: object) -> _FakeSubprocess:
        long_log = "\n".join(f"line {i}" for i in range(100))
        out = (
            f"{long_log}\n"
            "FAILED tests/test_old.py::test_legacy\n"
            "FAILED tests/test_new.py::test_new\n"
        )
        return _FakeSubprocess(1, out.encode("utf-8"), b"")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _new_fail_exec)
    res_new = await run_verification_gate(
        tmp_path,
        active_files=[],
        verification_cmd="pytest -q",
        config=VerifierConfig(max_output_tail_lines=10),
        baseline=baseline,
    )
    assert res_new.passed is False
    assert "Target/new test failures" in res_new.raw_output_tail
    assert "omitted" in res_new.raw_output_tail

    # 2. Missing module raises VerificationEnvironmentError immediately
    async def _missing_mod_exec(*args: object, **kwargs: object) -> _FakeSubprocess:
        return _FakeSubprocess(1, b"", b"No module named pytest")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _missing_mod_exec)
    with pytest.raises(VerificationEnvironmentError):
        await run_verification_gate(
            tmp_path,
            active_files=[],
            verification_cmd="python -m pytest -q",
            baseline=VerificationBaseline(),
        )

    # 3. Timeout kills process cleanly
    hanging = _FakeSubprocess(None, b"", b"", pid=0)

    async def _hang() -> tuple[bytes, bytes]:
        await asyncio.sleep(5)
        return b"", b""

    hanging.communicate = _hang  # type: ignore[method-assign]

    async def _hang_exec(*args: object, **kwargs: object) -> _FakeSubprocess:
        return hanging

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _hang_exec)
    timeout_res = await run_verification_gate(
        tmp_path,
        active_files=[],
        verification_cmd="pytest -q",
        config=VerifierConfig(command_timeout_sec=0.05),
    )
    assert timeout_res.passed is False
    assert hanging.killed is True
    assert "timed out" in timeout_res.error_summary.lower()


async def test_baseline_does_not_ignore_target_failing_test_and_warns_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Still-failing target tests fail the gate; fallback warns once per process per runner."""
    reset_fallback_warning_cache()
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "calc.py").write_text("def avg(a, b):\n    return a\n", encoding="utf-8")
    (tmp_path / "tests").mkdir()

    baseline = VerificationBaseline(
        failing_tests=[
            "tests/test_calc.py::test_average",
            "tests/test_legacy.py::test_old",
            "tests/test_misc.py::test_special_case",
        ],
        baseline_passed=False,
    )

    monkeypatch.setattr(
        "zerotoken.verifier.gate.resolve_runner_executable",
        lambda name, root: (f"C:\\global\\{name}.exe", False),
    )

    # 1. Target test `test_calc.py::test_average` still failing -> MUST FAIL gate
    async def _still_failing_target(*args: object, **kwargs: object) -> _FakeSubprocess:
        if "ruff" in str(args[0]):
            return _FakeSubprocess(0, b"", b"")
        return _FakeSubprocess(
            1,
            b"FAILED tests/test_calc.py::test_average\nFAILED tests/test_legacy.py::test_old\n",
            b"",
        )

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _still_failing_target)
    res_target_fail = await run_verification_gate(
        tmp_path,
        active_files=["src/calc.py"],
        verification_cmd="pytest -q",
        baseline=baseline,
    )
    assert res_target_fail.passed is False
    assert "test_average" in res_target_fail.error_summary
    assert "C:\\global\\ruff.exe" in res_target_fail.raw_output_tail
    assert "C:\\global\\pytest.exe" in res_target_fail.raw_output_tail

    # 2. Task-referenced test `test_special_case` still failing -> MUST FAIL gate
    async def _task_mentioned_fail(*args: object, **kwargs: object) -> _FakeSubprocess:
        return _FakeSubprocess(1, b"FAILED tests/test_misc.py::test_special_case\n", b"")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _task_mentioned_fail)
    res_prompt_fail = await run_verification_gate(
        tmp_path,
        active_files=[],
        verification_cmd="pytest -q",
        baseline=baseline,
        task_text="Fix test_special_case handling",
    )
    assert res_prompt_fail.passed is False
    assert "test_special_case" in res_prompt_fail.error_summary

    # 3. Once target test turns green and only unrelated legacy test fails -> PASSES
    async def _only_unrelated(*args: object, **kwargs: object) -> _FakeSubprocess:
        if "ruff" in str(args[0]):
            return _FakeSubprocess(0, b"", b"")
        return _FakeSubprocess(1, b"FAILED tests/test_legacy.py::test_old\n", b"")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _only_unrelated)
    res_ok = await run_verification_gate(
        tmp_path,
        active_files=["src/calc.py"],
        verification_cmd="pytest -q",
        baseline=baseline,
    )
    assert res_ok.passed is True
    # Second gate run MUST NOT re-emit the fallback warning in the same process
    assert "falling back to C:\\global\\pytest.exe" not in res_ok.raw_output_tail

    # 3b. skip_tests=True runs syntax + ruff only and skips pytest completely
    called_cmds: list[str] = []

    async def _ruff_only(*args: object, **kwargs: object) -> _FakeSubprocess:
        called_cmds.append(str(args[0]))
        return _FakeSubprocess(0, b"", b"")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _ruff_only)
    res_skip = await run_verification_gate(
        tmp_path,
        active_files=["src/calc.py"],
        verification_cmd="pytest -q",
        baseline=baseline,
        skip_tests=True,
    )
    assert res_skip.passed is True
    assert len(called_cmds) == 1 and "ruff" in called_cmds[0]

    # 4. Missing pytest in both .venv and PATH raises VerificationEnvironmentError
    monkeypatch.setattr(
        "zerotoken.verifier.gate.resolve_runner_executable",
        lambda name, root: (None, False),
    )
    with pytest.raises(VerificationEnvironmentError, match="pytest"):
        await run_verification_gate(
            tmp_path,
            active_files=[],
            verification_cmd="pytest -q",
        )


async def test_gate_enable_mypy_passes_fails_and_skips_when_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`verifier.enable_mypy` runs mypy on active Python files and degrades cleanly if missing."""
    reset_fallback_warning_cache()
    (tmp_path / "typed_mod.py").write_text("x: int = 1\n", encoding="utf-8")

    invoked: list[tuple[object, ...]] = []

    monkeypatch.setattr(
        "zerotoken.verifier.gate.resolve_runner_executable",
        lambda name, root: (f"C:\\venv\\{name}.exe", True),
    )

    # 1. Passing mypy
    async def _mypy_pass(*args: object, **kwargs: object) -> _FakeSubprocess:
        invoked.append(args)
        return _FakeSubprocess(0, b"Success: no issues found\n", b"")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _mypy_pass)
    res_pass = await run_verification_gate(
        tmp_path,
        active_files=["typed_mod.py"],
        verification_cmd=None,
        config=VerifierConfig(enable_ruff=False, enable_mypy=True),
    )
    assert res_pass.passed is True
    assert res_pass.lint_ok is True
    assert len(invoked) == 1
    assert invoked[0] == ("C:\\venv\\mypy.exe", "--", "typed_mod.py")

    # 2. Failing mypy blocks the gate
    async def _mypy_fail(*args: object, **kwargs: object) -> _FakeSubprocess:
        return _FakeSubprocess(1, b"typed_mod.py:1: error: Incompatible types\n", b"")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _mypy_fail)
    res_fail = await run_verification_gate(
        tmp_path,
        active_files=["typed_mod.py"],
        verification_cmd=None,
        config=VerifierConfig(enable_ruff=False, enable_mypy=True),
    )
    assert res_fail.passed is False
    assert res_fail.syntax_ok is True
    assert res_fail.lint_ok is False
    assert "mypy" in res_fail.error_summary.lower()
    assert "Incompatible types" in res_fail.raw_output_tail

    # 3. Missing mypy skips gracefully with a note
    monkeypatch.setattr(
        "zerotoken.verifier.gate.resolve_runner_executable",
        lambda name, root: (None, False),
    )
    res_skip = await run_verification_gate(
        tmp_path,
        active_files=["typed_mod.py"],
        verification_cmd=None,
        config=VerifierConfig(enable_ruff=False, enable_mypy=True),
    )
    assert res_skip.passed is True
    assert "mypy not found" in res_skip.raw_output_tail.lower()
