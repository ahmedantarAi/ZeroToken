"""Offline unit tests for Windows-safe BYO-CLI adapters (`cli_adapters/`)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from zerotoken.cli_adapters import build_cli_adapter
from zerotoken.cli_adapters.base import (
    CLIInvocationError,
    CLIParseError,
    CLITimeoutError,
    to_strict_json_schema,
)
from zerotoken.cli_adapters.gemini import GeminiCLIAdapter
from zerotoken.cli_adapters.generic import CodexCLIAdapter
from zerotoken.config import SupervisorCLIConfig, default_supervisor_clis
from zerotoken.schemas import CapabilityTag, ExecutionPlan, PlanCritique, SubTask


class _FakeCLIProcess:
    def __init__(
        self,
        returncode: int | None,
        stdout: bytes,
        stderr: bytes,
        pid: int = 0,
        on_communicate: object | None = None,
    ) -> None:
        self.returncode = returncode
        self._stdout = stdout
        self._stderr = stderr
        self.pid = pid
        self.killed = False
        self.received_stdin: bytes = b""
        self._on_communicate = on_communicate

    async def communicate(self, input_data: bytes | None = None) -> tuple[bytes, bytes]:
        self.received_stdin = input_data or b""
        if callable(self._on_communicate):
            self._on_communicate()
        return self._stdout, self._stderr

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9

    async def wait(self) -> int:
        return -9


def test_to_strict_json_schema_recursive_and_cmd_argv_safety() -> None:
    """Strict schema flattens $defs, closes objects, strips unsupported keys; CMD argv safe."""
    strict = to_strict_json_schema(ExecutionPlan.model_json_schema())
    assert "$defs" not in strict
    assert "$ref" not in json.dumps(strict)
    assert strict["additionalProperties"] is False
    assert set(strict["required"]) == {"summary", "subtasks", "global_verification_cmd"}

    subtask_schema = strict["properties"]["subtasks"]["items"]
    assert subtask_schema["additionalProperties"] is False
    assert "id" in subtask_schema["required"]
    assert "minLength" not in subtask_schema["properties"]["id"]
    assert "Constraints:" in subtask_schema["properties"]["id"]["description"]

    critique_strict = to_strict_json_schema(PlanCritique.model_json_schema())
    issue_schema = critique_strict["properties"]["issues"]["items"]
    assert issue_schema["additionalProperties"] is False
    assert "anyOf" in issue_schema["properties"]["target_subtask_id"]

    # Default Windows .CMD templates contain none of &, %, ^, |, ", \n, \r
    unsafe_chars = set('&%^|"\n\r')
    for cli_cfg in default_supervisor_clis():
        for arg in cli_cfg.command[1:]:
            assert not (set(arg) & unsafe_chars), f"Unsafe char in {cli_cfg.name}: {arg!r}"


async def test_gemini_adapter_empty_cwd_long_stdin_and_envelope_stats(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GeminiCLIAdapter runs in empty temp cwd, pipes >12k UTF-8 stdin, and unwraps -o json."""
    recorded: dict[str, object] = {}
    cwd_was_empty = False

    monkeypatch.setattr(
        "zerotoken.cli_adapters.base.resolve_windows_executable",
        lambda cmd: r"C:\Users\dev\AppData\Roaming\npm\gemini.CMD",
    )

    plan_json = ExecutionPlan(
        summary="Fix calc",
        subtasks=[
            SubTask(
                id="t1",
                title="Fix add",
                target_files=["src/calc.py"],
                capability=CapabilityTag.CODING,
                instructions="Fix add(a, b)",
            )
        ],
    ).model_dump_json()

    envelope = json.dumps(
        {
            "response": f"```json\n{plan_json}\n```",
            "stats": {
                "models": {
                    "gemini-2.5-pro": {
                        "tokens": {"prompt": 3100, "candidates": 140},
                    }
                }
            },
        }
    )

    async def _fake_exec(*args: object, **kwargs: object) -> _FakeCLIProcess:
        nonlocal cwd_was_empty
        cwd_path = Path(str(kwargs["cwd"]))
        cwd_was_empty = cwd_path.is_dir() and list(cwd_path.iterdir()) == []
        recorded["args"] = args
        recorded["cwd"] = cwd_path
        recorded["env"] = kwargs["env"]
        proc = _FakeCLIProcess(0, f"Hook banner\n{envelope}".encode(), b"")
        recorded["proc"] = proc
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _fake_exec)

    gemini_cfg = next(c for c in default_supervisor_clis() if c.name == "gemini")
    adapter = GeminiCLIAdapter(
        name="gemini",
        command=gemini_cfg.command,
        default_timeout_sec=180,
    )

    long_prompt = "Context UTF-8 café 🚀 " + ("x" * 12_000)
    parsed, metrics = await adapter.invoke("System prompt", long_prompt, ExecutionPlan)

    assert parsed.summary == "Fix calc"
    assert cwd_was_empty is True
    assert not Path(str(recorded["cwd"])).exists()  # cleaned up in finally
    proc = recorded["proc"]
    assert isinstance(proc, _FakeCLIProcess)
    assert len(proc.received_stdin.decode("utf-8")) > 12_000
    assert metrics.est_input_tokens == 3100
    assert metrics.est_output_tokens == 140
    assert metrics.token_source == "cli_reported"
    assert metrics.retries == 0
    env = recorded["env"]
    assert isinstance(env, dict) and env["PYTHONUTF8"] == "1"

    # Rejects unsafe .CMD argv injection
    bad_adapter = GeminiCLIAdapter(
        name="gemini",
        command=["gemini", "-p", "ok & calc.exe"],
    )
    with pytest.raises(CLIInvocationError, match="Unsafe character"):
        await bad_adapter.invoke("sys", "usr", ExecutionPlan)


async def test_codex_adapter_schema_output_files_and_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CodexCLIAdapter writes strict schema, reads -o output_file, and cleans up temp dirs."""
    seen_schema_path: list[Path] = []
    seen_schema_valid = False

    monkeypatch.setattr(
        "zerotoken.cli_adapters.base.resolve_windows_executable",
        lambda cmd: r"C:\Users\dev\AppData\Roaming\npm\codex.CMD",
    )

    critique_json = PlanCritique(
        approved=True,
        issues=[],
        overall_assessment="Looks good",
    ).model_dump_json()

    async def _fake_exec(*args: object, **kwargs: object) -> _FakeCLIProcess:
        nonlocal seen_schema_valid
        argv = [str(a) for a in args]
        schema_idx = argv.index("--output-schema") + 1
        out_idx = argv.index("-o") + 1
        schema_path = Path(argv[schema_idx])
        out_path = Path(argv[out_idx])
        seen_schema_path.append(schema_path)
        schema_data = json.loads(schema_path.read_text(encoding="utf-8"))
        seen_schema_valid = (
            schema_data.get("additionalProperties") is False and "$defs" not in schema_data
        )
        # Ensure cwd stays completely empty (io_dir is separate from cwd)
        assert list(Path(str(kwargs["cwd"])).iterdir()) == []
        out_path.write_text(critique_json, encoding="utf-8")
        return _FakeCLIProcess(0, b"", b"")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _fake_exec)

    codex_cfg = next(c for c in default_supervisor_clis() if c.name == "codex")
    adapter = CodexCLIAdapter(name="codex", command=codex_cfg.command)
    parsed, metrics = await adapter.invoke("Critic sys", "Check plan", PlanCritique)

    assert parsed.approved is True
    assert seen_schema_valid is True
    assert not seen_schema_path[0].exists()
    assert metrics.token_source == "input_only_estimate"
    assert metrics.est_input_tokens > 0


async def test_adapter_format_repair_retry_parse_error_and_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Adapter retries once with Pydantic validation error, or raises CLIParseError/Timeout."""
    monkeypatch.setattr(
        "zerotoken.cli_adapters.base.resolve_windows_executable",
        lambda cmd: r"C:\bin\gemini.CMD",
    )

    calls = 0
    valid_json = PlanCritique(approved=True, issues=[], overall_assessment="ok").model_dump_json()

    async def _repair_exec(*args: object, **kwargs: object) -> _FakeCLIProcess:
        nonlocal calls
        calls += 1
        if calls == 1:
            return _FakeCLIProcess(
                0,
                json.dumps({"response": '{"approved": "not_a_bool"}'}).encode("utf-8"),
                b"",
            )
        return _FakeCLIProcess(
            0,
            json.dumps({"response": valid_json}).encode("utf-8"),
            b"",
        )

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _repair_exec)
    adapter = GeminiCLIAdapter(name="gemini", command=["gemini", "-p", "ok", "-o", "json"])

    repaired, metrics = await adapter.invoke("sys", "usr", PlanCritique)
    assert repaired.approved is True
    assert calls == 2
    assert metrics.retries == 1

    # Always malformed -> CLIParseError after 1 retry
    async def _always_bad(*args: object, **kwargs: object) -> _FakeCLIProcess:
        return _FakeCLIProcess(0, json.dumps({"response": "not json"}).encode("utf-8"), b"")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _always_bad)
    with pytest.raises(CLIParseError) as exc_info:
        await adapter.invoke("sys", "usr", PlanCritique)
    assert exc_info.value.metrics.retries == 1

    # Timeout -> CLITimeoutError with process killed
    hanging = _FakeCLIProcess(None, b"", b"", pid=0)

    async def _hang(input_data: bytes | None = None) -> tuple[bytes, bytes]:
        await asyncio.sleep(5)
        return b"", b""

    hanging.communicate = _hang  # type: ignore[method-assign]

    async def _hang_exec(*args: object, **kwargs: object) -> _FakeCLIProcess:
        return hanging

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _hang_exec)
    with pytest.raises(CLITimeoutError) as timeout_exc:
        await adapter.invoke("sys", "usr", PlanCritique, timeout_sec=0.05)
    assert timeout_exc.value.error_category == "timeout"
    assert "timeout_sec" in timeout_exc.value.fix_hint


async def test_cli_error_classification_skips_format_repair_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Auth, model_not_found, and quota errors raise immediately without repair retry."""
    monkeypatch.setattr(
        "zerotoken.cli_adapters.base.resolve_windows_executable",
        lambda cmd: r"C:\bin\cli.CMD",
    )

    # 1. Auth 401 (both non-zero exit AND rc=0 error payload) -> 1 call, no retry
    for rc, stdout_b, stderr_b in [
        (1, b"", b"401 UNAUTHENTICATED: API key not valid"),
        (
            0,
            json.dumps(
                {"error": {"code": 401, "message": "ACCESS_TOKEN_TYPE_UNSUPPORTED"}}
            ).encode("utf-8"),
            b"",
        ),
    ]:
        calls = 0

        async def _auth_exec(
            *args: object,
            _rc: int = rc,
            _out: bytes = stdout_b,
            _err: bytes = stderr_b,
            **kwargs: object,
        ) -> _FakeCLIProcess:
            nonlocal calls
            calls += 1
            return _FakeCLIProcess(_rc, _out, _err)

        monkeypatch.setattr(asyncio, "create_subprocess_exec", _auth_exec)
        gemini = GeminiCLIAdapter(name="gemini", command=["gemini", "-p", "ok", "-o", "json"])
        with pytest.raises(CLIInvocationError) as auth_exc:
            await gemini.invoke("sys", "usr", PlanCritique)
        assert calls == 1
        assert auth_exc.value.error_category == "auth"
        assert "Fix hint:" in str(auth_exc.value)
        assert "Gemini CLI" in auth_exc.value.fix_hint

    # 2. model_not_found -> 1 call, no retry, actionable zerotoken.yaml hint
    model_calls = 0

    async def _model_exec(*args: object, **kwargs: object) -> _FakeCLIProcess:
        nonlocal model_calls
        model_calls += 1
        return _FakeCLIProcess(
            1,
            b"",
            b'ERROR: {"error":{"code":"model_not_found","message":"The gpt-6-luna model..."}}',
        )

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _model_exec)
    codex = CodexCLIAdapter(name="codex", command=["codex", "exec", "-"])
    with pytest.raises(CLIInvocationError) as model_exc:
        await codex.invoke("sys", "usr", PlanCritique)
    assert model_calls == 1
    assert model_exc.value.error_category == "model_not_found"
    assert "zerotoken.yaml" in model_exc.value.fix_hint

    # 3. 429 quota -> 1 call, no retry, --tier 1 / --fallback-local hint (even if rc=0 text)
    quota_calls = 0

    async def _quota_exec(*args: object, **kwargs: object) -> _FakeCLIProcess:
        nonlocal quota_calls
        quota_calls += 1
        return _FakeCLIProcess(0, b"429 RESOURCE_EXHAUSTED quota exceeded", b"")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _quota_exec)
    with pytest.raises(CLIInvocationError) as quota_exc:
        await codex.invoke("sys", "usr", PlanCritique)
    assert quota_calls == 1
    assert quota_exc.value.error_category == "quota"
    assert "--fallback-local" in quota_exc.value.fix_hint


async def test_supervisor_cli_model_override_injection_and_cmd_safety(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`SupervisorCLIConfig.model` passes `-m <model>` without modifying global CLI configs."""
    captured_argvs: list[tuple[object, ...]] = []
    valid_critique = PlanCritique(
        approved=True, issues=[], overall_assessment="ok"
    ).model_dump_json()

    monkeypatch.setattr(
        "zerotoken.cli_adapters.base.resolve_windows_executable",
        lambda cmd: rf"C:\bin\{cmd}.CMD",
    )

    async def _fake_exec(*args: object, **kwargs: object) -> _FakeCLIProcess:
        captured_argvs.append(args)
        argv = [str(a) for a in args]
        if "-o" in argv:
            out_next = argv[argv.index("-o") + 1]
            if out_next != "json":
                Path(out_next).write_text(valid_critique, encoding="utf-8")
                return _FakeCLIProcess(0, b"", b"")
        return _FakeCLIProcess(0, json.dumps({"response": valid_critique}).encode("utf-8"), b"")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _fake_exec)

    gem_cfg = SupervisorCLIConfig(
        name="gemini",
        adapter="gemini",
        command=["gemini", "-p", "ok", "-o", "json"],
        model="gemini-2.5-flash",
    )
    gem_adapter = build_cli_adapter(gem_cfg)
    await gem_adapter.invoke("sys", "usr", PlanCritique)
    assert list(captured_argvs[-1][-2:]) == ["-m", "gemini-2.5-flash"]

    codex_cfg = SupervisorCLIConfig(
        name="codex",
        adapter="codex",
        command=["codex", "exec", "-", "-s", "read-only", "-o", "{output_file}"],
        model="gpt-5.4",
    )
    codex_adapter = build_cli_adapter(codex_cfg)
    await codex_adapter.invoke("sys", "usr", PlanCritique)
    codex_argv = [str(a) for a in captured_argvs[-1]]
    assert codex_argv[1:4] == ["exec", "-m", "gpt-5.4"]

    # Rejects unsafe .CMD characters inside model override
    bad_codex = build_cli_adapter(
        SupervisorCLIConfig(
            name="codex",
            adapter="codex",
            command=["codex", "exec", "-"],
            model="bad&calc",
        )
    )
    with pytest.raises(CLIInvocationError, match="Unsafe character"):
        await bad_codex.invoke("sys", "usr", PlanCritique)
