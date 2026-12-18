"""Windows-safe BYO-CLI base adapter, strict schema helper, and probing utilities."""

from __future__ import annotations

import asyncio
import copy
import json
import os
import shutil
import subprocess
import tempfile
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, ValidationError

from zerotoken.local.ollama_client import (
    extract_outermost_json_object,
    inline_json_schema_refs,
    strip_thinking_and_fences,
)
from zerotoken.schemas import CLICallMetrics, CLIProbeResult

T = TypeVar("T", bound=BaseModel)

CLIErrorCategory = Literal["auth", "model_not_found", "quota", "timeout", "invocation", "parse"]
_CMD_UNSAFE_CHARS = ("&", "%", "^", "|", '"', "\n", "\r")
_STRICT_STRIPPED_KEYS = (
    "default",
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "minLength",
    "maxLength",
    "minItems",
    "maxItems",
)
_AUTH_ERROR_PATTERNS = (
    "401",
    "unauthenticated",
    "unauthorized",
    "api key not valid",
    "access_token_type_unsupported",
    "invalid_api_key",
    "authentication failed",
    "login required",
    "not authenticated",
    "invalid credentials",
)
_MODEL_ERROR_PATTERNS = (
    "model_not_found",
    "model_not_in_accessible_catalog",
    "not supported when using",
    "model not found",
    "unknown model",
    "invalid model",
)
_QUOTA_ERROR_PATTERNS = (
    "429",
    "quota",
    "rate limit",
    "rate_limit",
    "resource_exhausted",
    "too many requests",
    "insufficient_quota",
)


def classify_cli_error(
    detail: str,
    *,
    is_timeout: bool = False,
    cli_name: str = "",
) -> tuple[CLIErrorCategory, str]:
    """Classify a Supervisor CLI failure and return `(category, actionable_fix_hint)`."""
    if is_timeout:
        target = cli_name or "this CLI"
        return (
            "timeout",
            f"Increase `timeout_sec` for {target} in zerotoken.yaml "
            "or check CLI/network responsiveness.",
        )

    lowered = detail.lower()
    if any(pat in lowered for pat in _AUTH_ERROR_PATTERNS):
        lower_cli = cli_name.lower()
        if "gemini" in lower_cli:
            hint = "Re-authenticate Gemini CLI or check ~/.gemini credentials/auth mode."
        elif "codex" in lower_cli:
            hint = "Re-authenticate Codex CLI with 'codex login'."
        else:
            hint = "Re-authenticate this Supervisor CLI and verify active credentials."
        return "auth", hint

    if any(pat in lowered for pat in _MODEL_ERROR_PATTERNS):
        return (
            "model_not_found",
            "Set an accessible `model:` override for this CLI in zerotoken.yaml "
            "(passed via `-m <model>`) without modifying your global CLI config.",
        )

    if any(pat in lowered for pat in _QUOTA_ERROR_PATTERNS):
        return (
            "quota",
            "Wait for quota reset, switch to another enabled CLI, "
            "or re-run with '--tier 1' / '--fallback-local'.",
        )

    return (
        "invocation",
        "Inspect CLI output above or run `zt doctor --deep` to verify CLI access.",
    )


class CLIAdapterError(RuntimeError):
    """Base exception for Supervisor CLI adapter failures."""

    def __init__(
        self,
        message: str,
        *,
        error_category: CLIErrorCategory = "invocation",
        fix_hint: str = "",
    ) -> None:
        self.error_category: CLIErrorCategory = error_category
        self.fix_hint = fix_hint
        super().__init__(message)


class CLIInvocationError(CLIAdapterError):
    """Raised when launching or running a Supervisor CLI fails."""

    def __init__(
        self,
        message: str,
        metrics: CLICallMetrics | None = None,
        *,
        error_category: CLIErrorCategory | None = None,
        fix_hint: str | None = None,
        cli_name: str = "",
    ) -> None:
        inferred_name = cli_name or (metrics.cli_name if metrics is not None else "")
        classified_cat, classified_hint = classify_cli_error(message, cli_name=inferred_name)
        resolved_cat: CLIErrorCategory = (
            error_category if error_category is not None else classified_cat
        )
        resolved_hint = fix_hint if fix_hint is not None else classified_hint
        full_msg = message
        if resolved_hint and "Fix hint:" not in message:
            full_msg = f"{message} Fix hint: {resolved_hint}"
        self.metrics = metrics
        super().__init__(full_msg, error_category=resolved_cat, fix_hint=resolved_hint)


class CLITimeoutError(CLIAdapterError):
    """Raised when a Supervisor CLI call exceeds its timeout."""

    def __init__(
        self,
        message: str,
        metrics: CLICallMetrics | None = None,
        *,
        cli_name: str = "",
    ) -> None:
        inferred_name = cli_name or (metrics.cli_name if metrics is not None else "")
        _, resolved_hint = classify_cli_error(message, is_timeout=True, cli_name=inferred_name)
        full_msg = f"{message} Fix hint: {resolved_hint}" if "Fix hint:" not in message else message
        self.metrics = metrics
        super().__init__(full_msg, error_category="timeout", fix_hint=resolved_hint)


class CLIParseError(CLIAdapterError):
    """Raised when a Supervisor CLI fails Pydantic JSON validation after retry."""

    def __init__(
        self,
        raw_output: str,
        validation_error: str,
        metrics: CLICallMetrics,
    ) -> None:
        self.raw_output = raw_output
        self.validation_error = validation_error
        self.metrics = metrics
        hint = "CLI returned malformed JSON after 1 format-repair retry."
        super().__init__(
            f"CLI {metrics.cli_name!r} returned invalid JSON after retry: {validation_error}",
            error_category="parse",
            fix_hint=hint,
        )


def _inject_model_args(args: list[str], model: str | None) -> list[str]:
    """Inject `-m <model>` when configured and not already present in command args."""
    if not model:
        return list(args)
    if any(a in ("-m", "--model") or a.startswith("--model=") for a in args):
        return list(args)
    updated = list(args)
    if updated and updated[0] == "exec":
        return ["exec", "-m", model, *updated[1:]]
    return [*updated, "-m", model]


def resolve_windows_executable(command_name: str) -> str | None:
    """Resolve a command (including `.CMD`/`.BAT`/`.EXE` shims on Windows) via PATH."""
    return shutil.which(command_name)


def _extract_cli_error_detail(stderr_text: str, stdout_text: str, max_lines: int = 8) -> str:
    """Extract the most informative error lines from CLI stderr/stdout tails."""
    combined = "\n".join(part for part in (stderr_text.strip(), stdout_text.strip()) if part)
    lines = [line.strip() for line in combined.splitlines() if line.strip()]
    if not lines:
        return ""
    error_lines = [line for line in lines if "error" in line.lower() or "401" in line]
    if error_lines:
        return " | ".join(error_lines[-3:])[:400]
    return " | ".join(lines[-max_lines:])[:400]


def _validate_cmd_argv(resolved_exe: str, args: list[str]) -> None:
    """Reject shell metacharacters and quotes in argv when invoking Windows `.CMD`/`.BAT` shims."""
    if not resolved_exe.lower().endswith((".cmd", ".bat")):
        return
    for arg in args:
        for ch in _CMD_UNSAFE_CHARS:
            if ch in arg:
                raise CLIInvocationError(
                    f"Unsafe character {ch!r} in Windows .CMD argument {arg!r}"
                )


def to_strict_json_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Convert a Pydantic JSON schema into an inlined strict JSON schema."""
    inlined = inline_json_schema_refs(copy.deepcopy(schema))

    def _transform(node: Any) -> Any:
        if isinstance(node, list):
            return [_transform(item) for item in node]
        if not isinstance(node, dict):
            return node

        out: dict[str, Any] = {}
        constraint_notes: list[str] = []

        for key, value in node.items():
            if key in _STRICT_STRIPPED_KEYS:
                constraint_notes.append(f"{key}={value!r}")
                continue
            out[key] = _transform(value)

        if constraint_notes:
            existing_desc = str(out.get("description") or "").strip()
            note = f"Constraints: {', '.join(constraint_notes)}"
            out["description"] = f"{existing_desc} ({note})" if existing_desc else note

        props = out.get("properties")
        if isinstance(props, dict):
            out["additionalProperties"] = False
            out["required"] = list(props.keys())
        elif out.get("type") == "object" and "additionalProperties" not in out:
            out["additionalProperties"] = False

        return out

    transformed = _transform(inlined)
    return transformed if isinstance(transformed, dict) else {}


async def _kill_process_tree(proc: asyncio.subprocess.Process) -> None:
    if proc.returncode is not None:
        return
    pid = getattr(proc, "pid", 0)
    if os.name == "nt" and pid:
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(pid)],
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


async def probe_cli_executable(
    name: str,
    command_name: str,
    version_args: list[str] | None = None,
    timeout_sec: float = 10.0,
) -> CLIProbeResult:
    """Probe an external CLI executable safely without shell=True."""
    resolved = resolve_windows_executable(command_name)
    if resolved is None:
        return CLIProbeResult(
            name=name,
            executable_path=None,
            available=False,
            version=None,
            error="Executable not found on PATH",
        )

    args = version_args if version_args is not None else ["--version"]
    proc: asyncio.subprocess.Process | None = None
    try:
        proc = await asyncio.create_subprocess_exec(
            resolved,
            *args,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout_bytes, stderr_bytes = await asyncio.wait_for(
            proc.communicate(),
            timeout=timeout_sec,
        )
    except TimeoutError:
        if proc is not None:
            await _kill_process_tree(proc)
        return CLIProbeResult(
            name=name,
            executable_path=resolved,
            available=False,
            version=None,
            error=f"Timed out after {timeout_sec:.1f}s",
        )
    except OSError as exc:
        return CLIProbeResult(
            name=name,
            executable_path=resolved,
            available=False,
            version=None,
            error=str(exc),
        )

    stdout_text = stdout_bytes.decode("utf-8", errors="replace")
    stderr_text = stderr_bytes.decode("utf-8", errors="replace")
    lines = [line.strip() for line in stdout_text.splitlines() if line.strip()]
    stderr_lines = [line.strip() for line in stderr_text.splitlines() if line.strip()]
    version_line = (lines[0] if lines else None) or (stderr_lines[0] if stderr_lines else None)

    if proc.returncode == 0:
        return CLIProbeResult(
            name=name,
            executable_path=resolved,
            available=True,
            version=version_line,
            error=None,
        )

    err_detail = _extract_cli_error_detail(stderr_text, stdout_text)
    return CLIProbeResult(
        name=name,
        executable_path=resolved,
        available=False,
        version=version_line,
        error=f"Exited with code {proc.returncode}" + (f": {err_detail}" if err_detail else ""),
    )


class BaseCLIAdapter(ABC):
    """Abstract contract for Windows-safe Supervisor CLI adapters."""

    name: str

    @abstractmethod
    async def is_available(self) -> bool:
        """Return True if the CLI executable is installed and responsive."""

    @abstractmethod
    async def invoke(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        timeout_sec: float = 180,
    ) -> tuple[T, CLICallMetrics]:
        """Invoke the CLI via UTF-8 stdin and return a validated Pydantic response."""


def _build_stdin_payload(
    system_prompt: str,
    user_prompt: str,
    response_model: type[BaseModel],
) -> str:
    schema_json = json.dumps(to_strict_json_schema(response_model.model_json_schema()), indent=2)
    return (
        "=== SYSTEM INSTRUCTIONS ===\n"
        f"{system_prompt.strip()}\n\n"
        "=== REQUIRED JSON SCHEMA ===\n"
        "Return ONLY valid JSON conforming strictly to this schema "
        "(no prose, no markdown fences if avoidable):\n"
        f"{schema_json}\n\n"
        "=== USER REQUEST ===\n"
        f"{user_prompt.strip()}\n"
    )


def _build_repair_stdin_payload(
    original_payload: str,
    bad_output: str,
    validation_error: str,
) -> str:
    snippet = bad_output.strip()[:2000]
    return (
        f"{original_payload}\n\n"
        "=== PREVIOUS OUTPUT FAILED JSON SCHEMA VALIDATION ===\n"
        f"Validation error:\n{validation_error}\n\n"
        f"Previous output snippet:\n{snippet}\n\n"
        "Repair the output and respond with ONLY valid JSON matching the schema above.\n"
    )


def _validate_model_json(raw_text: str, response_model: type[T]) -> T:
    cleaned = strip_thinking_and_fences(raw_text)
    try:
        return response_model.model_validate_json(cleaned)
    except ValidationError as first_exc:
        extracted = extract_outermost_json_object(cleaned)
        if extracted is not None and extracted != cleaned:
            return response_model.model_validate_json(extracted)
        raise first_exc


class SubprocessCLIAdapter(BaseCLIAdapter):
    """Windows-safe headless CLI adapter piping UTF-8 prompts via stdin in an empty temp cwd."""

    def __init__(
        self,
        name: str,
        command: list[str],
        model: str | None = None,
        version_args: list[str] | None = None,
        probe_timeout_sec: float = 10.0,
        default_timeout_sec: int = 180,
    ) -> None:
        self.name = name
        self.command = list(command)
        self.model = model
        self.version_args = version_args if version_args is not None else ["--version"]
        self.probe_timeout_sec = probe_timeout_sec
        self.default_timeout_sec = default_timeout_sec

    async def is_available(self) -> bool:
        """Return True if the configured CLI executable is installed and responsive."""
        probe = await probe_cli_executable(
            name=self.name,
            command_name=self.command[0],
            version_args=self.version_args,
            timeout_sec=self.probe_timeout_sec,
        )
        return probe.available

    def _prepare_invocation(
        self,
        response_model: type[BaseModel],
        io_dir: Path,
    ) -> tuple[list[str], Path | None]:
        """Return `(args_after_executable, optional_output_file)` for one subprocess call."""
        _ = response_model, io_dir
        return list(self.command[1:]), None

    def _extract_text_and_tokens(
        self,
        stdout_text: str,
        stderr_text: str,
        output_file: Path | None,
        stdin_payload: str,
        response_model: type[BaseModel],
    ) -> tuple[str, int, int, Literal["cli_reported", "input_only_estimate"]]:
        """Extract candidate JSON text and token counts from CLI output."""
        _ = stderr_text, output_file, response_model
        est_in = max(1, len(stdin_payload) // 4)
        return stdout_text, est_in, 0, "input_only_estimate"

    async def _run_once(
        self,
        resolved_exe: str,
        args: list[str],
        stdin_payload: str,
        timeout_sec: float,
    ) -> tuple[int, str, str, float]:
        _validate_cmd_argv(resolved_exe, args)
        env = dict(os.environ)
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"

        started = time.perf_counter()
        proc: asyncio.subprocess.Process | None = None
        with tempfile.TemporaryDirectory(
            prefix="zt_cli_cwd_", ignore_cleanup_errors=True
        ) as empty_cwd:
            try:
                proc = await asyncio.create_subprocess_exec(
                    resolved_exe,
                    *args,
                    cwd=empty_cwd,
                    env=env,
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                stdout_bytes, stderr_bytes = await asyncio.wait_for(
                    proc.communicate(stdin_payload.encode("utf-8")),
                    timeout=float(timeout_sec),
                )
            except TimeoutError as exc:
                if proc is not None:
                    await _kill_process_tree(proc)
                elapsed = time.perf_counter() - started
                raise CLITimeoutError(
                    f"Supervisor CLI {self.name!r} timed out after {timeout_sec}s",
                    metrics=CLICallMetrics(
                        cli_name=self.name,
                        latency_sec=elapsed,
                        est_input_tokens=max(1, len(stdin_payload) // 4),
                        est_output_tokens=0,
                        return_code=-1,
                        retries=0,
                        token_source="input_only_estimate",
                    ),
                ) from exc
            except OSError as exc:
                elapsed = time.perf_counter() - started
                raise CLIInvocationError(
                    f"Failed to launch CLI {self.name!r}: {exc}",
                    metrics=CLICallMetrics(
                        cli_name=self.name,
                        latency_sec=elapsed,
                        est_input_tokens=max(1, len(stdin_payload) // 4),
                        est_output_tokens=0,
                        return_code=-1,
                        retries=0,
                        token_source="input_only_estimate",
                    ),
                ) from exc

        elapsed = time.perf_counter() - started
        rc = proc.returncode if proc.returncode is not None else 1
        return (
            rc,
            stdout_bytes.decode("utf-8", errors="replace"),
            stderr_bytes.decode("utf-8", errors="replace"),
            elapsed,
        )

    async def invoke(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        timeout_sec: float = 180,
    ) -> tuple[T, CLICallMetrics]:
        """Invoke CLI via UTF-8 stdin in an empty temp cwd with 1 format-repair retry."""
        resolved_exe = resolve_windows_executable(self.command[0])
        if resolved_exe is None:
            raise CLIInvocationError(
                f"Supervisor CLI executable {self.command[0]!r} not found on PATH."
            )

        effective_timeout = (
            float(timeout_sec) if timeout_sec > 0 else float(self.default_timeout_sec)
        )
        base_payload = _build_stdin_payload(system_prompt, user_prompt, response_model)
        current_payload = base_payload

        total_latency = 0.0
        total_in_tokens = 0
        total_out_tokens = 0
        final_token_source: Literal["cli_reported", "input_only_estimate"] = "input_only_estimate"
        last_raw = ""
        last_error = ""
        last_rc = 0

        for attempt in range(2):
            with tempfile.TemporaryDirectory(prefix="zt_cli_io_") as io_dir_str:
                io_dir = Path(io_dir_str)
                args, output_file = self._prepare_invocation(response_model, io_dir)
                args = _inject_model_args(args, self.model)
                rc, stdout_text, stderr_text, elapsed = await self._run_once(
                    resolved_exe=resolved_exe,
                    args=args,
                    stdin_payload=current_payload,
                    timeout_sec=effective_timeout,
                )
                total_latency += elapsed
                last_rc = rc

                if rc != 0:
                    err_line = (
                        _extract_cli_error_detail(stderr_text, stdout_text) or f"exit code {rc}"
                    )
                    err_cat, err_hint = classify_cli_error(err_line, cli_name=self.name)
                    raise CLIInvocationError(
                        f"Supervisor CLI {self.name!r} failed (exit {rc}): {err_line}",
                        metrics=CLICallMetrics(
                            cli_name=self.name,
                            latency_sec=total_latency,
                            est_input_tokens=total_in_tokens
                            + max(1, len(current_payload) // 4),
                            est_output_tokens=total_out_tokens,
                            return_code=rc,
                            retries=attempt,
                            token_source=final_token_source,
                        ),
                        error_category=err_cat,
                        fix_hint=err_hint,
                        cli_name=self.name,
                    )

                extracted_text, in_tok, out_tok, tok_src = self._extract_text_and_tokens(
                    stdout_text=stdout_text,
                    stderr_text=stderr_text,
                    output_file=output_file,
                    stdin_payload=current_payload,
                    response_model=response_model,
                )
                total_in_tokens += in_tok
                total_out_tokens += out_tok
                if tok_src == "cli_reported":
                    final_token_source = "cli_reported"
                last_raw = extracted_text

            try:
                parsed = _validate_model_json(extracted_text, response_model)
                metrics = CLICallMetrics(
                    cli_name=self.name,
                    latency_sec=total_latency,
                    est_input_tokens=total_in_tokens,
                    est_output_tokens=total_out_tokens,
                    return_code=last_rc,
                    retries=attempt,
                    token_source=final_token_source,
                )
                return parsed, metrics
            except (ValidationError, ValueError) as exc:
                non_parse_cat, non_parse_hint = classify_cli_error(
                    f"{extracted_text}\n{stderr_text}",
                    cli_name=self.name,
                )
                if non_parse_cat in ("auth", "model_not_found", "quota"):
                    detail = _extract_cli_error_detail(stderr_text, extracted_text) or str(exc)
                    raise CLIInvocationError(
                        f"Supervisor CLI {self.name!r} returned an error: {detail}",
                        metrics=CLICallMetrics(
                            cli_name=self.name,
                            latency_sec=total_latency,
                            est_input_tokens=total_in_tokens,
                            est_output_tokens=total_out_tokens,
                            return_code=last_rc,
                            retries=attempt,
                            token_source=final_token_source,
                        ),
                        error_category=non_parse_cat,
                        fix_hint=non_parse_hint,
                        cli_name=self.name,
                    ) from exc

                last_error = str(exc)
                if attempt == 0:
                    current_payload = _build_repair_stdin_payload(
                        base_payload,
                        extracted_text,
                        last_error,
                    )

        metrics = CLICallMetrics(
            cli_name=self.name,
            latency_sec=total_latency,
            est_input_tokens=total_in_tokens,
            est_output_tokens=total_out_tokens,
            return_code=last_rc,
            retries=1,
            token_source=final_token_source,
        )
        raise CLIParseError(
            raw_output=last_raw,
            validation_error=last_error,
            metrics=metrics,
        )


class CLIHealthPing(BaseModel):
    """Minimal JSON schema used by `zt doctor --deep` to verify real CLI access."""

    model_config = ConfigDict(extra="ignore")

    ok: bool


class CLIDeepProbeResult(BaseModel):
    """Outcome of a live tiny JSON probe against one Supervisor CLI adapter."""

    model_config = ConfigDict(extra="forbid")

    cli_name: str
    ok: bool
    latency_sec: float = 0.0
    error_category: str | None = None
    detail: str = ""
    fix_hint: str | None = None


async def deep_probe_cli_adapter(
    adapter: BaseCLIAdapter,
    timeout_sec: float = 30.0,
) -> CLIDeepProbeResult:
    """Run one tiny JSON health call (`{\"ok\": true}`) to verify auth/model access."""
    started = time.perf_counter()
    try:
        parsed, metrics = await adapter.invoke(
            system_prompt='Return ONLY valid JSON: {"ok": true}',
            user_prompt='Health check. Respond with {"ok": true}.',
            response_model=CLIHealthPing,
            timeout_sec=timeout_sec,
        )
        if parsed.ok:
            return CLIDeepProbeResult(
                cli_name=adapter.name,
                ok=True,
                latency_sec=metrics.latency_sec,
                detail="ok",
            )
        return CLIDeepProbeResult(
            cli_name=adapter.name,
            ok=False,
            latency_sec=metrics.latency_sec,
            error_category="invocation",
            detail="CLI returned ok=false on health ping",
            fix_hint="Verify CLI model configuration and re-run `zt doctor --deep`.",
        )
    except CLIAdapterError as exc:
        elapsed = time.perf_counter() - started
        metrics_obj = getattr(exc, "metrics", None)
        latency = (
            float(metrics_obj.latency_sec)
            if isinstance(metrics_obj, CLICallMetrics)
            else elapsed
        )
        return CLIDeepProbeResult(
            cli_name=adapter.name,
            ok=False,
            latency_sec=latency,
            error_category=exc.error_category,
            detail=str(exc),
            fix_hint=exc.fix_hint or None,
        )
