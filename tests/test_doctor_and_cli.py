"""Offline-mocked tests for Windows-safe CLI probing and Typer CLI commands."""

from __future__ import annotations

import asyncio
import io
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest
from typer.testing import CliRunner

from zerotoken.cli_adapters.base import CLIDeepProbeResult, probe_cli_executable
from zerotoken.config import SupervisorCLIConfig, ZeroTokenConfig
from zerotoken.local.ollama_client import OllamaClient, OllamaHealthStatus
from zerotoken.main import _configure_utf8_streams, app, collect_doctor_report
from zerotoken.schemas import (
    CapabilityTag,
    CheckStatus,
    CLIProbeResult,
    ComplexityTier,
    DiagnosticItem,
    DoctorReport,
    RunSummary,
)
from zerotoken.telemetry.db import TelemetryDB

runner = CliRunner()


class _FakeProcess:
    def __init__(self, returncode: int | None, stdout: bytes, stderr: bytes) -> None:
        self.returncode = returncode
        self._stdout = stdout
        self._stderr = stderr
        self.killed = False

    async def communicate(self) -> tuple[bytes, bytes]:
        return self._stdout, self._stderr

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9

    async def wait(self) -> int:
        return -9


async def test_probe_cli_windows_cmd_shim_and_stderr_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """probe_cli_executable resolves .CMD shims, uses DEVNULL stdin, and falls back to stderr."""
    captured: dict[str, object] = {}

    monkeypatch.setattr(
        "zerotoken.cli_adapters.base.shutil.which",
        lambda cmd: r"C:\Users\dev\AppData\Roaming\npm\gemini.CMD",
    )

    async def _fake_exec(*args: object, **kwargs: object) -> _FakeProcess:
        captured["args"] = args
        captured["kwargs"] = kwargs
        return _FakeProcess(returncode=0, stdout=b"", stderr=b"0.55.1\r\n")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _fake_exec)

    res = await probe_cli_executable("gemini", "gemini", ["--version"])
    assert res.available is True
    assert res.executable_path == r"C:\Users\dev\AppData\Roaming\npm\gemini.CMD"
    assert res.version == "0.55.1"
    assert captured["args"] == (r"C:\Users\dev\AppData\Roaming\npm\gemini.CMD", "--version")
    assert captured["kwargs"] == {
        "stdin": asyncio.subprocess.DEVNULL,
        "stdout": asyncio.subprocess.PIPE,
        "stderr": asyncio.subprocess.PIPE,
    }


async def test_probe_cli_timeout_kills_subprocess(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Timed-out CLI probes kill the subprocess cleanly and report timeout."""
    proc = _FakeProcess(returncode=None, stdout=b"", stderr=b"")

    async def _hanging_communicate() -> tuple[bytes, bytes]:
        await asyncio.sleep(5)
        return b"", b""

    proc.communicate = _hanging_communicate  # type: ignore[method-assign]

    monkeypatch.setattr(
        "zerotoken.cli_adapters.base.shutil.which",
        lambda cmd: r"C:\Tools\gemini.CMD",
    )

    async def _fake_exec(*args: object, **kwargs: object) -> _FakeProcess:
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _fake_exec)

    res = await probe_cli_executable("gemini", "gemini", timeout_sec=0.05)
    assert res.available is False
    assert proc.killed is True
    assert res.error is not None and "Timed out" in res.error


async def test_doctor_does_not_create_state_dir_and_uses_probe_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """collect_doctor_report avoids creating .zerotoken/ and passes probe_timeout_sec."""
    recorded_timeouts: list[tuple[str, float]] = []

    async def _fake_probe(
        name: str,
        command_name: str,
        version_args: list[str] | None = None,
        timeout_sec: float = 10.0,
    ) -> CLIProbeResult:
        recorded_timeouts.append((name, timeout_sec))
        return CLIProbeResult(
            name=name,
            executable_path=f"C:\\bin\\{command_name}.exe",
            available=True,
            version="1.0.0",
        )

    monkeypatch.setattr("zerotoken.main.probe_cli_executable", _fake_probe)

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(
                200,
                json={"models": [{"name": "qwen2.5-coder:7b", "size": 1000}]},
            )
        if request.url.path == "/api/show":
            return httpx.Response(
                200,
                json={"capabilities": ["completion"], "model_info": {"qwen2.context_length": 4096}},
            )
        return httpx.Response(404)

    cfg = ZeroTokenConfig(
        supervisor_clis=[
            SupervisorCLIConfig(
                name="gemini",
                command=["gemini", "-p", "-"],
                probe_timeout_sec=4.5,
                timeout_sec=120,
            ),
            SupervisorCLIConfig(
                name="codex",
                command=["codex", "exec", "-"],
                probe_timeout_sec=7.5,
                timeout_sec=180,
            ),
        ]
    )
    client = OllamaClient(transport=httpx.MockTransport(_handler))
    report = await collect_doctor_report(config=cfg, repo_path=tmp_path, ollama_client=client)

    assert report.all_required_passed is True
    assert not (tmp_path / ".zerotoken").exists()
    assert list(tmp_path.glob(".zt_probe_*")) == []
    assert ("gemini", 4.5) in recorded_timeouts
    assert ("codex", 7.5) in recorded_timeouts

    cli_items = [item for item in report.items if item.category == "Supervisor CLI"]
    assert all("installed" in item.detail and "ready" not in item.detail for item in cli_items)
    council_item = next(item for item in report.items if item.category == "Council")
    assert "installed" in council_item.detail
    assert "ready" not in council_item.detail


def test_doctor_deep_flag_verifies_auth_and_reports_fix_hints(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`zt doctor --deep` sends tiny JSON checks (with quota notice) and classifies errors."""
    monkeypatch.setattr(
        "zerotoken.main.probe_cli_executable",
        AsyncMock(
            side_effect=[
                CLIProbeResult(
                    name="git",
                    executable_path=r"C:\Git\git.exe",
                    available=True,
                    version="2.45.1",
                ),
                CLIProbeResult(
                    name="gemini",
                    executable_path=r"C:\npm\gemini.CMD",
                    available=True,
                    version="0.55.1",
                ),
                CLIProbeResult(
                    name="codex",
                    executable_path=r"C:\npm\codex.CMD",
                    available=True,
                    version="0.149.0",
                ),
            ]
        ),
    )

    async def _fake_deep(adapter: object, timeout_sec: float = 30.0) -> CLIDeepProbeResult:
        name = str(getattr(adapter, "name", ""))
        if name == "gemini":
            return CLIDeepProbeResult(cli_name="gemini", ok=True, latency_sec=0.42, detail="ok")
        return CLIDeepProbeResult(
            cli_name="codex",
            ok=False,
            latency_sec=0.81,
            error_category="model_not_found",
            detail="The 'gpt-6-luna' model is not supported",
            fix_hint="Set an accessible `model:` override for this CLI in zerotoken.yaml",
        )

    monkeypatch.setattr("zerotoken.main.deep_probe_cli_adapter", _fake_deep)
    monkeypatch.setattr(
        "zerotoken.main.OllamaClient",
        lambda **kwargs: OllamaClient(
            transport=httpx.MockTransport(
                lambda req: (
                    httpx.Response(200, json={"models": [{"name": "qwen2.5-coder:7b", "size": 1}]})
                    if req.url.path == "/api/tags"
                    else httpx.Response(200, json={"capabilities": ["completion"]})
                )
            )
        ),
    )

    deep_report = asyncio.run(
        collect_doctor_report(
            config=ZeroTokenConfig(),
            repo_path=tmp_path,
            deep=True,
        )
    )
    gem_item = next(i for i in deep_report.items if i.name == "gemini")
    codex_item = next(i for i in deep_report.items if i.name == "codex")
    council_item = next(i for i in deep_report.items if i.category == "Council")

    assert gem_item.status == CheckStatus.PASS
    assert "ready" in gem_item.detail
    assert codex_item.status == CheckStatus.FAIL
    assert "model_not_found" in codex_item.detail
    assert codex_item.remediation is not None and "zerotoken.yaml" in codex_item.remediation
    assert "Single-CLI Adversarial Council ready (gemini" in council_item.detail

    monkeypatch.setattr(
        "zerotoken.main.collect_doctor_report",
        AsyncMock(return_value=deep_report),
    )
    cli_res = runner.invoke(
        app,
        ["doctor", "--repo", str(tmp_path), "--deep"],
        env={"COLUMNS": "140"},
    )
    assert cli_res.exit_code == 0
    normalized_out = re.sub(r"\s+", " ", cli_res.output.replace("│", " "))
    assert "consumes a small amount of CLI quota" in normalized_out
    assert "Remediation Hints" in normalized_out


def test_doctor_exit_codes_normal_vs_strict(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`zt doctor` exits 0 by default when Ollama is offline, and 1 with `--strict`."""
    offline_report = DoctorReport(
        items=[
            DiagnosticItem(
                category="Runtime",
                name="Python",
                status=CheckStatus.PASS,
                detail="Python 3.13.7",
                required=True,
            ),
            DiagnosticItem(
                category="Local LLM",
                name="Ollama",
                status=CheckStatus.WARN,
                detail="Binary found, daemon offline",
                remediation="Start Ollama daemon with 'ollama serve'",
                required=True,
            ),
        ]
    )

    monkeypatch.setattr(
        "zerotoken.main.collect_doctor_report",
        AsyncMock(return_value=offline_report),
    )

    res_normal = runner.invoke(app, ["doctor", "--repo", str(tmp_path)])
    assert res_normal.exit_code == 0
    assert "WARN" in res_normal.output
    assert "ollama serve" in res_normal.output

    res_strict = runner.invoke(app, ["doctor", "--repo", str(tmp_path), "--strict"])
    assert res_strict.exit_code == 1


@pytest.mark.slow
def test_utf8_stream_reconfigure_safe_on_stringio_and_piped_doctor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stream reconfiguration skips StringIO safely and `doctor` works over piped cp1252 stdout."""
    fake_out = io.StringIO()
    fake_err = io.StringIO()
    monkeypatch.setattr(sys, "stdout", fake_out)
    monkeypatch.setattr(sys, "stderr", fake_err)
    _configure_utf8_streams()  # Must not raise AttributeError

    script = (
        "from unittest.mock import AsyncMock; "
        "import zerotoken.main as m; "
        "from zerotoken.schemas import CheckStatus, DiagnosticItem, DoctorReport; "
        "m.collect_doctor_report = AsyncMock(return_value=DoctorReport(items=["
        "DiagnosticItem(category='Runtime', name='Python', status=CheckStatus.PASS, detail='ok')"
        "])); "
        "m.app(['doctor', '--repo', r'" + str(tmp_path) + "'])"
    )
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "cp1252"
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        env=env,
        timeout=15,
    )
    assert proc.returncode == 0
    decoded_out = proc.stdout.decode("utf-8", errors="replace")
    assert "ZeroToken Doctor" in decoded_out
    assert "PASS" in decoded_out
    assert not (tmp_path / ".zerotoken").exists()


def test_models_command_online_and_offline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`zt models` displays capabilities online and handles offline daemon cleanly."""

    def _online_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(
                200,
                json={
                    "models": [
                        {"name": "qwen2.5-coder:7b", "size": 4_294_967_296},
                        {"name": "nomic-embed-text:latest", "size": 1000},
                        {"name": "qwen3-coder:480b-cloud", "size": 0},
                    ]
                },
            )
        if request.url.path == "/api/show":
            body = json.loads(request.content.decode("utf-8"))
            if body["model"] == "nomic-embed-text:latest":
                return httpx.Response(200, json={"capabilities": ["embedding"]})
            return httpx.Response(
                200,
                json={
                    "model_info": {"qwen2.context_length": 32768},
                    "capabilities": ["completion"],
                },
            )
        return httpx.Response(404)

    monkeypatch.setattr(
        "zerotoken.main.OllamaClient",
        lambda base_url, timeout_sec: OllamaClient(
            base_url=base_url,
            timeout_sec=timeout_sec,
            transport=httpx.MockTransport(_online_handler),
        ),
    )

    res_online = runner.invoke(app, ["models", "--repo", str(tmp_path)], env={"COLUMNS": "140"})
    assert res_online.exit_code == 0
    assert "qwen2.5-coder:7b" in res_online.output
    assert "single-model fallback" in res_online.output
    assert "Filtered Models" in res_online.output
    assert "qwen3-coder:480b-cloud" in res_online.output

    offline_client = AsyncMock()
    offline_client.check_health = AsyncMock(
        return_value=OllamaHealthStatus(
            binary_path="ollama.exe",
            server_reachable=False,
            base_url="http://localhost:11434",
            error="ConnectError",
        )
    )
    monkeypatch.setattr("zerotoken.main.OllamaClient", lambda **kwargs: offline_client)

    res_offline = runner.invoke(app, ["models", "--repo", str(tmp_path)])
    assert res_offline.exit_code == 0
    assert "Ollama Offline" in res_offline.output


def test_stats_and_stub_commands(tmp_path: Path) -> None:
    """`zt stats` handles empty and populated SQLite DBs; `run`/`bench` stubs work."""
    res_empty = runner.invoke(app, ["stats", "--repo", str(tmp_path)])
    assert res_empty.exit_code == 0
    assert "No ZeroToken runs recorded yet" in res_empty.output

    async def _seed_db() -> None:
        db = TelemetryDB(tmp_path / ".zerotoken" / "telemetry.db")
        await db.init_db()
        await db.record_run_start(
            run_id="run-abc",
            task="Fix bug",
            repo_path=str(tmp_path),
            tier=ComplexityTier.LOCAL_ONLY,
        )
        await db.record_subtask(
            run_id="run-abc",
            subtask_id="s1",
            capability=CapabilityTag.CODING,
            assigned_model="qwen2.5-coder:7b",
            passed_first_try=True,
            retries=0,
            escalated=False,
            duration_sec=1.0,
        )
        await db.finalize_run(
            RunSummary(
                run_id="run-abc",
                tier=ComplexityTier.LOCAL_ONLY,
                passed=True,
                cloud_calls=0,
                local_calls=1,
                est_cloud_tokens=0,
                local_tokens=200,
                est_cloud_savings_pct=100.0,
                vram_swaps=0,
                duration_sec=1.2,
            ),
            local_first_pass_rate=1.0,
        )

    asyncio.run(_seed_db())

    res_pop = runner.invoke(app, ["stats", "--repo", str(tmp_path)], env={"COLUMNS": "140"})
    assert res_pop.exit_code == 0
    assert "run-abc" in res_pop.output
    assert "100.0%" in res_pop.output

    res_bench = runner.invoke(
        app,
        ["bench", "--help"],
        env={"NO_COLOR": "1", "TERM": "dumb", "COLUMNS": "140"},
    )
    assert res_bench.exit_code == 0
    bench_help = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", res_bench.output)
    assert "--suite" in bench_help
    assert "--modes" in bench_help
    assert "--output" in bench_help
    assert "--keep-workdirs" in bench_help
    assert "--repeats" in bench_help
    assert "--yes" in bench_help
    assert "--max-minutes" in bench_help


def test_rollback_cli_command_restores_and_errors_cleanly(tmp_path: Path) -> None:
    """`zt rollback <run_id>` restores snapshot files and exits 1 when snapshot is missing."""
    from zerotoken.local.patcher import SafePatcher, save_run_snapshot
    from zerotoken.schemas import SearchReplaceBlock

    src_file = tmp_path / "app.py"
    src_file.write_text("x = 1\n", encoding="utf-8")
    tx = SafePatcher(tmp_path).apply_edits(
        [
            SearchReplaceBlock(file_path="app.py", action="edit", search="x = 1", replace="x = 99"),
            SearchReplaceBlock(file_path="added.py", action="create", replace="y = 2\n"),
        ],
        persist_snapshots=False,
    )
    tx.commit()
    save_run_snapshot(tmp_path, "cli-rb-1", [tx])

    res_ok = runner.invoke(app, ["rollback", "cli-rb-1", "--repo", str(tmp_path)])
    assert res_ok.exit_code == 0, res_ok.output
    assert "Rollback Complete" in res_ok.output
    assert src_file.read_text(encoding="utf-8") == "x = 1\n"
    assert not (tmp_path / "added.py").exists()

    res_missing = runner.invoke(app, ["rollback", "no-such-run", "--repo", str(tmp_path)])
    assert res_missing.exit_code == 1
    assert "Rollback Error" in res_missing.output

    # Safety hash check refuses when file changed post-run, unless --force is passed
    src_file.write_text("x = 1\n", encoding="utf-8")
    tx2 = SafePatcher(tmp_path).apply_edits(
        [SearchReplaceBlock(file_path="app.py", action="edit", search="x = 1", replace="x = 50")],
        persist_snapshots=False,
    )
    tx2.commit()
    save_run_snapshot(tmp_path, "cli-rb-guard", [tx2])
    src_file.write_text("x = 777\n", encoding="utf-8")

    res_refused = runner.invoke(app, ["rollback", "cli-rb-guard", "--repo", str(tmp_path)])
    assert res_refused.exit_code == 1
    assert "app.py" in res_refused.output
    assert "--force" in res_refused.output
    assert src_file.read_text(encoding="utf-8") == "x = 777\n"

    res_forced = runner.invoke(
        app, ["rollback", "cli-rb-guard", "--repo", str(tmp_path), "--force"]
    )
    assert res_forced.exit_code == 0, res_forced.output
    assert src_file.read_text(encoding="utf-8") == "x = 1\n"
