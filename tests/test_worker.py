"""Offline unit tests for LocalWorker execution and clean-slate self-repair loop."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from zerotoken.config import ZeroTokenConfig
from zerotoken.local.ollama_client import OllamaClient
from zerotoken.local.patcher import PatchTransaction
from zerotoken.local.worker import LocalWorker
from zerotoken.schemas import CapabilityTag, SubTask, VerificationResult
from zerotoken.telemetry.db import TelemetryDB
from zerotoken.verifier.gate import VerificationEnvironmentError


def _make_subtask() -> SubTask:
    return SubTask(
        id="t1",
        title="Fix add",
        target_files=["src/calc.py"],
        capability=CapabilityTag.CODING,
        instructions="Make add(a, b) return a + b",
        acceptance_criteria=["add(2, 3) == 5"],
        verification_cmd="pytest -q",
    )


async def test_worker_self_repairs_with_fresh_prompt_and_temp_ramp(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Worker rolls back failed attempt, rebuilds fresh prompt with ramped temp, and commits fix."""
    src = tmp_path / "src"
    src.mkdir()
    calc = src / "calc.py"
    calc.write_text("def add(a: int, b: int) -> int:\n    return a - b\n", encoding="utf-8")

    seen_calls: list[dict[str, Any]] = []

    def _chat_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/show":
            return httpx.Response(200, json={"model_info": {"qwen2.context_length": 8192}})
        if request.url.path == "/api/chat":
            body = json.loads(request.content.decode("utf-8"))
            seen_calls.append(body)
            if len(seen_calls) == 1:
                content = json.dumps(
                    {
                        "edits": [
                            {
                                "file_path": "src/calc.py",
                                "action": "edit",
                                "search": "    return a - b",
                                "replace": "    return a * b",
                            }
                        ],
                        "notes": "wrong op",
                    }
                )
            else:
                content = json.dumps(
                    {
                        "edits": [
                            {
                                "file_path": "src/calc.py",
                                "action": "edit",
                                "search": "    return a - b",
                                "replace": "    return a + b",
                            }
                        ],
                        "notes": "fixed",
                    }
                )
            return httpx.Response(
                200,
                json={
                    "model": "qwen2.5-coder:7b",
                    "message": {"role": "assistant", "content": content},
                    "prompt_eval_count": 100,
                    "eval_count": 40,
                },
            )
        return httpx.Response(404)

    async def _fake_gate(
        repo_root: Path, active_files: list[str], **kwargs: object
    ) -> VerificationResult:
        text = (repo_root / "src" / "calc.py").read_text(encoding="utf-8")
        if "a + b" in text:
            return VerificationResult(
                passed=True,
                syntax_ok=True,
                lint_ok=True,
                tests_ok=True,
                duration_sec=0.05,
            )
        return VerificationResult(
            passed=False,
            syntax_ok=True,
            lint_ok=True,
            tests_ok=False,
            error_summary="AssertionError: expected 5, got 6",
            raw_output_tail="FAILED test_add: assert 6 == 5",
            duration_sec=0.05,
        )

    monkeypatch.setattr("zerotoken.local.worker.run_verification_gate", _fake_gate)

    db = TelemetryDB(tmp_path / ".zerotoken" / "telemetry.db")
    await db.init_db()
    await db.record_run_start("run-w1", "Fix add", str(tmp_path), tier=1)  # type: ignore[arg-type]

    client = OllamaClient(transport=httpx.MockTransport(_chat_handler))
    worker = LocalWorker(tmp_path, ZeroTokenConfig(), client, telemetry_db=db)
    committed: list[PatchTransaction] = []

    result = await worker.execute_subtask(
        _make_subtask(),
        "qwen2.5-coder:7b",
        run_id="run-w1",
        committed_transactions=committed,
    )

    assert result.passed is True
    assert result.passed_first_try is False
    assert result.retries == 1
    assert result.attempts == 2
    assert len(committed) == 1 and committed[0].committed is True
    assert "return a + b" in calc.read_text(encoding="utf-8")

    # Fresh prompt per attempt: attempt 1 has [sys, ctx], attempt 2 has [sys, ctx, latest_failure]
    assert len(seen_calls[0]["messages"]) == 2
    assert len(seen_calls[1]["messages"]) == 3
    assert "AssertionError" in seen_calls[1]["messages"][2]["content"]
    assert "return a * b" in seen_calls[1]["messages"][2]["content"]
    assert seen_calls[0]["options"]["temperature"] == 0.2
    assert seen_calls[1]["options"]["temperature"] == 0.35


async def test_worker_aborts_on_identical_edits_and_env_error_and_base_exception(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Worker aborts early on duplicate edits or env errors, and rolls back on BaseException."""
    src = tmp_path / "src"
    src.mkdir()
    calc = src / "calc.py"
    original_text = "def add(a: int, b: int) -> int:\n    return a - b\n"
    calc.write_text(original_text, encoding="utf-8")

    same_payload = json.dumps(
        {
            "edits": [
                {
                    "file_path": "src/calc.py",
                    "action": "edit",
                    "search": "    return a - b",
                    "replace": "    return 0",
                }
            ],
            "notes": "same",
        }
    )

    def _dup_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/show":
            return httpx.Response(200, json={"model_info": {"qwen2.context_length": 8192}})
        return httpx.Response(
            200,
            json={
                "model": "qwen2.5-coder:7b",
                "message": {"role": "assistant", "content": same_payload},
                "prompt_eval_count": 20,
                "eval_count": 10,
            },
        )

    async def _always_fail(
        repo_root: Path, active_files: list[str], **kwargs: object
    ) -> VerificationResult:
        return VerificationResult(
            passed=False,
            syntax_ok=True,
            lint_ok=True,
            tests_ok=False,
            error_summary="test failed",
            duration_sec=0.01,
        )

    monkeypatch.setattr("zerotoken.local.worker.run_verification_gate", _always_fail)
    worker = LocalWorker(
        tmp_path,
        ZeroTokenConfig(),
        OllamaClient(transport=httpx.MockTransport(_dup_handler)),
    )
    res_dup = await worker.execute_subtask(_make_subtask(), "qwen2.5-coder:7b")
    assert res_dup.passed is False
    assert res_dup.attempts == 2  # Aborted on 2nd attempt instead of running 4
    assert res_dup.aborted_reason is not None and "identical" in res_dup.aborted_reason.lower()
    assert calc.read_text(encoding="utf-8") == original_text

    # Environment error aborts immediately after 1 attempt
    async def _env_err(
        repo_root: Path, active_files: list[str], **kwargs: object
    ) -> VerificationResult:
        raise VerificationEnvironmentError("pytest missing")

    monkeypatch.setattr("zerotoken.local.worker.run_verification_gate", _env_err)
    res_env = await worker.execute_subtask(_make_subtask(), "qwen2.5-coder:7b")
    assert res_env.passed is False
    assert res_env.attempts == 1
    assert res_env.aborted_reason == "pytest missing"
    assert calc.read_text(encoding="utf-8") == original_text

    # BaseException (e.g. KeyboardInterrupt) inside verify rolls back cleanly before propagating
    async def _interrupt(
        repo_root: Path, active_files: list[str], **kwargs: object
    ) -> VerificationResult:
        raise KeyboardInterrupt("user cancelled")

    monkeypatch.setattr("zerotoken.local.worker.run_verification_gate", _interrupt)
    with pytest.raises(KeyboardInterrupt):
        await worker.execute_subtask(_make_subtask(), "qwen2.5-coder:7b")
    assert calc.read_text(encoding="utf-8") == original_text


async def test_worker_rejects_redacted_replace_and_forwards_skip_tests(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LocalWorker rejects '[REDACTED:' edits, self-repairs, and forwards skip_tests=True."""
    src = tmp_path / "src"
    src.mkdir()
    calc = src / "calc.py"
    calc.write_text("def add(a: int, b: int) -> int:\n    return a - b\n", encoding="utf-8")

    call_no = {"n": 0}
    seen_skip_flags: list[bool] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/show":
            return httpx.Response(200, json={"model_info": {"qwen2.context_length": 8192}})
        call_no["n"] += 1
        if call_no["n"] == 1:
            content = json.dumps(
                {
                    "edits": [
                        {
                            "file_path": "src/calc.py",
                            "action": "edit",
                            "search": "    return a - b",
                            "replace": "    key = '[REDACTED:secret]'\n    return a + b",
                        }
                    ],
                    "notes": "bad redacted",
                }
            )
        else:
            content = json.dumps(
                {
                    "edits": [
                        {
                            "file_path": "src/calc.py",
                            "action": "edit",
                            "search": "    return a - b",
                            "replace": "    return a + b",
                        }
                    ],
                    "notes": "clean fix",
                }
            )
        return httpx.Response(
            200,
            json={
                "model": "qwen2.5-coder:7b",
                "message": {"role": "assistant", "content": content},
                "prompt_eval_count": 30,
                "eval_count": 15,
            },
        )

    async def _gate(
        repo_root: Path, active_files: list[str], *, skip_tests: bool = False, **kwargs: object
    ) -> VerificationResult:
        seen_skip_flags.append(skip_tests)
        return VerificationResult(
            passed=True, syntax_ok=True, lint_ok=True, tests_ok=True, duration_sec=0.01
        )

    monkeypatch.setattr("zerotoken.local.worker.run_verification_gate", _gate)
    worker = LocalWorker(
        tmp_path,
        ZeroTokenConfig(),
        OllamaClient(transport=httpx.MockTransport(_handler)),
    )
    res = await worker.execute_subtask(_make_subtask(), "qwen2.5-coder:7b", skip_tests=True)
    assert res.passed is True
    assert res.attempts == 2
    assert seen_skip_flags == [True]
    assert "[REDACTED:" not in calc.read_text(encoding="utf-8")
