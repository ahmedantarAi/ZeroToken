"""Live Milestone 2 smoke test against local Ollama (excluded from pytest)."""

from __future__ import annotations

import asyncio
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from zerotoken.config import load_config
from zerotoken.context.skeleton import build_repo_skeleton
from zerotoken.context.slicer import build_context_slice
from zerotoken.local.ollama_client import OllamaClient, OllamaParseError
from zerotoken.local.patcher import SafePatcher
from zerotoken.local.registry import LocalModelRegistry
from zerotoken.schemas import CapabilityTag, LocalModelInfo, SubTask, WorkerOutput


def _configure_utf8() -> None:
    for stream in (sys.stdout, sys.stderr):
        if stream is not None and hasattr(stream, "reconfigure"):
            reconfigure = getattr(stream, "reconfigure", None)
            if callable(reconfigure):
                try:
                    reconfigure(encoding="utf-8", errors="replace")
                except (AttributeError, OSError, ValueError):
                    pass


def _init_temp_git_repo(repo_dir: Path) -> bytes:
    src_dir = repo_dir / "src"
    tests_dir = repo_dir / "tests"
    src_dir.mkdir(parents=True, exist_ok=True)
    tests_dir.mkdir(parents=True, exist_ok=True)

    calc_bytes = b"def add(a: int, b: int) -> int:\r\n    return a - b\r\n"
    (src_dir / "calc.py").write_bytes(calc_bytes)
    (tests_dir / "test_calc.py").write_text(
        "from src.calc import add\n\ndef test_add():\n    assert add(2, 3) == 5\n",
        encoding="utf-8",
    )

    git_exe = shutil.which("git")
    if git_exe:
        for cmd in (
            [git_exe, "init", "-q"],
            [git_exe, "config", "user.email", "smoke@zerotoken.local"],
            [git_exe, "config", "user.name", "ZeroToken Smoke"],
            [git_exe, "add", "."],
            [git_exe, "commit", "-q", "-m", "init"],
        ):
            subprocess.run(cmd, cwd=repo_dir, stdin=subprocess.DEVNULL, capture_output=True)
    return calc_bytes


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


async def _find_thinking_model(
    client: OllamaClient,
    models: list[LocalModelInfo],
) -> LocalModelInfo | None:
    candidates: list[LocalModelInfo] = []
    for model in models:
        if model.is_fallback:
            continue
        details = await client.get_model_details(model.name)
        if "thinking" in details.capabilities or CapabilityTag.REASONING in model.capabilities:
            candidates.append(model)
    if not candidates:
        return None
    return min(candidates, key=lambda m: (m.size_bytes or sys.maxsize, m.name))


async def _run_smoke() -> int:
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
        print(
            f"Ollama daemon offline at {config.ollama.base_url}: {health.error or 'unreachable'}."
        )
        print("Start Ollama with 'ollama serve' and re-run scripts/smoke_m2.py for live inference.")
        return 0

    registry = LocalModelRegistry(client=client, rules=config.capability_profiles)
    discovery = await registry.discover_with_report(fetch_details=True)
    if not discovery.models:
        print("Ollama is online, but no local chat-capable models are installed.")
        return 0

    target_model = _pick_smallest(discovery.models, CapabilityTag.CODING) or _pick_smallest(
        discovery.models
    )
    assert target_model is not None

    with tempfile.TemporaryDirectory(prefix="zt_smoke_m2_") as tmp_dir:
        repo_dir = Path(tmp_dir)
        original_calc_bytes = _init_temp_git_repo(repo_dir)

        skeleton = build_repo_skeleton(
            repo_dir,
            task_prompt="Fix add in src/calc.py",
            max_tokens=config.context.max_skeleton_tokens,
        )
        subtask = SubTask(
            id="smoke-1",
            title="Fix add implementation",
            target_files=["src/calc.py"],
            capability=CapabilityTag.CODING,
            instructions=(
                "Fix add(a, b) in src/calc.py so it returns a + b instead of a - b. "
                "Return JSON matching WorkerOutput with an edit block for src/calc.py. "
                "For action='edit', you MUST include a non-empty 'search' field containing the "
                "exact existing code lines verbatim (NO 'L1:' line-number prefixes) and 'replace' "
                "with the updated code lines (NO 'L1:' prefixes)."
            ),
            acceptance_criteria=["add(2, 3) returns 5"],
            verification_cmd="pytest -q",
        )
        ctx_slice = build_context_slice(
            repo_dir,
            subtask,
            max_tokens=config.context.max_slice_tokens,
        )

        print(
            f"Context built: skeleton={skeleton.estimated_tokens} tok, "
            f"slice={ctx_slice.estimated_tokens} tok"
        )

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a precise coding assistant. Respond ONLY with valid JSON "
                    "matching the WorkerOutput schema. Whenever action is 'edit', provide "
                    "both 'search' (exact existing code lines without 'L<num>: ' prefixes) "
                    "and 'replace' (updated code lines without 'L<num>: ' prefixes)."
                ),
            },
            {
                "role": "user",
                "content": f"{skeleton.rendered}\n\n{ctx_slice.rendered}",
            },
        ]

        try:
            res = await client.chat(
                model=target_model.name,
                messages=messages,
                response_model=WorkerOutput,
                model_ctx_limit=target_model.context_length,
            )
            parse_success = res.parsed is not None
            print(
                f"[coding] model={res.model} prompt_eval_count={res.prompt_eval_count} "
                f"eval_count={res.eval_count} latency_sec={res.latency_sec:.2f} "
                f"parse_success={parse_success}"
            )
            if res.parsed is not None and res.parsed.edits:
                patcher = SafePatcher(repo_dir, run_id="smoke-m2")
                tx = patcher.apply_edits(res.parsed.edits)
                patched_bytes = (repo_dir / "src" / "calc.py").read_bytes()
                assert b"\r\n" in patched_bytes, "CRLF line endings were not preserved!"
                assert b"return a + b" in patched_bytes, "Expected patch edit was not applied!"
                rb_errors = tx.rollback()
                assert rb_errors == [], f"Rollback errors: {rb_errors}"
                restored_bytes = (repo_dir / "src" / "calc.py").read_bytes()
                assert restored_bytes == original_calc_bytes, "Byte-for-byte rollback mismatch!"
                print("Patcher CRLF preservation + byte-for-byte rollback verified.")
        except OllamaParseError as exc:
            print(
                f"[coding] model={target_model.name} prompt_eval_count={exc.prompt_eval_count} "
                f"eval_count={exc.eval_count} latency_sec={exc.latency_sec:.2f} "
                f"parse_success=False error={exc.validation_error}"
            )

        reasoning_model = await _find_thinking_model(client, discovery.models)
        if reasoning_model is not None:
            for think_flag in (True, False):
                try:
                    r_res = await client.chat(
                        model=reasoning_model.name,
                        messages=messages,
                        response_model=WorkerOutput,
                        model_ctx_limit=reasoning_model.context_length,
                        think=think_flag,
                    )
                    think_chars = len(r_res.thinking or "")
                    print(
                        f"[reasoning think={think_flag}] model={r_res.model} "
                        f"prompt_eval_count={r_res.prompt_eval_count} "
                        f"eval_count={r_res.eval_count} latency_sec={r_res.latency_sec:.2f} "
                        f"thinking_chars={think_chars} parse_success={r_res.parsed is not None}"
                    )
                except OllamaParseError as exc:
                    print(
                        f"[reasoning think={think_flag}] model={reasoning_model.name} "
                        f"prompt_eval_count={exc.prompt_eval_count} "
                        f"eval_count={exc.eval_count} latency_sec={exc.latency_sec:.2f} "
                        f"parse_success=False error={exc.validation_error}"
                    )
        else:
            print(
                "[reasoning] No dedicated thinking/reasoning model installed; skipping think test."
            )

    return 0


def main() -> int:
    _configure_utf8()
    return asyncio.run(_run_smoke())


if __name__ == "__main__":
    raise SystemExit(main())
