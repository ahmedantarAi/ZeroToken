"""Offline unit tests for OllamaClient and LocalModelRegistry using httpx.MockTransport."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from zerotoken.config import default_capability_profiles
from zerotoken.local.ollama_client import (
    OllamaClient,
    OllamaParseError,
    inline_json_schema_refs,
)
from zerotoken.local.registry import LocalModelRegistry
from zerotoken.schemas import CapabilityTag, LocalModelInfo, WorkerOutput


async def test_ollama_health_states_and_show_details() -> None:
    """OllamaClient handles health states and parses POST /api/show details offline."""
    seen_show_bodies: list[dict[str, object]] = []

    def _ok_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": []})
        if request.url.path == "/api/show":
            body = json.loads(request.content.decode("utf-8"))
            seen_show_bodies.append(body)
            return httpx.Response(
                200,
                json={
                    "details": {
                        "parameter_size": "7.6B",
                        "quantization_level": "Q4_K_M",
                    },
                    "model_info": {"qwen2.context_length": 32768},
                    "capabilities": ["completion", "tools"],
                },
            )
        return httpx.Response(404)

    client_ok = OllamaClient(transport=httpx.MockTransport(_ok_handler))
    status_ok = await client_ok.check_health()
    assert status_ok.server_reachable is True
    assert status_ok.error is None

    details = await client_ok.get_model_details("qwen2.5-coder:7b")
    assert seen_show_bodies == [{"model": "qwen2.5-coder:7b"}]
    assert details.context_length == 32768
    assert details.parameter_size == "7.6B"
    assert details.quantization_level == "Q4_K_M"
    assert details.capabilities == ["completion", "tools"]

    def _refused(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused", request=request)

    client_down = OllamaClient(transport=httpx.MockTransport(_refused))
    status_down = await client_down.check_health()
    assert status_down.server_reachable is False
    assert status_down.error is not None and "ConnectError" in status_down.error

    client_500 = OllamaClient(
        transport=httpx.MockTransport(lambda req: httpx.Response(500, text="Server Error"))
    )
    status_500 = await client_500.check_health()
    assert status_500.server_reachable is False
    assert status_500.error is not None and "HTTPStatusError" in status_500.error


async def test_registry_multi_model_and_filtering() -> None:
    """Registry filters embedding-only and remote/cloud models and parses show metadata."""

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(
                200,
                json={
                    "models": [
                        {
                            "name": "qwen2.5-coder:7b",
                            "size": 4_500_000_000,
                            "details": {
                                "parameter_size": "7.6B",
                                "quantization_level": "Q4_K_M",
                            },
                        },
                        {
                            "name": "deepseek-r1:8b",
                            "size": 4_900_000_000,
                            "details": {"parameter_size": "8B"},
                        },
                        {
                            "name": "custom-model:latest",
                            "size": 1_000_000_000,
                            "details": {},
                        },
                        {
                            "name": "mxbai-text-vectors:latest",
                            "size": 300_000_000,
                        },
                        {
                            "name": "nomic-embed-text:latest",
                            "size": 270_000_000,
                        },
                        {
                            "name": "qwen3-coder:480b-cloud",
                            "size": 0,
                        },
                        {
                            "name": "llama3.3:70b",
                            "remote_host": "https://ollama.com",
                            "remote_model": "llama3.3:70b",
                        },
                    ]
                },
            )
        if request.url.path == "/api/show":
            body = json.loads(request.content.decode("utf-8"))
            model = body["model"]
            if model == "qwen2.5-coder:7b":
                return httpx.Response(
                    200,
                    json={
                        "model_info": {"qwen2.context_length": 32768},
                        "capabilities": ["completion"],
                    },
                )
            if model == "mxbai-text-vectors:latest":
                return httpx.Response(
                    200,
                    json={
                        "model_info": {"bert.context_length": 512},
                        "capabilities": ["embedding"],
                    },
                )
            if model == "nomic-embed-text:latest":
                return httpx.Response(200, json={"model_info": {"nomic.context_length": 2048}})
            return httpx.Response(404, json={"error": "details missing"})
        return httpx.Response(404)

    client = OllamaClient(transport=httpx.MockTransport(_handler))
    registry = LocalModelRegistry(client=client, rules=default_capability_profiles())
    report = await registry.discover_with_report(fetch_details=True)

    assert len(report.models) == 3
    qwen, deepseek, custom = report.models
    assert qwen.capabilities == [CapabilityTag.CODING]
    assert qwen.context_length == 32768
    assert qwen.is_fallback is False

    assert deepseek.capabilities == [CapabilityTag.REASONING]
    assert deepseek.context_length is None  # /api/show 404 handled gracefully

    assert custom.capabilities == [CapabilityTag.GENERAL]
    assert registry.select_model(report.models, CapabilityTag.CODING) == qwen
    assert registry.select_model(report.models, CapabilityTag.DOCS) == custom

    assert report.skipped_embedding == ["mxbai-text-vectors:latest", "nomic-embed-text:latest"]
    assert report.skipped_remote == ["qwen3-coder:480b-cloud", "llama3.3:70b"]


async def test_registry_single_model_fallback_ignores_skipped_models() -> None:
    """Single-model fallback counts only local chat-capable models (ignoring embed/cloud)."""

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(
                200,
                json={
                    "models": [
                        {"name": "llama3.2:3b", "size": 2_000},
                        {"name": "nomic-embed-text:latest", "size": 1_000},
                        {"name": "gpt-oss:120b-cloud", "size": 0},
                    ]
                },
            )
        if request.url.path == "/api/show":
            body = json.loads(request.content.decode("utf-8"))
            if body["model"] == "llama3.2:3b":
                return httpx.Response(
                    200,
                    json={
                        "details": {
                            "parameter_size": "3.2B",
                            "quantization_level": "Q4_K_M",
                        },
                        "model_info": {"llama.context_length": 8192},
                        "capabilities": ["completion"],
                    },
                )
            return httpx.Response(200, json={"capabilities": ["embedding"]})
        return httpx.Response(404)

    client = OllamaClient(transport=httpx.MockTransport(_handler))
    registry = LocalModelRegistry(client=client, rules=default_capability_profiles())
    report = await registry.discover_with_report(fetch_details=True)

    assert len(report.models) == 1
    assert report.models[0].name == "llama3.2:3b"
    assert report.models[0].is_fallback is True
    assert set(report.models[0].capabilities) == set(CapabilityTag)
    assert report.models[0].context_length == 8192
    assert report.models[0].parameter_size == "3.2B"
    assert report.models[0].quantization_level == "Q4_K_M"
    assert report.skipped_embedding == ["nomic-embed-text:latest"]
    assert report.skipped_remote == ["gpt-oss:120b-cloud"]


async def test_inline_schema_refs_and_structured_chat() -> None:
    """chat() inlines $defs, computes num_ctx, handles think/JSON fallback, and tracks tokens."""
    inlined = inline_json_schema_refs(WorkerOutput.model_json_schema())
    assert "$defs" not in inlined
    assert "definitions" not in inlined
    assert "$ref" not in json.dumps(inlined)

    captured_requests: list[dict[str, Any]] = []

    def _chat_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/ps":
            return httpx.Response(200, json={"models": [{"name": "qwen2.5-coder:7b"}]})
        if request.url.path == "/api/chat":
            body = json.loads(request.content.decode("utf-8"))
            captured_requests.append(body)
            idx = len(captured_requests)
            if idx == 1:
                return httpx.Response(
                    200,
                    json={
                        "model": "qwen2.5-coder:7b",
                        "message": {
                            "role": "assistant",
                            "thinking": "Reasoning trace",
                            "content": (
                                "```json\n"
                                '{"edits":[{"file_path":"a.py","action":"create",'
                                '"replace":"x = 1\\n"}],"notes":"created"}\n'
                                "```"
                            ),
                        },
                        "prompt_eval_count": 120,
                        "eval_count": 45,
                        "total_duration": 1_500_000_000,
                    },
                )
            if idx == 2:
                return httpx.Response(
                    200,
                    json={
                        "model": "qwen2.5-coder:7b",
                        "message": {
                            "role": "assistant",
                            "content": (
                                "Sure! Here is the JSON: "
                                '{"edits":[],"notes":"fallback extracted"} Hope that helps.'
                            ),
                        },
                        "prompt_eval_count": 80,
                        "eval_count": 20,
                    },
                )
            return httpx.Response(
                200,
                json={
                    "model": "qwen2.5-coder:7b",
                    "message": {"role": "assistant", "content": "not valid json"},
                },
            )
        return httpx.Response(404)

    client = OllamaClient(
        transport=httpx.MockTransport(_chat_handler),
        default_num_ctx=8192,
        max_num_ctx=32768,
        output_headroom_tokens=2048,
    )
    assert await client.list_running_models() == ["qwen2.5-coder:7b"]

    res1 = await client.chat(
        model="qwen2.5-coder:7b",
        messages=[{"role": "user", "content": "x" * 400}],
        response_model=WorkerOutput,
        model_ctx_limit=16384,
        think=False,
    )
    assert res1.parsed is not None
    assert res1.parsed.edits[0].file_path == "a.py"
    assert res1.thinking == "Reasoning trace"
    assert res1.prompt_eval_count == 120
    assert res1.eval_count == 45
    assert captured_requests[0]["stream"] is False
    assert captured_requests[0]["think"] is False
    assert captured_requests[0]["options"]["num_ctx"] == 100 + 2048
    assert "$defs" not in json.dumps(captured_requests[0]["format"])

    res2 = await client.chat(
        model="qwen2.5-coder:7b",
        messages=[{"role": "user", "content": "hi"}],
        response_model=WorkerOutput,
    )
    assert res2.parsed is not None
    assert res2.parsed.notes == "fallback extracted"

    with pytest.raises(OllamaParseError) as exc_info:
        await client.chat(
            model="qwen2.5-coder:7b",
            messages=[{"role": "user", "content": "bad"}],
            response_model=WorkerOutput,
        )
    assert exc_info.value.raw_content == "not valid json"


def test_select_model_deterministic_tie_break() -> None:
    """select_model prefers loaded model, then specificity, then largest size, then name."""
    small_coding = LocalModelInfo(
        name="qwen2.5-coder:3b",
        size_bytes=2_000_000_000,
        context_length=8192,
        capabilities=[CapabilityTag.CODING],
    )
    large_coding = LocalModelInfo(
        name="qwen2.5-coder:14b",
        size_bytes=9_000_000_000,
        context_length=32768,
        capabilities=[CapabilityTag.CODING],
    )
    broad_fallback = LocalModelInfo(
        name="gemma3:12b",
        size_bytes=8_000_000_000,
        capabilities=[CapabilityTag.CODING, CapabilityTag.DOCS, CapabilityTag.GENERAL],
    )

    models = [small_coding, broad_fallback, large_coding]
    # Unloaded: specialist (len==1) largest beats smaller specialist and broader model
    assert LocalModelRegistry.select_model(models, CapabilityTag.CODING) == large_coding
    # Already loaded model wins tie-break
    assert (
        LocalModelRegistry.select_model(
            models, CapabilityTag.CODING, loaded_model="qwen2.5-coder:3b"
        )
        == small_coding
    )


async def test_chat_clamps_num_ctx_from_cached_show_4096() -> None:
    """chat() fetches /api/show once per model, caches it, and clamps num_ctx to 4096."""
    show_calls = 0
    seen_num_ctx: list[int] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal show_calls
        if request.url.path == "/api/show":
            show_calls += 1
            return httpx.Response(
                200,
                json={"model_info": {"llama.context_length": 4096}},
            )
        if request.url.path == "/api/chat":
            body = json.loads(request.content.decode("utf-8"))
            seen_num_ctx.append(int(body["options"]["num_ctx"]))
            return httpx.Response(
                200,
                json={
                    "model": "small-4k:latest",
                    "message": {
                        "role": "assistant",
                        "content": '{"edits":[],"notes":"ok"}',
                    },
                    "prompt_eval_count": 50,
                    "eval_count": 10,
                },
            )
        return httpx.Response(404)

    client = OllamaClient(
        transport=httpx.MockTransport(_handler),
        default_num_ctx=8192,
        max_num_ctx=32768,
        output_headroom_tokens=2048,
    )

    # First call: 20,000 chars (~5,000 prompt tokens + 2,048 headroom) clamped to 4,096
    res1 = await client.chat(
        model="small-4k:latest",
        messages=[{"role": "user", "content": "a" * 20_000}],
        response_model=WorkerOutput,
    )
    assert res1.parsed is not None
    # Second call: short prompt uses cached context_length without another /api/show call
    res2 = await client.chat(
        model="small-4k:latest",
        messages=[{"role": "user", "content": "hello"}],
        response_model=WorkerOutput,
    )
    assert res2.parsed is not None

    assert show_calls == 1
    assert seen_num_ctx[0] == 4096
    assert seen_num_ctx[1] <= 4096


async def test_chat_think_capability_guard_and_400_retry() -> None:
    """chat() omits think on non-thinking models and retries once on HTTP 400 fallback."""
    seen_bodies_non_think: list[dict[str, Any]] = []

    def _non_thinking_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/show":
            return httpx.Response(
                200,
                json={"capabilities": ["completion", "tools"]},
            )
        if request.url.path == "/api/chat":
            body = json.loads(request.content.decode("utf-8"))
            seen_bodies_non_think.append(body)
            return httpx.Response(
                200,
                json={
                    "model": "qwen2.5-coder:7b",
                    "message": {"role": "assistant", "content": '{"edits":[],"notes":"ok"}'},
                    "prompt_eval_count": 10,
                    "eval_count": 5,
                },
            )
        return httpx.Response(404)

    client1 = OllamaClient(transport=httpx.MockTransport(_non_thinking_handler))
    res1 = await client1.chat(
        model="qwen2.5-coder:7b",
        messages=[{"role": "user", "content": "hi"}],
        response_model=WorkerOutput,
        think=True,
    )
    assert res1.parsed is not None
    assert "think" not in seen_bodies_non_think[0]

    # When /api/show is unavailable (404), chat() sends think and retries once on 400 "think"
    seen_bodies_fallback: list[dict[str, Any]] = []

    def _fallback_400_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/show":
            return httpx.Response(404)
        if request.url.path == "/api/chat":
            body = json.loads(request.content.decode("utf-8"))
            seen_bodies_fallback.append(body)
            if "think" in body:
                return httpx.Response(
                    400,
                    json={"error": '"unknown:latest" does not support thinking (think)'},
                )
            return httpx.Response(
                200,
                json={
                    "model": "unknown:latest",
                    "message": {"role": "assistant", "content": "not json"},
                    "prompt_eval_count": 33,
                    "eval_count": 7,
                },
            )
        return httpx.Response(404)

    client2 = OllamaClient(transport=httpx.MockTransport(_fallback_400_handler))
    with pytest.raises(OllamaParseError) as exc_info:
        await client2.chat(
            model="unknown:latest",
            messages=[{"role": "user", "content": "hi"}],
            response_model=WorkerOutput,
            think=True,
        )
    assert len(seen_bodies_fallback) == 2
    assert "think" in seen_bodies_fallback[0]
    assert "think" not in seen_bodies_fallback[1]
    assert exc_info.value.prompt_eval_count == 33
    assert exc_info.value.eval_count == 7
    assert exc_info.value.latency_sec >= 0.0
