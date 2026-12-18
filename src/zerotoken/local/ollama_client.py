"""Async httpx client for local Ollama discovery and structured chat inference."""

from __future__ import annotations

import copy
import re
import shutil
import time
from typing import Any, Generic, TypeVar, overload

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

T = TypeVar("T", bound=BaseModel)

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(
    r"^\s*```(?:json)?\s*(.*?)\s*```\s*$",
    flags=re.DOTALL | re.IGNORECASE,
)


class OllamaParseError(ValueError):
    """Raised when Ollama chat output fails Pydantic JSON validation."""

    def __init__(
        self,
        raw_content: str,
        validation_error: str,
        *,
        prompt_eval_count: int = 0,
        eval_count: int = 0,
        latency_sec: float = 0.0,
    ) -> None:
        self.raw_content = raw_content
        self.validation_error = validation_error
        self.prompt_eval_count = max(0, prompt_eval_count)
        self.eval_count = max(0, eval_count)
        self.latency_sec = max(0.0, latency_sec)
        super().__init__(f"Failed to parse Ollama JSON response: {validation_error}")


class OllamaHealthStatus(BaseModel):
    """Health check summary for the local Ollama binary and HTTP daemon."""

    model_config = ConfigDict(extra="forbid")

    binary_path: str | None
    server_reachable: bool
    base_url: str
    error: str | None = None


class OllamaModelDetails(BaseModel):
    """Parsed metadata returned by Ollama `POST /api/show`."""

    model_config = ConfigDict(extra="forbid")

    context_length: int | None = None
    parameter_size: str | None = None
    quantization_level: str | None = None
    capabilities: list[str] = Field(default_factory=list)


class OllamaChatResult(BaseModel, Generic[T]):
    """Typed response and token telemetry from Ollama `POST /api/chat`."""

    model_config = ConfigDict(extra="forbid")

    model: str
    content: str
    thinking: str | None = None
    parsed: T | None = None
    prompt_eval_count: int = Field(default=0, ge=0)
    eval_count: int = Field(default=0, ge=0)
    total_duration_ns: int = Field(default=0, ge=0)
    latency_sec: float = Field(default=0.0, ge=0.0)


def parse_show_details(payload: dict[str, Any]) -> OllamaModelDetails:
    """Extract context length, quantization/param details, and capabilities from `/api/show`."""
    context_length: int | None = None
    model_info = payload.get("model_info")
    if isinstance(model_info, dict):
        for key, value in model_info.items():
            if (
                isinstance(key, str)
                and key.endswith(".context_length")
                and isinstance(value, int)
                and not isinstance(value, bool)
            ):
                context_length = value
                break

    parameter_size: str | None = None
    quantization_level: str | None = None
    details = payload.get("details")
    if isinstance(details, dict):
        raw_param = details.get("parameter_size")
        raw_quant = details.get("quantization_level")
        if isinstance(raw_param, str) and raw_param.strip():
            parameter_size = raw_param.strip()
        if isinstance(raw_quant, str) and raw_quant.strip():
            quantization_level = raw_quant.strip()

    raw_caps = payload.get("capabilities")
    capabilities = (
        [cap.strip().lower() for cap in raw_caps if isinstance(cap, str) and cap.strip()]
        if isinstance(raw_caps, list)
        else []
    )

    return OllamaModelDetails(
        context_length=context_length,
        parameter_size=parameter_size,
        quantization_level=quantization_level,
        capabilities=capabilities,
    )


def inline_json_schema_refs(schema: dict[str, Any]) -> dict[str, Any]:
    """Inline local `#/$defs/...` and `#/definitions/...` JSON Schema references."""
    defs: dict[str, Any] = {}
    for defs_key in ("$defs", "definitions"):
        raw_defs = schema.get(defs_key)
        if isinstance(raw_defs, dict):
            for name, target in raw_defs.items():
                if isinstance(name, str) and isinstance(target, dict):
                    defs[f"#/{defs_key}/{name}"] = target

    def _resolve(node: Any, seen_refs: frozenset[str]) -> Any:
        if isinstance(node, list):
            return [_resolve(item, seen_refs) for item in node]
        if not isinstance(node, dict):
            return node

        ref = node.get("$ref")
        if isinstance(ref, str) and ref in defs:
            if ref in seen_refs:
                fallback: dict[str, Any] = {"type": "object"}
                for key, val in node.items():
                    if key != "$ref":
                        fallback[key] = _resolve(val, seen_refs)
                return fallback

            inlined = _resolve(copy.deepcopy(defs[ref]), seen_refs | {ref})
            if isinstance(inlined, dict):
                merged = dict(inlined)
                for key, val in node.items():
                    if key != "$ref":
                        merged[key] = _resolve(val, seen_refs)
                return merged
            return inlined

        return {
            key: _resolve(val, seen_refs)
            for key, val in node.items()
            if key not in ("$defs", "definitions")
        }

    resolved = _resolve(copy.deepcopy(schema), frozenset())
    return resolved if isinstance(resolved, dict) else {}


def strip_thinking_and_fences(raw: str) -> str:
    """Remove `<think>...</think>` blocks and outer markdown code fences."""
    cleaned = _THINK_BLOCK_RE.sub("", raw).strip()
    fence_match = _CODE_FENCE_RE.match(cleaned)
    if fence_match:
        return fence_match.group(1).strip()
    return cleaned


def extract_outermost_json_object(text: str) -> str | None:
    """Return the first balanced `{...}` JSON object slice in `text`, if present."""
    start = text.find("{")
    if start < 0:
        return None

    depth = 0
    in_string = False
    escape = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue

        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : idx + 1]
    return None


class OllamaClient:
    """Async REST client for Ollama (`http://localhost:11434`)."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        timeout_sec: float = 10.0,
        transport: httpx.AsyncBaseTransport | None = None,
        *,
        chat_timeout_sec: float = 300.0,
        default_num_ctx: int = 8192,
        max_num_ctx: int = 32768,
        output_headroom_tokens: int = 2048,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_sec = timeout_sec
        self.chat_timeout_sec = chat_timeout_sec
        self.default_num_ctx = default_num_ctx
        self.max_num_ctx = max_num_ctx
        self.output_headroom_tokens = output_headroom_tokens
        self._transport = transport
        self._model_details_cache: dict[str, OllamaModelDetails | None] = {}

    @staticmethod
    def detect_binary() -> str | None:
        """Locate the `ollama` executable on PATH."""
        return shutil.which("ollama")

    def _build_client(self, timeout: float | httpx.Timeout | None = None) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            base_url=self.base_url,
            timeout=self.timeout_sec if timeout is None else timeout,
            transport=self._transport,
        )

    async def check_health(self) -> OllamaHealthStatus:
        """Check whether the Ollama binary is present and the daemon responds."""
        binary_path = self.detect_binary()
        try:
            async with self._build_client() as client:
                response = await client.get("/api/tags")
                response.raise_for_status()
            return OllamaHealthStatus(
                binary_path=binary_path,
                server_reachable=True,
                base_url=self.base_url,
                error=None,
            )
        except httpx.HTTPError as exc:
            return OllamaHealthStatus(
                binary_path=binary_path,
                server_reachable=False,
                base_url=self.base_url,
                error=f"{type(exc).__name__}: {exc}",
            )

    async def list_tags(self) -> list[dict[str, Any]]:
        """Query `GET /api/tags` and return raw model descriptor dictionaries."""
        async with self._build_client() as client:
            response = await client.get("/api/tags")
            response.raise_for_status()
            payload = response.json()
        if not isinstance(payload, dict):
            return []
        models = payload.get("models", [])
        if not isinstance(models, list):
            return []
        return [item for item in models if isinstance(item, dict)]

    async def list_running_models(self) -> list[str]:
        """Query `GET /api/ps` and return currently loaded Ollama model names."""
        async with self._build_client() as client:
            response = await client.get("/api/ps")
            response.raise_for_status()
            payload = response.json()
        if not isinstance(payload, dict):
            return []
        models = payload.get("models", [])
        if not isinstance(models, list):
            return []
        running: list[str] = []
        for item in models:
            if not isinstance(item, dict):
                continue
            name = item.get("name") or item.get("model")
            if isinstance(name, str) and name.strip():
                running.append(name.strip())
        return running

    async def show_model(self, model_name: str) -> dict[str, Any]:
        """Query `POST /api/show` for detailed metadata on a specific model."""
        async with self._build_client() as client:
            response = await client.post("/api/show", json={"model": model_name})
            response.raise_for_status()
            payload = response.json()
        return payload if isinstance(payload, dict) else {}

    async def get_model_details(self, model_name: str) -> OllamaModelDetails:
        """Fetch and parse `/api/show` details for a specific Ollama model."""
        payload = await self.show_model(model_name)
        return parse_show_details(payload)

    async def _resolve_model_details(self, model: str) -> OllamaModelDetails | None:
        if model in self._model_details_cache:
            return self._model_details_cache[model]
        try:
            details: OllamaModelDetails | None = await self.get_model_details(model)
        except httpx.HTTPError:
            details = None
        self._model_details_cache[model] = details
        return details

    def _compute_num_ctx(
        self,
        messages: list[dict[str, str]],
        model_ctx_limit: int | None,
    ) -> int:
        total_chars = sum(len(msg.get("content", "")) for msg in messages)
        estimated_prompt_tokens = max(1, total_chars // 4)
        base_limit = (
            min(model_ctx_limit, self.max_num_ctx)
            if model_ctx_limit is not None and model_ctx_limit > 0
            else min(self.default_num_ctx, self.max_num_ctx)
        )
        return min(base_limit, estimated_prompt_tokens + self.output_headroom_tokens)

    @overload
    async def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        response_model: type[T],
        *,
        model_ctx_limit: int | None = None,
        temperature: float | None = None,
        think: bool | None = None,
        keep_alive: str | int | None = None,
    ) -> OllamaChatResult[T]: ...

    @overload
    async def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        response_model: None = None,
        *,
        model_ctx_limit: int | None = None,
        temperature: float | None = None,
        think: bool | None = None,
        keep_alive: str | int | None = None,
    ) -> OllamaChatResult[Any]: ...

    async def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        response_model: type[T] | None = None,
        *,
        model_ctx_limit: int | None = None,
        temperature: float | None = None,
        think: bool | None = None,
        keep_alive: str | int | None = None,
    ) -> OllamaChatResult[Any]:
        """Invoke `POST /api/chat` (`stream=false`) with dynamic `num_ctx` and optional schema."""
        details: OllamaModelDetails | None = None
        if model_ctx_limit is None or think is not None:
            details = await self._resolve_model_details(model)

        resolved_ctx_limit = (
            model_ctx_limit
            if model_ctx_limit is not None
            else (details.context_length if details is not None else None)
        )
        num_ctx = self._compute_num_ctx(messages, resolved_ctx_limit)
        options: dict[str, Any] = {"num_ctx": num_ctx}
        if temperature is not None:
            options["temperature"] = temperature

        request_body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": options,
        }
        if response_model is not None:
            request_body["format"] = inline_json_schema_refs(response_model.model_json_schema())
        if think is not None:
            if details is not None and details.capabilities:
                if "thinking" in details.capabilities:
                    request_body["think"] = think
            else:
                request_body["think"] = think
        if keep_alive is not None:
            request_body["keep_alive"] = keep_alive

        chat_timeout = httpx.Timeout(
            connect=5.0,
            read=self.chat_timeout_sec,
            write=30.0,
            pool=10.0,
        )
        started = time.perf_counter()
        async with self._build_client(timeout=chat_timeout) as client:
            try:
                response = await client.post("/api/chat", json=request_body)
                response.raise_for_status()
            except httpx.HTTPStatusError as exc:
                if (
                    "think" in request_body
                    and exc.response.status_code == 400
                    and "think" in exc.response.text.lower()
                ):
                    request_body.pop("think", None)
                    response = await client.post("/api/chat", json=request_body)
                    response.raise_for_status()
                else:
                    raise
            payload = response.json()
        latency_sec = time.perf_counter() - started

        if not isinstance(payload, dict):
            raise OllamaParseError(
                raw_content="",
                validation_error="Ollama response is not a JSON object",
                latency_sec=latency_sec,
            )

        message = payload.get("message")
        message_dict = message if isinstance(message, dict) else {}
        raw_content = message_dict.get("content")
        content = raw_content if isinstance(raw_content, str) else ""
        raw_thinking = message_dict.get("thinking")
        thinking = raw_thinking if isinstance(raw_thinking, str) else None

        prompt_eval_count = max(0, int(payload.get("prompt_eval_count") or 0))
        eval_count = max(0, int(payload.get("eval_count") or 0))
        total_duration_ns = max(0, int(payload.get("total_duration") or 0))

        parsed_obj: Any = None
        if response_model is not None:
            cleaned = strip_thinking_and_fences(content)
            try:
                parsed_obj = response_model.model_validate_json(cleaned)
            except ValidationError as first_exc:
                extracted = extract_outermost_json_object(cleaned)
                if extracted is not None and extracted != cleaned:
                    try:
                        parsed_obj = response_model.model_validate_json(extracted)
                    except ValidationError as second_exc:
                        raise OllamaParseError(
                            raw_content=content,
                            validation_error=str(second_exc),
                            prompt_eval_count=prompt_eval_count,
                            eval_count=eval_count,
                            latency_sec=latency_sec,
                        ) from second_exc
                else:
                    raise OllamaParseError(
                        raw_content=content,
                        validation_error=str(first_exc),
                        prompt_eval_count=prompt_eval_count,
                        eval_count=eval_count,
                        latency_sec=latency_sec,
                    ) from first_exc

        return OllamaChatResult(
            model=str(payload.get("model") or model),
            content=content,
            thinking=thinking,
            parsed=parsed_obj,
            prompt_eval_count=prompt_eval_count,
            eval_count=eval_count,
            total_duration_ns=total_duration_ns,
            latency_sec=latency_sec,
        )
