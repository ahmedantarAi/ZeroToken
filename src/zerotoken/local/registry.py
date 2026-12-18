"""Local Ollama model discovery and capability-profile matching."""

from __future__ import annotations

from fnmatch import fnmatchcase
from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict, Field

from zerotoken.config import CapabilityRule
from zerotoken.local.ollama_client import OllamaClient, OllamaModelDetails
from zerotoken.schemas import CapabilityTag, LocalModelInfo


class ModelDiscoveryReport(BaseModel):
    """Result of discovering local chat-capable Ollama models and filtered entries."""

    model_config = ConfigDict(extra="forbid")

    models: list[LocalModelInfo] = Field(default_factory=list)
    skipped_embedding: list[str] = Field(default_factory=list)
    skipped_remote: list[str] = Field(default_factory=list)


def match_capabilities(model_name: str, rules: list[CapabilityRule]) -> list[CapabilityTag]:
    """Match a model name against glob rules, falling back to `[GENERAL]`."""
    lowered_full = model_name.lower()
    lowered_base = lowered_full.split(":", 1)[0]

    matched: list[CapabilityTag] = []
    for rule in rules:
        pattern = rule.pattern.lower()
        if fnmatchcase(lowered_full, pattern) or fnmatchcase(lowered_base, pattern):
            for tag in rule.capabilities:
                if tag not in matched:
                    matched.append(tag)

    return matched if matched else [CapabilityTag.GENERAL]


def is_remote_or_cloud_model(tag_item: dict[str, Any], model_name: str) -> bool:
    """Return True if an Ollama tag entry represents a remote or cloud-proxied model."""
    remote_host = tag_item.get("remote_host")
    remote_model = tag_item.get("remote_model")
    if isinstance(remote_host, str) and remote_host.strip():
        return True
    if isinstance(remote_model, str) and remote_model.strip():
        return True

    lowered = model_name.lower()
    return ":cloud" in lowered or "-cloud" in lowered


def is_embedding_model(model_name: str, capabilities: list[str] | None = None) -> bool:
    """Return True if the model is embedding-only (via `/api/show` capabilities or name)."""
    if capabilities:
        caps = {cap.strip().lower() for cap in capabilities if cap.strip()}
        if ("embedding" in caps or "embeddings" in caps) and (
            "completion" not in caps and "chat" not in caps
        ):
            return True
        if "completion" in caps or "chat" in caps:
            return False

    return "embed" in model_name.lower()


class LocalModelRegistry:
    """Discovers installed Ollama models and maps them to specialist capabilities."""

    def __init__(self, client: OllamaClient, rules: list[CapabilityRule]) -> None:
        self.client = client
        self.rules = rules

    async def discover_with_report(self, fetch_details: bool = True) -> ModelDiscoveryReport:
        """Discover local chat-capable models while skipping remote/cloud and embedding models."""
        raw_models = await self.client.list_tags()
        discovered: list[LocalModelInfo] = []
        skipped_embedding: list[str] = []
        skipped_remote: list[str] = []

        for item in raw_models:
            raw_name = item.get("name") or item.get("model")
            if not isinstance(raw_name, str) or not raw_name:
                continue

            if is_remote_or_cloud_model(item, raw_name):
                skipped_remote.append(raw_name)
                continue

            details = item.get("details")
            details_dict = details if isinstance(details, dict) else {}
            parameter_size = details_dict.get("parameter_size")
            quantization_level = details_dict.get("quantization_level")
            size_val = item.get("size", 0)
            size_bytes = int(size_val) if isinstance(size_val, int) and size_val >= 0 else 0

            show_details = OllamaModelDetails()
            if fetch_details:
                try:
                    show_details = await self.client.get_model_details(raw_name)
                except httpx.HTTPError:
                    show_details = OllamaModelDetails()

            if is_embedding_model(raw_name, show_details.capabilities):
                skipped_embedding.append(raw_name)
                continue

            final_param = (
                str(parameter_size) if parameter_size else show_details.parameter_size
            )
            final_quant = (
                str(quantization_level)
                if quantization_level
                else show_details.quantization_level
            )

            capabilities = match_capabilities(raw_name, self.rules)
            discovered.append(
                LocalModelInfo(
                    name=raw_name,
                    size_bytes=size_bytes,
                    parameter_size=final_param,
                    quantization_level=final_quant,
                    context_length=show_details.context_length,
                    capabilities=capabilities,
                    is_fallback=False,
                )
            )

        if len(discovered) == 1:
            discovered[0] = discovered[0].model_copy(
                update={
                    "capabilities": list(CapabilityTag),
                    "is_fallback": True,
                }
            )

        return ModelDiscoveryReport(
            models=discovered,
            skipped_embedding=skipped_embedding,
            skipped_remote=skipped_remote,
        )

    async def discover_models(self, fetch_details: bool = True) -> list[LocalModelInfo]:
        """Discover installed local chat-capable Ollama models."""
        report = await self.discover_with_report(fetch_details=fetch_details)
        return report.models

    @staticmethod
    def select_model(
        models: list[LocalModelInfo],
        capability: CapabilityTag,
        loaded_model: str | None = None,
    ) -> LocalModelInfo | None:
        """Select the best local model deterministically (loaded > specificity > size > name)."""
        if not models:
            return None

        exact_matches = [model for model in models if capability in model.capabilities]
        candidates = exact_matches or [
            model for model in models if CapabilityTag.GENERAL in model.capabilities
        ]
        if not candidates:
            candidates = list(models)

        return min(
            candidates,
            key=lambda model: (
                0 if (loaded_model is not None and model.name == loaded_model) else 1,
                len(model.capabilities),
                -model.size_bytes,
                -(model.context_length or 0),
                model.name,
            ),
        )
