"""Windows-safe BYO-CLI supervisor adapter modules and factory helpers."""

from __future__ import annotations

import asyncio

from zerotoken.cli_adapters.base import (
    BaseCLIAdapter,
    CLIAdapterError,
    CLIDeepProbeResult,
    CLIInvocationError,
    CLIParseError,
    CLITimeoutError,
    deep_probe_cli_adapter,
)
from zerotoken.cli_adapters.gemini import GeminiCLIAdapter
from zerotoken.cli_adapters.generic import CodexCLIAdapter, GenericCLIAdapter
from zerotoken.config import SupervisorCLIConfig, ZeroTokenConfig


def build_cli_adapter(cli_cfg: SupervisorCLIConfig) -> BaseCLIAdapter:
    """Instantiate the appropriate concrete CLI adapter for a `SupervisorCLIConfig`."""
    adapter_kind = cli_cfg.adapter
    if adapter_kind == "auto":
        lowered = cli_cfg.name.lower()
        if "gemini" in lowered:
            adapter_kind = "gemini"
        elif "codex" in lowered:
            adapter_kind = "codex"
        else:
            adapter_kind = "generic"

    if adapter_kind == "gemini":
        return GeminiCLIAdapter(
            name=cli_cfg.name,
            command=cli_cfg.command,
            model=cli_cfg.model,
            version_args=cli_cfg.version_args,
            probe_timeout_sec=cli_cfg.probe_timeout_sec,
            default_timeout_sec=cli_cfg.timeout_sec,
        )
    if adapter_kind == "codex":
        return CodexCLIAdapter(
            name=cli_cfg.name,
            command=cli_cfg.command,
            model=cli_cfg.model,
            version_args=cli_cfg.version_args,
            probe_timeout_sec=cli_cfg.probe_timeout_sec,
            default_timeout_sec=cli_cfg.timeout_sec,
        )
    return GenericCLIAdapter(
        name=cli_cfg.name,
        command=cli_cfg.command,
        model=cli_cfg.model,
        version_args=cli_cfg.version_args,
        probe_timeout_sec=cli_cfg.probe_timeout_sec,
        default_timeout_sec=cli_cfg.timeout_sec,
    )


async def discover_available_adapters(config: ZeroTokenConfig) -> list[BaseCLIAdapter]:
    """Concurrently probe enabled supervisor CLIs and return available adapters."""
    enabled = [build_cli_adapter(cli) for cli in config.supervisor_clis if cli.enabled]
    if not enabled:
        return []
    availability = await asyncio.gather(*(adapter.is_available() for adapter in enabled))
    return [adapter for adapter, ok in zip(enabled, availability, strict=True) if ok]


__all__ = [
    "BaseCLIAdapter",
    "CLIAdapterError",
    "CLIDeepProbeResult",
    "CLIInvocationError",
    "CLIParseError",
    "CLITimeoutError",
    "CodexCLIAdapter",
    "GeminiCLIAdapter",
    "GenericCLIAdapter",
    "build_cli_adapter",
    "deep_probe_cli_adapter",
    "discover_available_adapters",
]
