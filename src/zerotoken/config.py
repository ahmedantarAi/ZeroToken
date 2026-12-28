"""Layered YAML + environment configuration loader for ZeroToken."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)

from zerotoken.schemas import CapabilityTag

_FORBIDDEN_TELEMETRY_SEGMENTS = frozenset({".git", ".github"})


def _validate_safe_relative_subpath(
    value: str,
    field_name: str,
    *,
    allow_nested: bool,
) -> str:
    """Validate that a telemetry path setting stays relative and inside repo_root."""
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"telemetry.{field_name} must not be empty")
    if "\x00" in cleaned or ":" in cleaned or cleaned.startswith(("/", "\\")):
        raise ValueError(
            f"telemetry.{field_name} must be a relative path inside repo_root: {value!r}"
        )
    parts = [part for part in re.split(r"[\\/]", cleaned) if part]
    if not parts:
        raise ValueError(f"telemetry.{field_name} must not be empty")
    if not allow_nested and (len(parts) != 1 or "/" in cleaned or "\\" in cleaned):
        raise ValueError(f"telemetry.{field_name} must be a single filename: {value!r}")
    for part in parts:
        if part in (".", ".."):
            raise ValueError(
                f"telemetry.{field_name} must not contain traversal segments: {value!r}"
            )
        if part.lower() in _FORBIDDEN_TELEMETRY_SEGMENTS:
            raise ValueError(f"telemetry.{field_name} must not target {part!r}")
    return cleaned


class OllamaConfig(BaseModel):
    """Local Ollama server connection settings."""

    model_config = ConfigDict(extra="forbid")

    base_url: str = "http://localhost:11434"
    request_timeout_sec: float = Field(default=30.0, gt=0)
    chat_timeout_sec: float = Field(default=300.0, gt=0)
    default_num_ctx: int = Field(default=8192, ge=1024, le=131072)
    max_num_ctx: int = Field(default=32768, ge=1024, le=262144)
    output_headroom_tokens: int = Field(default=2048, ge=256, le=32768)


class CapabilityRule(BaseModel):
    """Maps a model-name glob pattern to specialist capability tags."""

    model_config = ConfigDict(extra="forbid")

    pattern: str = Field(min_length=1)
    capabilities: list[CapabilityTag] = Field(min_length=1)


class SupervisorCLIConfig(BaseModel):
    """Configuration for a BYO-CLI supervisor executable."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    adapter: Literal["auto", "gemini", "codex", "generic"] = "auto"
    command: list[str] = Field(min_length=1)
    model: str | None = None
    version_args: list[str] = Field(default_factory=lambda: ["--version"])
    probe_timeout_sec: float = Field(default=10.0, gt=0)
    timeout_sec: int = Field(default=180, gt=0)
    enabled: bool = True


class ContextConfig(BaseModel):
    """Context compiler token budget settings."""

    model_config = ConfigDict(extra="forbid")

    max_skeleton_tokens: int = Field(default=3500, ge=256, le=32000)
    max_slice_tokens: int = Field(default=6000, ge=512, le=64000)


class LimitsConfig(BaseModel):
    """Hard loop-bound guardrails enforced per Section 9."""

    model_config = ConfigDict(extra="forbid")

    max_debate_rounds: int = Field(default=1, ge=0, le=2)
    max_local_retries: int = Field(default=3, ge=0, le=3)
    max_review_rounds: int = Field(default=2, ge=0, le=2)


class TelemetryConfig(BaseModel):
    """Local SQLite telemetry and trajectory directory settings."""

    model_config = ConfigDict(extra="forbid")

    state_dir: str = ".zerotoken"
    db_filename: str = "telemetry.db"
    export_trajectories: bool = True
    trajectories_dirname: str = "trajectories"
    redact_outbound_payloads: bool = True

    @field_validator("state_dir")
    @classmethod
    def _check_state_dir(cls, value: str) -> str:
        return _validate_safe_relative_subpath(value, "state_dir", allow_nested=True)

    @field_validator("db_filename")
    @classmethod
    def _check_db_filename(cls, value: str) -> str:
        return _validate_safe_relative_subpath(value, "db_filename", allow_nested=False)

    @field_validator("trajectories_dirname")
    @classmethod
    def _check_trajectories_dirname(cls, value: str) -> str:
        return _validate_safe_relative_subpath(value, "trajectories_dirname", allow_nested=True)


class ReviewConfig(BaseModel):
    """Evidence-based final diff review settings."""

    model_config = ConfigDict(extra="forbid")

    tier3_enabled: bool = True
    tier2_enabled: bool = False
    max_diff_lines: int = Field(default=400, ge=50, le=2000)
    evidence_context_lines: int = Field(default=8, ge=2, le=40)
    max_blocking_issues: int = Field(default=5, ge=1, le=10)


class EscalationConfig(BaseModel):
    """Compact cloud escalation handoff settings after local retries exhaust."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    max_diff_lines: int = Field(default=120, ge=20, le=600)
    max_per_run: int = Field(default=2, ge=0, le=10)


class VerifierConfig(BaseModel):
    """Deterministic local verification gate settings."""

    model_config = ConfigDict(extra="forbid")

    command_timeout_sec: float = Field(default=60.0, gt=0)
    max_output_tail_lines: int = Field(default=60, ge=10, le=500)
    enable_ruff: bool = True
    ruff_blocking_rules: str = "E9,F63,F7,F82"
    enable_mypy: bool = False


def default_capability_profiles() -> list[CapabilityRule]:
    """Return built-in capability profile rules for common local models."""
    return [
        CapabilityRule(pattern="qwen*", capabilities=[CapabilityTag.CODING]),
        CapabilityRule(pattern="deepseek-r1*", capabilities=[CapabilityTag.REASONING]),
        CapabilityRule(pattern="devstral*", capabilities=[CapabilityTag.CODING]),
        CapabilityRule(pattern="gemma*", capabilities=[CapabilityTag.DOCS, CapabilityTag.GENERAL]),
        CapabilityRule(pattern="phi*", capabilities=[CapabilityTag.TESTS, CapabilityTag.GENERAL]),
    ]


def default_supervisor_clis() -> list[SupervisorCLIConfig]:
    """Return pre-configured default BYO-CLI supervisor entries."""
    return [
        SupervisorCLIConfig(
            name="gemini",
            adapter="gemini",
            command=[
                "gemini",
                "-p",
                "Follow the instructions from stdin and return ONLY valid JSON "
                "matching the schema.",
                "-o",
                "json",
                "--approval-mode",
                "plan",
            ],
            timeout_sec=180,
            enabled=True,
        ),
        SupervisorCLIConfig(
            name="codex",
            adapter="codex",
            command=[
                "codex",
                "exec",
                "-",
                "-s",
                "read-only",
                "--ephemeral",
                "--skip-git-repo-check",
                "--color",
                "never",
                "--output-schema",
                "{schema_file}",
                "-o",
                "{output_file}",
            ],
            timeout_sec=180,
            enabled=True,
        ),
        SupervisorCLIConfig(
            name="claude",
            adapter="generic",
            command=[
                "claude",
                "-p",
                "Follow the instructions from stdin and return ONLY valid JSON "
                "matching the schema.",
                "--output-format",
                "json",
            ],
            timeout_sec=180,
            enabled=False,
        ),
    ]


class ZeroTokenConfig(BaseSettings):
    """Root ZeroToken configuration with strict precedence: env > YAML (init) > defaults."""

    model_config = SettingsConfigDict(
        env_prefix="ZEROTOKEN_",
        env_nested_delimiter="__",
        extra="forbid",
    )

    ollama: OllamaConfig = Field(default_factory=OllamaConfig)
    capability_profiles: list[CapabilityRule] = Field(default_factory=default_capability_profiles)
    supervisor_clis: list[SupervisorCLIConfig] = Field(default_factory=default_supervisor_clis)
    context: ContextConfig = Field(default_factory=ContextConfig)
    limits: LimitsConfig = Field(default_factory=LimitsConfig)
    telemetry: TelemetryConfig = Field(default_factory=TelemetryConfig)
    verifier: VerifierConfig = Field(default_factory=VerifierConfig)
    review: ReviewConfig = Field(default_factory=ReviewConfig)
    escalation: EscalationConfig = Field(default_factory=EscalationConfig)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        """Prioritize ZEROTOKEN_* env vars above YAML kwargs passed via init_settings."""
        return (env_settings, init_settings, file_secret_settings)

    def resolve_state_dir(self, repo_root: Path | None = None) -> Path:
        """Resolve `.zerotoken` directory path strictly inside `repo_root`."""
        root = (repo_root or Path.cwd()).resolve()
        raw_state = _validate_safe_relative_subpath(
            self.telemetry.state_dir, "state_dir", allow_nested=True
        )
        candidate = (root / Path(*re.split(r"[\\/]", raw_state))).resolve()
        if candidate == root or not candidate.is_relative_to(root):
            raise ValueError(
                f"telemetry.state_dir {self.telemetry.state_dir!r} escapes repository root {root}"
            )
        return candidate

    def resolve_db_path(self, repo_root: Path | None = None) -> Path:
        """Resolve SQLite telemetry database file path strictly inside state_dir."""
        state_dir = self.resolve_state_dir(repo_root)
        db_name = _validate_safe_relative_subpath(
            self.telemetry.db_filename, "db_filename", allow_nested=False
        )
        db_path = (state_dir / db_name).resolve()
        if not db_path.is_relative_to(state_dir):
            raise ValueError(
                f"telemetry.db_filename {self.telemetry.db_filename!r} escapes state_dir"
            )
        return db_path

    def resolve_trajectories_path(self, repo_root: Path | None = None) -> Path:
        """Resolve verified-fixes JSONL trajectory file path strictly inside state_dir."""
        state_dir = self.resolve_state_dir(repo_root)
        traj_dir = _validate_safe_relative_subpath(
            self.telemetry.trajectories_dirname, "trajectories_dirname", allow_nested=True
        )
        traj_path = (
            state_dir / Path(*re.split(r"[\\/]", traj_dir)) / "verified_fixes.jsonl"
        ).resolve()
        if not traj_path.is_relative_to(state_dir):
            raise ValueError(
                f"telemetry.trajectories_dirname {self.telemetry.trajectories_dirname!r} "
                "escapes state_dir"
            )
        return traj_path


def _read_yaml_dict(yaml_path: Path) -> dict[str, Any]:
    """Load a YAML mapping file, returning `{}` when empty."""
    raw_text = yaml_path.read_text(encoding="utf-8")
    loaded = yaml.safe_load(raw_text)
    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise ValueError(
            f"Expected mapping at root of config file {yaml_path}, got {type(loaded).__name__}"
        )
    return loaded


def load_config(
    config_path: Path | None = None,
    repo_root: Path | None = None,
) -> ZeroTokenConfig:
    """Load ZeroTokenConfig with precedence: ZEROTOKEN_* env > YAML > defaults.

    If `config_path` is provided, it must exist or `FileNotFoundError` is raised.
    Otherwise `<repo_root>/zerotoken.yaml` is loaded if present.
    """
    resolved_root = (repo_root or Path.cwd()).resolve()
    yaml_data: dict[str, Any] = {}

    if config_path is not None:
        if not config_path.is_file():
            raise FileNotFoundError(f"Configuration file not found: {config_path}")
        yaml_data = _read_yaml_dict(config_path)
    else:
        default_yaml = resolved_root / "zerotoken.yaml"
        if default_yaml.is_file():
            yaml_data = _read_yaml_dict(default_yaml)

    return ZeroTokenConfig(**yaml_data)
