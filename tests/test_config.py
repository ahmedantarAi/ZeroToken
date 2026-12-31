"""Unit tests for layered YAML + env configuration and Section 9 hard caps."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from zerotoken.config import ZeroTokenConfig, load_config
from zerotoken.schemas import CapabilityTag


def test_zero_config_defaults_require_no_api_keys(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ZeroTokenConfig works out of the box with zero paid API key env vars."""
    for key in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(key, raising=False)

    cfg = load_config(repo_root=tmp_path)
    assert cfg.ollama.base_url == "http://localhost:11434"
    assert cfg.ollama.request_timeout_sec == 30.0
    assert cfg.ollama.chat_timeout_sec == 300.0
    assert cfg.ollama.default_num_ctx == 8192
    assert cfg.ollama.max_num_ctx == 32768
    assert cfg.ollama.output_headroom_tokens == 2048
    assert cfg.context.max_skeleton_tokens == 3500
    assert cfg.context.max_slice_tokens == 6000
    assert cfg.limits.max_debate_rounds == 1
    assert cfg.limits.max_local_retries == 3
    assert cfg.limits.max_review_rounds == 2
    assert cfg.escalation.max_per_run == 2
    assert cfg.resolve_state_dir(tmp_path) == tmp_path.resolve() / ".zerotoken"
    assert cfg.resolve_db_path(tmp_path) == tmp_path.resolve() / ".zerotoken" / "telemetry.db"
    assert any(cli.name == "gemini" for cli in cfg.supervisor_clis)
    gemini_cli = next(cli for cli in cfg.supervisor_clis if cli.name == "gemini")
    assert gemini_cli.probe_timeout_sec == 10.0
    assert gemini_cli.timeout_sec == 180
    assert gemini_cli.model is None
    assert gemini_cli.enabled is True
    claude_cli = next(cli for cli in cfg.supervisor_clis if cli.name == "claude")
    assert claude_cli.enabled is False

    custom_yaml = tmp_path / "with_model.yaml"
    custom_yaml.write_text(
        """
supervisor_clis:
  - name: "codex"
    adapter: "codex"
    command: ["codex", "exec", "-"]
    model: "gpt-5.4"
""",
        encoding="utf-8",
    )
    custom_cfg = load_config(config_path=custom_yaml)
    assert custom_cfg.supervisor_clis[0].model == "gpt-5.4"


def test_example_yaml_loads_cleanly() -> None:
    """The checked-in zerotoken.example.yaml validates against ZeroTokenConfig."""
    example_path = Path(__file__).resolve().parents[1] / "zerotoken.example.yaml"
    cfg = load_config(config_path=example_path)
    assert cfg.context.max_skeleton_tokens == 3500
    assert cfg.capability_profiles[0].capabilities == [CapabilityTag.CODING]
    assert cfg.supervisor_clis[0].probe_timeout_sec == 10.0
    assert cfg.supervisor_clis[0].timeout_sec == 180
    assert cfg.escalation.max_per_run == 2


def test_env_vars_override_yaml_and_defaults(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Precedence is strictly: ZEROTOKEN_* env vars > zerotoken.yaml > built-in defaults."""
    yaml_file = tmp_path / "zerotoken.yaml"
    yaml_file.write_text(
        """
ollama:
  base_url: "http://127.0.0.1:11435"
  request_timeout_sec: 45.0
context:
  max_skeleton_tokens: 2048
limits:
  max_debate_rounds: 1
""",
        encoding="utf-8",
    )

    monkeypatch.setenv("ZEROTOKEN_OLLAMA__BASE_URL", "http://10.0.0.5:11434")
    monkeypatch.setenv("ZEROTOKEN_LIMITS__MAX_DEBATE_ROUNDS", "2")
    monkeypatch.setenv("ZEROTOKEN_LIMITS__MAX_LOCAL_RETRIES", "1")

    cfg = load_config(repo_root=tmp_path)
    # Env overrides YAML
    assert cfg.ollama.base_url == "http://10.0.0.5:11434"
    assert cfg.limits.max_debate_rounds == 2
    # Sibling YAML key preserved when only one nested field overridden by env
    assert cfg.ollama.request_timeout_sec == 45.0
    # YAML overrides default
    assert cfg.context.max_skeleton_tokens == 2048
    # Env overrides default
    assert cfg.limits.max_local_retries == 1
    # Built-in default preserved when unset in both env and YAML
    assert cfg.limits.max_review_rounds == 2


def test_config_forbids_unknown_keys_and_enforces_hard_caps(tmp_path: Path) -> None:
    """Section 9 loop caps and extra='forbid' reject invalid configs."""
    bad_extra = tmp_path / "bad_extra.yaml"
    bad_extra.write_text("unknown_top_level: true\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        load_config(config_path=bad_extra)

    with pytest.raises(ValidationError):
        ZeroTokenConfig(limits={"max_debate_rounds": 3})  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        ZeroTokenConfig(limits={"max_local_retries": 4})  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        ZeroTokenConfig(limits={"max_review_rounds": 3})  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        ZeroTokenConfig(escalation={"max_per_run": 11})  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        ZeroTokenConfig(escalation={"max_per_run": -1})  # type: ignore[arg-type]

    assert ZeroTokenConfig(escalation={"max_per_run": 0}).escalation.max_per_run == 0  # type: ignore[arg-type]
    assert ZeroTokenConfig(escalation={"max_per_run": 10}).escalation.max_per_run == 10  # type: ignore[arg-type]

    with pytest.raises(FileNotFoundError):
        load_config(config_path=tmp_path / "missing.yaml")


def test_telemetry_state_dir_confined_inside_repo_root(tmp_path: Path) -> None:
    """`telemetry.state_dir`, `db_filename`, and `trajectories_dirname` stay inside repo_root."""
    for bad_state in ("../outside", "..\\outside", "/tmp/zt", "C:\\temp\\zt", ".git", ".github"):
        with pytest.raises(ValidationError):
            ZeroTokenConfig(telemetry={"state_dir": bad_state})  # type: ignore[arg-type]

    for bad_db in ("../telemetry.db", "sub/telemetry.db", "C:telemetry.db"):
        with pytest.raises(ValidationError):
            ZeroTokenConfig(telemetry={"db_filename": bad_db})  # type: ignore[arg-type]

    for bad_traj in ("../trajectories", "/abs/traj", ".git/traj"):
        with pytest.raises(ValidationError):
            ZeroTokenConfig(telemetry={"trajectories_dirname": bad_traj})  # type: ignore[arg-type]

    ok_cfg = ZeroTokenConfig(
        telemetry={  # type: ignore[arg-type]
            "state_dir": ".zerotoken/custom",
            "db_filename": "runs.db",
            "trajectories_dirname": "traj/v1",
        }
    )
    state_dir = ok_cfg.resolve_state_dir(tmp_path)
    assert state_dir == (tmp_path / ".zerotoken" / "custom").resolve()
    assert state_dir.is_relative_to(tmp_path.resolve())
    assert ok_cfg.resolve_db_path(tmp_path) == state_dir / "runs.db"
    assert ok_cfg.resolve_trajectories_path(tmp_path) == (
        state_dir / "traj" / "v1" / "verified_fixes.jsonl"
    )

    # Even if mutated post-validation, resolve_state_dir still enforces containment
    ok_cfg.telemetry.state_dir = "../escaped"
    with pytest.raises(ValueError, match="traversal"):
        ok_cfg.resolve_state_dir(tmp_path)
