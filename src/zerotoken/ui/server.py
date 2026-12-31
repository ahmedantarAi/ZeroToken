"""FastAPI backend server wiring ZeroToken subsystems to the local Web UI."""

from __future__ import annotations

import asyncio
import difflib
import hashlib
import hmac
import ipaddress
import json
import re
import secrets
import uuid
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

import aiosqlite
import httpx
import yaml
from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from zerotoken import __version__
from zerotoken.benchmark import (
    BenchmarkMode,
    BenchmarkReport,
    BenchmarkRunner,
    CloudCallEstimate,
    TaskModeResult,
    compute_summaries,
    estimate_benchmark_cloud_calls,
    load_benchmark_csv,
    load_benchmark_suite,
    parse_modes,
    render_benchmark_markdown,
    select_tasks,
)
from zerotoken.cli_adapters.base import _CMD_UNSAFE_CHARS
from zerotoken.config import ZeroTokenConfig, load_config
from zerotoken.local.ollama_client import OllamaClient
from zerotoken.local.patcher import (
    PatchError,
    PathContainmentError,
    _atomic_write_bytes,
    _validate_run_id,
    resolve_safe_repo_path,
    restore_run_snapshot,
)
from zerotoken.local.registry import LocalModelRegistry, ModelDiscoveryReport
from zerotoken.orchestrator import OrchestratorResult, ZeroTokenOrchestrator
from zerotoken.schemas import DoctorReport, RunSummary
from zerotoken.telemetry.db import TelemetryDB
from zerotoken.telemetry.reporter import (
    _all_cloud_metrics,
    _token_source_label,
    build_run_markdown,
    build_stats_markdown,
)

_STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"
_HUNK_HEADER_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(.*)$")
_AUTH_HEADER_NAME = "X-ZeroToken-Token"
_AUTH_TOKEN_PLACEHOLDER = "__ZEROTOKEN_AUTH_TOKEN__"
_FORBIDDEN_REPO_DIRS = frozenset({".git", ".github", ".gitlab", ".circleci", ".vscode", ".husky"})
_ALLOWED_UI_SUPERVISOR_EXECUTABLES = frozenset({"gemini", "codex", "claude"})
_UNSAFE_UI_CLI_RE = re.compile(r"(?:&&|\|\||[;&%^|><`\n\r\x00]|\$\()")


# ---------------------------------------------------------------------------
# Request / Response & Job State Models
# ---------------------------------------------------------------------------


class RunTaskRequest(BaseModel):
    """JSON body for `POST /api/run`."""

    model_config = ConfigDict(extra="forbid")

    task: str = Field(min_length=1)
    tier: Literal["auto", "1", "2", "3"] = "auto"
    dry_run: bool = False
    review: bool = False
    no_review: bool = False
    reuse_plan: bool = False
    fallback_local: bool = False
    config_path: str | None = None
    markdown_export: str | None = None


class RollbackRequest(BaseModel):
    """JSON body for `POST /api/rollback/{run_id}`."""

    model_config = ConfigDict(extra="forbid")

    force: bool = False


class BenchmarkEstimateRequest(BaseModel):
    """JSON body for `POST /api/bench/estimate`."""

    model_config = ConfigDict(extra="forbid")

    modes: list[str] = Field(default_factory=lambda: ["local", "hybrid", "cloud"])
    tasks: list[str] | None = None
    repeats: int = Field(default=1, ge=1, le=20)
    config_path: str | None = None


class BenchmarkRunRequest(BaseModel):
    """JSON body for `POST /api/bench/run`."""

    model_config = ConfigDict(extra="forbid")

    modes: list[str] = Field(default_factory=lambda: ["local"])
    tasks: list[str] | None = None
    repeats: int = Field(default=1, ge=1, le=20)
    max_minutes: float | None = Field(default=None, gt=0)
    keep_workdirs: bool = False
    config_path: str | None = None


class ConfigUpdateRequest(BaseModel):
    """JSON body for `PUT /api/config`."""

    model_config = ConfigDict(extra="forbid")

    path: str | None = None
    config: dict[str, Any] | None = None
    yaml_text: str | None = None


class BenchmarkJobState(BaseModel):
    """Tracks the single active or most recent background benchmark job."""

    model_config = ConfigDict(extra="forbid")

    job_id: str | None = None
    status: Literal["idle", "running", "completed", "failed"] = "idle"
    started_at: str | None = None
    finished_at: str | None = None
    modes: list[str] = Field(default_factory=list)
    task_ids: list[str] = Field(default_factory=list)
    repeats: int = 1
    max_minutes: float | None = None
    keep_workdirs: bool = False
    total_runs: int = 0
    completed_runs: int = 0
    estimate: CloudCallEstimate | None = None
    csv_path: str | None = None
    markdown_path: str | None = None
    report: dict[str, Any] | None = None
    markdown: str | None = None
    csv: str | None = None
    error: str | None = None


OrchestratorFactory = Callable[..., ZeroTokenOrchestrator]
OllamaClientFactory = Callable[..., OllamaClient]
DoctorCollector = Callable[..., Awaitable[DoctorReport]]
BenchmarkRunnerFactory = Callable[..., BenchmarkRunner]


def _default_doctor_collector(
    config: ZeroTokenConfig,
    repo_path: Path,
    deep: bool = False,
) -> Awaitable[DoctorReport]:
    from zerotoken.main import collect_doctor_report

    return collect_doctor_report(config=config, repo_path=repo_path, deep=deep)


@dataclass
class UIServerState:
    """Shared runtime state and dependency factories for the FastAPI UI server."""

    repo_path: Path
    config_path: Path | None = None
    auth_token: str = field(default_factory=lambda: secrets.token_urlsafe(32))
    allow_remote: bool = False
    bench_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    bench_job: BenchmarkJobState = field(default_factory=BenchmarkJobState)
    bench_task: asyncio.Task[None] | None = None
    bench_known_csvs: set[Path] = field(default_factory=set)
    orchestrator_factory: OrchestratorFactory = ZeroTokenOrchestrator
    ollama_client_factory: OllamaClientFactory = OllamaClient
    doctor_collector: DoctorCollector = _default_doctor_collector
    benchmark_runner_factory: BenchmarkRunnerFactory = BenchmarkRunner

    def __post_init__(self) -> None:
        self.repo_path = self.repo_path.resolve()
        if self.config_path is not None:
            self.config_path = self.config_path.resolve()
        if not self.auth_token:
            self.auth_token = secrets.token_urlsafe(32)


# ---------------------------------------------------------------------------
# Security & Configuration Helpers
# ---------------------------------------------------------------------------


def _is_loopback_hostname(hostname: str) -> bool:
    normalized = hostname.strip().lower()
    if normalized.startswith("[") and normalized.endswith("]"):
        normalized = normalized[1:-1]
    if normalized == "localhost":
        return True
    try:
        return ipaddress.ip_address(normalized).is_loopback
    except ValueError:
        return False


def _parse_host_header(host_header: str) -> tuple[str, int | None] | None:
    """Parse an HTTP `Host` header into `(hostname, port)` or return None if malformed."""
    cleaned = host_header.strip()
    if not cleaned or any(ch in cleaned for ch in (" ", "\t", "/", "\\", "@", "?", "#", "\x00")):
        return None
    try:
        parsed = urlsplit(f"http://{cleaned}")
        hostname = parsed.hostname
        port = parsed.port
    except ValueError:
        return None
    if not hostname or parsed.username is not None or parsed.password is not None or parsed.path:
        return None
    return hostname.lower(), port


def _is_valid_origin_header(
    origin_or_referer: str,
    expected_host: tuple[str, int | None],
    *,
    allow_remote: bool,
) -> bool:
    """Validate an `Origin` or `Referer` header against loopback & same-host policy."""
    cleaned = origin_or_referer.strip()
    if not cleaned or cleaned.lower() == "null":
        return False
    try:
        parsed = urlsplit(cleaned)
        hostname = parsed.hostname
        port = parsed.port
    except ValueError:
        return False
    if parsed.scheme.lower() not in {"http", "https"} or not hostname:
        return False
    lowered_host = hostname.lower()
    if not allow_remote and not _is_loopback_hostname(lowered_host):
        return False
    expected_hostname, expected_port = expected_host
    if lowered_host != expected_hostname:
        return False
    if expected_port is not None and port is not None and port != expected_port:
        return False
    if (expected_port is None) != (port is None):
        default_port = 443 if parsed.scheme.lower() == "https" else 80
        if (expected_port or default_port) != (port or default_port):
            return False
    return True


def _extract_request_token(request: Request, *, allow_query: bool = False) -> str:
    header_tok = (request.headers.get(_AUTH_HEADER_NAME) or "").strip()
    if header_tok:
        return header_tok
    auth_header = (request.headers.get("authorization") or "").strip()
    if auth_header.lower().startswith("bearer "):
        return auth_header[7:].strip()
    if allow_query:
        return (request.query_params.get("token") or "").strip()
    return ""


def _validate_ui_supervisor_clis(
    existing_cfg: ZeroTokenConfig,
    incoming_cfg: ZeroTokenConfig,
) -> list[dict[str, Any]]:
    """Reject arbitrary executable overrides in `supervisor_clis[].command` via Web UI."""
    trusted_pairs: set[tuple[tuple[str, ...], tuple[str, ...]]] = {
        (tuple(cli.command), tuple(cli.version_args)) for cli in existing_cfg.supervisor_clis
    }
    trusted_pairs.update(
        (tuple(cli.command), tuple(cli.version_args)) for cli in ZeroTokenConfig().supervisor_clis
    )

    errors: list[dict[str, Any]] = []
    for idx, cli in enumerate(incoming_cfg.supervisor_clis):
        pair = (tuple(cli.command), tuple(cli.version_args))
        if pair in trusted_pairs:
            continue

        raw_exe = cli.command[0].strip() if cli.command else ""
        if (
            not raw_exe
            or any(ch in raw_exe for ch in ("/", "\\", ":", " ", "\t", "\x00"))
            or ".." in raw_exe
        ):
            errors.append(
                {
                    "loc": ["supervisor_clis", str(idx), "command"],
                    "msg": (
                        f"Disallowed supervisor CLI executable path {raw_exe!r}; "
                        "only allowlisted bare CLI names (gemini, codex, claude) may be "
                        "configured via the Web UI."
                    ),
                }
            )
            continue

        exe_stem = raw_exe.lower()
        for suffix in (".exe", ".cmd", ".bat"):
            if exe_stem.endswith(suffix):
                exe_stem = exe_stem[: -len(suffix)]
                break

        if exe_stem not in _ALLOWED_UI_SUPERVISOR_EXECUTABLES:
            errors.append(
                {
                    "loc": ["supervisor_clis", str(idx), "command"],
                    "msg": (
                        f"Disallowed supervisor CLI executable {raw_exe!r}; "
                        f"allowed via Web UI: {sorted(_ALLOWED_UI_SUPERVISOR_EXECUTABLES)}."
                    ),
                }
            )
            continue

        all_args = [*cli.command, *cli.version_args]
        bad_arg = next(
            (
                arg
                for arg in all_args
                if _UNSAFE_UI_CLI_RE.search(arg) or any(ch in arg for ch in _CMD_UNSAFE_CHARS)
            ),
            None,
        )
        if bad_arg is not None:
            errors.append(
                {
                    "loc": ["supervisor_clis", str(idx), "command"],
                    "msg": f"Unsafe shell metacharacter in supervisor CLI argument {bad_arg!r}.",
                }
            )

    return errors


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _format_display_path(repo_root: Path, path: Path) -> str:
    resolved = path.resolve()
    root = repo_root.resolve()
    if resolved.is_relative_to(root):
        return resolved.relative_to(root).as_posix()
    return str(resolved)


def _resolve_active_config_path(state: UIServerState) -> Path:
    if state.config_path is not None:
        return state.config_path
    default_yaml = state.repo_path / "zerotoken.yaml"
    if default_yaml.is_file():
        return default_yaml
    bench_yaml = state.repo_path / ".zerotoken" / "bench_config.yaml"
    if bench_yaml.is_file():
        return bench_yaml
    return default_yaml


def _list_available_config_paths(state: UIServerState) -> list[str]:
    candidates: list[str] = ["zerotoken.yaml"]
    bench_yaml = state.repo_path / ".zerotoken" / "bench_config.yaml"
    if bench_yaml.is_file():
        candidates.append(".zerotoken/bench_config.yaml")
    if state.config_path is not None:
        disp = _format_display_path(state.repo_path, state.config_path)
        if disp not in candidates:
            candidates.append(disp)
    return candidates


def resolve_safe_config_path(state: UIServerState, raw_path: str | None) -> Path:
    """Resolve a user-supplied YAML config path strictly to allowed config locations."""
    if raw_path is None or not raw_path.strip():
        return _resolve_active_config_path(state)

    cleaned = raw_path.strip()
    if "\x00" in cleaned:
        raise HTTPException(status_code=400, detail="Config path contains NUL byte.")

    if state.config_path is not None and cleaned == str(state.config_path):
        return state.config_path

    if ":" in cleaned or cleaned.startswith(("/", "\\")):
        raise HTTPException(
            status_code=400,
            detail="Config path must be a relative path inside the repository.",
        )

    raw_parts = re.split(r"[\\/]", cleaned)
    for part in raw_parts:
        if not part or part in (".", ".."):
            raise HTTPException(status_code=400, detail=f"Unsafe config path segment: {part!r}")
        if part.lower() in _FORBIDDEN_REPO_DIRS:
            raise HTTPException(
                status_code=400, detail=f"Config path inside {part!r} is forbidden."
            )

    root = state.repo_path.resolve()
    candidate = (root / Path(*raw_parts)).resolve()
    if candidate == root or not candidate.is_relative_to(root):
        raise HTTPException(status_code=400, detail="Config path escapes repository root.")
    if candidate.suffix.lower() not in {".yaml", ".yml"}:
        raise HTTPException(
            status_code=400, detail="Config path must have a .yaml or .yml extension."
        )

    rel_parts = candidate.relative_to(root).parts
    if any(p.lower() in _FORBIDDEN_REPO_DIRS for p in rel_parts):
        raise HTTPException(status_code=400, detail="Config path inside restricted directory.")

    if state.config_path is not None and candidate == state.config_path:
        return candidate

    is_root_zerotoken_yaml = len(rel_parts) == 1 and rel_parts[0].lower().startswith("zerotoken.")
    is_dot_zerotoken_yaml = len(rel_parts) == 2 and rel_parts[0].lower() == ".zerotoken"
    if not (is_root_zerotoken_yaml or is_dot_zerotoken_yaml):
        raise HTTPException(
            status_code=400,
            detail=(
                "Config path must target zerotoken*.yaml at repository root or a "
                ".yaml/.yml file inside .zerotoken/."
            ),
        )
    return candidate


def resolve_safe_export_path(repo_root: Path, raw_path: str) -> Path:
    """Resolve a markdown export path strictly inside `repo_root` with `.md` extension."""
    cleaned = raw_path.strip()
    if not cleaned:
        raise HTTPException(status_code=400, detail="Export path must not be empty.")
    if "\x00" in cleaned or ":" in cleaned or cleaned.startswith(("/", "\\")):
        raise HTTPException(
            status_code=400,
            detail="Export path must be a relative path inside the repository.",
        )

    parts = re.split(r"[\\/]", cleaned)
    for part in parts:
        if not part or part in (".", ".."):
            raise HTTPException(status_code=400, detail=f"Unsafe export path segment: {part!r}")
        if part.lower() in _FORBIDDEN_REPO_DIRS:
            raise HTTPException(
                status_code=400, detail=f"Export path inside {part!r} is forbidden."
            )

    root = repo_root.resolve()
    candidate = (root / Path(*parts)).resolve()
    if candidate == root or not candidate.is_relative_to(root):
        raise HTTPException(status_code=400, detail="Export path escapes repository root.")
    if any(p.lower() in _FORBIDDEN_REPO_DIRS for p in candidate.relative_to(root).parts):
        raise HTTPException(status_code=400, detail="Export path inside restricted directory.")
    if candidate.suffix.lower() != ".md":
        raise HTTPException(status_code=400, detail="Export path must have a .md extension.")
    return candidate


def _load_active_config(
    state: UIServerState,
    explicit_path: str | None = None,
    *,
    require_existing: bool = False,
) -> tuple[ZeroTokenConfig, Path]:
    target = resolve_safe_config_path(state, explicit_path)
    try:
        if explicit_path is not None and (require_existing or target.is_file()):
            cfg = load_config(config_path=target, repo_root=state.repo_path)
        elif state.config_path is not None and target == state.config_path:
            cfg = load_config(config_path=target, repo_root=state.repo_path)
        elif target.is_file():
            cfg = load_config(config_path=target, repo_root=state.repo_path)
        else:
            cfg = load_config(config_path=None, repo_root=state.repo_path)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return cfg, target


def _validate_safe_run_id_or_400(run_id: str) -> str:
    try:
        return _validate_run_id(run_id)
    except PathContainmentError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# ---------------------------------------------------------------------------
# Diff & Run Serialization Helpers
# ---------------------------------------------------------------------------


def _parse_unified_diff_hunks(diff_lines: Sequence[str]) -> tuple[list[dict[str, Any]], int, int]:
    """Parse unified diff lines into structured hunks with old/new line numbers."""
    hunks: list[dict[str, Any]] = []
    current_hunk: dict[str, Any] | None = None
    old_line = 0
    new_line = 0
    additions = 0
    deletions = 0

    for line in diff_lines:
        if line.startswith(("--- ", "+++ ", "diff --git ", "index ")):
            continue
        match = _HUNK_HEADER_RE.match(line)
        if match:
            old_line = int(match.group(1))
            new_line = int(match.group(3))
            current_hunk = {
                "header": line,
                "old_start": old_line,
                "new_start": new_line,
                "lines": [],
            }
            hunks.append(current_hunk)
            continue
        if current_hunk is None:
            continue
        if line.startswith("+"):
            additions += 1
            current_hunk["lines"].append(
                {
                    "type": "add",
                    "old_line": None,
                    "new_line": new_line,
                    "content": line[1:],
                }
            )
            new_line += 1
        elif line.startswith("-"):
            deletions += 1
            current_hunk["lines"].append(
                {
                    "type": "del",
                    "old_line": old_line,
                    "new_line": None,
                    "content": line[1:],
                }
            )
            old_line += 1
        elif line.startswith("\\"):
            current_hunk["lines"].append(
                {
                    "type": "meta",
                    "old_line": None,
                    "new_line": None,
                    "content": line,
                }
            )
        else:
            content = line[1:] if line.startswith(" ") else line
            current_hunk["lines"].append(
                {
                    "type": "ctx",
                    "old_line": old_line,
                    "new_line": new_line,
                    "content": content,
                }
            )
            old_line += 1
            new_line += 1

    return hunks, additions, deletions


def _parse_multi_file_unified_diff(raw_diff: str) -> list[dict[str, Any]]:
    """Split a combined unified diff string into per-file hunk structures."""
    if not raw_diff.strip():
        return []

    sections: list[list[str]] = []
    current: list[str] = []
    for line in raw_diff.splitlines():
        if line.startswith("--- ") and current:
            sections.append(current)
            current = [line]
        else:
            current.append(line)
    if current:
        sections.append(current)

    parsed_files: list[dict[str, Any]] = []
    for sec in sections:
        from_line = next((ln for ln in sec if ln.startswith("--- ")), "")
        to_line = next((ln for ln in sec if ln.startswith("+++ ")), "")
        raw_to = to_line[4:].strip() if to_line else from_line[4:].strip()
        if raw_to.startswith(("a/", "b/")):
            raw_to = raw_to[2:]
        file_path = raw_to or "unknown"
        hunks, additions, deletions = _parse_unified_diff_hunks(sec)
        status = "modified"
        if from_line == "--- /dev/null" or (hunks and additions > 0 and deletions == 0):
            if "--- a/" not in from_line:
                status = "created"
        parsed_files.append(
            {
                "file_path": file_path,
                "status": status,
                "additions": additions,
                "deletions": deletions,
                "unified_diff": "\n".join(sec),
                "hunks": hunks,
            }
        )
    return parsed_files


def _build_run_diffs(
    repo_root: Path,
    state_dir: Path,
    result: OrchestratorResult,
) -> list[dict[str, Any]]:
    """Build per-file unified diff hunks from the preserved snapshot or subtask diffs."""
    if not result.dry_run and not result.rolled_back_on_failure:
        try:
            safe_id = _validate_run_id(result.run_id)
        except PathContainmentError:
            safe_id = ""
        if safe_id:
            snap_dir = state_dir / "snapshots" / safe_id
            manifest_path = snap_dir / "manifest.json"
            if manifest_path.is_file():
                try:
                    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
                    originals = raw.get("originals")
                    if isinstance(originals, dict):
                        diffs: list[dict[str, Any]] = []
                        files_root = (snap_dir / "files").resolve()
                        for rel_posix, existed_before in sorted(originals.items()):
                            if not isinstance(rel_posix, str) or not isinstance(
                                existed_before, bool
                            ):
                                continue
                            target = resolve_safe_repo_path(repo_root, rel_posix)
                            old_text = ""
                            if existed_before:
                                backup_path = (files_root / Path(*rel_posix.split("/"))).resolve()
                                if backup_path.is_relative_to(files_root) and backup_path.is_file():
                                    old_text = backup_path.read_bytes().decode(
                                        "utf-8", errors="replace"
                                    )
                            exists_now = target.is_file()
                            new_text = (
                                target.read_bytes().decode("utf-8", errors="replace")
                                if exists_now
                                else ""
                            )
                            status = (
                                "created"
                                if not existed_before
                                else ("deleted" if not exists_now else "modified")
                            )
                            diff_lines = list(
                                difflib.unified_diff(
                                    old_text.splitlines(),
                                    new_text.splitlines(),
                                    fromfile=f"a/{rel_posix}",
                                    tofile=f"b/{rel_posix}",
                                    lineterm="",
                                )
                            )
                            hunks, additions, deletions = _parse_unified_diff_hunks(diff_lines)
                            diffs.append(
                                {
                                    "file_path": rel_posix,
                                    "status": status,
                                    "additions": additions,
                                    "deletions": deletions,
                                    "unified_diff": "\n".join(diff_lines),
                                    "hunks": hunks,
                                }
                            )
                        if diffs:
                            return diffs
                except (OSError, json.JSONDecodeError, PathContainmentError):
                    pass

    combined_chunks: list[str] = []
    for sub in result.subtask_results:
        if sub.verified_diff.strip():
            combined_chunks.append(sub.verified_diff.strip())
    if result.review is not None:
        for fix_sub in result.review.fix_results:
            if fix_sub.verified_diff.strip():
                combined_chunks.append(fix_sub.verified_diff.strip())
    return _parse_multi_file_unified_diff("\n".join(combined_chunks))


def _build_run_stages(result: OrchestratorResult) -> dict[str, Any]:
    """Build structured pipeline stage trace for the Run Task Execution Trace tab."""
    council_data: dict[str, Any] | None = None
    if result.reused_cached_plan:
        council_data = {
            "mode": "cached_plan",
            "architect_cli": None,
            "critic_cli": None,
            "rounds_completed": 0,
            "converged": True,
            "failovers": [],
            "plan_cache_path": result.plan_cache_path,
        }
    elif result.council is not None:
        council_data = {
            "mode": result.council.mode,
            "architect_cli": result.council.architect_cli,
            "critic_cli": result.council.critic_cli,
            "rounds_completed": result.council.rounds_completed,
            "converged": result.council.converged,
            "failovers": [ev.model_dump(mode="json") for ev in result.council.failovers],
            "warnings": list(result.council.warnings),
            "plan_cache_path": result.plan_cache_path,
        }

    planned_subtasks: list[dict[str, Any]] = []
    if result.schedule is not None:
        for item in result.schedule.ordered:
            planned_subtasks.append(
                {
                    "id": item.subtask.id,
                    "title": item.subtask.title,
                    "capability": str(item.subtask.capability),
                    "assigned_model": item.assigned_model,
                    "batch_index": item.batch_index,
                    "depends_on": list(item.subtask.depends_on),
                    "target_files": list(item.subtask.target_files),
                    "verification_cmd": item.subtask.verification_cmd,
                }
            )
    elif result.plan is not None:
        for st in result.plan.subtasks:
            planned_subtasks.append(
                {
                    "id": st.id,
                    "title": st.title,
                    "capability": str(st.capability),
                    "assigned_model": None,
                    "batch_index": 0,
                    "depends_on": list(st.depends_on),
                    "target_files": list(st.target_files),
                    "verification_cmd": st.verification_cmd,
                }
            )

    return {
        "complexity_gate": {
            "tier": int(result.decision.tier),
            "tier_name": result.decision.tier.name,
            "confidence": result.decision.confidence,
            "rationale": result.decision.rationale,
            "candidate_files": list(result.decision.candidate_files),
        },
        "council": council_data,
        "plan": {
            "summary": result.plan.summary if result.plan is not None else None,
            "global_verification_cmd": (
                result.plan.global_verification_cmd if result.plan is not None else None
            ),
            "vram_swaps": result.schedule.vram_swaps if result.schedule is not None else 0,
            "subtasks": planned_subtasks,
        },
        "subtasks": [
            {
                "subtask_id": sub.subtask_id,
                "assigned_model": sub.assigned_model,
                "passed": sub.passed,
                "passed_first_try": sub.passed_first_try,
                "attempts": sub.attempts,
                "retries": sub.retries,
                "local_calls": sub.local_calls,
                "tokens": sub.prompt_tokens + sub.completion_tokens,
                "duration_sec": sub.duration_sec,
                "escalated": sub.escalated,
                "escalation_hint": sub.escalation_hint,
                "modified_files": list(sub.modified_files),
                "created_files": list(sub.created_files),
                "deleted_files": list(sub.deleted_files),
                "last_error": sub.last_error,
                "aborted_reason": sub.aborted_reason,
            }
            for sub in result.subtask_results
        ],
        "skipped_subtask_ids": list(result.skipped_subtask_ids),
        "escalations": [
            {
                "subtask_id": esc.subtask_id,
                "cli_name": esc.cli_name,
                "passed": esc.passed,
                "diagnosis": esc.hint.diagnosis if esc.hint is not None else None,
                "fix_instructions": esc.hint.fix_instructions if esc.hint is not None else None,
                "error": esc.error,
            }
            for esc in result.escalations
        ],
    }


def _build_verifier_outputs(result: OrchestratorResult) -> list[dict[str, Any]]:
    outputs: list[dict[str, Any]] = []
    for sub in result.subtask_results:
        if sub.last_verification is not None:
            v = sub.last_verification
            outputs.append(
                {
                    "subtask_id": sub.subtask_id,
                    "source": "subtask",
                    "passed": v.passed,
                    "syntax_ok": v.syntax_ok,
                    "lint_ok": v.lint_ok,
                    "tests_ok": v.tests_ok,
                    "error_summary": v.error_summary,
                    "raw_output_tail": v.raw_output_tail,
                    "duration_sec": v.duration_sec,
                }
            )
    if result.review is not None:
        for fix_sub in result.review.fix_results:
            if fix_sub.last_verification is not None:
                v = fix_sub.last_verification
                outputs.append(
                    {
                        "subtask_id": fix_sub.subtask_id,
                        "source": "review_fix",
                        "passed": v.passed,
                        "syntax_ok": v.syntax_ok,
                        "lint_ok": v.lint_ok,
                        "tests_ok": v.tests_ok,
                        "error_summary": v.error_summary,
                        "raw_output_tail": v.raw_output_tail,
                        "duration_sec": v.duration_sec,
                    }
                )
    return outputs


def _snapshot_meta_for_run(state_dir: Path, run_id: str) -> tuple[bool, int]:
    try:
        safe_id = _validate_run_id(run_id)
    except PathContainmentError:
        return False, 0
    manifest_path = state_dir / "snapshots" / safe_id / "manifest.json"
    if not manifest_path.is_file():
        return False, 0
    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        originals = raw.get("originals")
        if isinstance(originals, dict):
            return True, len(originals)
    except (OSError, json.JSONDecodeError):
        pass
    return True, 0


async def _fetch_run_task_metadata(
    db_path: Path, run_ids: Sequence[str]
) -> dict[str, dict[str, str]]:
    """Best-effort fetch of task descriptions & timestamps from TelemetryDB `runs` table."""
    if not run_ids or not db_path.is_file():
        return {}
    meta: dict[str, dict[str, str]] = {}
    try:
        async with aiosqlite.connect(db_path) as conn:
            conn.row_factory = aiosqlite.Row
            placeholders = ",".join("?" for _ in run_ids)
            query = (
                "SELECT run_id, started_at, finished_at, task "
                f"FROM runs WHERE run_id IN ({placeholders})"
            )
            cursor = await conn.execute(query, tuple(run_ids))
            rows = await cursor.fetchall()
            await cursor.close()
            for row in rows:
                meta[str(row["run_id"])] = {
                    "task": str(row["task"] or ""),
                    "started_at": str(row["started_at"] or ""),
                    "finished_at": str(row["finished_at"] or ""),
                }
    except aiosqlite.Error:
        return {}
    return meta


def _zero_aggregate_stats() -> dict[str, int | float]:
    return {
        "total_runs": 0,
        "passed_runs": 0,
        "avg_cloud_savings_pct": 0.0,
        "total_cloud_calls": 0,
        "total_local_calls": 0,
        "total_vram_swaps": 0,
        "total_escalations": 0,
        "review_conflicts": 0,
        "total_trajectories": 0,
    }


def _find_benchmark_csvs(bench_dir: Path) -> list[Path]:
    if not bench_dir.is_dir():
        return []
    files = [p for p in bench_dir.glob("benchmark_*.csv") if p.is_file()]
    files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return files


def _build_benchmark_payload_from_csv(csv_path: Path) -> dict[str, Any]:
    run_id, results = load_benchmark_csv(csv_path)
    present_modes_raw: list[BenchmarkMode] = []
    seen_modes: set[str] = set()
    for r in results:
        if r.mode not in seen_modes:
            seen_modes.add(r.mode)
            present_modes_raw.append(r.mode)
    modes: list[BenchmarkMode] = present_modes_raw or ["local"]
    repeats = max((r.repeat for r in results), default=1)
    mode_summaries, tier_summaries = compute_summaries(results, modes, repeats=repeats)
    task_ids = list(dict.fromkeys(r.task_id for r in results))

    md_path = csv_path.with_suffix(".md")
    report = BenchmarkReport(
        run_id=run_id or csv_path.stem.removeprefix("benchmark_"),
        created_at=datetime.fromtimestamp(csv_path.stat().st_mtime, tz=UTC).isoformat(),
        suite_name="zerotoken-v1-python-15",
        suite_path="benchmarks/tasks.yaml",
        modes=modes,
        task_ids=task_ids,
        repeats=repeats,
        results=results,
        mode_summaries=mode_summaries,
        tier_summaries=tier_summaries,
        markdown_path=str(md_path) if md_path.is_file() else None,
        csv_path=str(csv_path),
    )
    markdown_text = (
        md_path.read_text(encoding="utf-8", errors="replace")
        if md_path.is_file()
        else render_benchmark_markdown(report)
    )
    csv_text = csv_path.read_text(encoding="utf-8", errors="replace")
    return {
        "found": True,
        "csv_filename": csv_path.name,
        "report": report.model_dump(mode="json"),
        "markdown": markdown_text,
        "csv": csv_text,
    }


def _dict_list_from_results(results: Sequence[TaskModeResult]) -> list[dict[str, Any]]:
    return [r.model_dump(mode="json") for r in results]


# ---------------------------------------------------------------------------
# FastAPI Application Factory
# ---------------------------------------------------------------------------


def create_app(
    repo_path: Path | None = None,
    config_path: Path | None = None,
    *,
    state: UIServerState | None = None,
    auth_token: str | None = None,
    allow_remote: bool = False,
) -> FastAPI:
    """Create and configure the ZeroToken local web UI FastAPI application."""
    server_state = state or UIServerState(
        repo_path=(repo_path or Path.cwd()).resolve(),
        config_path=config_path.resolve() if config_path is not None else None,
        auth_token=auth_token or secrets.token_urlsafe(32),
        allow_remote=allow_remote,
    )

    app = FastAPI(
        title="ZeroToken Local UI",
        version=__version__,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.state.zerotoken = server_state

    async def _security_middleware(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        host_header = (request.headers.get("host") or "").strip()
        parsed_host = _parse_host_header(host_header)
        if parsed_host is None:
            return JSONResponse(
                status_code=403,
                content={"detail": f"Invalid or missing Host header: {host_header!r}"},
            )
        if not server_state.allow_remote and not _is_loopback_hostname(parsed_host[0]):
            return JSONResponse(
                status_code=403,
                content={"detail": f"Non-loopback Host header rejected: {host_header!r}"},
            )

        origin = request.headers.get("origin")
        if origin is not None:
            if not _is_valid_origin_header(
                origin, parsed_host, allow_remote=server_state.allow_remote
            ):
                return JSONResponse(
                    status_code=403,
                    content={"detail": f"Disallowed Origin header rejected: {origin!r}"},
                )
        elif request.method.upper() in {"POST", "PUT", "PATCH", "DELETE"}:
            referer = request.headers.get("referer")
            if referer is not None and not _is_valid_origin_header(
                referer, parsed_host, allow_remote=server_state.allow_remote
            ):
                return JSONResponse(
                    status_code=403,
                    content={"detail": "Disallowed Referer header rejected."},
                )

        path = request.url.path
        if path == "/api" or path.startswith("/api/"):
            provided_token = _extract_request_token(request, allow_query=False)
            if not provided_token or not hmac.compare_digest(
                provided_token, server_state.auth_token
            ):
                return JSONResponse(
                    status_code=401,
                    content={"detail": f"Missing or invalid {_AUTH_HEADER_NAME} header."},
                )

        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault("Cache-Control", "no-store")
        if path == "/":
            response.headers.setdefault("Content-Security-Policy", "frame-ancestors 'none'")
        return response

    app.middleware("http")(_security_middleware)

    async def get_index(request: Request) -> HTMLResponse:
        if not _STATIC_INDEX.is_file():
            raise HTTPException(status_code=500, detail="UI static asset index.html missing.")
        html = _STATIC_INDEX.read_text(encoding="utf-8")
        injected_token = ""
        if not server_state.allow_remote:
            injected_token = server_state.auth_token
        else:
            supplied = _extract_request_token(request, allow_query=True)
            if supplied and hmac.compare_digest(supplied, server_state.auth_token):
                injected_token = server_state.auth_token
        html = html.replace(_AUTH_TOKEN_PLACEHOLDER, injected_token, 1)
        return HTMLResponse(content=html, media_type="text/html; charset=utf-8")

    async def get_meta() -> dict[str, Any]:
        from zerotoken.main import _get_dirty_git_files

        cfg, cfg_path = _load_active_config(server_state)
        dirty_files = await asyncio.to_thread(_get_dirty_git_files, server_state.repo_path)

        client = server_state.ollama_client_factory(
            base_url=cfg.ollama.base_url,
            timeout_sec=min(cfg.ollama.request_timeout_sec, 3.0),
        )
        health = await client.check_health()
        model_names: list[str] = []
        if health.server_reachable:
            registry = LocalModelRegistry(client=client, rules=cfg.capability_profiles)
            try:
                discovery = await registry.discover_with_report(fetch_details=False)
                model_names = [m.name for m in discovery.models]
            except httpx.HTTPError:
                model_names = []

        supervisors = [
            {
                "name": cli.name,
                "adapter": cli.adapter,
                "model": cli.model,
            }
            for cli in cfg.supervisor_clis
            if cli.enabled
        ]

        return {
            "repo_path": str(server_state.repo_path),
            "version": __version__,
            "config_path": _format_display_path(server_state.repo_path, cfg_path),
            "config_exists": cfg_path.is_file(),
            "available_configs": _list_available_config_paths(server_state),
            "dirty_files": dirty_files,
            "dirty_count": len(dirty_files),
            "ollama": {
                "reachable": health.server_reachable,
                "base_url": health.base_url,
                "binary_path": health.binary_path,
                "error": health.error,
                "model_count": len(model_names),
                "models": model_names,
            },
            "supervisors": supervisors,
        }

    async def post_run(body: RunTaskRequest) -> dict[str, Any]:
        task_text = body.task.strip()
        if not task_text:
            raise HTTPException(status_code=422, detail="Task description must not be empty.")

        cfg, _ = _load_active_config(
            server_state,
            body.config_path,
            require_existing=body.config_path is not None,
        )
        export_target: Path | None = None
        if body.markdown_export is not None and body.markdown_export.strip():
            export_target = resolve_safe_export_path(server_state.repo_path, body.markdown_export)

        orch = server_state.orchestrator_factory(config=cfg, repo_root=server_state.repo_path)
        try:
            result = await orch.run(
                task_text,
                tier_override=body.tier,
                dry_run=body.dry_run,
                no_review=body.no_review,
                force_review=body.review,
                reuse_plan=body.reuse_plan,
                fallback_local=body.fallback_local,
            )
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if result.dry_run:
            exit_code = 0
            status = "dry_run"
        elif result.review is not None and result.review.status == "conflict":
            exit_code = 3
            status = "conflict"
        elif result.summary is not None and not result.summary.passed:
            exit_code = 1
            status = "failed"
        else:
            exit_code = 0
            status = "passed"

        all_cloud = _all_cloud_metrics(result)
        token_source = _token_source_label(all_cloud)
        summary = result.summary
        if summary is not None:
            local_calls = summary.local_calls
            local_tokens = summary.local_tokens
            cloud_calls = summary.cloud_calls
            cloud_tokens = summary.est_cloud_tokens
            duration_sec = summary.duration_sec
            vram_swaps = summary.vram_swaps
            escalations = summary.escalations
        else:
            cloud_calls = len(all_cloud)
            cloud_tokens = sum(m.est_input_tokens + m.est_output_tokens for m in all_cloud)
            local_calls = sum(r.local_calls for r in result.subtask_results)
            local_tokens = sum(
                r.prompt_tokens + r.completion_tokens for r in result.subtask_results
            )
            duration_sec = sum(m.latency_sec for m in all_cloud) + sum(
                r.duration_sec for r in result.subtask_results
            )
            vram_swaps = result.schedule.vram_swaps if result.schedule is not None else 0
            escalations = len(result.escalations)

        state_dir = cfg.resolve_state_dir(server_state.repo_path)
        diffs = _build_run_diffs(server_state.repo_path, state_dir, result)
        has_snapshot, _ = _snapshot_meta_for_run(state_dir, result.run_id)
        markdown_text = build_run_markdown(result)
        exported_rel: str | None = None
        if export_target is not None:
            _atomic_write_bytes(export_target, markdown_text.encode("utf-8"))
            exported_rel = _format_display_path(server_state.repo_path, export_target)

        return {
            "run_id": result.run_id,
            "status": status,
            "exit_code": exit_code,
            "tier": int(result.decision.tier),
            "tier_name": result.decision.tier.name,
            "duration_sec": duration_sec,
            "local_calls": local_calls,
            "local_tokens": local_tokens,
            "cloud_calls": cloud_calls,
            "cloud_tokens": cloud_tokens,
            "token_source": token_source,
            "vram_swaps": vram_swaps,
            "escalations": escalations,
            "dry_run": result.dry_run,
            "reused_cached_plan": result.reused_cached_plan,
            "rolled_back_on_failure": result.rolled_back_on_failure,
            "has_snapshot": has_snapshot,
            "warnings": list(result.warnings),
            "error_message": result.error_message,
            "unsupported_tier_message": result.unsupported_tier_message,
            "stages": _build_run_stages(result),
            "diffs": diffs,
            "verifier_output": _build_verifier_outputs(result),
            "review": result.review.model_dump(mode="json") if result.review is not None else None,
            "markdown": markdown_text,
            "markdown_export_path": exported_rel,
        }

    async def get_runs(last: int = Query(default=20, ge=1, le=200)) -> dict[str, Any]:
        cfg, _ = _load_active_config(server_state)
        state_dir = cfg.resolve_state_dir(server_state.repo_path)
        db_path = cfg.resolve_db_path(server_state.repo_path)

        agg = _zero_aggregate_stats()
        recent_runs: list[RunSummary] = []
        if db_path.is_file():
            db = TelemetryDB(db_path)
            async with db.session():
                await db.init_db()
                agg = await db.get_aggregate_stats()
                recent_runs = await db.get_recent_runs(limit=last)

        task_meta = await _fetch_run_task_metadata(db_path, [r.run_id for r in recent_runs])
        known_ids: set[str] = set()
        runs_payload: list[dict[str, Any]] = []
        for run_item in recent_runs:
            known_ids.add(run_item.run_id)
            has_snap, file_count = _snapshot_meta_for_run(state_dir, run_item.run_id)
            item_dict = run_item.model_dump(mode="json")
            item_dict["tier"] = int(run_item.tier)
            item_dict["has_snapshot"] = has_snap
            item_dict["snapshot_file_count"] = file_count
            meta_row = task_meta.get(run_item.run_id, {})
            item_dict["task"] = meta_row.get("task", "")
            item_dict["started_at"] = meta_row.get("started_at", "")
            item_dict["finished_at"] = meta_row.get("finished_at", "")
            runs_payload.append(item_dict)

        orphan_snapshots: list[dict[str, Any]] = []
        snaps_dir = state_dir / "snapshots"
        if snaps_dir.is_dir():
            for sub in sorted(snaps_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
                if not sub.is_dir() or sub.name in known_ids:
                    continue
                if (sub / "manifest.json").is_file():
                    _, count = _snapshot_meta_for_run(state_dir, sub.name)
                    orphan_snapshots.append({"run_id": sub.name, "file_count": count})

        return {
            "db_exists": db_path.is_file(),
            "aggregate": agg,
            "runs": runs_payload,
            "orphan_snapshots": orphan_snapshots,
        }

    async def get_snapshot(run_id: str) -> dict[str, Any]:
        safe_id = _validate_safe_run_id_or_400(run_id)
        cfg, _ = _load_active_config(server_state)
        state_dir = cfg.resolve_state_dir(server_state.repo_path)
        snap_dir = state_dir / "snapshots" / safe_id
        manifest_path = snap_dir / "manifest.json"
        if not snap_dir.is_dir() or not manifest_path.is_file():
            raise HTTPException(
                status_code=404,
                detail=f"No snapshot found for run_id {safe_id!r}.",
            )

        try:
            raw_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise HTTPException(
                status_code=400, detail=f"Invalid snapshot manifest: {exc}"
            ) from exc

        originals = raw_manifest.get("originals")
        if not isinstance(originals, dict) or not all(
            isinstance(k, str) and isinstance(v, bool) for k, v in originals.items()
        ):
            raise HTTPException(status_code=400, detail="Malformed snapshot originals map.")

        raw_hashes = raw_manifest.get("post_run_hashes")
        post_run_hashes: dict[str, str | None] = raw_hashes if isinstance(raw_hashes, dict) else {}
        records = raw_manifest.get("records")
        files_payload: list[dict[str, Any]] = []
        any_modified = False

        for rel_posix in sorted(originals):
            existed_before = bool(originals[rel_posix])
            try:
                target_path = resolve_safe_repo_path(server_state.repo_path, rel_posix)
            except PathContainmentError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

            exists_on_disk = target_path.is_file()
            current_sha256 = _sha256_bytes(target_path.read_bytes()) if exists_on_disk else None
            has_expected = rel_posix in post_run_hashes
            expected_sha256 = post_run_hashes.get(rel_posix) if has_expected else None
            modified_on_disk = bool(has_expected and current_sha256 != expected_sha256)
            if modified_on_disk:
                any_modified = True

            if not existed_before:
                action = "created"
            elif has_expected and expected_sha256 is None:
                action = "deleted"
            else:
                action = "modified"

            files_payload.append(
                {
                    "file_path": rel_posix,
                    "action": action,
                    "existed_before": existed_before,
                    "exists_on_disk": exists_on_disk,
                    "expected_sha256": expected_sha256,
                    "current_sha256": current_sha256,
                    "hash_tracked": has_expected,
                    "modified_on_disk": modified_on_disk,
                }
            )

        return {
            "run_id": safe_id,
            "snapshot_dir": _format_display_path(server_state.repo_path, snap_dir),
            "any_modified_on_disk": any_modified,
            "files": files_payload,
            "records": records if isinstance(records, list) else [],
        }

    async def post_rollback(run_id: str, body: RollbackRequest) -> dict[str, Any]:
        safe_id = _validate_safe_run_id_or_400(run_id)
        cfg, _ = _load_active_config(server_state)
        state_dir = cfg.resolve_state_dir(server_state.repo_path)

        try:
            rb = restore_run_snapshot(
                server_state.repo_path,
                safe_id,
                state_dir=state_dir,
                force=body.force,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (PathContainmentError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except PatchError as exc:
            msg = str(exc)
            if "Refusing rollback" in msg or "modified after the run" in msg:
                raise HTTPException(status_code=409, detail=msg) from exc
            raise HTTPException(status_code=400, detail=msg) from exc

        return rb.model_dump(mode="json")

    async def get_stats(last: int = Query(default=10, ge=1, le=100)) -> dict[str, Any]:
        cfg, _ = _load_active_config(server_state)
        db_path = cfg.resolve_db_path(server_state.repo_path)
        if not db_path.is_file():
            agg = _zero_aggregate_stats()
            return {
                "db_exists": False,
                "db_path": _format_display_path(server_state.repo_path, db_path),
                "aggregate": agg,
                "recent_runs": [],
                "markdown": build_stats_markdown(agg, []),
            }

        db = TelemetryDB(db_path)
        async with db.session():
            await db.init_db()
            agg = await db.get_aggregate_stats()
            recent = await db.get_recent_runs(limit=last)

        recent_payload = []
        for r in recent:
            item = r.model_dump(mode="json")
            item["tier"] = int(r.tier)
            recent_payload.append(item)

        return {
            "db_exists": True,
            "db_path": _format_display_path(server_state.repo_path, db_path),
            "aggregate": agg,
            "recent_runs": recent_payload,
            "markdown": build_stats_markdown(agg, recent),
        }

    async def get_models() -> dict[str, Any]:
        cfg, _ = _load_active_config(server_state)
        client = server_state.ollama_client_factory(
            base_url=cfg.ollama.base_url,
            timeout_sec=cfg.ollama.request_timeout_sec,
        )
        health = await client.check_health()
        discovery = ModelDiscoveryReport()
        if health.server_reachable:
            registry = LocalModelRegistry(client=client, rules=cfg.capability_profiles)
            try:
                discovery = await registry.discover_with_report(fetch_details=True)
            except httpx.HTTPError:
                discovery = ModelDiscoveryReport()

        return {
            "health": health.model_dump(mode="json"),
            "models": [m.model_dump(mode="json") for m in discovery.models],
            "skipped_embedding": list(discovery.skipped_embedding),
            "skipped_remote": list(discovery.skipped_remote),
        }

    async def get_doctor(
        strict: bool = Query(default=False),
        deep: bool = Query(default=False),
    ) -> dict[str, Any]:
        cfg, _ = _load_active_config(server_state)
        report = await server_state.doctor_collector(
            config=cfg,
            repo_path=server_state.repo_path,
            deep=deep,
        )
        exit_code = 1 if strict and not report.strict_passed else 0
        return {
            "strict": strict,
            "deep": deep,
            "all_required_passed": report.all_required_passed,
            "strict_passed": report.strict_passed,
            "has_warnings": report.has_warnings,
            "exit_code": exit_code,
            "items": [item.model_dump(mode="json") for item in report.items],
        }

    async def get_bench_tasks() -> dict[str, Any]:
        suite_path = server_state.repo_path / "benchmarks" / "tasks.yaml"
        try:
            suite = load_benchmark_suite(suite_path)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return {
            "suite_name": suite.name,
            "description": suite.description,
            "suite_path": _format_display_path(server_state.repo_path, suite_path),
            "tasks": [
                {
                    "id": t.id,
                    "title": t.title,
                    "expected_tier": int(t.expected_tier),
                    "task": t.task.strip(),
                    "verification_cmd": t.verification_cmd,
                    "files": sorted(t.files.keys()),
                    "protected_test_files": list(t.protected_test_files),
                }
                for t in suite.tasks
            ],
        }

    async def post_bench_estimate(body: BenchmarkEstimateRequest) -> dict[str, Any]:
        cfg, _ = _load_active_config(
            server_state,
            body.config_path,
            require_existing=body.config_path is not None,
        )
        suite_path = server_state.repo_path / "benchmarks" / "tasks.yaml"
        try:
            suite = load_benchmark_suite(suite_path)
            parsed_modes = parse_modes(",".join(body.modes))
            selected = select_tasks(
                suite,
                task_ids_raw=",".join(body.tasks) if body.tasks else None,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        est = estimate_benchmark_cloud_calls(
            selected,
            parsed_modes,
            repeats=body.repeats,
            config=cfg,
        )
        return est.model_dump(mode="json")

    async def get_bench_latest() -> dict[str, Any]:
        cfg, _ = _load_active_config(server_state)
        bench_dir = cfg.resolve_state_dir(server_state.repo_path) / "benchmarks"
        csv_files = _find_benchmark_csvs(bench_dir)
        if not csv_files:
            return {"found": False, "available_reports": []}

        payload = _build_benchmark_payload_from_csv(csv_files[0])
        payload["available_reports"] = [p.name for p in csv_files[:15]]
        return payload

    async def _run_benchmark_background(
        *,
        job_id: str,
        cfg: ZeroTokenConfig,
        suite_path: Path,
        modes: list[BenchmarkMode],
        task_ids: list[str],
        repeats: int,
        max_minutes: float | None,
        keep_workdirs: bool,
        bench_dir: Path,
    ) -> None:
        try:
            suite = load_benchmark_suite(suite_path)
            runner = server_state.benchmark_runner_factory(config=cfg)
            report = await runner.run(
                suite,
                suite_path=suite_path,
                modes=modes,
                task_ids=task_ids,
                output_dir=bench_dir,
                repeats=repeats,
                keep_workdirs=keep_workdirs,
                max_minutes=max_minutes,
            )
            csv_text = (
                Path(report.csv_path).read_text(encoding="utf-8", errors="replace")
                if report.csv_path and Path(report.csv_path).is_file()
                else ""
            )
            md_text = (
                Path(report.markdown_path).read_text(encoding="utf-8", errors="replace")
                if report.markdown_path and Path(report.markdown_path).is_file()
                else render_benchmark_markdown(report)
            )
            if server_state.bench_job.job_id == job_id:
                server_state.bench_job.status = "completed"
                server_state.bench_job.finished_at = datetime.now(tz=UTC).isoformat()
                server_state.bench_job.completed_runs = len(report.results)
                server_state.bench_job.csv_path = report.csv_path
                server_state.bench_job.markdown_path = report.markdown_path
                server_state.bench_job.report = report.model_dump(mode="json")
                server_state.bench_job.markdown = md_text
                server_state.bench_job.csv = csv_text
        except Exception as exc:  # noqa: BLE001
            if server_state.bench_job.job_id == job_id:
                server_state.bench_job.status = "failed"
                server_state.bench_job.finished_at = datetime.now(tz=UTC).isoformat()
                server_state.bench_job.error = str(exc) or type(exc).__name__

    async def post_bench_run(body: BenchmarkRunRequest) -> JSONResponse:
        cfg, _ = _load_active_config(
            server_state,
            body.config_path,
            require_existing=body.config_path is not None,
        )
        suite_path = server_state.repo_path / "benchmarks" / "tasks.yaml"
        try:
            suite = load_benchmark_suite(suite_path)
            parsed_modes = parse_modes(",".join(body.modes))
            selected = select_tasks(
                suite,
                task_ids_raw=",".join(body.tasks) if body.tasks else None,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        async with server_state.bench_lock:
            if server_state.bench_job.status == "running":
                raise HTTPException(
                    status_code=409,
                    detail="A benchmark job is already running. Wait for it to finish.",
                )

            bench_dir = cfg.resolve_state_dir(server_state.repo_path) / "benchmarks"
            server_state.bench_known_csvs = set(_find_benchmark_csvs(bench_dir))
            est = estimate_benchmark_cloud_calls(
                selected,
                parsed_modes,
                repeats=body.repeats,
                config=cfg,
            )
            job_id = uuid.uuid4().hex[:10]
            task_ids = [t.id for t in selected]
            server_state.bench_job = BenchmarkJobState(
                job_id=job_id,
                status="running",
                started_at=datetime.now(tz=UTC).isoformat(),
                modes=list(parsed_modes),
                task_ids=task_ids,
                repeats=body.repeats,
                max_minutes=body.max_minutes,
                keep_workdirs=body.keep_workdirs,
                total_runs=est.total_runs,
                completed_runs=0,
                estimate=est,
            )
            server_state.bench_task = asyncio.create_task(
                _run_benchmark_background(
                    job_id=job_id,
                    cfg=cfg,
                    suite_path=suite_path,
                    modes=parsed_modes,
                    task_ids=task_ids,
                    repeats=body.repeats,
                    max_minutes=body.max_minutes,
                    keep_workdirs=body.keep_workdirs,
                    bench_dir=bench_dir,
                )
            )
            return JSONResponse(
                status_code=202,
                content=server_state.bench_job.model_dump(mode="json"),
            )

    async def get_bench_status() -> dict[str, Any]:
        job = server_state.bench_job
        payload = job.model_dump(mode="json")
        partial_results: list[dict[str, Any]] = []
        if job.status == "running":
            cfg, _ = _load_active_config(server_state)
            bench_dir = cfg.resolve_state_dir(server_state.repo_path) / "benchmarks"
            new_csvs = [
                p for p in _find_benchmark_csvs(bench_dir) if p not in server_state.bench_known_csvs
            ]
            if new_csvs:
                try:
                    _, rows = load_benchmark_csv(new_csvs[0])
                    payload["completed_runs"] = len(rows)
                    partial_results = _dict_list_from_results(rows)
                except (OSError, ValueError):
                    pass
        payload["partial_results"] = partial_results
        return payload

    async def get_config(path: str | None = Query(default=None)) -> dict[str, Any]:
        target_path = resolve_safe_config_path(server_state, path)
        exists = target_path.is_file()
        if exists:
            try:
                raw_text = target_path.read_text(encoding="utf-8")
                cfg = load_config(config_path=target_path, repo_root=server_state.repo_path)
            except (OSError, ValueError) as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
        else:
            cfg = ZeroTokenConfig()
            raw_text = yaml.safe_dump(cfg.model_dump(mode="json"), sort_keys=False)

        return {
            "path": _format_display_path(server_state.repo_path, target_path),
            "absolute_path": str(target_path),
            "exists": exists,
            "available_paths": _list_available_config_paths(server_state),
            "config": cfg.model_dump(mode="json"),
            "yaml_text": raw_text,
        }

    async def put_config(body: ConfigUpdateRequest) -> JSONResponse:
        target_path = resolve_safe_config_path(server_state, body.path)
        if body.yaml_text is not None:
            try:
                parsed = yaml.safe_load(body.yaml_text)
            except yaml.YAMLError as exc:
                return JSONResponse(
                    status_code=422,
                    content={
                        "detail": f"Invalid YAML syntax: {exc}",
                        "errors": [{"loc": ["yaml"], "msg": str(exc)}],
                    },
                )
            if parsed is None:
                parsed = {}
            if not isinstance(parsed, dict):
                return JSONResponse(
                    status_code=422,
                    content={
                        "detail": "YAML root must be a mapping/object.",
                        "errors": [{"loc": ["yaml"], "msg": "Expected mapping at root."}],
                    },
                )
            raw_dict = parsed
        elif body.config is not None:
            raw_dict = body.config
        else:
            raise HTTPException(
                status_code=422,
                detail="Provide either 'config' or 'yaml_text' to update configuration.",
            )

        try:
            validated = ZeroTokenConfig.model_validate(raw_dict)
        except ValidationError as exc:
            formatted_errors = [
                {
                    "loc": [str(part) for part in err.get("loc", ())],
                    "msg": str(err.get("msg", "Invalid value")),
                }
                for err in exc.errors()
            ]
            return JSONResponse(
                status_code=422,
                content={
                    "detail": (
                        f"Configuration validation failed ({len(formatted_errors)} error(s))."
                    ),
                    "errors": formatted_errors,
                },
            )

        existing_cfg = ZeroTokenConfig()
        if target_path.is_file():
            try:
                existing_cfg = load_config(
                    config_path=target_path, repo_root=server_state.repo_path
                )
            except (OSError, ValueError):
                existing_cfg = ZeroTokenConfig()
        cli_errors = _validate_ui_supervisor_clis(existing_cfg, validated)
        if cli_errors:
            return JSONResponse(
                status_code=422,
                content={
                    "detail": (
                        "Configuration rejected: arbitrary supervisor CLI executables or unsafe "
                        "command arguments cannot be configured via the Web UI."
                    ),
                    "errors": cli_errors,
                },
            )

        canonical_yaml = (
            body.yaml_text
            if body.yaml_text is not None
            else yaml.safe_dump(validated.model_dump(mode="json"), sort_keys=False)
        )
        _atomic_write_bytes(target_path, canonical_yaml.encode("utf-8"))

        return JSONResponse(
            status_code=200,
            content={
                "path": _format_display_path(server_state.repo_path, target_path),
                "absolute_path": str(target_path),
                "exists": True,
                "available_paths": _list_available_config_paths(server_state),
                "config": validated.model_dump(mode="json"),
                "yaml_text": canonical_yaml,
            },
        )

    # Register routes programmatically (avoids untyped decorator issues in mypy --strict)
    app.add_api_route("/", get_index, methods=["GET"], response_class=HTMLResponse)
    app.add_api_route("/api/meta", get_meta, methods=["GET"])
    app.add_api_route("/api/run", post_run, methods=["POST"])
    app.add_api_route("/api/runs", get_runs, methods=["GET"])
    app.add_api_route("/api/snapshots/{run_id}", get_snapshot, methods=["GET"])
    app.add_api_route("/api/rollback/{run_id}", post_rollback, methods=["POST"])
    app.add_api_route("/api/stats", get_stats, methods=["GET"])
    app.add_api_route("/api/models", get_models, methods=["GET"])
    app.add_api_route("/api/doctor", get_doctor, methods=["GET"])
    app.add_api_route("/api/bench/tasks", get_bench_tasks, methods=["GET"])
    app.add_api_route("/api/bench/estimate", post_bench_estimate, methods=["POST"])
    app.add_api_route("/api/bench/latest", get_bench_latest, methods=["GET"])
    app.add_api_route("/api/bench/run", post_bench_run, methods=["POST"])
    app.add_api_route("/api/bench/status", get_bench_status, methods=["GET"])
    app.add_api_route("/api/config", get_config, methods=["GET"])
    app.add_api_route("/api/config", put_config, methods=["PUT"])

    return app
