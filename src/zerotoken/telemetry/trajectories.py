"""Verified-fix JSONL trajectory exporter and secret redactor (Phase 2 QLoRA ready)."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict

from zerotoken.config import ZeroTokenConfig

if TYPE_CHECKING:
    from zerotoken.local.worker import SubTaskExecutionResult

_SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "private_key",
        re.compile(
            r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]+?-----END [A-Z0-9 ]*PRIVATE KEY-----"
        ),
    ),
    ("aws_key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    (
        "github_token",
        re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{40,})\b"),
    ),
    ("anthropic_key", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}\b")),
    ("openai_key", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{20,}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("slack_token", re.compile(r"\bxox[abposr]-[A-Za-z0-9-]{10,}\b")),
    (
        "jwt",
        re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b"),
    ),
    ("bearer", re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/-]{16,}=*")),
]

_ASSIGNMENT_RE = re.compile(
    r"(?i)\b([A-Za-z0-9_]*(?:api[_-]?key|secret|token|passw(?:or)?d|pwd|access[_-]?key)[A-Za-z0-9_]*)"
    r"(\s*[:=]\s*)(['\"]?)([^\s'\"]{6,})\3"
)


def redact_secrets(text: str) -> str:
    """Redact common API keys, private keys, JWTs, bearer tokens, and secret assignments."""
    if not text:
        return text

    redacted = text
    for kind, pattern in _SECRET_PATTERNS:
        redacted = pattern.sub(f"[REDACTED:{kind}]", redacted)

    def _replace_assignment(match: re.Match[str]) -> str:
        key_name, sep, quote, val = match.groups()
        if val.startswith("[REDACTED:"):
            return match.group(0)
        return f"{key_name}{sep}{quote}[REDACTED:secret]{quote}"

    return _ASSIGNMENT_RE.sub(_replace_assignment, redacted)


class TrajectoryRecord(BaseModel):
    """Verified-fix training example written to `.zerotoken/trajectories/verified_fixes.jsonl`."""

    model_config = ConfigDict(extra="forbid")

    schema_version: int = 1
    record_id: str
    created_at: str
    run_id: str
    subtask_id: str
    task: str
    context_slice: str
    failed_attempt: str
    error_trace: str
    verified_solution: str
    model_used: str
    fix_source: Literal["local_retry", "cloud_escalation"]
    supervisor_hint: str | None = None
    verification_summary: str = ""


class TrajectoryExporter:
    """Exports gate-verified recovery trajectories strictly inside `.zerotoken/trajectories/`."""

    def __init__(self, config: ZeroTokenConfig, repo_root: Path) -> None:
        self.config = config
        self.repo_root = repo_root.resolve()
        self._state_dir = self.config.resolve_state_dir(self.repo_root).resolve()
        target_path = self.config.resolve_trajectories_path(self.repo_root).resolve()
        if not target_path.is_relative_to(self._state_dir):
            raise ValueError(
                f"Trajectories path {target_path} must remain strictly inside {self._state_dir}"
            )
        self._path = target_path

    @property
    def path(self) -> Path:
        """Resolved local JSONL output file path."""
        return self._path

    def build_records(
        self,
        *,
        run_id: str,
        task: str,
        results: Sequence[SubTaskExecutionResult],
    ) -> list[TrajectoryRecord]:
        """Build secret-redacted trajectory records for passed tasks that recovered from failure."""
        records: list[TrajectoryRecord] = []
        created_at = datetime.now(tz=UTC).isoformat()

        for res in results:
            if not res.passed:
                continue
            if not (res.retries > 0 or res.escalated):
                continue
            if not res.last_failed_attempt and not res.last_failed_error_trace:
                continue

            redacted_task = redact_secrets(task)
            redacted_context = redact_secrets(res.context_slice)
            redacted_failed = redact_secrets(res.last_failed_attempt)
            redacted_error = redact_secrets(res.last_failed_error_trace)
            redacted_solution = redact_secrets(res.verified_diff)
            redacted_hint = (
                redact_secrets(res.escalation_hint) if res.escalation_hint is not None else None
            )
            verif_tail = res.last_verification.raw_output_tail if res.last_verification else ""
            redacted_verif = redact_secrets(verif_tail)

            digest = hashlib.sha256(
                f"{redacted_task}\0{res.subtask_id}\0{redacted_solution}".encode()
            ).hexdigest()[:16]
            fix_source: Literal["local_retry", "cloud_escalation"] = (
                "cloud_escalation" if res.escalated else "local_retry"
            )
            records.append(
                TrajectoryRecord(
                    record_id=digest,
                    created_at=created_at,
                    run_id=run_id,
                    subtask_id=res.subtask_id,
                    task=redacted_task,
                    context_slice=redacted_context,
                    failed_attempt=redacted_failed,
                    error_trace=redacted_error,
                    verified_solution=redacted_solution,
                    model_used=res.assigned_model,
                    fix_source=fix_source,
                    supervisor_hint=redacted_hint,
                    verification_summary=redacted_verif,
                )
            )
        return records

    def _read_existing_ids(self) -> set[str]:
        if not self._path.is_file():
            return set()
        seen: set[str] = set()
        try:
            content = self._path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return seen
        for line in content.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict) and isinstance(obj.get("record_id"), str):
                seen.add(obj["record_id"])
        return seen

    def export(self, records: Sequence[TrajectoryRecord]) -> int:
        """Append unseen trajectory records to local JSONL; return number of written lines."""
        if not records:
            return 0

        self._path.parent.mkdir(parents=True, exist_ok=True)
        gitignore_path = self._path.parent / ".gitignore"
        if not gitignore_path.exists():
            gitignore_path.write_text("*\n", encoding="utf-8")

        seen_ids = self._read_existing_ids()
        to_write: list[str] = []
        for rec in records:
            if rec.record_id in seen_ids:
                continue
            seen_ids.add(rec.record_id)
            to_write.append(rec.model_dump_json() + "\n")

        if not to_write:
            return 0

        with self._path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.writelines(to_write)
        return len(to_write)
