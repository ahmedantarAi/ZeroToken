"""Async SQLite telemetry persistence for ZeroToken runs and metrics."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

import aiosqlite

from zerotoken.schemas import (
    CapabilityTag,
    CLICallMetrics,
    ComplexityTier,
    ReviewStatus,
    RunSummary,
    VerificationResult,
)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    task TEXT NOT NULL,
    repo_path TEXT NOT NULL,
    tier INTEGER NOT NULL,
    passed INTEGER NOT NULL DEFAULT 0,
    cloud_calls_count INTEGER NOT NULL DEFAULT 0,
    estimated_cloud_tokens INTEGER NOT NULL DEFAULT 0,
    local_calls_count INTEGER NOT NULL DEFAULT 0,
    local_tokens_generated INTEGER NOT NULL DEFAULT 0,
    estimated_cloud_savings_pct REAL NOT NULL DEFAULT 0.0,
    local_first_pass_rate REAL NOT NULL DEFAULT 0.0,
    vram_swaps INTEGER NOT NULL DEFAULT 0,
    wall_clock_sec REAL NOT NULL DEFAULT 0.0,
    escalations INTEGER NOT NULL DEFAULT 0,
    review_outcome TEXT NOT NULL DEFAULT 'skipped',
    trajectories_exported INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS subtasks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    subtask_id TEXT NOT NULL,
    capability TEXT NOT NULL,
    assigned_model TEXT NOT NULL,
    passed_first_try INTEGER NOT NULL,
    retries INTEGER NOT NULL DEFAULT 0,
    escalated INTEGER NOT NULL DEFAULT 0,
    duration_sec REAL NOT NULL DEFAULT 0.0
);

CREATE TABLE IF NOT EXISTS cli_calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    cli_name TEXT NOT NULL,
    role TEXT NOT NULL,
    est_input_tokens INTEGER NOT NULL DEFAULT 0,
    est_output_tokens INTEGER NOT NULL DEFAULT 0,
    latency_sec REAL NOT NULL DEFAULT 0.0,
    return_code INTEGER NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS local_calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    subtask_id TEXT NOT NULL,
    model_name TEXT NOT NULL,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    latency_sec REAL NOT NULL DEFAULT 0.0,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS verification_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    subtask_id TEXT NOT NULL,
    attempt INTEGER NOT NULL,
    passed INTEGER NOT NULL,
    syntax_ok INTEGER NOT NULL,
    lint_ok INTEGER NOT NULL,
    tests_ok INTEGER NOT NULL,
    error_summary TEXT NOT NULL DEFAULT '',
    duration_sec REAL NOT NULL DEFAULT 0.0,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS council_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    event_type TEXT NOT NULL,
    role TEXT NOT NULL,
    from_cli TEXT NOT NULL,
    to_cli TEXT NOT NULL,
    error_category TEXT NOT NULL DEFAULT '',
    reason TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS review_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    round INTEGER NOT NULL,
    issue_index INTEGER NOT NULL,
    severity TEXT NOT NULL,
    file_path TEXT NOT NULL,
    line_hint TEXT NOT NULL DEFAULT '',
    verdict TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_subtasks_run_id ON subtasks(run_id);
CREATE INDEX IF NOT EXISTS idx_cli_calls_run_id ON cli_calls(run_id);
CREATE INDEX IF NOT EXISTS idx_local_calls_run_id ON local_calls(run_id);
CREATE INDEX IF NOT EXISTS idx_verification_events_run_id ON verification_events(run_id);
CREATE INDEX IF NOT EXISTS idx_council_events_run_id ON council_events(run_id);
CREATE INDEX IF NOT EXISTS idx_review_events_run_id ON review_events(run_id);
"""

_RUNS_MIGRATION_COLUMNS: tuple[tuple[str, str], ...] = (
    ("escalations", "INTEGER NOT NULL DEFAULT 0"),
    ("review_outcome", "TEXT NOT NULL DEFAULT 'skipped'"),
    ("trajectories_exported", "INTEGER NOT NULL DEFAULT 0"),
)
_VALID_REVIEW_STATUSES: set[str] = {
    "skipped",
    "approved",
    "approved_after_fixes",
    "conflict",
    "error",
}


def _utc_now_iso() -> str:
    return datetime.now(tz=UTC).isoformat()


class TelemetryDB:
    """Async SQLite repository for ZeroToken run, call, and verification metrics."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._active_conn: aiosqlite.Connection | None = None

    async def _connect(self) -> aiosqlite.Connection:
        conn = await aiosqlite.connect(self.db_path)
        conn.row_factory = aiosqlite.Row
        await conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    @asynccontextmanager
    async def session(self) -> AsyncIterator[TelemetryDB]:
        """Reuse a single SQLite connection across all DB calls within this async block."""
        if self._active_conn is not None:
            yield self
            return
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = await self._connect()
        self._active_conn = conn
        try:
            yield self
        finally:
            self._active_conn = None
            await conn.close()

    @asynccontextmanager
    async def _connection(self) -> AsyncIterator[aiosqlite.Connection]:
        if self._active_conn is not None:
            yield self._active_conn
            return
        conn = await self._connect()
        try:
            yield conn
        finally:
            await conn.close()

    async def init_db(self) -> None:
        """Create parent directories, enable WAL mode, and initialize/migrate schema."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        async with self._connection() as conn:
            await conn.execute("PRAGMA journal_mode=WAL;")
            await conn.executescript(_SCHEMA_SQL)
            cursor = await conn.execute("PRAGMA table_info(runs);")
            existing_cols = {str(row["name"]) for row in await cursor.fetchall()}
            await cursor.close()
            for col_name, col_ddl in _RUNS_MIGRATION_COLUMNS:
                if col_name not in existing_cols:
                    await conn.execute(
                        f"ALTER TABLE runs ADD COLUMN {col_name} {col_ddl};"
                    )
            await conn.commit()

    async def record_run_start(
        self,
        run_id: str,
        task: str,
        repo_path: str,
        tier: ComplexityTier,
    ) -> None:
        """Insert a new run row at pipeline start."""
        async with self._connection() as conn:
            await conn.execute(
                """
                INSERT INTO runs (run_id, started_at, task, repo_path, tier)
                VALUES (?, ?, ?, ?, ?)
                """,
                (run_id, _utc_now_iso(), task, repo_path, int(tier)),
            )
            await conn.commit()

    async def finalize_run(
        self,
        summary: RunSummary,
        local_first_pass_rate: float = 0.0,
    ) -> None:
        """Update an existing run row with final metrics."""
        async with self._connection() as conn:
            await conn.execute(
                """
                UPDATE runs
                SET finished_at = ?,
                    tier = ?,
                    passed = ?,
                    cloud_calls_count = ?,
                    estimated_cloud_tokens = ?,
                    local_calls_count = ?,
                    local_tokens_generated = ?,
                    estimated_cloud_savings_pct = ?,
                    local_first_pass_rate = ?,
                    vram_swaps = ?,
                    wall_clock_sec = ?,
                    escalations = ?,
                    review_outcome = ?,
                    trajectories_exported = ?
                WHERE run_id = ?
                """,
                (
                    _utc_now_iso(),
                    int(summary.tier),
                    int(summary.passed),
                    summary.cloud_calls,
                    summary.est_cloud_tokens,
                    summary.local_calls,
                    summary.local_tokens,
                    summary.est_cloud_savings_pct,
                    local_first_pass_rate,
                    summary.vram_swaps,
                    summary.duration_sec,
                    summary.escalations,
                    summary.review_outcome,
                    summary.trajectories_exported,
                    summary.run_id,
                ),
            )
            await conn.commit()

    async def record_subtask(
        self,
        run_id: str,
        subtask_id: str,
        capability: CapabilityTag,
        assigned_model: str,
        passed_first_try: bool,
        retries: int,
        escalated: bool,
        duration_sec: float,
    ) -> None:
        """Persist a completed or failed subtask execution record."""
        async with self._connection() as conn:
            await conn.execute(
                """
                INSERT INTO subtasks (
                    run_id, subtask_id, capability, assigned_model,
                    passed_first_try, retries, escalated, duration_sec
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    subtask_id,
                    str(capability),
                    assigned_model,
                    int(passed_first_try),
                    retries,
                    int(escalated),
                    duration_sec,
                ),
            )
            await conn.commit()

    async def record_cli_call(
        self,
        run_id: str,
        role: str,
        metrics: CLICallMetrics,
    ) -> None:
        """Persist metrics from one Supervisor CLI invocation."""
        async with self._connection() as conn:
            await conn.execute(
                """
                INSERT INTO cli_calls (
                    run_id, cli_name, role, est_input_tokens,
                    est_output_tokens, latency_sec, return_code, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    metrics.cli_name,
                    role,
                    metrics.est_input_tokens,
                    metrics.est_output_tokens,
                    metrics.latency_sec,
                    metrics.return_code,
                    _utc_now_iso(),
                ),
            )
            await conn.commit()

    async def record_council_failover(
        self,
        run_id: str,
        role: str,
        from_cli: str,
        to_cli: str,
        error_category: str,
        reason: str,
    ) -> None:
        """Persist a Council CLI failover event (e.g. Critic -> Single-CLI fallback)."""
        async with self._connection() as conn:
            await conn.execute(
                """
                INSERT INTO council_events (
                    run_id, event_type, role, from_cli, to_cli,
                    error_category, reason, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    "failover",
                    role,
                    from_cli,
                    to_cli,
                    error_category,
                    reason[:500],
                    _utc_now_iso(),
                ),
            )
            await conn.commit()

    async def get_council_events(self, run_id: str) -> list[dict[str, str]]:
        """Fetch recorded Council events for a run in chronological order."""
        async with self._connection() as conn:
            cursor = await conn.execute(
                """
                SELECT event_type, role, from_cli, to_cli, error_category, reason, created_at
                FROM council_events
                WHERE run_id = ?
                ORDER BY id ASC
                """,
                (run_id,),
            )
            rows = await cursor.fetchall()
            await cursor.close()

        return [
            {
                "event_type": str(row["event_type"]),
                "role": str(row["role"]),
                "from_cli": str(row["from_cli"]),
                "to_cli": str(row["to_cli"]),
                "error_category": str(row["error_category"]),
                "reason": str(row["reason"]),
                "created_at": str(row["created_at"]),
            }
            for row in rows
        ]

    async def record_review_event(
        self,
        *,
        run_id: str,
        round_num: int,
        issue_index: int,
        severity: str,
        file_path: str,
        line_hint: str | None,
        verdict: str,
    ) -> None:
        """Persist one Evidence-Based Review issue adjudication event."""
        async with self._connection() as conn:
            await conn.execute(
                """
                INSERT INTO review_events (
                    run_id, round, issue_index, severity,
                    file_path, line_hint, verdict, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    round_num,
                    issue_index,
                    severity,
                    file_path,
                    line_hint or "",
                    verdict,
                    _utc_now_iso(),
                ),
            )
            await conn.commit()

    async def get_review_events(self, run_id: str) -> list[dict[str, str | int]]:
        """Fetch recorded review events for a run in chronological order."""
        async with self._connection() as conn:
            cursor = await conn.execute(
                """
                SELECT round, issue_index, severity, file_path, line_hint, verdict, created_at
                FROM review_events
                WHERE run_id = ?
                ORDER BY id ASC
                """,
                (run_id,),
            )
            rows = await cursor.fetchall()
            await cursor.close()

        return [
            {
                "round": int(row["round"]),
                "issue_index": int(row["issue_index"]),
                "severity": str(row["severity"]),
                "file_path": str(row["file_path"]),
                "line_hint": str(row["line_hint"]),
                "verdict": str(row["verdict"]),
                "created_at": str(row["created_at"]),
            }
            for row in rows
        ]

    async def record_local_call(
        self,
        run_id: str,
        subtask_id: str,
        model_name: str,
        prompt_tokens: int,
        completion_tokens: int,
        latency_sec: float,
    ) -> None:
        """Persist metrics from one local Ollama model call."""
        async with self._connection() as conn:
            await conn.execute(
                """
                INSERT INTO local_calls (
                    run_id, subtask_id, model_name, prompt_tokens,
                    completion_tokens, latency_sec, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    subtask_id,
                    model_name,
                    prompt_tokens,
                    completion_tokens,
                    latency_sec,
                    _utc_now_iso(),
                ),
            )
            await conn.commit()

    async def record_verification_event(
        self,
        run_id: str,
        subtask_id: str,
        attempt: int,
        result: VerificationResult,
    ) -> None:
        """Persist a deterministic verification gate outcome."""
        async with self._connection() as conn:
            await conn.execute(
                """
                INSERT INTO verification_events (
                    run_id, subtask_id, attempt, passed, syntax_ok,
                    lint_ok, tests_ok, error_summary, duration_sec, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    subtask_id,
                    attempt,
                    int(result.passed),
                    int(result.syntax_ok),
                    int(result.lint_ok),
                    int(result.tests_ok),
                    result.error_summary,
                    result.duration_sec,
                    _utc_now_iso(),
                ),
            )
            await conn.commit()

    async def get_recent_runs(self, limit: int = 10) -> list[RunSummary]:
        """Fetch up to `limit` most recent finalized runs ordered newest first."""
        async with self._connection() as conn:
            cursor = await conn.execute(
                """
                SELECT run_id, tier, passed, cloud_calls_count, local_calls_count,
                       estimated_cloud_tokens, local_tokens_generated,
                       estimated_cloud_savings_pct, vram_swaps, wall_clock_sec,
                       escalations, review_outcome, trajectories_exported
                FROM runs
                WHERE finished_at IS NOT NULL
                ORDER BY started_at DESC, rowid DESC
                LIMIT ?
                """,
                (limit,),
            )
            rows = await cursor.fetchall()
            await cursor.close()

        summaries: list[RunSummary] = []
        for row in rows:
            raw_review = str(row["review_outcome"] or "skipped")
            review_status: ReviewStatus = (
                cast(ReviewStatus, raw_review)
                if raw_review in _VALID_REVIEW_STATUSES
                else "skipped"
            )
            summaries.append(
                RunSummary(
                    run_id=str(row["run_id"]),
                    tier=ComplexityTier(int(row["tier"])),
                    passed=bool(row["passed"]),
                    cloud_calls=int(row["cloud_calls_count"]),
                    local_calls=int(row["local_calls_count"]),
                    est_cloud_tokens=int(row["estimated_cloud_tokens"]),
                    local_tokens=int(row["local_tokens_generated"]),
                    est_cloud_savings_pct=float(row["estimated_cloud_savings_pct"]),
                    vram_swaps=int(row["vram_swaps"]),
                    duration_sec=float(row["wall_clock_sec"]),
                    escalations=int(row["escalations"] or 0),
                    review_outcome=review_status,
                    trajectories_exported=int(row["trajectories_exported"] or 0),
                )
            )
        return summaries

    async def get_aggregate_stats(self) -> dict[str, int | float]:
        """Return cumulative aggregate telemetry statistics across all recorded runs."""
        async with self._connection() as conn:
            cursor = await conn.execute(
                """
                SELECT
                    COUNT(*) AS total_runs,
                    COALESCE(SUM(passed), 0) AS passed_runs,
                    COALESCE(AVG(estimated_cloud_savings_pct), 0.0) AS avg_cloud_savings_pct,
                    COALESCE(SUM(cloud_calls_count), 0) AS total_cloud_calls,
                    COALESCE(SUM(local_calls_count), 0) AS total_local_calls,
                    COALESCE(SUM(vram_swaps), 0) AS total_vram_swaps,
                    COALESCE(SUM(escalations), 0) AS total_escalations,
                    COALESCE(SUM(CASE WHEN review_outcome = 'conflict' THEN 1 ELSE 0 END), 0)
                        AS review_conflicts,
                    COALESCE(SUM(trajectories_exported), 0) AS total_trajectories
                FROM runs
                WHERE finished_at IS NOT NULL
                """
            )
            row = await cursor.fetchone()
            await cursor.close()

        if row is None:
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

        return {
            "total_runs": int(row["total_runs"]),
            "passed_runs": int(row["passed_runs"]),
            "avg_cloud_savings_pct": float(row["avg_cloud_savings_pct"]),
            "total_cloud_calls": int(row["total_cloud_calls"]),
            "total_local_calls": int(row["total_local_calls"]),
            "total_vram_swaps": int(row["total_vram_swaps"]),
            "total_escalations": int(row["total_escalations"]),
            "review_conflicts": int(row["review_conflicts"]),
            "total_trajectories": int(row["total_trajectories"]),
        }
