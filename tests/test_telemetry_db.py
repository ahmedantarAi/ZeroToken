"""Unit tests for async 5-table SQLite telemetry storage."""

from __future__ import annotations

from pathlib import Path

import aiosqlite
import pytest

from zerotoken.schemas import (
    CapabilityTag,
    CLICallMetrics,
    ComplexityTier,
    RunSummary,
    VerificationResult,
)
from zerotoken.telemetry.db import TelemetryDB


async def test_telemetry_db_schema_and_crud_roundtrip(tmp_path: Path) -> None:
    """init_db creates all 5 tables in WAL mode and persists full run telemetry."""
    db_path = tmp_path / ".zerotoken" / "telemetry.db"
    db = TelemetryDB(db_path)
    await db.init_db()

    async with aiosqlite.connect(db_path) as conn:
        cursor = await conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name;"
        )
        tables = {row[0] for row in await cursor.fetchall()}
        assert {
            "runs",
            "subtasks",
            "cli_calls",
            "local_calls",
            "verification_events",
        }.issubset(tables)

        wal_cur = await conn.execute("PRAGMA journal_mode;")
        wal_row = await wal_cur.fetchone()
        assert wal_row is not None
        assert str(wal_row[0]).lower() == "wal"

    await db.record_run_start(
        run_id="run-123",
        task="Add unit test",
        repo_path=str(tmp_path),
        tier=ComplexityTier.SINGLE_CLI_HYBRID,
    )
    await db.record_subtask(
        run_id="run-123",
        subtask_id="t1",
        capability=CapabilityTag.TESTS,
        assigned_model="phi4:latest",
        passed_first_try=True,
        retries=0,
        escalated=False,
        duration_sec=1.5,
    )
    await db.record_cli_call(
        run_id="run-123",
        role="architect",
        metrics=CLICallMetrics(
            cli_name="gemini",
            latency_sec=2.1,
            est_input_tokens=400,
            est_output_tokens=180,
            return_code=0,
        ),
    )
    await db.record_local_call(
        run_id="run-123",
        subtask_id="t1",
        model_name="phi4:latest",
        prompt_tokens=300,
        completion_tokens=120,
        latency_sec=0.9,
    )
    await db.record_verification_event(
        run_id="run-123",
        subtask_id="t1",
        attempt=1,
        result=VerificationResult(
            passed=True,
            syntax_ok=True,
            lint_ok=True,
            tests_ok=True,
            duration_sec=0.3,
        ),
    )

    summary = RunSummary(
        run_id="run-123",
        tier=ComplexityTier.SINGLE_CLI_HYBRID,
        passed=True,
        cloud_calls=1,
        local_calls=1,
        est_cloud_tokens=580,
        local_tokens=420,
        est_cloud_savings_pct=76.0,
        vram_swaps=0,
        duration_sec=3.4,
    )
    await db.finalize_run(summary, local_first_pass_rate=1.0)

    recent = await db.get_recent_runs(limit=5)
    assert recent == [summary]

    agg = await db.get_aggregate_stats()
    assert agg["total_runs"] == 1
    assert agg["passed_runs"] == 1
    assert agg["avg_cloud_savings_pct"] == pytest.approx(76.0)
    assert agg["total_cloud_calls"] == 1
    assert agg["total_local_calls"] == 1


async def test_telemetry_db_enforces_foreign_keys(tmp_path: Path) -> None:
    """Inserting child records for a nonexistent run_id raises IntegrityError."""
    db = TelemetryDB(tmp_path / ".zerotoken" / "telemetry.db")
    await db.init_db()

    with pytest.raises(aiosqlite.IntegrityError):
        await db.record_local_call(
            run_id="nonexistent-run",
            subtask_id="t1",
            model_name="qwen2.5-coder:7b",
            prompt_tokens=10,
            completion_tokens=10,
            latency_sec=0.1,
        )


async def test_telemetry_db_excludes_unfinalized_runs(tmp_path: Path) -> None:
    """get_recent_runs and get_aggregate_stats only return finalized runs."""
    db = TelemetryDB(tmp_path / ".zerotoken" / "telemetry.db")
    await db.init_db()

    await db.record_run_start(
        run_id="run-pending",
        task="Incomplete task",
        repo_path=str(tmp_path),
        tier=ComplexityTier.LOCAL_ONLY,
    )
    await db.record_run_start(
        run_id="run-done",
        task="Completed task",
        repo_path=str(tmp_path),
        tier=ComplexityTier.SINGLE_CLI_HYBRID,
    )
    finalized_summary = RunSummary(
        run_id="run-done",
        tier=ComplexityTier.SINGLE_CLI_HYBRID,
        passed=True,
        cloud_calls=1,
        local_calls=2,
        est_cloud_tokens=300,
        local_tokens=500,
        est_cloud_savings_pct=80.0,
        vram_swaps=0,
        duration_sec=2.5,
    )
    await db.finalize_run(finalized_summary, local_first_pass_rate=1.0)

    recent = await db.get_recent_runs(limit=10)
    assert recent == [finalized_summary]

    agg = await db.get_aggregate_stats()
    assert agg["total_runs"] == 1
    assert agg["passed_runs"] == 1
    assert agg["total_cloud_calls"] == 1

