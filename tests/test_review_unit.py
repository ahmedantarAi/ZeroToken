"""Unit tests for Evidence-Based Review, secret redaction, DB migration, and Markdown reports."""

from __future__ import annotations

from pathlib import Path

import aiosqlite

from zerotoken.config import ZeroTokenConfig
from zerotoken.local.patcher import SafePatcher, compact_diff_for_transactions
from zerotoken.local.worker import SubTaskExecutionResult
from zerotoken.orchestrator import OrchestratorResult
from zerotoken.review.evidence_review import (
    IssueResponse,
    ReviewOutcome,
    ReviewRound,
    _review_fix_subtask,
    gather_issue_evidence,
    should_run_review,
    validate_rebuttal,
)
from zerotoken.schemas import (
    CapabilityTag,
    ComplexityDecision,
    ComplexityTier,
    DiffReview,
    EvidenceRebuttal,
    ExecutionPlan,
    ReviewIssue,
    RunSummary,
    SearchReplaceBlock,
    SubTask,
    VerificationResult,
)
from zerotoken.telemetry.db import TelemetryDB
from zerotoken.telemetry.reporter import build_run_markdown, build_stats_markdown
from zerotoken.telemetry.trajectories import redact_secrets


def test_validate_rebuttal_edge_cases(tmp_path: Path) -> None:
    """validate_rebuttal enforces >= 12 non-ws chars, verbatim quotes, and evidence window."""
    (tmp_path / "src").mkdir()
    target = tmp_path / "src" / "calc.py"
    filler = "\n".join(f"filler_var_{i} = {i}" for i in range(1, 25))
    target.write_text(
        f"def add(a: int, b: int) -> int:\n    return a + b\n{filler}\n"
        "def distant_unrelated_helper() -> str:\n    return 'outside_window'\n",
        encoding="utf-8",
    )
    issue = ReviewIssue(
        severity="blocking",
        file_path="src/calc.py",
        line_hint="L2",
        problem="Subtraction bug",
        suggested_fix="Use +",
    )
    verif = VerificationResult(
        passed=True,
        syntax_ok=True,
        lint_ok=True,
        tests_ok=True,
        raw_output_tail="3 passed in 0.04s",
        duration_sec=0.04,
    )

    # Quote with >= 12 non-ws chars inside L2 evidence window passes
    ok_window = EvidenceRebuttal(
        issue_index=0,
        accepted=False,
        evidence_quote="def add(a: int, b: int) -> int:\n    return a + b",
        explanation="Lines 1-2 already add a and b.",
    )
    assert (
        validate_rebuttal(ok_window, issue, tmp_path, verif, expected_index=0, context_lines=4)
        is None
    )

    # Valid L-prefixed quote (>= 12 non-ws chars)
    ok_prefixed = EvidenceRebuttal(
        issue_index=0,
        accepted=False,
        evidence_quote="L1: def add(a: int, b: int) -> int:\nL2:     return a + b",
        explanation="Matches lines 1-2 in workspace.",
    )
    assert (
        validate_rebuttal(ok_prefixed, issue, tmp_path, verif, expected_index=0, context_lines=4)
        is None
    )

    # Valid quote from verification output (>= 12 non-ws chars)
    ok_verif = EvidenceRebuttal(
        issue_index=0,
        accepted=False,
        evidence_quote="3 passed in 0.04s",
        explanation="Tests passed cleanly.",
    )
    assert validate_rebuttal(ok_verif, issue, tmp_path, verif, expected_index=0) is None

    # Short quote (< 12 non-ws chars, e.g. "return a + b" = 9 non-ws chars) is rejected
    too_short = EvidenceRebuttal(
        issue_index=0,
        accepted=False,
        evidence_quote="return a + b",
        explanation="Only 9 non-ws chars.",
    )
    assert "too short" in (validate_rebuttal(too_short, issue, tmp_path, verif) or "").lower()

    # Exact 12 non-ws chars works when inside evidence window
    (tmp_path / "src" / "short.py").write_text("value_ok = 1234\n", encoding="utf-8")
    short_issue = ReviewIssue(
        severity="blocking",
        file_path="src/short.py",
        line_hint="L1",
        problem="Check value_ok",
        suggested_fix="Set value_ok = 1234",
    )
    eleven_chars = EvidenceRebuttal(
        issue_index=0,
        accepted=False,
        evidence_quote="value_ok=12",  # 11 non-ws chars
        explanation="Too short",
    )
    assert validate_rebuttal(eleven_chars, short_issue, tmp_path, verif) is not None
    twelve_chars = EvidenceRebuttal(
        issue_index=0,
        accepted=False,
        evidence_quote="value_ok = 1234",  # 13 non-ws chars
        explanation="value_ok is 1234",
    )
    assert validate_rebuttal(twelve_chars, short_issue, tmp_path, verif) is None

    # Verbatim quote from distant lines outside the issue's evidence window MUST be rejected
    outside_window = EvidenceRebuttal(
        issue_index=0,
        accepted=False,
        evidence_quote="def distant_unrelated_helper() -> str:",
        explanation="Exists in file but outside L2 evidence window.",
    )
    assert (
        "evidence window"
        in (
            validate_rebuttal(
                outside_window, issue, tmp_path, verif, expected_index=0, context_lines=4
            )
            or ""
        ).lower()
    )

    # Without a valid line_hint (None or out-of-bounds), file quotes fail; verif quotes pass
    no_hint_issue = ReviewIssue(
        severity="blocking",
        file_path="src/calc.py",
        line_hint=None,
        problem="Check behavior",
        suggested_fix="Verify",
    )
    assert (
        validate_rebuttal(ok_window, no_hint_issue, tmp_path, verif, expected_index=0) is not None
    )
    assert validate_rebuttal(ok_verif, no_hint_issue, tmp_path, verif, expected_index=0) is None

    oob_hint_issue = ReviewIssue(
        severity="blocking",
        file_path="src/calc.py",
        line_hint="L999",
        problem="Out of bounds",
        suggested_fix="Verify",
    )
    assert (
        validate_rebuttal(ok_window, oob_hint_issue, tmp_path, verif, expected_index=0) is not None
    )
    assert validate_rebuttal(ok_verif, oob_hint_issue, tmp_path, verif, expected_index=0) is None

    # Fabricated quote rejected
    fake = EvidenceRebuttal(
        issue_index=0,
        accepted=False,
        evidence_quote="return a * b + nonexistent",
        explanation="Claimed",
    )
    assert "not found verbatim" in (validate_rebuttal(fake, issue, tmp_path, verif) or "")

    # Missing explanation & index mismatch rejected
    no_exp = EvidenceRebuttal(
        issue_index=0,
        accepted=False,
        evidence_quote="def add(a: int, b: int) -> int:",
        explanation="   ",
    )
    assert "explanation" in (validate_rebuttal(no_exp, issue, tmp_path, verif) or "").lower()
    assert "mismatch" in (
        validate_rebuttal(ok_window, issue, tmp_path, verif, expected_index=1) or ""
    )


def test_gather_issue_evidence_and_review_fix_subtask_paths(tmp_path: Path) -> None:
    """gather_issue_evidence parses line hints & rejects traversal; paths normalize."""
    (tmp_path / "src").mkdir()
    calc = tmp_path / "src" / "calc.py"
    calc.write_text("a = 1\nb = 2\nc = a + b\nd = 4\n", encoding="utf-8")
    verif = VerificationResult(
        passed=True,
        syntax_ok=True,
        lint_ok=True,
        tests_ok=True,
        raw_output_tail="1 passed",
        duration_sec=0.01,
    )

    ev_num = gather_issue_evidence(
        tmp_path,
        ReviewIssue(
            severity="blocking",
            file_path="src/calc.py",
            line_hint="L2-L3",
            problem="p",
            suggested_fix="f",
        ),
        verif,
        context_lines=1,
    )
    assert "L2: b = 2" in ev_num and "L3: c = a + b" in ev_num

    ev_sym = gather_issue_evidence(
        tmp_path,
        ReviewIssue(
            severity="blocking",
            file_path="src/calc.py",
            line_hint="a + b",
            problem="p",
            suggested_fix="f",
        ),
        verif,
        context_lines=1,
    )
    assert "L3: c = a + b" in ev_sym

    ev_bad = gather_issue_evidence(
        tmp_path,
        ReviewIssue(
            severity="blocking",
            file_path="../secret.py",
            problem="p",
            suggested_fix="f",
        ),
        verif,
    )
    assert "Unsafe path rejected" in ev_bad

    plan = ExecutionPlan(
        summary="p",
        subtasks=[
            SubTask(
                id="t1",
                title="t",
                target_files=["src/calc.py"],
                capability=CapabilityTag.CODING,
                instructions="do",
            )
        ],
    )
    # Windows backslash path in issue.file_path normalizes and intersects with POSIX changed file
    win_resp = IssueResponse(
        round=1,
        issue_index=0,
        issue=ReviewIssue(
            severity="blocking",
            file_path=r"src\calc.py",
            problem="bug",
            suggested_fix="fix",
        ),
        verdict="confirmed",
    )
    fix_st = _review_fix_subtask(1, [win_resp], ["src/calc.py"], tmp_path, plan)
    assert fix_st is not None and fix_st.target_files == ["src/calc.py"]

    # Empty intersection returns None cleanly without empty-target SubTask
    other_resp = IssueResponse(
        round=1,
        issue_index=0,
        issue=ReviewIssue(
            severity="blocking",
            file_path="src/untouched.py",
            problem="bug",
            suggested_fix="fix",
        ),
        verdict="confirmed",
    )
    assert _review_fix_subtask(1, [other_resp], ["src/calc.py"], tmp_path, plan) is None


def test_should_run_review_and_redact_secrets_and_multi_tx_diff(tmp_path: Path) -> None:
    """Verify tier gating, secret redaction patterns, and earliest-original multi-tx diff."""
    cfg = ZeroTokenConfig()
    assert (
        should_run_review(
            ComplexityTier.LOCAL_ONLY, no_review=False, force_review=True, config=cfg.review
        )[0]
        is False
    )
    assert (
        should_run_review(
            ComplexityTier.SINGLE_CLI_HYBRID, no_review=False, force_review=False, config=cfg.review
        )[0]
        is False
    )
    assert (
        should_run_review(
            ComplexityTier.SINGLE_CLI_HYBRID, no_review=False, force_review=True, config=cfg.review
        )[0]
        is True
    )
    assert (
        should_run_review(
            ComplexityTier.DUAL_CLI_COUNCIL, no_review=False, force_review=False, config=cfg.review
        )[0]
        is True
    )
    assert (
        should_run_review(
            ComplexityTier.DUAL_CLI_COUNCIL, no_review=True, force_review=True, config=cfg.review
        )[0]
        is False
    )

    synthetic_google_key = "".join(["AI", "za", "Sy", "TestFixture", "0" * 22])
    sample = (
        "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA12345\n-----END RSA PRIVATE KEY-----\n"
        "aws=AKIAIOSFODNN7EXAMPLE\n"
        "gh=ghp_1234567890abcdef1234567890abcdef1234\n"
        "ant=sk-ant-api03-abcdefghijklmnopqrstuvwxyz123456\n"
        "oai=sk-proj-abcdefghijklmnopqrstuvwxyz123456\n"
        f"goog={synthetic_google_key}\n"
        "jwt=eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlF\n"
        "Authorization: Bearer abcdef1234567890abcdef\n"
        'db_password = "supersecretvalue123"\n'
    )
    redacted = redact_secrets(sample)
    assert "[REDACTED:private_key]" in redacted
    assert "[REDACTED:aws_key]" in redacted
    assert "[REDACTED:github_token]" in redacted
    assert "[REDACTED:anthropic_key]" in redacted
    assert "[REDACTED:openai_key]" in redacted
    assert "[REDACTED:google_api_key]" in redacted
    assert "[REDACTED:jwt]" in redacted
    assert "[REDACTED:bearer]" in redacted
    assert "[REDACTED:secret]" in redacted
    assert "AKIAIOSFODNN7EXAMPLE" not in redacted
    assert "supersecretvalue123" not in redacted

    # Earliest original wins across sequential transactions
    f = tmp_path / "a.py"
    f.write_text("x = 1\n", encoding="utf-8")
    p = SafePatcher(tmp_path)
    tx1 = p.apply_edits(
        [SearchReplaceBlock(file_path="a.py", action="edit", search="x = 1", replace="x = 2")],
        persist_snapshots=False,
    )
    tx1.commit()
    tx2 = p.apply_edits(
        [SearchReplaceBlock(file_path="a.py", action="edit", search="x = 2", replace="x = 3")],
        persist_snapshots=False,
    )
    tx2.commit()
    diff = compact_diff_for_transactions(tmp_path, [tx1, tx2], max_lines=50)
    assert "-x = 1" in diff and "+x = 3" in diff and "-x = 2" not in diff


async def test_telemetry_db_pre_m5_migration_and_markdown_reports(tmp_path: Path) -> None:
    """TelemetryDB upgrades a pre-M5 runs table idempotently; Markdown renderers work."""
    db_path = tmp_path / ".zerotoken" / "telemetry.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    async with aiosqlite.connect(db_path) as conn:
        await conn.execute(
            """
            CREATE TABLE runs (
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
                wall_clock_sec REAL NOT NULL DEFAULT 0.0
            );
            """
        )
        await conn.commit()

    db = TelemetryDB(db_path)
    async with db.session():
        await db.init_db()
        await db.record_run_start("r-m5", "task", str(tmp_path), ComplexityTier.DUAL_CLI_COUNCIL)
        summary = RunSummary(
            run_id="r-m5",
            tier=ComplexityTier.DUAL_CLI_COUNCIL,
            passed=False,
            cloud_calls=3,
            local_calls=2,
            est_cloud_tokens=900,
            local_tokens=300,
            est_cloud_savings_pct=0.0,
            vram_swaps=0,
            duration_sec=1.2,
            escalations=1,
            review_outcome="conflict",
            trajectories_exported=1,
        )
        await db.finalize_run(summary, local_first_pass_rate=0.5)
        await db.record_review_event(
            run_id="r-m5",
            round_num=1,
            issue_index=0,
            severity="blocking",
            file_path="src/calc.py",
            line_hint="L2",
            verdict="refuted",
        )
        agg = await db.get_aggregate_stats()
        recent = await db.get_recent_runs(limit=5)
        rev_events = await db.get_review_events("r-m5")

    assert agg["total_escalations"] == 1
    assert agg["review_conflicts"] == 1
    assert agg["total_trajectories"] == 1
    assert recent == [summary]
    assert len(rev_events) == 1 and rev_events[0]["verdict"] == "refuted"

    res = OrchestratorResult(
        run_id="r-m5",
        decision=ComplexityDecision(
            tier=ComplexityTier.DUAL_CLI_COUNCIL,
            confidence=0.9,
            rationale="complex",
            candidate_files=["src/calc.py"],
        ),
        subtask_results=[
            SubTaskExecutionResult(
                subtask_id="t1",
                assigned_model="qwen2.5-coder:7b",
                passed=True,
                passed_first_try=False,
                retries=1,
                attempts=2,
                local_calls=2,
                prompt_tokens=100,
                completion_tokens=50,
                escalated=True,
            )
        ],
        review=ReviewOutcome(
            status="conflict",
            reviewer_cli="codex",
            rounds=[
                ReviewRound(
                    round=1,
                    review=DiffReview(
                        approved=False,
                        issues=[
                            ReviewIssue(
                                severity="blocking",
                                file_path="src/calc.py",
                                problem="Bug",
                                suggested_fix="Fix",
                            )
                        ],
                    ),
                )
            ],
            conflicts=[
                IssueResponse(
                    round=1,
                    issue_index=0,
                    issue=ReviewIssue(
                        severity="blocking",
                        file_path="src/calc.py",
                        problem="Bug",
                        suggested_fix="Fix",
                    ),
                    verdict="refuted",
                    rebuttal=EvidenceRebuttal(
                        issue_index=0,
                        accepted=False,
                        evidence_quote="return a + b",
                        explanation="Verified",
                    ),
                )
            ],
        ),
        summary=summary,
    )
    run_md = build_run_markdown(res)
    stats_md = build_stats_markdown(agg, recent)
    assert "# ZeroToken Run Report (`r-m5`)" in run_md
    assert "### Unresolved Conflicts" in run_md
    assert "# ZeroToken Telemetry Stats" in stats_md
    assert "`r-m5`" in stats_md
