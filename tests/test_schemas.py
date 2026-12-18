"""Unit tests for strict Pydantic v2 data contracts in `zerotoken.schemas`."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from zerotoken.schemas import (
    CapabilityTag,
    CheckStatus,
    CLICallMetrics,
    CLIProbeResult,
    ComplexityDecision,
    ComplexityTier,
    CritiqueIssue,
    DiagnosticItem,
    DiffReview,
    DoctorReport,
    EvidenceRebuttal,
    ExecutionPlan,
    LocalModelInfo,
    PlanCritique,
    ReviewIssue,
    RunSummary,
    SearchReplaceBlock,
    SubTask,
    VerificationResult,
    WorkerOutput,
)


def test_all_section_6_schemas_roundtrip() -> None:
    """All 14 Section 6 schemas serialize and validate cleanly."""
    decision = ComplexityDecision(
        tier=ComplexityTier.SINGLE_CLI_HYBRID,
        confidence=0.85,
        rationale="Touches two modules and tests",
        candidate_files=["src/app.py", "tests/test_app.py"],
    )
    assert ComplexityDecision.model_validate_json(decision.model_dump_json()) == decision

    plan = ExecutionPlan(
        summary="Add health endpoint and test",
        subtasks=[
            SubTask(
                id="t1",
                title="Add endpoint",
                depends_on=[],
                target_files=["src/app.py"],
                capability=CapabilityTag.CODING,
                instructions="Implement /health route",
                acceptance_criteria=["Returns 200 OK"],
                verification_cmd="pytest -q",
            ),
            SubTask(
                id="t2",
                title="Add unit test",
                depends_on=["t1"],
                target_files=["tests/test_app.py"],
                capability=CapabilityTag.TESTS,
                instructions="Test /health returns 200 OK",
                acceptance_criteria=["Test passes"],
                verification_cmd="pytest -q",
            ),
        ],
        global_verification_cmd="pytest -q",
    )
    assert ExecutionPlan.model_validate_json(plan.model_dump_json()) == plan

    critique = PlanCritique(
        approved=False,
        issues=[
            CritiqueIssue(
                severity="blocking",
                target_subtask_id="t1",
                description="Missing schema",
                evidence_or_risk="Endpoint returns raw dict",
                suggested_fix="Add response model",
            )
        ],
        overall_assessment="Needs one adjustment",
    )
    assert PlanCritique.model_validate_json(critique.model_dump_json()) == critique

    worker_out = WorkerOutput(
        edits=[
            SearchReplaceBlock(
                file_path="src/app.py",
                action="edit",
                search="def old():\n    pass",
                replace="def old():\n    return True",
            ),
            SearchReplaceBlock(
                file_path="src/unused.py",
                action="delete",
            ),
        ],
        notes="Updated and removed dead file",
    )
    assert WorkerOutput.model_validate_json(worker_out.model_dump_json()) == worker_out
    assert worker_out.edits[1].replace == ""

    verif = VerificationResult(
        passed=True,
        syntax_ok=True,
        lint_ok=True,
        tests_ok=True,
        error_summary="",
        raw_output_tail="2 passed in 0.12s",
        duration_sec=0.12,
    )
    assert VerificationResult.model_validate_json(verif.model_dump_json()) == verif

    review = DiffReview(
        approved=True,
        issues=[
            ReviewIssue(
                severity="nit",
                file_path="src/app.py",
                line_hint="L10",
                problem="Minor naming",
                suggested_fix="Rename helper",
            )
        ],
    )
    assert DiffReview.model_validate_json(review.model_dump_json()) == review

    rebuttal = EvidenceRebuttal(
        issue_index=0,
        accepted=False,
        evidence_quote="L10: def health_check():",
        explanation="Already follows repo convention",
    )
    assert EvidenceRebuttal.model_validate_json(rebuttal.model_dump_json()) == rebuttal

    summary = RunSummary(
        run_id="run-001",
        tier=ComplexityTier.DUAL_CLI_COUNCIL,
        passed=True,
        cloud_calls=2,
        local_calls=4,
        est_cloud_tokens=1500,
        local_tokens=3200,
        est_cloud_savings_pct=78.5,
        vram_swaps=1,
        duration_sec=12.4,
    )
    assert RunSummary.model_validate_json(summary.model_dump_json()) == summary


def test_llm_facing_schemas_ignore_extra_fields() -> None:
    """All 10 LLM-facing schemas use extra='ignore' so extra model chatter does not fail."""
    decision = ComplexityDecision.model_validate(
        {
            "tier": 1,
            "confidence": 0.9,
            "rationale": "Simple docstring edit",
            "estimated_files": ["a.py"],
            "llm_thought": "ignored extra field",
        }
    )
    assert decision.candidate_files == ["a.py"]

    subtask = SubTask.model_validate(
        {
            "id": "s1",
            "title": "Edit",
            "capability": "coding",
            "instructions": "Do work",
            "extra_key": 123,
        }
    )
    plan = ExecutionPlan.model_validate(
        {"summary": "Plan", "subtasks": [subtask.model_dump()], "extra_plan_note": "ok"}
    )
    assert len(plan.subtasks) == 1

    PlanCritique.model_validate(
        {
            "approved": True,
            "issues": [
                {
                    "severity": "warning",
                    "description": "d",
                    "evidence_or_risk": "r",
                    "suggested_fix": "f",
                    "extra": True,
                }
            ],
            "overall_assessment": "Good",
            "extra_top": "ok",
        }
    )

    WorkerOutput.model_validate(
        {
            "edits": [
                {
                    "file_path": "a.py",
                    "action": "create",
                    "replace": "x = 1\n",
                    "extra_block_meta": "ignored",
                }
            ],
            "notes": "done",
            "extra_out": "ignored",
        }
    )

    DiffReview.model_validate(
        {
            "approved": False,
            "issues": [
                {
                    "severity": "blocking",
                    "file_path": "a.py",
                    "problem": "bug",
                    "suggested_fix": "fix",
                    "extra_issue": 1,
                }
            ],
            "extra_review": "ignored",
        }
    )

    EvidenceRebuttal.model_validate(
        {
            "issue_index": 0,
            "accepted": True,
            "evidence_quote": "line 1",
            "explanation": "fixed",
            "extra_rebuttal": "ignored",
        }
    )


def test_internal_models_forbid_extra_fields() -> None:
    """Internal and diagnostic schemas reject unexpected extra keys."""
    internal_cases: list[tuple[type[object], dict[str, object]]] = [
        (
            VerificationResult,
            {
                "passed": True,
                "syntax_ok": True,
                "lint_ok": True,
                "tests_ok": True,
                "duration_sec": 0.1,
                "unexpected": 1,
            },
        ),
        (
            RunSummary,
            {
                "run_id": "r1",
                "tier": 1,
                "passed": True,
                "cloud_calls": 0,
                "local_calls": 1,
                "est_cloud_tokens": 0,
                "local_tokens": 100,
                "est_cloud_savings_pct": 100.0,
                "vram_swaps": 0,
                "duration_sec": 1.0,
                "unexpected": 1,
            },
        ),
        (
            CLICallMetrics,
            {
                "cli_name": "gemini",
                "latency_sec": 1.2,
                "est_input_tokens": 100,
                "est_output_tokens": 50,
                "return_code": 0,
                "unexpected": 1,
            },
        ),
        (CLIProbeResult, {"name": "gemini", "unexpected": 1}),
        (LocalModelInfo, {"name": "qwen2.5-coder:7b", "unexpected": 1}),
        (
            DiagnosticItem,
            {
                "category": "Runtime",
                "name": "Python",
                "status": CheckStatus.PASS,
                "detail": "ok",
                "unexpected": 1,
            },
        ),
        (DoctorReport, {"items": [], "unexpected": 1}),
    ]
    for model_cls, payload in internal_cases:
        with pytest.raises(ValidationError):
            model_cls.model_validate(payload)  # type: ignore[attr-defined]


def test_execution_plan_dag_validation() -> None:
    """ExecutionPlan rejects duplicate IDs, unknown dependencies, self-deps, and cycles."""
    base_task = {
        "title": "Task",
        "capability": CapabilityTag.CODING,
        "instructions": "Do it",
    }

    with pytest.raises(ValidationError, match="Duplicate subtask id"):
        ExecutionPlan(
            summary="dup",
            subtasks=[
                SubTask(id="t1", **base_task),
                SubTask(id="t1", **base_task),
            ],
        )

    with pytest.raises(ValidationError, match="unknown dependency"):
        ExecutionPlan(
            summary="missing dep",
            subtasks=[SubTask(id="t1", depends_on=["t99"], **base_task)],
        )

    with pytest.raises(ValidationError, match="depend on itself"):
        ExecutionPlan(
            summary="self dep",
            subtasks=[SubTask(id="t1", depends_on=["t1"], **base_task)],
        )

    with pytest.raises(ValidationError, match="cycle"):
        ExecutionPlan(
            summary="cycle",
            subtasks=[
                SubTask(id="t1", depends_on=["t2"], **base_task),
                SubTask(id="t2", depends_on=["t1"], **base_task),
            ],
        )


def test_search_replace_block_validation_and_bounds() -> None:
    """SearchReplaceBlock validates edit search text and ComplexityDecision checks confidence."""
    with pytest.raises(ValidationError, match="search must be a non-empty string"):
        SearchReplaceBlock(file_path="a.py", action="edit", search="", replace="x")

    with pytest.raises(ValidationError, match="search must be a non-empty string"):
        SearchReplaceBlock(file_path="a.py", action="edit", search=None, replace="x")

    deleted = SearchReplaceBlock(file_path="a.py", action="delete")
    assert deleted.replace == ""
    assert deleted.search is None

    with pytest.raises(ValidationError):
        ComplexityDecision(
            tier=ComplexityTier.LOCAL_ONLY,
            confidence=1.5,
            rationale="Invalid confidence",
        )

    sr_schema = SearchReplaceBlock.model_json_schema()
    props = sr_schema["properties"]
    assert "action == 'edit'" in props["search"]["description"]
    assert "Operation type" in props["action"]["description"]
    assert "Replacement code" in props["replace"]["description"]
