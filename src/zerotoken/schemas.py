"""Strict Pydantic v2 data contracts for all ZeroToken subsystems."""

from __future__ import annotations

from collections import deque
from enum import IntEnum, StrEnum
from typing import Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator, model_validator


class ComplexityTier(IntEnum):
    """Adaptive routing tier determining local vs. supervisor involvement."""

    LOCAL_ONLY = 1
    SINGLE_CLI_HYBRID = 2
    DUAL_CLI_COUNCIL = 3


class CapabilityTag(StrEnum):
    """Specialist capability tags matched to local Ollama models."""

    CODING = "coding"
    REASONING = "reasoning"
    TESTS = "tests"
    DOCS = "docs"
    GENERAL = "general"


class CheckStatus(StrEnum):
    """Diagnostic check result status."""

    PASS = "pass"
    WARN = "warn"
    FAIL = "fail"


# ---------------------------------------------------------------------------
# LLM-facing schemas (extra="ignore" for resilient structured JSON parsing)
# ---------------------------------------------------------------------------


class ComplexityDecision(BaseModel):
    """Output of the 3-Tier Complexity Gate."""

    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    tier: ComplexityTier
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str
    candidate_files: list[str] = Field(
        default_factory=list,
        validation_alias=AliasChoices("candidate_files", "estimated_files"),
    )


class SubTask(BaseModel):
    """Single unit of work inside an ExecutionPlan DAG."""

    model_config = ConfigDict(extra="ignore")

    id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    depends_on: list[str] = Field(default_factory=list)
    target_files: list[str] = Field(default_factory=list)
    capability: CapabilityTag
    instructions: str = Field(min_length=1)
    acceptance_criteria: list[str] = Field(default_factory=list)
    verification_cmd: str | None = None


class ExecutionPlan(BaseModel):
    """Ordered DAG of subtasks produced by the Architect / Planner."""

    model_config = ConfigDict(extra="ignore")

    summary: str
    subtasks: list[SubTask]
    global_verification_cmd: str | None = None

    @model_validator(mode="after")
    def _validate_dag(self) -> ExecutionPlan:
        seen_ids: set[str] = set()
        for subtask in self.subtasks:
            if subtask.id in seen_ids:
                raise ValueError(f"Duplicate subtask id: {subtask.id!r}")
            seen_ids.add(subtask.id)

        indegree: dict[str, int] = {subtask.id: 0 for subtask in self.subtasks}
        dependents: dict[str, list[str]] = {subtask.id: [] for subtask in self.subtasks}

        for subtask in self.subtasks:
            for dep_id in subtask.depends_on:
                if dep_id == subtask.id:
                    raise ValueError(f"Subtask {subtask.id!r} cannot depend on itself")
                if dep_id not in seen_ids:
                    raise ValueError(
                        f"Subtask {subtask.id!r} references unknown dependency {dep_id!r}"
                    )
                indegree[subtask.id] += 1
                dependents[dep_id].append(subtask.id)

        queue: deque[str] = deque(sid for sid, deg in indegree.items() if deg == 0)
        visited = 0
        while queue:
            current = queue.popleft()
            visited += 1
            for nxt in dependents[current]:
                indegree[nxt] -= 1
                if indegree[nxt] == 0:
                    queue.append(nxt)

        if visited != len(self.subtasks):
            raise ValueError("ExecutionPlan subtask dependencies contain a cycle")

        return self


class CritiqueIssue(BaseModel):
    """Actionable issue raised by the Adversarial Critic against a plan."""

    model_config = ConfigDict(extra="ignore")

    severity: Literal["blocking", "warning"]
    target_subtask_id: str | None = None
    description: str
    evidence_or_risk: str
    suggested_fix: str


class PlanCritique(BaseModel):
    """Adversarial Critic evaluation of an ExecutionPlan."""

    model_config = ConfigDict(extra="ignore")

    approved: bool
    issues: list[CritiqueIssue] = Field(default_factory=list)
    overall_assessment: str


class SearchReplaceBlock(BaseModel):
    """Structured file modification block emitted by local worker models."""

    model_config = ConfigDict(extra="ignore")

    file_path: str = Field(
        min_length=1,
        description="Relative path to the target file inside the repository (e.g. 'src/calc.py').",
    )
    action: Literal["edit", "create", "delete"] = Field(
        description=(
            "Operation type: 'edit' to modify existing lines, "
            "'create' for a new file, or 'delete' to remove a file."
        ),
    )
    search: str | None = Field(
        default=None,
        description=(
            "REQUIRED when action == 'edit': exact existing code lines from the file to replace "
            "(must be non-empty, verbatim without any 'L<num>: ' line-number prefixes). "
            "Omit or set null for 'create' and 'delete'."
        ),
    )
    replace: str = Field(
        default="",
        description=(
            "Replacement code lines (without 'L<num>: ' prefixes) for 'edit', "
            "full file contents for 'create', or empty string '' for 'delete'."
        ),
    )

    @model_validator(mode="after")
    def _validate_action_fields(self) -> SearchReplaceBlock:
        if self.action == "edit" and not self.search:
            raise ValueError("search must be a non-empty string when action is 'edit'")
        return self


class WorkerOutput(BaseModel):
    """Structured output returned by a local specialist worker."""

    model_config = ConfigDict(extra="ignore")

    edits: list[SearchReplaceBlock] = Field(default_factory=list)
    notes: str = ""


class ReviewIssue(BaseModel):
    """Issue identified during Supervisor evidence-based diff review."""

    model_config = ConfigDict(extra="ignore")

    severity: Literal["blocking", "nit"]
    file_path: str
    line_hint: str | None = None
    problem: str
    suggested_fix: str


class DiffReview(BaseModel):
    """Supervisor review of the verified git diff."""

    model_config = ConfigDict(extra="ignore")

    approved: bool
    issues: list[ReviewIssue] = Field(default_factory=list)


class EvidenceRebuttal(BaseModel):
    """Evidence-backed pushback from the local model against a ReviewIssue."""

    model_config = ConfigDict(extra="ignore")

    issue_index: int = Field(ge=0)
    accepted: bool
    evidence_quote: str
    explanation: str


ReviewStatus = Literal["skipped", "approved", "approved_after_fixes", "conflict", "error"]


class EscalationBundle(BaseModel):
    """Compact handoff sent to the Supervisor after local retries exhaust (nothing else)."""

    model_config = ConfigDict(extra="forbid")

    subtask: SubTask
    compact_diff: str = ""
    last_error_trace: str = ""
    local_attempts_summary: list[str] = Field(default_factory=list)
    ancestor_target_files: list[str] = Field(default_factory=list)
    ancestor_context: str = ""


class EscalationFixHint(BaseModel):
    """Targeted diagnosis and fix hint returned by the Supervisor CLI on escalation."""

    model_config = ConfigDict(extra="ignore")

    diagnosis: str
    fix_instructions: str
    suggested_edits: list[SearchReplaceBlock] = Field(default_factory=list)

    @field_validator("suggested_edits", mode="before")
    @classmethod
    def _coerce_null_suggested_edits(cls, value: object) -> object:
        return [] if value is None else value


# ---------------------------------------------------------------------------
# Internal & diagnostic schemas (extra="forbid" for strict internal safety)
# ---------------------------------------------------------------------------


class VerificationResult(BaseModel):
    """Result of the deterministic local syntax/lint/test verification gate."""

    model_config = ConfigDict(extra="forbid")

    passed: bool
    syntax_ok: bool
    lint_ok: bool
    tests_ok: bool
    error_summary: str = ""
    raw_output_tail: str = ""
    duration_sec: float = Field(ge=0.0)


class RunSummary(BaseModel):
    """End-of-run telemetry summary persisted in SQLite and shown in stats."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    tier: ComplexityTier
    passed: bool
    cloud_calls: int = Field(ge=0)
    local_calls: int = Field(ge=0)
    est_cloud_tokens: int = Field(ge=0)
    local_tokens: int = Field(ge=0)
    est_cloud_savings_pct: float
    vram_swaps: int = Field(ge=0)
    duration_sec: float = Field(ge=0.0)
    escalations: int = Field(default=0, ge=0)
    review_outcome: ReviewStatus = "skipped"
    trajectories_exported: int = Field(default=0, ge=0)


class CLICallMetrics(BaseModel):
    """Latency and token usage recorded for a single Supervisor CLI call."""

    model_config = ConfigDict(extra="forbid")

    cli_name: str
    latency_sec: float = Field(ge=0.0)
    est_input_tokens: int = Field(ge=0)
    est_output_tokens: int = Field(ge=0)
    return_code: int
    retries: int = Field(default=0, ge=0)
    token_source: Literal["cli_reported", "input_only_estimate"] = "input_only_estimate"


class CLIProbeResult(BaseModel):
    """Result of probing a local CLI binary via Windows-safe resolution."""

    model_config = ConfigDict(extra="forbid")

    name: str
    executable_path: str | None = None
    available: bool = False
    version: str | None = None
    error: str | None = None


class LocalModelInfo(BaseModel):
    """Discovered local Ollama model metadata and matched capabilities."""

    model_config = ConfigDict(extra="forbid")

    name: str
    size_bytes: int = Field(default=0, ge=0)
    parameter_size: str | None = None
    quantization_level: str | None = None
    context_length: int | None = None
    capabilities: list[CapabilityTag] = Field(default_factory=list)
    is_fallback: bool = False


class DiagnosticItem(BaseModel):
    """Single row in the `zt doctor` diagnostic report."""

    model_config = ConfigDict(extra="forbid")

    category: str
    name: str
    status: CheckStatus
    detail: str
    remediation: str | None = None
    required: bool = True


class DoctorReport(BaseModel):
    """Full diagnostic report collected by `zt doctor`."""

    model_config = ConfigDict(extra="forbid")

    items: list[DiagnosticItem] = Field(default_factory=list)

    @property
    def all_required_passed(self) -> bool:
        """True when no required diagnostic item has FAIL status."""
        return all(item.status != CheckStatus.FAIL for item in self.items if item.required)

    @property
    def strict_passed(self) -> bool:
        """True when every required diagnostic item has PASS status."""
        return all(item.status == CheckStatus.PASS for item in self.items if item.required)

    @property
    def has_warnings(self) -> bool:
        """True when any diagnostic item has WARN status."""
        return any(item.status == CheckStatus.WARN for item in self.items)
