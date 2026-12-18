"""Prompt templates for Architect, Adversarial Critic, and plan repair roles."""

from __future__ import annotations

from zerotoken.context.skeleton import RepoSkeleton
from zerotoken.schemas import CapabilityTag, ExecutionPlan, PlanCritique


def _format_capabilities(available_capabilities: list[CapabilityTag]) -> str:
    caps = sorted({str(c) for c in available_capabilities}) or [str(CapabilityTag.GENERAL)]
    return ", ".join(caps)


def _format_repo_files(repo_files: list[str], limit: int = 120) -> str:
    if not repo_files:
        return "(none)"
    shown = repo_files[:limit]
    extra = f"\n... (+{len(repo_files) - limit} more)" if len(repo_files) > limit else ""
    return "\n".join(f"- {path}" for path in shown) + extra


def build_architect_prompts(
    task: str,
    skeleton: RepoSkeleton,
    available_capabilities: list[CapabilityTag],
    repo_files: list[str],
) -> tuple[str, str]:
    """Build `(system_prompt, user_prompt)` for the Supervisor Architect."""
    caps_str = _format_capabilities(available_capabilities)
    system_prompt = (
        "You are the Lead Software Architect planning work for small local 7B coding models.\n"
        "Strict planning rules:\n"
        "1. Target 1 file per SubTask whenever possible so local workers get focused slices.\n"
        "2. Write concrete, step-by-step instructions naming exact functions, classes, and "
        "behaviors suitable for a 7B coding model.\n"
        "3. Never invent file paths or functions unless that SubTask explicitly creates them.\n"
        "4. Assign each SubTask.capability ONLY from the installed local capabilities: "
        f"[{caps_str}].\n"
        "5. Reuse existing safe test commands (e.g. 'pytest -q' or null to auto-detect). "
        "NEVER use shell operators (&&, ||, ;, |, >) or `python -c` in verification_cmd.\n"
        "6. Keep subtask IDs unique and `depends_on` strictly acyclic; for coupled multi-file "
        "changes, declare ordering via `depends_on` and list accurate `target_files` per subtask "
        "(intermediate subtasks run syntax+lint only until downstream sink subtasks run tests).\n"
        "7. Return ONLY valid JSON matching the ExecutionPlan schema."
    )
    user_prompt = (
        f"## User Task\n{task.strip()}\n\n"
        f"## Available Local Capabilities\n{caps_str}\n\n"
        f"## Repository Files\n{_format_repo_files(repo_files)}\n\n"
        f"## Compressed Repository Skeleton\n{skeleton.rendered}\n"
    )
    return system_prompt, user_prompt


def build_critic_prompts(
    task: str,
    skeleton: RepoSkeleton,
    plan: ExecutionPlan,
    available_capabilities: list[CapabilityTag],
) -> tuple[str, str]:
    """Build stateless `(system_prompt, user_prompt)` for the Adversarial Critic."""
    caps_str = _format_capabilities(available_capabilities)
    system_prompt = (
        "You are an independent, skeptical Adversarial Plan Critic.\n"
        "Evaluate the proposed ExecutionPlan against the User Task and Repository Skeleton.\n"
        "Focus ONLY on concrete defects: missing subtasks, wrong file paths, broken DAG "
        "dependencies, missing edge cases or tests, unsafe commands, or unassigned capabilities.\n"
        "Rules:\n"
        "- Mark real defects that would cause failure as severity='blocking' with concrete "
        "evidence_or_risk and suggested_fix.\n"
        "- Mark minor stylistic suggestions as severity='warning'.\n"
        "- If the plan is sound and has zero blocking issues, set approved=true.\n"
        "- Return ONLY valid JSON matching the PlanCritique schema."
    )
    user_prompt = (
        f"## User Task\n{task.strip()}\n\n"
        f"## Available Local Capabilities\n{caps_str}\n\n"
        f"## Proposed ExecutionPlan\n{plan.model_dump_json(indent=2)}\n\n"
        f"## Compressed Repository Skeleton\n{skeleton.rendered}\n"
    )
    return system_prompt, user_prompt


def build_revision_prompts(
    task: str,
    skeleton: RepoSkeleton,
    previous_plan: ExecutionPlan,
    critique: PlanCritique,
    available_capabilities: list[CapabilityTag],
) -> tuple[str, str]:
    """Build `(system_prompt, user_prompt)` for Architect plan revision after critique."""
    caps_str = _format_capabilities(available_capabilities)
    system_prompt = (
        "You are the Lead Software Architect revising your ExecutionPlan to address every "
        "blocking issue raised by the Adversarial Critic.\n"
        f"Installed local capabilities: [{caps_str}].\n"
        "Keep subtasks focused (1 file per subtask where possible), safe, and acyclic. "
        "Return ONLY valid JSON matching the complete ExecutionPlan schema."
    )
    user_prompt = (
        f"## User Task\n{task.strip()}\n\n"
        f"## Previous ExecutionPlan\n{previous_plan.model_dump_json(indent=2)}\n\n"
        f"## Adversarial Critique\n{critique.model_dump_json(indent=2)}\n\n"
        f"## Compressed Repository Skeleton\n{skeleton.rendered}\n"
    )
    return system_prompt, user_prompt


def build_plan_security_repair_prompts(
    task: str,
    skeleton: RepoSkeleton,
    invalid_plan: ExecutionPlan,
    violations: list[str],
    available_capabilities: list[CapabilityTag],
) -> tuple[str, str]:
    """Build `(system_prompt, user_prompt)` to repair plan security/schema violations."""
    caps_str = _format_capabilities(available_capabilities)
    violations_text = "\n".join(f"- {v}" for v in violations)
    system_prompt = (
        "You are the Lead Software Architect repairing an ExecutionPlan that violated "
        "repository safety or command allowlist rules.\n"
        f"Installed local capabilities: [{caps_str}].\n"
        "Target paths must stay strictly inside the repo (never .git/, .zerotoken/, or '..').\n"
        "verification_cmd must be null or a safe allowlisted test runner without shell operators.\n"
        "Return ONLY valid JSON matching the ExecutionPlan schema."
    )
    user_prompt = (
        f"## User Task\n{task.strip()}\n\n"
        f"## Security / Validation Violations to Fix\n{violations_text}\n\n"
        f"## Rejected ExecutionPlan\n{invalid_plan.model_dump_json(indent=2)}\n\n"
        f"## Compressed Repository Skeleton\n{skeleton.rendered}\n"
    )
    return system_prompt, user_prompt
