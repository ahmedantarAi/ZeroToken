"""VRAM-aware model-affinity topological scheduler for ExecutionPlan DAGs."""

from __future__ import annotations

from collections import defaultdict

import httpx
from pydantic import BaseModel, ConfigDict, Field

from zerotoken.local.ollama_client import OllamaClient
from zerotoken.local.registry import LocalModelRegistry
from zerotoken.schemas import ExecutionPlan, LocalModelInfo, SubTask


class ScheduledSubTask(BaseModel):
    """Single subtask annotated with its assigned local model and batch index."""

    model_config = ConfigDict(extra="forbid")

    subtask: SubTask
    assigned_model: str
    batch_index: int = Field(ge=0)


class ExecutionBatch(BaseModel):
    """Contiguous group of subtasks executed on the same local Ollama model."""

    model_config = ConfigDict(extra="forbid")

    batch_index: int = Field(ge=0)
    model_name: str
    subtasks: list[SubTask]


class ScheduleResult(BaseModel):
    """Topologically valid execution schedule minimizing VRAM model swaps."""

    model_config = ConfigDict(extra="forbid")

    ordered: list[ScheduledSubTask] = Field(default_factory=list)
    batches: list[ExecutionBatch] = Field(default_factory=list)
    vram_swaps: int = Field(default=0, ge=0)
    initial_model: str | None = None


async def detect_initial_loaded_model(client: OllamaClient) -> str | None:
    """Query Ollama `/api/ps` to seed the scheduler's currently loaded model."""
    try:
        running = await client.list_running_models()
    except httpx.HTTPError:
        return None
    return running[0] if running else None


def schedule_plan(
    plan: ExecutionPlan,
    available_models: list[LocalModelInfo],
    initial_loaded_model: str | None = None,
) -> ScheduleResult:
    """Schedule an ExecutionPlan DAG using model-affinity topological sorting.

    When a model switch is unavoidable, selects the model with the largest ready
    cluster (breaking ties by earliest subtask appearance in the plan).
    """
    if not plan.subtasks:
        return ScheduleResult(
            ordered=[],
            batches=[],
            vram_swaps=0,
            initial_model=initial_loaded_model,
        )

    if not available_models:
        raise ValueError("available_models must not be empty when scheduling subtasks")

    subtasks_by_id: dict[str, SubTask] = {}
    plan_index: dict[str, int] = {}
    assigned_model_by_id: dict[str, str] = {}

    for idx, subtask in enumerate(plan.subtasks):
        subtasks_by_id[subtask.id] = subtask
        plan_index[subtask.id] = idx
        chosen = LocalModelRegistry.select_model(
            available_models,
            subtask.capability,
            loaded_model=initial_loaded_model,
        )
        if chosen is None:
            raise ValueError(f"Could not assign any local model for subtask {subtask.id!r}")
        assigned_model_by_id[subtask.id] = chosen.name

    indegree: dict[str, int] = {subtask.id: 0 for subtask in plan.subtasks}
    dependents: dict[str, list[str]] = {subtask.id: [] for subtask in plan.subtasks}
    for subtask in plan.subtasks:
        for dep_id in subtask.depends_on:
            if dep_id not in subtasks_by_id or dep_id == subtask.id:
                raise ValueError(
                    f"Scheduler deadlock/invalid dependency on subtask {subtask.id!r}: {dep_id!r}"
                )
            indegree[subtask.id] += 1
            dependents[dep_id].append(subtask.id)

    remaining: set[str] = set(subtasks_by_id)
    ready_ids: list[str] = sorted(
        (sid for sid, deg in indegree.items() if deg == 0),
        key=lambda sid: plan_index[sid],
    )

    ordered: list[ScheduledSubTask] = []
    batches: list[ExecutionBatch] = []
    current_model: str | None = initial_loaded_model
    prev_executed_model: str | None = None
    vram_swaps = 0

    while remaining:
        if not ready_ids:
            raise ValueError(
                "Scheduler deadlock: no ready subtask found with remaining unscheduled tasks"
            )

        matching_ready = (
            [sid for sid in ready_ids if assigned_model_by_id[sid] == current_model]
            if current_model is not None
            else []
        )

        if matching_ready:
            chosen_id = matching_ready[0]
        else:
            clusters: dict[str, list[str]] = defaultdict(list)
            for sid in ready_ids:
                clusters[assigned_model_by_id[sid]].append(sid)

            best_model = min(
                clusters,
                key=lambda model_name: (
                    -len(clusters[model_name]),
                    plan_index[clusters[model_name][0]],
                    model_name,
                ),
            )
            chosen_id = clusters[best_model][0]

        chosen_model = assigned_model_by_id[chosen_id]
        if prev_executed_model is not None and chosen_model != prev_executed_model:
            vram_swaps += 1

        if not batches or batches[-1].model_name != chosen_model:
            batches.append(
                ExecutionBatch(
                    batch_index=len(batches),
                    model_name=chosen_model,
                    subtasks=[],
                )
            )

        batch_idx = batches[-1].batch_index
        chosen_subtask = subtasks_by_id[chosen_id]
        batches[-1].subtasks.append(chosen_subtask)
        ordered.append(
            ScheduledSubTask(
                subtask=chosen_subtask,
                assigned_model=chosen_model,
                batch_index=batch_idx,
            )
        )

        remaining.remove(chosen_id)
        ready_ids.remove(chosen_id)
        prev_executed_model = chosen_model
        current_model = chosen_model

        for nxt in dependents[chosen_id]:
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                ready_ids.append(nxt)
        ready_ids.sort(key=lambda sid: plan_index[sid])

    return ScheduleResult(
        ordered=ordered,
        batches=batches,
        vram_swaps=vram_swaps,
        initial_model=initial_loaded_model,
    )
