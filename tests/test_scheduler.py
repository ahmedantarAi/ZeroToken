"""Offline unit tests for the VRAM-aware model-affinity topological scheduler."""

from __future__ import annotations

import httpx
import pytest

from zerotoken.local.ollama_client import OllamaClient
from zerotoken.local.scheduler import detect_initial_loaded_model, schedule_plan
from zerotoken.schemas import CapabilityTag, ExecutionPlan, LocalModelInfo, SubTask


def _models() -> list[LocalModelInfo]:
    return [
        LocalModelInfo(
            name="qwen2.5-coder:7b",
            size_bytes=4_500_000_000,
            capabilities=[CapabilityTag.CODING],
        ),
        LocalModelInfo(
            name="deepseek-r1:8b",
            size_bytes=4_900_000_000,
            capabilities=[CapabilityTag.REASONING],
        ),
        LocalModelInfo(
            name="phi4:latest",
            size_bytes=3_000_000_000,
            capabilities=[CapabilityTag.TESTS],
        ),
    ]


def test_scheduler_minimizes_vram_swaps_on_5_task_dag() -> None:
    """5-task multi-model DAG groups model runs without violating dependencies."""
    # Naive plan order alternates models: coding -> tests -> coding -> reasoning -> tests (4 swaps)
    # Optimal topological schedule groups by model affinity: <= 2 swaps.
    plan = ExecutionPlan(
        summary="5-task DAG",
        subtasks=[
            SubTask(
                id="t1",
                title="Core module",
                depends_on=[],
                capability=CapabilityTag.CODING,
                instructions="Write core",
            ),
            SubTask(
                id="t2",
                title="Test setup",
                depends_on=[],
                capability=CapabilityTag.TESTS,
                instructions="Write test fixtures",
            ),
            SubTask(
                id="t3",
                title="Feature module",
                depends_on=["t1"],
                capability=CapabilityTag.CODING,
                instructions="Write feature",
            ),
            SubTask(
                id="t4",
                title="Analyze edge cases",
                depends_on=["t1"],
                capability=CapabilityTag.REASONING,
                instructions="Review math",
            ),
            SubTask(
                id="t5",
                title="Feature tests",
                depends_on=["t3"],
                capability=CapabilityTag.TESTS,
                instructions="Test feature",
            ),
        ],
    )

    result = schedule_plan(plan, _models(), initial_loaded_model="qwen2.5-coder:7b")
    ordered_ids = [item.subtask.id for item in result.ordered]
    assert set(ordered_ids) == {"t1", "t2", "t3", "t4", "t5"}
    # Dependency constraints respected
    assert ordered_ids.index("t1") < ordered_ids.index("t3")
    assert ordered_ids.index("t1") < ordered_ids.index("t4")
    assert ordered_ids.index("t3") < ordered_ids.index("t5")
    # Starts on loaded qwen, finishes t1 and t3 before swapping
    assert ordered_ids[:2] == ["t1", "t3"]
    assert result.vram_swaps <= 2
    assert len(result.batches) == result.vram_swaps + 1


def test_scheduler_largest_ready_cluster_tie_break_and_single_model() -> None:
    """When cold-starting or swapping, scheduler picks the model with the largest ready cluster."""
    plan = ExecutionPlan(
        summary="Cluster tie-break",
        subtasks=[
            SubTask(
                id="r1",
                title="Reason",
                capability=CapabilityTag.REASONING,
                instructions="Plan",
            ),
            SubTask(
                id="c1",
                title="Code 1",
                capability=CapabilityTag.CODING,
                instructions="Code 1",
            ),
            SubTask(
                id="c2",
                title="Code 2",
                capability=CapabilityTag.CODING,
                instructions="Code 2",
            ),
        ],
    )

    res = schedule_plan(plan, _models(), initial_loaded_model=None)
    # Ready cluster: coding=2, reasoning=1 -> coding runs first (c1, c2), then r1 (1 swap)
    assert [s.subtask.id for s in res.ordered] == ["c1", "c2", "r1"]
    assert res.vram_swaps == 1

    single_model = [
        LocalModelInfo(
            name="llama3.2:3b",
            capabilities=list(CapabilityTag),
            is_fallback=True,
        )
    ]
    single_res = schedule_plan(plan, single_model)
    assert single_res.vram_swaps == 0
    assert len(single_res.batches) == 1


def test_scheduler_errors_on_empty_models_or_deadlock() -> None:
    """Scheduler raises clear ValueError when available_models is empty or DAG deadlocks."""
    plan = ExecutionPlan(
        summary="Single",
        subtasks=[
            SubTask(
                id="t1",
                title="T1",
                capability=CapabilityTag.CODING,
                instructions="Do",
            )
        ],
    )
    with pytest.raises(ValueError, match="available_models must not be empty"):
        schedule_plan(plan, [])

    # Bypass ExecutionPlan validator with model_construct to verify scheduler deadlock guard
    cyclic_plan = ExecutionPlan.model_construct(
        summary="Deadlock",
        subtasks=[
            SubTask(
                id="a",
                title="A",
                depends_on=["b"],
                capability=CapabilityTag.CODING,
                instructions="A",
            ),
            SubTask(
                id="b",
                title="B",
                depends_on=["a"],
                capability=CapabilityTag.CODING,
                instructions="B",
            ),
        ],
        global_verification_cmd=None,
    )
    with pytest.raises(ValueError, match="deadlock"):
        schedule_plan(cyclic_plan, _models())


async def test_detect_initial_loaded_model() -> None:
    """detect_initial_loaded_model reads /api/ps and degrades gracefully on errors."""
    ok_client = OllamaClient(
        transport=httpx.MockTransport(
            lambda req: httpx.Response(200, json={"models": [{"name": "phi4:latest"}]})
        )
    )
    assert await detect_initial_loaded_model(ok_client) == "phi4:latest"

    def _err(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("offline", request=req)

    err_client = OllamaClient(transport=httpx.MockTransport(_err))
    assert await detect_initial_loaded_model(err_client) is None
