"""Tests for the 20-task FaultBench specification registry."""

from __future__ import annotations

import pytest

from faultbench.core.types import TaskPriority, TaskStatus
from faultbench_tasks.registry import TASK_REGISTRY, get_task_meta, list_tasks, make_env


def test_registry_matches_20_task_spec() -> None:
    all_tasks = list_tasks()
    assert len(all_tasks) == 20
    assert len(TASK_REGISTRY) == 20

    domains = {t.domain for t in all_tasks}
    assert len(domains) == 6

    implemented = list_tasks(status=TaskStatus.IMPLEMENTED)
    planned = list_tasks(status=TaskStatus.PLANNED)
    assert [t.task_id for t in implemented] == ["gpu_thermal/vram_thermal_pad_replacement"]
    assert len(planned) == 19

    vram_meta = get_task_meta("gpu_thermal/vram_thermal_pad_replacement")
    assert vram_meta.priority == TaskPriority.P1
    assert vram_meta.robot_config == "Dual-arm FR3"


def test_planned_tasks_raise_not_implemented() -> None:
    for meta in list_tasks(status=TaskStatus.PLANNED):
        with pytest.raises(NotImplementedError):
            make_env(meta.task_id)
