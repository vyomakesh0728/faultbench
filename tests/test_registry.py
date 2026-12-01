"""Tests for the 20-task FaultBench specification registry and unified factories."""

from __future__ import annotations

import pytest

from faultbench.core.env import NewtonTaskEnv
from faultbench.core.types import TaskPriority, TaskStatus
from faultbench_tasks.registry import (
    TASK_REGISTRY,
    get_task_meta,
    list_task_policies,
    list_tasks,
    make_env,
    make_task,
    make_task_policy,
)


def test_registry_matches_20_task_spec() -> None:
    all_tasks = list_tasks()
    assert len(all_tasks) == 20
    assert len(TASK_REGISTRY) == 20

    domains = {t.domain for t in all_tasks}
    assert len(domains) == 6

    implemented = list_tasks(status=TaskStatus.IMPLEMENTED)
    planned = list_tasks(status=TaskStatus.PLANNED)
    assert len(implemented) == 20
    assert len(planned) == 0

    vram_meta = get_task_meta("gpu_thermal/vram_thermal_pad_replacement")
    assert vram_meta.priority == TaskPriority.P1
    assert vram_meta.robot_config == "Dual-arm FR3"


def test_every_task_resolves_via_make_task_and_policy_factory() -> None:
    for meta in list_tasks():
        env = make_task(meta.task_id)
        assert isinstance(env, NewtonTaskEnv)
        assert env.task_id == meta.task_id

        policies = list_task_policies(meta.task_id)
        assert "oracle" in policies
        assert len(policies) >= 2

        oracle = make_task_policy(meta.task_id, "oracle")
        assert callable(getattr(oracle, "reset", None))
        assert callable(getattr(oracle, "act", None))


def test_make_env_alias_and_unknown_task_id() -> None:
    env = make_env("gpu_thermal/vram_thermal_pad_replacement")
    assert env.task_id == "gpu_thermal/vram_thermal_pad_replacement"

    with pytest.raises(KeyError):
        make_task("nonexistent/task_id")

    with pytest.raises(KeyError):
        make_task_policy("nonexistent/task_id", "oracle")
