"""FaultBench task packages and 20-task benchmark registry."""

from faultbench_tasks.registry import (
    TASK_REGISTRY,
    get_task_meta,
    list_task_policies,
    list_tasks,
    make_env,
    make_task,
    make_task_policy,
)

__all__ = [
    "TASK_REGISTRY",
    "get_task_meta",
    "list_task_policies",
    "list_tasks",
    "make_env",
    "make_task",
    "make_task_policy",
]
