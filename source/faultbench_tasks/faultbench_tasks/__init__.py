"""FaultBench task packages and 20-task benchmark registry."""

from faultbench_tasks.registry import (
    TASK_REGISTRY,
    get_task_meta,
    list_tasks,
    make_env,
)

__all__ = [
    "TASK_REGISTRY",
    "get_task_meta",
    "list_tasks",
    "make_env",
]
