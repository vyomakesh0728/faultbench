"""Core domain contracts, base environment interface, seeding, and deterministic replay."""

from faultbench.core.env import NewtonTaskEnv
from faultbench.core.replay import (
    ReplayFrame,
    ReplayTrace,
    compute_trace_digest,
    replay_trace,
    run_rollout,
)
from faultbench.core.seeding import SeededRNG
from faultbench.core.types import (
    DualArmCommand,
    RolloutResult,
    RubricCriterion,
    RubricReport,
    TaskMeta,
    TaskPriority,
    TaskStatus,
)

__all__ = [
    "DualArmCommand",
    "NewtonTaskEnv",
    "ReplayFrame",
    "ReplayTrace",
    "RolloutResult",
    "RubricCriterion",
    "RubricReport",
    "SeededRNG",
    "TaskMeta",
    "TaskPriority",
    "TaskStatus",
    "compute_trace_digest",
    "replay_trace",
    "run_rollout",
]
