"""Self-contained motherboard trace damage repair benchmark task (Task #7, P3)."""

from faultbench_tasks.pcb_repair.motherboard_trace_damage_repair.cfg import (
    ResetRandomizationCfg,
    RubricCfg,
    TaskCfg,
    WorkcellPoseCfg,
)
from faultbench_tasks.pcb_repair.motherboard_trace_damage_repair.domain import (
    BreakProfile,
    EpisodeSpec,
    SceneSnapshot,
    TraceLane,
    TraceTelemetry,
    sample_episode_spec,
)
from faultbench_tasks.pcb_repair.motherboard_trace_damage_repair.env import (
    MotherboardTraceDamageRepairEnv,
)
from faultbench_tasks.pcb_repair.motherboard_trace_damage_repair.oracle import (
    FailureMode,
    TraceRepairOraclePolicy,
    make_policy,
)
from faultbench_tasks.pcb_repair.motherboard_trace_damage_repair.rubric import (
    evaluate_rubric,
)

__all__ = [
    "BreakProfile",
    "EpisodeSpec",
    "FailureMode",
    "MotherboardTraceDamageRepairEnv",
    "ResetRandomizationCfg",
    "RubricCfg",
    "SceneSnapshot",
    "TaskCfg",
    "TraceLane",
    "TraceRepairOraclePolicy",
    "TraceTelemetry",
    "WorkcellPoseCfg",
    "evaluate_rubric",
    "make_policy",
    "sample_episode_spec",
]
