"""Cold Plate Unclogging benchmark task (Task #14, Dual-arm FR3)."""

from faultbench_tasks.liquid_cooling.cold_plate_unclogging.cfg import (
    FlowPhysicsCfg,
    ResetRandomizationCfg,
    RubricCfg,
    TaskCfg,
    WorkcellPoseCfg,
)
from faultbench_tasks.liquid_cooling.cold_plate_unclogging.domain import (
    ChannelLane,
    DebrisVariant,
    EpisodeSpec,
    FlowTelemetry,
    SceneSnapshot,
    TaskPhase,
    infer_task_phase,
    sample_episode_spec,
)
from faultbench_tasks.liquid_cooling.cold_plate_unclogging.env import (
    ColdPlateUncloggingEnv,
)
from faultbench_tasks.liquid_cooling.cold_plate_unclogging.oracle import (
    DualFR3ColdPlateOraclePolicy,
    FailureMode,
    make_policy,
)
from faultbench_tasks.liquid_cooling.cold_plate_unclogging.rubric import (
    compute_modeled_flow,
    evaluate_rubric,
)

__all__ = [
    "ChannelLane",
    "ColdPlateUncloggingEnv",
    "DebrisVariant",
    "DualFR3ColdPlateOraclePolicy",
    "EpisodeSpec",
    "FailureMode",
    "FlowPhysicsCfg",
    "FlowTelemetry",
    "ResetRandomizationCfg",
    "RubricCfg",
    "SceneSnapshot",
    "TaskCfg",
    "TaskPhase",
    "WorkcellPoseCfg",
    "compute_modeled_flow",
    "evaluate_rubric",
    "infer_task_phase",
    "make_policy",
    "sample_episode_spec",
]
