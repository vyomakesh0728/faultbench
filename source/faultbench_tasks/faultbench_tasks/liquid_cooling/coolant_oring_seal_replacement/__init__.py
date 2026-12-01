"""Coolant O-Ring Seal Replacement benchmark task (Task #13, Dual-arm FR3)."""

from faultbench_tasks.liquid_cooling.coolant_oring_seal_replacement.cfg import (
    ResetRandomizationCfg,
    RubricCfg,
    SealPhysicsCfg,
    TaskCfg,
    WorkcellPoseCfg,
)
from faultbench_tasks.liquid_cooling.coolant_oring_seal_replacement.domain import (
    EpisodeSpec,
    PortSpec,
    SafetyTelemetry,
    SceneSnapshot,
    SealDamageVariant,
    SealObservation,
    SealSpec,
    TaskPhase,
    TraySlotSpec,
    infer_task_phase,
    sample_episode_spec,
)
from faultbench_tasks.liquid_cooling.coolant_oring_seal_replacement.env import (
    CoolantOringSealReplacementEnv,
)
from faultbench_tasks.liquid_cooling.coolant_oring_seal_replacement.oracle import (
    DualFR3OringOraclePolicy,
    FailureMode,
    make_policy,
)
from faultbench_tasks.liquid_cooling.coolant_oring_seal_replacement.rubric import (
    compute_modeled_pressure_test,
    evaluate_rubric,
)

__all__ = [
    "CoolantOringSealReplacementEnv",
    "DualFR3OringOraclePolicy",
    "EpisodeSpec",
    "FailureMode",
    "PortSpec",
    "ResetRandomizationCfg",
    "RubricCfg",
    "SafetyTelemetry",
    "SceneSnapshot",
    "SealDamageVariant",
    "SealObservation",
    "SealPhysicsCfg",
    "SealSpec",
    "TaskCfg",
    "TaskPhase",
    "TraySlotSpec",
    "WorkcellPoseCfg",
    "compute_modeled_pressure_test",
    "evaluate_rubric",
    "infer_task_phase",
    "make_policy",
    "sample_episode_spec",
]
