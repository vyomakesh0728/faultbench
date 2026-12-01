"""Task #17: Damaged Cable Retermination & Crimping (Dual-arm FR3)."""

from faultbench_tasks.networking.damaged_cable_retermination_crimping.cfg import (
    CablePhysicsCfg,
    ResetRandomizationCfg,
    RubricCfg,
    SimCfg,
    TaskCfg,
    WorkcellPoseCfg,
)
from faultbench_tasks.networking.damaged_cable_retermination_crimping.domain import (
    BodyPose,
    CableDamageVariant,
    CableGauge,
    CableTelemetry,
    EpisodeSpec,
    PinoutStandard,
    PlugSlotSpec,
    SceneSnapshot,
    TaskPhase,
    compute_modeled_pull_strength_n,
    infer_task_phase,
    sample_episode_spec,
)
from faultbench_tasks.networking.damaged_cable_retermination_crimping.env import (
    DamagedCableReterminationCrimpingEnv,
)
from faultbench_tasks.networking.damaged_cable_retermination_crimping.oracle import (
    DualFR3CableCrimpOracle,
    FailureMode,
    make_policy,
)
from faultbench_tasks.networking.damaged_cable_retermination_crimping.rubric import evaluate_rubric

__all__ = [
    "BodyPose",
    "CableDamageVariant",
    "CableGauge",
    "CablePhysicsCfg",
    "CableTelemetry",
    "DamagedCableReterminationCrimpingEnv",
    "DualFR3CableCrimpOracle",
    "EpisodeSpec",
    "FailureMode",
    "PinoutStandard",
    "PlugSlotSpec",
    "ResetRandomizationCfg",
    "RubricCfg",
    "SceneSnapshot",
    "SimCfg",
    "TaskCfg",
    "TaskPhase",
    "WorkcellPoseCfg",
    "compute_modeled_pull_strength_n",
    "evaluate_rubric",
    "infer_task_phase",
    "make_policy",
    "sample_episode_spec",
]
