"""Self-contained VRAM thermal pad replacement benchmark task (Task #2, P1)."""

from faultbench_tasks.gpu_thermal.vram_thermal_pad_replacement.cfg import (
    PeelPhysicsCfg,
    ResetRandomizationCfg,
    RubricCfg,
    SimCfg,
    TaskCfg,
    WorkcellPoseCfg,
)
from faultbench_tasks.gpu_thermal.vram_thermal_pad_replacement.domain import (
    BodyPose,
    DamageVariant,
    DropEvent,
    EpisodeSpec,
    GraspState,
    LinerFilmState,
    PadObservation,
    SafetyTelemetry,
    SceneSnapshot,
    StageAudit,
    TaskPhase,
    ThicknessSpec,
    TraySlotSpec,
    VramSiteSpec,
    infer_task_phase,
    sample_episode_spec,
)
from faultbench_tasks.gpu_thermal.vram_thermal_pad_replacement.env import (
    VramThermalPadReplacementEnv,
)
from faultbench_tasks.gpu_thermal.vram_thermal_pad_replacement.oracle import (
    DualFR3OraclePolicy,
    FailureMode,
    make_policy,
)
from faultbench_tasks.gpu_thermal.vram_thermal_pad_replacement.rubric import (
    evaluate_rubric,
)

__all__ = [
    "BodyPose",
    "DamageVariant",
    "DropEvent",
    "DualFR3OraclePolicy",
    "EpisodeSpec",
    "FailureMode",
    "GraspState",
    "LinerFilmState",
    "PadObservation",
    "PeelPhysicsCfg",
    "ResetRandomizationCfg",
    "RubricCfg",
    "SafetyTelemetry",
    "SceneSnapshot",
    "SimCfg",
    "StageAudit",
    "TaskCfg",
    "TaskPhase",
    "ThicknessSpec",
    "TraySlotSpec",
    "VramSiteSpec",
    "VramThermalPadReplacementEnv",
    "WorkcellPoseCfg",
    "evaluate_rubric",
    "infer_task_phase",
    "make_policy",
    "sample_episode_spec",
]
