"""Self-contained GPU thermal paste replacement benchmark task (Task #1, P2)."""

from faultbench_tasks.gpu_thermal.thermal_paste_replacement.cfg import (
    PastePhysicsCfg,
    ResetRandomizationCfg,
    RubricCfg,
    SimCfg,
    TaskCfg,
    WorkcellPoseCfg,
)
from faultbench_tasks.gpu_thermal.thermal_paste_replacement.domain import (
    BodyPose,
    DispensePattern,
    DropEvent,
    EpisodeSpec,
    GraspState,
    PasteCondition,
    PasteGridState,
    SafetyTelemetry,
    SceneSnapshot,
    StageAudit,
    TaskPhase,
    infer_task_phase,
    sample_episode_spec,
)
from faultbench_tasks.gpu_thermal.thermal_paste_replacement.env import (
    ThermalPasteReplacementEnv,
)
from faultbench_tasks.gpu_thermal.thermal_paste_replacement.oracle import (
    FailureMode,
    SingleFR3ThermalPasteOracle,
    make_policy,
)
from faultbench_tasks.gpu_thermal.thermal_paste_replacement.rubric import (
    evaluate_rubric,
)

__all__ = [
    "BodyPose",
    "DispensePattern",
    "DropEvent",
    "EpisodeSpec",
    "FailureMode",
    "GraspState",
    "PasteCondition",
    "PasteGridState",
    "PastePhysicsCfg",
    "ResetRandomizationCfg",
    "RubricCfg",
    "SafetyTelemetry",
    "SceneSnapshot",
    "SimCfg",
    "SingleFR3ThermalPasteOracle",
    "StageAudit",
    "TaskCfg",
    "TaskPhase",
    "ThermalPasteReplacementEnv",
    "WorkcellPoseCfg",
    "evaluate_rubric",
    "infer_task_phase",
    "make_policy",
    "sample_episode_spec",
]
