"""Self-contained GPU heatsink fin straightening benchmark task (Task #3, P3)."""

from faultbench_tasks.gpu_thermal.heatsink_fin_straightening.cfg import (
    FinPhysicsCfg,
    ResetRandomizationCfg,
    RubricCfg,
    SimCfg,
    TaskCfg,
    WorkcellPoseCfg,
)
from faultbench_tasks.gpu_thermal.heatsink_fin_straightening.domain import (
    BendDirection,
    BendSeverity,
    BodyPose,
    DropEvent,
    EpisodeSpec,
    FinObservation,
    GraspState,
    SafetyTelemetry,
    SceneSnapshot,
    StageAudit,
    TaskPhase,
    infer_task_phase,
    sample_episode_spec,
)
from faultbench_tasks.gpu_thermal.heatsink_fin_straightening.env import (
    HeatsinkFinStraighteningEnv,
)
from faultbench_tasks.gpu_thermal.heatsink_fin_straightening.oracle import (
    FailureMode,
    SingleFR3HeatsinkOracle,
    make_policy,
)
from faultbench_tasks.gpu_thermal.heatsink_fin_straightening.rubric import (
    evaluate_rubric,
)

__all__ = [
    "BendDirection",
    "BendSeverity",
    "BodyPose",
    "DropEvent",
    "EpisodeSpec",
    "FailureMode",
    "FinObservation",
    "FinPhysicsCfg",
    "GraspState",
    "HeatsinkFinStraighteningEnv",
    "ResetRandomizationCfg",
    "RubricCfg",
    "SafetyTelemetry",
    "SceneSnapshot",
    "SimCfg",
    "SingleFR3HeatsinkOracle",
    "StageAudit",
    "TaskCfg",
    "TaskPhase",
    "WorkcellPoseCfg",
    "evaluate_rubric",
    "infer_task_phase",
    "make_policy",
    "sample_episode_spec",
]
