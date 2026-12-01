"""Task #18: Optical Fiber Inspection & Scratch Detection (Single-arm FR3)."""

from faultbench_tasks.networking.optical_fiber_inspection_scratch_detection.cfg import (
    OpticsCfg,
    ResetRandomizationCfg,
    RubricCfg,
    SimCfg,
    TaskCfg,
    WorkcellPoseCfg,
)
from faultbench_tasks.networking.optical_fiber_inspection_scratch_detection.domain import (
    BodyPose,
    ConsoleButtonSpec,
    DefectClass,
    EpisodeSpec,
    FerrulePortSpec,
    FiberConnectorType,
    InspectionTelemetry,
    SceneSnapshot,
    TaskPhase,
    infer_task_phase,
    sample_episode_spec,
)
from faultbench_tasks.networking.optical_fiber_inspection_scratch_detection.env import (
    OpticalFiberInspectionEnv,
)
from faultbench_tasks.networking.optical_fiber_inspection_scratch_detection.oracle import (
    FailureMode,
    SingleFR3FiberInspectionOracle,
    make_policy,
)
from faultbench_tasks.networking.optical_fiber_inspection_scratch_detection.rubric import (
    evaluate_rubric,
)

__all__ = [
    "BodyPose",
    "ConsoleButtonSpec",
    "DefectClass",
    "EpisodeSpec",
    "FailureMode",
    "FerrulePortSpec",
    "FiberConnectorType",
    "InspectionTelemetry",
    "OpticalFiberInspectionEnv",
    "OpticsCfg",
    "ResetRandomizationCfg",
    "RubricCfg",
    "SceneSnapshot",
    "SimCfg",
    "SingleFR3FiberInspectionOracle",
    "TaskCfg",
    "TaskPhase",
    "WorkcellPoseCfg",
    "evaluate_rubric",
    "infer_task_phase",
    "make_policy",
    "sample_episode_spec",
]
