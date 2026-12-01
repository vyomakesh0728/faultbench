"""Task #16: Damaged Connector Latch Repair (Single-arm FR3)."""

from faultbench_tasks.networking.damaged_connector_latch_repair.cfg import (
    LatchPhysicsCfg,
    ResetRandomizationCfg,
    RubricCfg,
    SimCfg,
    TaskCfg,
    WorkcellPoseCfg,
)
from faultbench_tasks.networking.damaged_connector_latch_repair.domain import (
    BodyPose,
    ConnectorType,
    EpisodeSpec,
    LatchDamageVariant,
    LatchTelemetry,
    PortSlot,
    SceneSnapshot,
    SpareLatchSlot,
    TaskPhase,
    infer_task_phase,
    sample_episode_spec,
)
from faultbench_tasks.networking.damaged_connector_latch_repair.env import (
    DamagedConnectorLatchRepairEnv,
)
from faultbench_tasks.networking.damaged_connector_latch_repair.oracle import (
    FailureMode,
    SingleFR3LatchRepairOracle,
    make_policy,
)
from faultbench_tasks.networking.damaged_connector_latch_repair.rubric import evaluate_rubric

__all__ = [
    "BodyPose",
    "ConnectorType",
    "DamagedConnectorLatchRepairEnv",
    "EpisodeSpec",
    "FailureMode",
    "LatchDamageVariant",
    "LatchPhysicsCfg",
    "LatchTelemetry",
    "PortSlot",
    "ResetRandomizationCfg",
    "RubricCfg",
    "SceneSnapshot",
    "SimCfg",
    "SingleFR3LatchRepairOracle",
    "SpareLatchSlot",
    "TaskCfg",
    "TaskPhase",
    "WorkcellPoseCfg",
    "evaluate_rubric",
    "infer_task_phase",
    "make_policy",
    "sample_episode_spec",
]
