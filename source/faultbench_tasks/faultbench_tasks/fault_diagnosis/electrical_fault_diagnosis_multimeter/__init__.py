"""Self-contained electrical fault diagnosis using multimeter probes task (Task #19, P1)."""

from faultbench_tasks.fault_diagnosis.electrical_fault_diagnosis_multimeter.cfg import (
    ResetRandomizationCfg,
    RubricCfg,
    SimCfg,
    TaskCfg,
    WorkcellPoseCfg,
)
from faultbench_tasks.fault_diagnosis.electrical_fault_diagnosis_multimeter.domain import (
    BodyPose,
    ElectricalFaultType,
    ElectricalTelemetry,
    EpisodeSpec,
    ProbeAudit,
    SceneSnapshot,
    TaskPhase,
    TestPointSpec,
    VoltageRail,
    infer_task_phase,
    sample_episode_spec,
)
from faultbench_tasks.fault_diagnosis.electrical_fault_diagnosis_multimeter.env import (
    ElectricalFaultDiagnosisEnv,
)
from faultbench_tasks.fault_diagnosis.electrical_fault_diagnosis_multimeter.oracle import (
    FailureMode,
    MultimeterDiagnosisOraclePolicy,
    make_policy,
)
from faultbench_tasks.fault_diagnosis.electrical_fault_diagnosis_multimeter.rubric import (
    evaluate_rubric,
)

__all__ = [
    "BodyPose",
    "ElectricalFaultDiagnosisEnv",
    "ElectricalFaultType",
    "ElectricalTelemetry",
    "EpisodeSpec",
    "FailureMode",
    "MultimeterDiagnosisOraclePolicy",
    "ProbeAudit",
    "ResetRandomizationCfg",
    "RubricCfg",
    "SceneSnapshot",
    "SimCfg",
    "TaskCfg",
    "TaskPhase",
    "TestPointSpec",
    "VoltageRail",
    "WorkcellPoseCfg",
    "evaluate_rubric",
    "infer_task_phase",
    "make_policy",
    "sample_episode_spec",
]
