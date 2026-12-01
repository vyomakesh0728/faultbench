"""Self-contained multi-fault server diagnosis and restoration task (Task #20, P3)."""

from faultbench_tasks.fault_diagnosis.multi_fault_server_diagnosis_restoration.cfg import (
    ResetRandomizationCfg,
    RubricCfg,
    SimCfg,
    TaskCfg,
    WorkcellPoseCfg,
)
from faultbench_tasks.fault_diagnosis.multi_fault_server_diagnosis_restoration.domain import (
    BodyPose,
    EpisodeSpec,
    FaultPair,
    SceneSnapshot,
    ServerDiagnosticsTelemetry,
    TaskPhase,
    infer_task_phase,
    sample_episode_spec,
)
from faultbench_tasks.fault_diagnosis.multi_fault_server_diagnosis_restoration.env import (
    MultiFaultServerRestorationEnv,
)
from faultbench_tasks.fault_diagnosis.multi_fault_server_diagnosis_restoration.oracle import (
    FailureMode,
    ServerRestorationOraclePolicy,
    make_policy,
)
from faultbench_tasks.fault_diagnosis.multi_fault_server_diagnosis_restoration.rubric import (
    evaluate_rubric,
    evaluate_subsystem_health,
)

__all__ = [
    "BodyPose",
    "EpisodeSpec",
    "FailureMode",
    "FaultPair",
    "MultiFaultServerRestorationEnv",
    "ResetRandomizationCfg",
    "RubricCfg",
    "SceneSnapshot",
    "ServerDiagnosticsTelemetry",
    "ServerRestorationOraclePolicy",
    "SimCfg",
    "TaskCfg",
    "TaskPhase",
    "WorkcellPoseCfg",
    "evaluate_rubric",
    "evaluate_subsystem_health",
    "infer_task_phase",
    "make_policy",
    "sample_episode_spec",
]
