"""Self-contained capacitor replacement & microsoldering benchmark task (Task #5, P3)."""

from faultbench_tasks.pcb_repair.capacitor_replacement_microsoldering.cfg import (
    ResetRandomizationCfg,
    RubricCfg,
    TaskCfg,
    WorkcellPoseCfg,
)
from faultbench_tasks.pcb_repair.capacitor_replacement_microsoldering.domain import (
    CapacitorRating,
    CapObservation,
    CapSiteId,
    EpisodeSpec,
    SceneSnapshot,
    SolderTelemetry,
    TrayCapSlot,
    sample_episode_spec,
)
from faultbench_tasks.pcb_repair.capacitor_replacement_microsoldering.env import (
    CapacitorReplacementMicrosolderingEnv,
)
from faultbench_tasks.pcb_repair.capacitor_replacement_microsoldering.oracle import (
    CapacitorRepairOraclePolicy,
    FailureMode,
    make_policy,
)
from faultbench_tasks.pcb_repair.capacitor_replacement_microsoldering.rubric import (
    evaluate_rubric,
)

__all__ = [
    "CapObservation",
    "CapSiteId",
    "CapacitorRating",
    "CapacitorRepairOraclePolicy",
    "CapacitorReplacementMicrosolderingEnv",
    "EpisodeSpec",
    "FailureMode",
    "ResetRandomizationCfg",
    "RubricCfg",
    "SceneSnapshot",
    "SolderTelemetry",
    "TaskCfg",
    "TrayCapSlot",
    "WorkcellPoseCfg",
    "evaluate_rubric",
    "make_policy",
    "sample_episode_spec",
]
