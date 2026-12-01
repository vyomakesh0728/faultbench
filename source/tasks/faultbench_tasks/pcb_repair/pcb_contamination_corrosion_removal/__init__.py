"""Self-contained PCB contamination & corrosion removal benchmark task (Task #6, P2)."""

from faultbench_tasks.pcb_repair.pcb_contamination_corrosion_removal.cfg import (
    ResetRandomizationCfg,
    RubricCfg,
    TaskCfg,
    WorkcellPoseCfg,
)
from faultbench_tasks.pcb_repair.pcb_contamination_corrosion_removal.domain import (
    CleaningTelemetry,
    ContaminationType,
    ContaminationZone,
    EpisodeSpec,
    SceneSnapshot,
    sample_episode_spec,
)
from faultbench_tasks.pcb_repair.pcb_contamination_corrosion_removal.env import (
    PcbContaminationCorrosionRemovalEnv,
)
from faultbench_tasks.pcb_repair.pcb_contamination_corrosion_removal.oracle import (
    CorrosionRemovalOraclePolicy,
    FailureMode,
    make_policy,
)
from faultbench_tasks.pcb_repair.pcb_contamination_corrosion_removal.rubric import (
    evaluate_rubric,
)

__all__ = [
    "CleaningTelemetry",
    "ContaminationType",
    "ContaminationZone",
    "CorrosionRemovalOraclePolicy",
    "EpisodeSpec",
    "FailureMode",
    "PcbContaminationCorrosionRemovalEnv",
    "ResetRandomizationCfg",
    "RubricCfg",
    "SceneSnapshot",
    "TaskCfg",
    "WorkcellPoseCfg",
    "evaluate_rubric",
    "make_policy",
    "sample_episode_spec",
]
