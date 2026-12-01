"""Self-contained GPU PCB warpage inspection benchmark task (Task #8, P1)."""

from faultbench_tasks.pcb_repair.gpu_pcb_warpage_inspection.cfg import (
    ResetRandomizationCfg,
    RubricCfg,
    TaskCfg,
    WorkcellPoseCfg,
)
from faultbench_tasks.pcb_repair.gpu_pcb_warpage_inspection.domain import (
    EpisodeSpec,
    MetrologyTelemetry,
    MetrologyTileSpec,
    SceneSnapshot,
    WarpageDefectLabel,
    classify_deformation_map,
    sample_episode_spec,
)
from faultbench_tasks.pcb_repair.gpu_pcb_warpage_inspection.env import (
    GpuPcbWarpageInspectionEnv,
)
from faultbench_tasks.pcb_repair.gpu_pcb_warpage_inspection.oracle import (
    FailureMode,
    WarpageInspectionOraclePolicy,
    make_policy,
)
from faultbench_tasks.pcb_repair.gpu_pcb_warpage_inspection.rubric import (
    evaluate_rubric,
)

__all__ = [
    "EpisodeSpec",
    "FailureMode",
    "GpuPcbWarpageInspectionEnv",
    "MetrologyTelemetry",
    "MetrologyTileSpec",
    "ResetRandomizationCfg",
    "RubricCfg",
    "SceneSnapshot",
    "TaskCfg",
    "WarpageDefectLabel",
    "WarpageInspectionOraclePolicy",
    "WorkcellPoseCfg",
    "classify_deformation_map",
    "evaluate_rubric",
    "make_policy",
    "sample_episode_spec",
]
