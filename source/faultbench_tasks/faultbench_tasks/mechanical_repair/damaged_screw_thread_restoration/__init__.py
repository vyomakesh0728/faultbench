"""Task #10: Damaged Screw Thread Restoration (Single-arm FR3)."""

from faultbench_tasks.mechanical_repair.damaged_screw_thread_restoration.cfg import (
    ResetRandomizationCfg,
    RubricCfg,
    SimCfg,
    TaskCfg,
    ThreadingPhysicsCfg,
    WorkcellPoseCfg,
)
from faultbench_tasks.mechanical_repair.damaged_screw_thread_restoration.domain import (
    BossSiteSpec,
    EpisodeSpec,
    RestorationTelemetry,
    SceneSnapshot,
    ThreadDamageVariant,
    sample_episode_spec,
)
from faultbench_tasks.mechanical_repair.damaged_screw_thread_restoration.env import (
    DamagedScrewThreadRestorationEnv,
)
from faultbench_tasks.mechanical_repair.damaged_screw_thread_restoration.oracle import (
    FailureMode,
    ThreadRestorationOraclePolicy,
    make_policy,
)
from faultbench_tasks.mechanical_repair.damaged_screw_thread_restoration.rubric import (
    evaluate_rubric,
)

__all__ = [
    "BossSiteSpec",
    "DamagedScrewThreadRestorationEnv",
    "EpisodeSpec",
    "FailureMode",
    "ResetRandomizationCfg",
    "RestorationTelemetry",
    "RubricCfg",
    "SceneSnapshot",
    "SimCfg",
    "TaskCfg",
    "ThreadDamageVariant",
    "ThreadRestorationOraclePolicy",
    "ThreadingPhysicsCfg",
    "WorkcellPoseCfg",
    "evaluate_rubric",
    "make_policy",
    "sample_episode_spec",
]
