"""Self-contained bent CPU socket pin restoration benchmark task (Task #4, P3)."""

from faultbench_tasks.pcb_repair.bent_cpu_socket_pin_restoration.cfg import (
    PinPlasticityCfg,
    ResetRandomizationCfg,
    RubricCfg,
    TaskCfg,
    WorkcellPoseCfg,
)
from faultbench_tasks.pcb_repair.bent_cpu_socket_pin_restoration.domain import (
    BendDirection,
    EpisodeSpec,
    PinQuadrant,
    SafetyTelemetry,
    SceneSnapshot,
    sample_episode_spec,
)
from faultbench_tasks.pcb_repair.bent_cpu_socket_pin_restoration.env import (
    BentCpuSocketPinRestorationEnv,
)
from faultbench_tasks.pcb_repair.bent_cpu_socket_pin_restoration.oracle import (
    BentPinOraclePolicy,
    FailureMode,
    make_policy,
)
from faultbench_tasks.pcb_repair.bent_cpu_socket_pin_restoration.rubric import (
    evaluate_rubric,
)

__all__ = [
    "BendDirection",
    "BentCpuSocketPinRestorationEnv",
    "BentPinOraclePolicy",
    "EpisodeSpec",
    "FailureMode",
    "PinPlasticityCfg",
    "PinQuadrant",
    "ResetRandomizationCfg",
    "RubricCfg",
    "SafetyTelemetry",
    "SceneSnapshot",
    "TaskCfg",
    "WorkcellPoseCfg",
    "evaluate_rubric",
    "make_policy",
    "sample_episode_spec",
]
