"""Task #12: Server Fan Bearing Replacement (Dual-arm FR3)."""

from faultbench_tasks.mechanical_repair.server_fan_bearing_replacement.cfg import (
    PressFitPhysicsCfg,
    ResetRandomizationCfg,
    RubricCfg,
    SimCfg,
    TaskCfg,
    WorkcellPoseCfg,
)
from faultbench_tasks.mechanical_repair.server_fan_bearing_replacement.domain import (
    BearingFaultVariant,
    BearingTelemetry,
    EpisodeSpec,
    FanBayVariant,
    SceneSnapshot,
    sample_episode_spec,
)
from faultbench_tasks.mechanical_repair.server_fan_bearing_replacement.env import (
    ServerFanBearingReplacementEnv,
)
from faultbench_tasks.mechanical_repair.server_fan_bearing_replacement.oracle import (
    FailureMode,
    FanBearingOraclePolicy,
    make_policy,
)
from faultbench_tasks.mechanical_repair.server_fan_bearing_replacement.rubric import (
    evaluate_rubric,
)

__all__ = [
    "BearingFaultVariant",
    "BearingTelemetry",
    "EpisodeSpec",
    "FailureMode",
    "FanBayVariant",
    "FanBearingOraclePolicy",
    "PressFitPhysicsCfg",
    "ResetRandomizationCfg",
    "RubricCfg",
    "SceneSnapshot",
    "ServerFanBearingReplacementEnv",
    "SimCfg",
    "TaskCfg",
    "WorkcellPoseCfg",
    "evaluate_rubric",
    "make_policy",
    "sample_episode_spec",
]
