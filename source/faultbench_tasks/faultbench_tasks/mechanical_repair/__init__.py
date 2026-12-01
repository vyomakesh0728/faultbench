"""Mechanical Repair & Maintenance tasks (#9-#12) for FaultBench."""

from faultbench_tasks.mechanical_repair.damaged_screw_thread_restoration import (
    DamagedScrewThreadRestorationEnv,
)
from faultbench_tasks.mechanical_repair.jammed_server_rail_recovery import (
    JammedServerRailRecoveryEnv,
)
from faultbench_tasks.mechanical_repair.server_fan_bearing_replacement import (
    ServerFanBearingReplacementEnv,
)
from faultbench_tasks.mechanical_repair.stripped_screw_extraction import (
    StrippedScrewExtractionEnv,
)

__all__ = [
    "DamagedScrewThreadRestorationEnv",
    "JammedServerRailRecoveryEnv",
    "ServerFanBearingReplacementEnv",
    "StrippedScrewExtractionEnv",
]
