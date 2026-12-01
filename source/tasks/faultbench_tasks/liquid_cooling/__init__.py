"""Liquid Cooling benchmark tasks (#13, #14, #15)."""

from faultbench_tasks.liquid_cooling.cold_plate_unclogging import (
    ColdPlateUncloggingEnv,
)
from faultbench_tasks.liquid_cooling.coolant_leak_detection_isolation import (
    CoolantLeakDetectionIsolationEnv,
)
from faultbench_tasks.liquid_cooling.coolant_oring_seal_replacement import (
    CoolantOringSealReplacementEnv,
)

__all__ = [
    "ColdPlateUncloggingEnv",
    "CoolantLeakDetectionIsolationEnv",
    "CoolantOringSealReplacementEnv",
]
