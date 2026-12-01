"""Configuration dataclasses for Task #5: capacitor replacement and microsoldering."""

from __future__ import annotations

from dataclasses import dataclass

from faultbench_assets.robots.dual_fr3_cfg import DUAL_FR3_DEFAULT_CFG, DualFR3WorkcellCfg, FR3ArmMountCfg
from faultbench_tasks.pcb_repair._common import SINGLE_FR3_MOUNT, SingleFR3SimCfg


@dataclass(frozen=True)
class WorkcellPoseCfg:
    """Nominal benchtop coordinates for capacitor replacement & microsoldering [m]."""

    pcb_xy: tuple[float, float] = (0.06, 0.05)
    tray_xy: tuple[float, float] = (-0.14, -0.14)
    iron_dock_xy: tuple[float, float] = (-0.14, 0.16)
    scrap_bin_xy: tuple[float, float] = (0.06, -0.22)
    pcb_top_z: float = 0.016
    cap_half_extents: tuple[float, float, float] = (0.011, 0.008, 0.0055)


@dataclass(frozen=True)
class ResetRandomizationCfg:
    """Bounded deterministic reset perturbations sampled from episode seed."""

    pcb_xy_jitter_m: float = 0.005
    pcb_yaw_jitter_rad: float = 0.03
    tray_xy_jitter_m: float = 0.004


@dataclass(frozen=True)
class RubricCfg:
    """Deterministic verification tolerances for capacitor replacement & microsoldering."""

    min_damaged_clearance_m: float = 0.060
    max_xy_error_m: float = 0.0045
    max_yaw_error_rad: float = 0.16
    max_z_error_m: float = 0.0020
    max_tilt_rad: float = 0.12
    min_solder_force_n: float = 0.05
    max_safe_solder_force_n: float = 20.0
    max_ic_contact_force_n: float = 3.0
    max_iron_dock_dist_m: float = 0.035


@dataclass(frozen=True)
class TaskCfg:
    """Top-level configuration bundle for ``pcb_repair/capacitor_replacement_microsoldering``."""

    sim: SingleFR3SimCfg = SingleFR3SimCfg()
    workcell: WorkcellPoseCfg = WorkcellPoseCfg()
    randomization: ResetRandomizationCfg = ResetRandomizationCfg()
    rubric: RubricCfg = RubricCfg()
    robot: DualFR3WorkcellCfg = DUAL_FR3_DEFAULT_CFG
    mount: FR3ArmMountCfg = SINGLE_FR3_MOUNT
    max_episode_steps: int = 750
