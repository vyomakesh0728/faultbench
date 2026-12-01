"""Configuration dataclasses for Task #8: GPU PCB warpage inspection."""

from __future__ import annotations

from dataclasses import dataclass

from faultbench_assets.robots.dual_fr3_cfg import DUAL_FR3_DEFAULT_CFG, DualFR3WorkcellCfg, FR3ArmMountCfg
from faultbench_tasks.pcb_repair._common import SINGLE_FR3_MOUNT, SingleFR3SimCfg


@dataclass(frozen=True)
class WorkcellPoseCfg:
    """Nominal benchtop coordinates for GPU PCB warpage inspection [m]."""

    pcb_xy: tuple[float, float] = (0.06, 0.05)
    scanner_dock_xy: tuple[float, float] = (-0.15, 0.16)
    marker_start_xy: tuple[float, float] = (-0.15, -0.10)
    class_station_xy: tuple[float, float] = (-0.06, -0.20)
    nominal_pcb_top_z: float = 0.020


@dataclass(frozen=True)
class ResetRandomizationCfg:
    """Bounded deterministic reset perturbations sampled from episode seed."""

    pcb_xy_jitter_m: float = 0.005
    pcb_yaw_jitter_rad: float = 0.03


@dataclass(frozen=True)
class RubricCfg:
    """Deterministic verification tolerances for GPU PCB warpage inspection."""

    min_scan_coverage_ratio: float = 1.0
    max_map_rmse_mm: float = 0.35
    max_marker_pad_dist_m: float = 0.016
    max_pcb_contact_force_n: float = 2.5
    max_scanner_dock_dist_m: float = 0.035


@dataclass(frozen=True)
class TaskCfg:
    """Top-level configuration bundle for ``pcb_repair/gpu_pcb_warpage_inspection``."""

    sim: SingleFR3SimCfg = SingleFR3SimCfg()
    workcell: WorkcellPoseCfg = WorkcellPoseCfg()
    randomization: ResetRandomizationCfg = ResetRandomizationCfg()
    rubric: RubricCfg = RubricCfg()
    robot: DualFR3WorkcellCfg = DUAL_FR3_DEFAULT_CFG
    mount: FR3ArmMountCfg = SINGLE_FR3_MOUNT
    max_episode_steps: int = 750
