"""Configuration dataclasses for Task #6: PCB contamination and corrosion removal."""

from __future__ import annotations

from dataclasses import dataclass

from faultbench_assets.robots.dual_fr3_cfg import DUAL_FR3_DEFAULT_CFG, DualFR3WorkcellCfg, FR3ArmMountCfg
from faultbench_tasks.pcb_repair._common import SINGLE_FR3_MOUNT, SingleFR3SimCfg


@dataclass(frozen=True)
class WorkcellPoseCfg:
    """Nominal benchtop coordinates for PCB contamination & corrosion removal [m]."""

    pcb_xy: tuple[float, float] = (0.05, 0.03)
    tool_dock_xy: tuple[float, float] = (-0.13, -0.17)
    pcb_top_z: float = 0.016
    zone_half_extents_xy: tuple[float, float] = (0.024, 0.020)


@dataclass(frozen=True)
class ResetRandomizationCfg:
    """Bounded deterministic reset perturbations sampled from episode seed."""

    pcb_xy_jitter_m: float = 0.005
    pcb_yaw_jitter_rad: float = 0.03
    dock_xy_jitter_m: float = 0.004


@dataclass(frozen=True)
class RubricCfg:
    """Deterministic verification tolerances for PCB contamination & corrosion removal."""

    max_remaining_residue_ratio: float = 0.15
    min_wipe_force_n: float = 0.10
    max_safe_wipe_force_n: float = 35.0
    max_smd_contact_force_n: float = 3.0
    max_tool_dock_dist_m: float = 0.035


@dataclass(frozen=True)
class TaskCfg:
    """Top-level configuration bundle for ``pcb_repair/pcb_contamination_corrosion_removal``."""

    sim: SingleFR3SimCfg = SingleFR3SimCfg()
    workcell: WorkcellPoseCfg = WorkcellPoseCfg()
    randomization: ResetRandomizationCfg = ResetRandomizationCfg()
    rubric: RubricCfg = RubricCfg()
    robot: DualFR3WorkcellCfg = DUAL_FR3_DEFAULT_CFG
    mount: FR3ArmMountCfg = SINGLE_FR3_MOUNT
    max_episode_steps: int = 550
