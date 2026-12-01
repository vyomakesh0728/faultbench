"""Configuration dataclasses for Cold Plate Unclogging (Task #14, Dual-arm FR3)."""

from __future__ import annotations

from dataclasses import dataclass

from faultbench_assets.robots.dual_fr3_cfg import DUAL_FR3_DEFAULT_CFG, DualFR3WorkcellCfg
from faultbench_tasks.liquid_cooling._common import SimCfg


@dataclass(frozen=True)
class WorkcellPoseCfg:
    """Nominal benchtop station positions [m]."""

    cold_plate_xy: tuple[float, float] = (0.000, 0.095)
    cold_plate_floor_z: float = 0.024
    cover_stage_xy: tuple[float, float] = (-0.185, -0.115)
    cover_stage_z: float = 0.014
    tool_cradle_xy: tuple[float, float] = (0.185, -0.125)
    tool_cradle_z: float = 0.016


@dataclass(frozen=True)
class ResetRandomizationCfg:
    """Bounded deterministic reset perturbations sampled from episode seed."""

    cold_plate_xy_jitter_m: float = 0.005
    cold_plate_yaw_jitter_rad: float = 0.030
    debris_y_jitter_m: float = 0.003


@dataclass(frozen=True)
class FlowPhysicsCfg:
    """Modeled hydraulic flow parameters for the 3-lane GPU cold plate."""

    nominal_flow_lpm: float = 3.60
    clogged_lane_penalty_lpm: float = 2.45
    open_cover_bypass_penalty_lpm: float = 2.80
    nominal_dp_kpa: float = 22.0
    clogged_dp_kpa: float = 95.0
    valve_damping: float = 0.08
    valve_armature: float = 0.02


@dataclass(frozen=True)
class RubricCfg:
    """Deterministic verification tolerances for cold plate unclogging."""

    min_clog_clearance_m: float = 0.050
    max_cover_xy_error_m: float = 0.012
    max_cover_z_error_m: float = 0.006
    max_cover_tilt_rad: float = 0.14
    min_valve_on_angle_rad: float = 1.00
    min_restored_flow_lpm: float = 3.10
    max_restored_dp_kpa: float = 35.0
    max_fin_damage_force_n: float = 5.0


@dataclass(frozen=True)
class TaskCfg:
    """Top-level configuration bundle for ``liquid_cooling/cold_plate_unclogging``."""

    sim: SimCfg = SimCfg()
    workcell: WorkcellPoseCfg = WorkcellPoseCfg()
    randomization: ResetRandomizationCfg = ResetRandomizationCfg()
    physics: FlowPhysicsCfg = FlowPhysicsCfg()
    rubric: RubricCfg = RubricCfg()
    robot: DualFR3WorkcellCfg = DUAL_FR3_DEFAULT_CFG
    max_episode_steps: int = 850
