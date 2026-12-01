"""Configuration dataclasses for Coolant O-Ring Seal Replacement (Task #13, Dual-arm FR3)."""

from __future__ import annotations

from dataclasses import dataclass

from faultbench_assets.robots.dual_fr3_cfg import DUAL_FR3_DEFAULT_CFG, DualFR3WorkcellCfg
from faultbench_tasks.liquid_cooling._common import SimCfg


@dataclass(frozen=True)
class WorkcellPoseCfg:
    """Nominal benchtop station positions [m]."""

    manifold_xy: tuple[float, float] = (0.000, 0.095)
    manifold_top_z: float = 0.036
    supply_tray_xy: tuple[float, float] = (-0.185, -0.140)
    supply_tray_top_z: float = 0.016
    scrap_bin_xy: tuple[float, float] = (-0.015, -0.235)
    scrap_bin_floor_z: float = 0.008


@dataclass(frozen=True)
class ResetRandomizationCfg:
    """Bounded deterministic reset perturbations sampled from episode seed."""

    manifold_xy_jitter_m: float = 0.005
    manifold_yaw_jitter_rad: float = 0.035
    tray_xy_jitter_m: float = 0.004
    damaged_seal_xy_jitter_m: float = 0.0015
    damaged_seal_yaw_jitter_rad: float = 0.25


@dataclass(frozen=True)
class SealPhysicsCfg:
    """Compliant elastomer O-ring compression and pressure-test valve joint parameters."""

    seal_compliance_ke: float = 12000.0
    seal_compliance_kd: float = 110.0
    seal_compliance_armature: float = 0.18
    valve_damping: float = 0.08
    valve_armature: float = 0.02
    test_pressure_target_kpa: float = 250.0


@dataclass(frozen=True)
class RubricCfg:
    """Deterministic verification tolerances for coolant O-ring seal replacement."""

    min_damaged_seal_clearance_m: float = 0.080
    max_xy_error_m: float = 0.0065
    max_z_seating_error_m: float = 0.0030
    max_tilt_rad: float = 0.12
    min_seating_force_n: float = 0.15
    max_safe_seating_force_n: float = 35.0
    min_compression_mm: float = 0.08
    min_valve_test_angle_rad: float = 1.05
    min_pressure_hold_kpa: float = 235.0
    max_leak_rate_kpa_per_s: float = 1.5
    max_manifold_damage_force_n: float = 3.0


@dataclass(frozen=True)
class TaskCfg:
    """Top-level configuration bundle for ``liquid_cooling/coolant_oring_seal_replacement``."""

    sim: SimCfg = SimCfg()
    workcell: WorkcellPoseCfg = WorkcellPoseCfg()
    randomization: ResetRandomizationCfg = ResetRandomizationCfg()
    physics: SealPhysicsCfg = SealPhysicsCfg()
    rubric: RubricCfg = RubricCfg()
    robot: DualFR3WorkcellCfg = DUAL_FR3_DEFAULT_CFG
    max_episode_steps: int = 750
