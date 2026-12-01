"""Configuration dataclasses for Coolant Leak Detection & Isolation (Task #15, Single-arm FR3)."""

from __future__ import annotations

from dataclasses import dataclass

from faultbench_assets.robots.dual_fr3_cfg import DUAL_FR3_DEFAULT_CFG, DualFR3WorkcellCfg, FR3ArmMountCfg
from faultbench_tasks.liquid_cooling._common import SINGLE_FR3_DEFAULT_MOUNT, SimCfg


@dataclass(frozen=True)
class WorkcellPoseCfg:
    """Nominal benchtop station positions [m] for the single-arm FR3 leak isolation cell."""

    manifold_xy: tuple[float, float] = (0.085, 0.000)
    manifold_top_z: float = 0.032
    probe_dock_xy: tuple[float, float] = (-0.080, -0.175)
    probe_dock_z: float = 0.014


@dataclass(frozen=True)
class ResetRandomizationCfg:
    """Bounded deterministic reset perturbations sampled from episode seed."""

    manifold_xy_jitter_m: float = 0.005
    manifold_yaw_jitter_rad: float = 0.030


@dataclass(frozen=True)
class HydraulicCfg:
    """Modeled cooling loop pressure and acoustic/moisture leak sensor parameters."""

    nominal_pressure_kpa: float = 200.0
    active_leak_drop_kpa: float = 72.0
    healthy_closed_overpressure_kpa: float = 34.0
    sensor_detect_radius_m: float = 0.038
    sensor_detect_threshold: float = 0.60
    valve_damping: float = 0.08
    valve_armature: float = 0.02


@dataclass(frozen=True)
class RubricCfg:
    """Deterministic verification tolerances for coolant leak detection and isolation."""

    min_valve_closed_rad: float = 1.10
    max_valve_open_rad: float = 0.28
    min_stable_pressure_kpa: float = 185.0
    max_stable_pressure_kpa: float = 215.0
    max_leak_rate_ml_per_s: float = 1.0
    max_probe_dock_xy_err_m: float = 0.045
    max_electronics_force_n: float = 3.0


@dataclass(frozen=True)
class TaskCfg:
    """Top-level configuration bundle for ``liquid_cooling/coolant_leak_detection_isolation``."""

    sim: SimCfg = SimCfg()
    workcell: WorkcellPoseCfg = WorkcellPoseCfg()
    randomization: ResetRandomizationCfg = ResetRandomizationCfg()
    hydraulics: HydraulicCfg = HydraulicCfg()
    rubric: RubricCfg = RubricCfg()
    arm_mount: FR3ArmMountCfg = SINGLE_FR3_DEFAULT_MOUNT
    robot_cfg: DualFR3WorkcellCfg = DUAL_FR3_DEFAULT_CFG
    max_episode_steps: int = 800
