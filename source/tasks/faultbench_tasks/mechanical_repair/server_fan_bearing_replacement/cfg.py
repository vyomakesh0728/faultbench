"""Configuration dataclasses for Task #12: Server Fan Bearing Replacement (Dual-arm FR3)."""

from __future__ import annotations

from dataclasses import dataclass

from faultbench_assets.robots.dual_fr3_cfg import DUAL_FR3_DEFAULT_CFG, DualFR3WorkcellCfg


@dataclass(frozen=True)
class SimCfg:
    """Newton SolverMuJoCo stepping parameters."""

    control_hz: float = 30.0
    substeps: int = 8
    use_mujoco_cpu: bool = True
    solver_iterations: int = 20
    ls_iterations: int = 50
    nconmax: int = 2048
    njmax: int = 4096

    @property
    def control_dt(self) -> float:
        return 1.0 / self.control_hz

    @property
    def sim_dt(self) -> float:
        return self.control_dt / self.substeps


@dataclass(frozen=True)
class WorkcellPoseCfg:
    """Nominal dual-arm benchtop coordinates [m]."""

    fan_cradle_xy: tuple[float, float] = (0.00, 0.05)
    fresh_tray_xy: tuple[float, float] = (0.17, -0.14)
    scrap_bin_xy: tuple[float, float] = (0.18, 0.21)


@dataclass(frozen=True)
class ResetRandomizationCfg:
    """Bounded deterministic reset perturbations."""

    cradle_xy_jitter_m: float = 0.006
    tray_xy_jitter_m: float = 0.004


@dataclass(frozen=True)
class PressFitPhysicsCfg:
    """Press-fit retention, insertion seating, and rotor drag parameters."""

    extract_stiffness_n_per_m: float = 65.0
    extract_damping_ns_per_m: float = 0.6
    max_extract_force_n: float = 0.85
    extract_release_sep_m: float = 0.016
    seat_stiffness_n_per_m: float = 110.0
    seat_damping_ns_per_m: float = 1.1
    max_seat_wrench_n: float = 1.6
    seat_xy_tol_m: float = 0.015
    seat_tilt_tol_rad: float = 0.16
    seized_rotor_drag: float = 0.018
    free_rotor_drag: float = 0.0002


@dataclass(frozen=True)
class RubricCfg:
    """Deterministic verification tolerances for server fan bearing replacement."""

    min_worn_clearance_m: float = 0.09
    max_scrap_dist_m: float = 0.070
    max_fresh_xy_err_m: float = 0.012
    max_fresh_z_err_m: float = 0.008
    max_fresh_tilt_rad: float = 0.16
    min_rotor_rotation_rad: float = 0.25
    max_housing_force_n: float = 45.0


@dataclass(frozen=True)
class TaskCfg:
    """Top-level configuration bundle for ``mechanical_repair/server_fan_bearing_replacement``."""

    sim: SimCfg = SimCfg()
    workcell: WorkcellPoseCfg = WorkcellPoseCfg()
    randomization: ResetRandomizationCfg = ResetRandomizationCfg()
    press_fit: PressFitPhysicsCfg = PressFitPhysicsCfg()
    rubric: RubricCfg = RubricCfg()
    robot: DualFR3WorkcellCfg = DUAL_FR3_DEFAULT_CFG
    max_episode_steps: int = 660
