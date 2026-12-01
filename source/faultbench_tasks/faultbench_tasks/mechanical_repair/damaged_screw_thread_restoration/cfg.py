"""Configuration dataclasses for Task #10: Damaged Screw Thread Restoration (Single-arm FR3)."""

from __future__ import annotations

from dataclasses import dataclass

from faultbench_assets.robots.dual_fr3_cfg import DUAL_FR3_DEFAULT_CFG, DualFR3WorkcellCfg, FR3ArmMountCfg
from faultbench_tasks.mechanical_repair._common import SINGLE_FR3_DEFAULT_MOUNT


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
    """Nominal benchtop coordinates [m]."""

    chassis_xy: tuple[float, float] = (0.09, 0.05)
    tap_holder_xy: tuple[float, float] = (-0.02, -0.18)
    fastener_tray_xy: tuple[float, float] = (0.20, -0.17)


@dataclass(frozen=True)
class ResetRandomizationCfg:
    """Bounded deterministic reset perturbations."""

    chassis_xy_jitter_m: float = 0.007
    holder_xy_jitter_m: float = 0.004


@dataclass(frozen=True)
class ThreadingPhysicsCfg:
    """Thread chasing and fastener seating physics parameters."""

    tap_align_xy_tol_m: float = 0.016
    tap_align_z_tol_m: float = 0.015
    tap_align_tilt_tol_rad: float = 0.16
    min_cw_step_yaw_rad: float = 0.004
    min_tap_contact_force_n: float = 0.25
    tap_chase_rate_per_s: float = 1.05
    seat_xy_tol_m: float = 0.016
    seat_stiffness_n_per_m: float = 110.0
    seat_damping_ns_per_m: float = 1.1
    max_seat_wrench_n: float = 1.6


@dataclass(frozen=True)
class RubricCfg:
    """Deterministic verification tolerances for thread restoration."""

    min_thread_restoration: float = 0.99
    max_fastener_xy_err_m: float = 0.012
    max_fastener_z_err_m: float = 0.008
    max_fastener_tilt_rad: float = 0.16
    max_boss_force_n: float = 40.0
    max_chassis_force_n: float = 15.0


@dataclass(frozen=True)
class TaskCfg:
    """Top-level configuration bundle for ``mechanical_repair/damaged_screw_thread_restoration``."""

    sim: SimCfg = SimCfg()
    workcell: WorkcellPoseCfg = WorkcellPoseCfg()
    randomization: ResetRandomizationCfg = ResetRandomizationCfg()
    threading: ThreadingPhysicsCfg = ThreadingPhysicsCfg()
    rubric: RubricCfg = RubricCfg()
    robot: DualFR3WorkcellCfg = DUAL_FR3_DEFAULT_CFG
    mount: FR3ArmMountCfg = SINGLE_FR3_DEFAULT_MOUNT
    max_episode_steps: int = 600
