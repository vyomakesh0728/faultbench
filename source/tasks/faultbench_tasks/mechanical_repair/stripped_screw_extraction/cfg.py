"""Configuration dataclasses for Task #9: Stripped Screw Extraction (Single-arm FR3)."""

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
    """Nominal benchtop station coordinates [m]."""

    pcb_xy: tuple[float, float] = (0.09, 0.05)
    tool_rack_xy: tuple[float, float] = (-0.01, -0.19)
    scrap_tray_xy: tuple[float, float] = (0.21, -0.17)


@dataclass(frozen=True)
class ResetRandomizationCfg:
    """Bounded deterministic reset perturbations."""

    pcb_xy_jitter_m: float = 0.008
    rack_xy_jitter_m: float = 0.004


@dataclass(frozen=True)
class ExtractionPhysicsCfg:
    """Thread coupling and unthreading progression parameters."""

    thread_travel_m: float = 0.012
    thread_stiffness_n_per_m: float = 120.0
    thread_damping_ns_per_m: float = 1.2
    max_thread_wrench_n: float = 1.8
    unthread_rate_per_s: float = 1.45
    engage_xy_tol_m: float = 0.020
    engage_z_tol_m: float = 0.015
    min_ccw_step_yaw_rad: float = 0.002
    min_engage_contact_force_n: float = 0.20


@dataclass(frozen=True)
class RubricCfg:
    """Deterministic verification tolerances for stripped screw extraction."""

    min_extraction_progress: float = 0.99
    min_standoff_clearance_m: float = 0.065
    max_scrap_tray_dist_m: float = 0.060
    max_pcb_contact_force_n: float = 8.0
    max_thread_damage_force_n: float = 35.0
    min_engagement_steps: int = 12


@dataclass(frozen=True)
class TaskCfg:
    """Top-level configuration bundle for ``mechanical_repair/stripped_screw_extraction``."""

    sim: SimCfg = SimCfg()
    workcell: WorkcellPoseCfg = WorkcellPoseCfg()
    randomization: ResetRandomizationCfg = ResetRandomizationCfg()
    extraction: ExtractionPhysicsCfg = ExtractionPhysicsCfg()
    rubric: RubricCfg = RubricCfg()
    robot: DualFR3WorkcellCfg = DUAL_FR3_DEFAULT_CFG
    mount: FR3ArmMountCfg = SINGLE_FR3_DEFAULT_MOUNT
    max_episode_steps: int = 600
