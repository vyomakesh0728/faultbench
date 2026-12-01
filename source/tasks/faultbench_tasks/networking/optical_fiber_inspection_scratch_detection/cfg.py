"""Configuration dataclasses for Task #18: Optical Fiber Inspection & Scratch Detection (Single-arm FR3)."""

from __future__ import annotations

from dataclasses import dataclass

from faultbench_assets.robots.dual_fr3_cfg import DUAL_FR3_DEFAULT_CFG, DualFR3WorkcellCfg, FR3ArmMountCfg
from faultbench_tasks.networking.common import SINGLE_FR3_DEFAULT_MOUNT


@dataclass(frozen=True)
class SimCfg:
    """Newton SolverMuJoCo stepping parameters."""

    control_hz: float = 30.0
    substeps: int = 8
    use_mujoco_cpu: bool = True
    solver_iterations: int = 20
    ls_iterations: int = 50
    nconmax: int = 1024
    njmax: int = 2048

    @property
    def control_dt(self) -> float:
        return 1.0 / self.control_hz

    @property
    def sim_dt(self) -> float:
        return self.control_dt / self.substeps


@dataclass(frozen=True)
class WorkcellPoseCfg:
    """Nominal benchtop coordinates for the optical fiber inspection station [m]."""

    fiber_panel_xy: tuple[float, float] = (0.045, 0.000)
    scope_dock_xy: tuple[float, float] = (-0.070, -0.165)
    console_xy: tuple[float, float] = (0.055, 0.165)


@dataclass(frozen=True)
class ResetRandomizationCfg:
    """Bounded deterministic reset perturbations sampled from episode seed."""

    panel_xy_jitter_m: float = 0.005
    dock_xy_jitter_m: float = 0.004
    console_xy_jitter_m: float = 0.004


@dataclass(frozen=True)
class OpticsCfg:
    """Active-vision optical fiber microscope focal standoff and tolerance parameters."""

    optimal_standoff_z_m: float = 0.022  # lens tip to ceramic ferrule end-face
    max_focus_xy_error_m: float = 0.008
    max_focus_z_error_m: float = 0.006
    max_focus_tilt_rad: float = 0.14
    min_focus_quality: float = 0.72
    min_scan_dwell_steps: int = 4


@dataclass(frozen=True)
class RubricCfg:
    """Deterministic verification tolerances for optical fiber inspection & scratch detection."""

    max_localization_error_m: float = 0.008
    min_button_press_force_n: float = 0.15
    max_ferrule_contact_force_n: float = 0.80


@dataclass(frozen=True)
class TaskCfg:
    """Top-level configuration bundle for ``networking/optical_fiber_inspection_scratch_detection``."""

    sim: SimCfg = SimCfg()
    workcell: WorkcellPoseCfg = WorkcellPoseCfg()
    randomization: ResetRandomizationCfg = ResetRandomizationCfg()
    optics: OpticsCfg = OpticsCfg()
    rubric: RubricCfg = RubricCfg()
    arm_mount: FR3ArmMountCfg = SINGLE_FR3_DEFAULT_MOUNT
    robot_cfg: DualFR3WorkcellCfg = DUAL_FR3_DEFAULT_CFG
    max_episode_steps: int = 750
