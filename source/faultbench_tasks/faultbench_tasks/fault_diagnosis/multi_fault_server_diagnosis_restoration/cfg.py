"""Configuration dataclasses for Task #20: Multi-fault server diagnosis and restoration."""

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
    """Nominal benchtop coordinates for the multi-fault server repair workcell [m]."""

    chassis_xy: tuple[float, float] = (0.000, 0.085)
    left_spare_tray_xy: tuple[float, float] = (-0.180, -0.140)
    right_spare_tray_xy: tuple[float, float] = (0.180, -0.140)
    quarantine_bin_xy: tuple[float, float] = (0.000, -0.240)


@dataclass(frozen=True)
class ResetRandomizationCfg:
    """Bounded deterministic reset perturbations sampled from episode seed."""

    chassis_xy_jitter_m: float = 0.005
    chassis_yaw_jitter_rad: float = 0.025


@dataclass(frozen=True)
class RubricCfg:
    """Deterministic verification tolerances for multi-fault server restoration."""

    max_module_xy_error_m: float = 0.008
    max_module_yaw_error_rad: float = 0.18
    max_module_z_error_m: float = 0.003
    max_module_tilt_rad: float = 0.14
    min_faulty_removal_clearance_m: float = 0.065
    min_breaker_engaged_q_m: float = 0.025
    min_seating_force_n: float = 0.05
    max_safe_seating_force_n: float = 30.0
    min_diag_press_force_n: float = 0.05
    max_cpu_keepout_force_n: float = 2.5


@dataclass(frozen=True)
class TaskCfg:
    """Top-level configuration bundle for ``fault_diagnosis/multi_fault_server_diagnosis_restoration``."""

    sim: SimCfg = SimCfg()
    workcell: WorkcellPoseCfg = WorkcellPoseCfg()
    randomization: ResetRandomizationCfg = ResetRandomizationCfg()
    rubric: RubricCfg = RubricCfg()
    robot: DualFR3WorkcellCfg = DUAL_FR3_DEFAULT_CFG
    max_episode_steps: int = 900
