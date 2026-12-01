"""Configuration dataclasses for Task #19: Electrical fault diagnosis using multimeter probes."""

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
    """Nominal benchtop coordinates for the multimeter diagnosis workcell [m]."""

    pcb_xy: tuple[float, float] = (0.000, 0.085)
    left_dock_xy: tuple[float, float] = (-0.185, -0.115)
    right_dock_xy: tuple[float, float] = (0.185, -0.115)
    console_xy: tuple[float, float] = (0.000, -0.185)


@dataclass(frozen=True)
class ResetRandomizationCfg:
    """Bounded deterministic reset perturbations sampled from episode seed."""

    pcb_xy_jitter_m: float = 0.006
    pcb_yaw_jitter_rad: float = 0.03


@dataclass(frozen=True)
class RubricCfg:
    """Deterministic verification tolerances for electrical fault diagnosis."""

    min_probe_contact_force_n: float = 0.05
    max_safe_probe_force_n: float = 20.0
    max_short_bus_force_n: float = 0.05
    min_diag_press_force_n: float = 0.05
    min_probed_steps_for_reading: int = 2


@dataclass(frozen=True)
class TaskCfg:
    """Top-level configuration bundle for ``fault_diagnosis/electrical_fault_diagnosis_multimeter``."""

    sim: SimCfg = SimCfg()
    workcell: WorkcellPoseCfg = WorkcellPoseCfg()
    randomization: ResetRandomizationCfg = ResetRandomizationCfg()
    rubric: RubricCfg = RubricCfg()
    robot: DualFR3WorkcellCfg = DUAL_FR3_DEFAULT_CFG
    max_episode_steps: int = 900
