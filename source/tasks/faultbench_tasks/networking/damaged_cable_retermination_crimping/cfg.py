"""Configuration dataclasses for Task #17: Damaged Cable Retermination & Crimping (Dual-arm FR3)."""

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
    nconmax: int = 1536
    njmax: int = 3072

    @property
    def control_dt(self) -> float:
        return 1.0 / self.control_hz

    @property
    def sim_dt(self) -> float:
        return self.control_dt / self.substeps


@dataclass(frozen=True)
class WorkcellPoseCfg:
    """Nominal benchtop coordinates for the dual-arm cable retermination stations [m]."""

    clamp_xy: tuple[float, float] = (-0.045, 0.000)
    scrap_bin_xy: tuple[float, float] = (0.145, 0.000)
    plug_tray_xy: tuple[float, float] = (0.115, -0.155)
    crimper_xy: tuple[float, float] = (0.035, 0.125)


@dataclass(frozen=True)
class ResetRandomizationCfg:
    """Bounded deterministic reset perturbations sampled from episode seed."""

    clamp_xy_jitter_m: float = 0.004
    tray_xy_jitter_m: float = 0.004
    crimper_xy_jitter_m: float = 0.004


@dataclass(frozen=True)
class CablePhysicsCfg:
    """Cohesive cut/strip bond and crimper die spring parameters."""

    cut_bond_kp: float = 45.0
    cut_bond_kd: float = 0.45
    cut_bond_max_force_n: float = 2.0
    strip_bond_kp: float = 38.0
    strip_bond_kd: float = 0.35
    strip_bond_max_force_n: float = 1.6
    strip_release_sep_m: float = 0.020
    plug_bond_kp: float = 50.0
    plug_bond_kd: float = 0.42
    plug_bond_max_force_n: float = 2.5
    crimper_ke: float = 450.0
    crimper_kd: float = 35.0
    crimper_armature: float = 0.08


@dataclass(frozen=True)
class RubricCfg:
    """Deterministic verification tolerances for cable retermination and crimping."""

    min_cut_force_n: float = 0.20
    min_scrap_clearance_m: float = 0.055
    max_plug_xy_error_m: float = 0.015
    min_crimp_force_n: float = 1.0
    max_safe_crimp_force_n: float = 45.0
    min_crimp_travel_mm: float = 4.0
    min_pull_strength_n: float = 50.0  # TIA-568 modular plug retention spec


@dataclass(frozen=True)
class TaskCfg:
    """Top-level configuration bundle for ``networking/damaged_cable_retermination_crimping``."""

    sim: SimCfg = SimCfg()
    workcell: WorkcellPoseCfg = WorkcellPoseCfg()
    randomization: ResetRandomizationCfg = ResetRandomizationCfg()
    cable_physics: CablePhysicsCfg = CablePhysicsCfg()
    rubric: RubricCfg = RubricCfg()
    robot: DualFR3WorkcellCfg = DUAL_FR3_DEFAULT_CFG
    max_episode_steps: int = 850
