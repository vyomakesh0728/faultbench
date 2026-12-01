"""Configuration dataclasses for Task #16: Damaged Connector Latch Repair (Single-arm FR3)."""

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
    """Nominal benchtop coordinates for the single-arm latch repair station [m]."""

    cradle_xy: tuple[float, float] = (0.000, 0.000)
    spare_tray_xy: tuple[float, float] = (-0.060, -0.175)
    scrap_bin_xy: tuple[float, float] = (-0.060, 0.175)
    switch_module_xy: tuple[float, float] = (0.125, 0.000)


@dataclass(frozen=True)
class ResetRandomizationCfg:
    """Bounded deterministic reset perturbations sampled from episode seed."""

    cradle_xy_jitter_m: float = 0.005
    cradle_yaw_jitter_rad: float = 0.03
    tray_xy_jitter_m: float = 0.004
    switch_xy_jitter_m: float = 0.004


@dataclass(frozen=True)
class LatchPhysicsCfg:
    """Spring-damper coupling for latch snap-fit and port retention detent.

    Gains are bounded inside the explicit-Euler stability envelope for
    ``sim_dt = 1/240 s``, ``m_latch = 0.006 kg``, ``I_latch = 1.5e-6 kg*m^2``,
    and ``m_conn = 0.022 kg``, ``I_conn = 6.0e-6 kg*m^2``.
    """

    latch_bond_kp: float = 42.0
    latch_bond_kd: float = 0.32
    latch_bond_rot_kp: float = 0.0012
    latch_bond_rot_kd: float = 0.00004
    latch_bond_max_force_n: float = 1.8
    detent_kp: float = 140.0
    detent_kd: float = 1.1
    detent_rot_kp: float = 0.004
    detent_rot_kd: float = 0.00018
    detent_max_force_n: float = 12.0


@dataclass(frozen=True)
class RubricCfg:
    """Deterministic verification tolerances for damaged connector latch repair."""

    min_damaged_latch_clearance_m: float = 0.060
    max_latch_xy_error_m: float = 0.008
    max_latch_z_error_m: float = 0.005
    max_connector_xy_error_m: float = 0.009
    max_connector_z_error_m: float = 0.004
    max_connector_yaw_error_rad: float = 0.22
    min_mate_force_n: float = 0.10
    max_mate_force_n: float = 35.0
    max_pull_displacement_m: float = 0.006
    max_keepout_force_n: float = 2.5


@dataclass(frozen=True)
class TaskCfg:
    """Top-level configuration bundle for ``networking/damaged_connector_latch_repair``."""

    sim: SimCfg = SimCfg()
    workcell: WorkcellPoseCfg = WorkcellPoseCfg()
    randomization: ResetRandomizationCfg = ResetRandomizationCfg()
    latch_physics: LatchPhysicsCfg = LatchPhysicsCfg()
    rubric: RubricCfg = RubricCfg()
    arm_mount: FR3ArmMountCfg = SINGLE_FR3_DEFAULT_MOUNT
    robot_cfg: DualFR3WorkcellCfg = DUAL_FR3_DEFAULT_CFG
    max_episode_steps: int = 750
