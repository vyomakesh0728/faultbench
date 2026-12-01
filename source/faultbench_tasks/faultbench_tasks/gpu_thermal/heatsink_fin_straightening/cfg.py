"""Configuration dataclasses for GPU heatsink fin straightening (Task #3, P3)."""

from __future__ import annotations

from dataclasses import dataclass

from faultbench_assets.robots.dual_fr3_cfg import DUAL_FR3_DEFAULT_CFG, DualFR3WorkcellCfg, FR3ArmMountCfg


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
    """Nominal benchtop coordinates for the single-arm FR3 heatsink station [m]."""

    heatsink_xy: tuple[float, float] = (0.040, 0.055)
    tool_cradle_xy: tuple[float, float] = (-0.065, -0.155)
    cradle_height_m: float = 0.024
    baseplate_top_z_m: float = 0.032


@dataclass(frozen=True)
class ResetRandomizationCfg:
    """Bounded deterministic reset perturbations sampled from episode seed."""

    heatsink_xy_jitter_m: float = 0.005
    heatsink_yaw_jitter_rad: float = 0.04
    cradle_xy_jitter_m: float = 0.004


@dataclass(frozen=True)
class FinPhysicsCfg:
    """Elasto-plastic aluminum heatsink fin geometry and yielding parameters."""

    num_fins: int = 6
    fin_pitch_m: float = 0.024
    fin_thickness_m: float = 0.0022
    fin_width_y_m: float = 0.068
    fin_height_m: float = 0.042
    fin_mass_kg: float = 0.012
    joint_stiffness: float = 0.55
    joint_damping: float = 0.03
    joint_armature: float = 2.0e-4
    yield_angle_rad: float = 0.040
    fracture_angle_rad: float = 0.40
    fracture_force_n: float = 25.0


@dataclass(frozen=True)
class RubricCfg:
    """Deterministic verification tolerances for heatsink fin straightening."""

    max_residual_angle_rad: float = 0.065
    max_spacing_error_m: float = 0.0028
    max_safe_fin_force_n: float = 25.0
    min_reshaping_force_n: float = 0.15
    max_neighbor_angle_rad: float = 0.065


@dataclass(frozen=True)
class TaskCfg:
    """Top-level configuration bundle for ``gpu_thermal/heatsink_fin_straightening``."""

    sim: SimCfg = SimCfg()
    workcell: WorkcellPoseCfg = WorkcellPoseCfg()
    randomization: ResetRandomizationCfg = ResetRandomizationCfg()
    fin: FinPhysicsCfg = FinPhysicsCfg()
    rubric: RubricCfg = RubricCfg()
    arm_mount: FR3ArmMountCfg = FR3ArmMountCfg(
        name="fr3",
        base_pos=(-0.46, 0.0, 0.0),
        base_yaw_rad=0.0,
        ready_arm_q=(0.0, -0.55, 0.0, -2.20, 0.0, 1.65, 0.785),
        ready_gripper_width=0.035,
    )
    robot_cfg: DualFR3WorkcellCfg = DUAL_FR3_DEFAULT_CFG
    max_episode_steps: int = 650
