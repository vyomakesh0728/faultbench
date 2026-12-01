"""Configuration dataclasses for Task #4: bent CPU socket pin restoration."""

from __future__ import annotations

from dataclasses import dataclass

from faultbench_assets.robots.dual_fr3_cfg import DUAL_FR3_DEFAULT_CFG, DualFR3WorkcellCfg, FR3ArmMountCfg
from faultbench_tasks.pcb_repair._common import SINGLE_FR3_MOUNT, SingleFR3SimCfg


@dataclass(frozen=True)
class WorkcellPoseCfg:
    """Nominal benchtop coordinates for the CPU socket pin restoration workcell [m]."""

    socket_xy: tuple[float, float] = (0.04, 0.03)
    tool_dock_xy: tuple[float, float] = (-0.12, -0.17)
    socket_base_z: float = 0.020
    pin_length_m: float = 0.022
    pin_half_width_m: float = 0.0022


@dataclass(frozen=True)
class ResetRandomizationCfg:
    """Bounded deterministic reset perturbations sampled from episode seed."""

    socket_xy_jitter_m: float = 0.005
    socket_yaw_jitter_rad: float = 0.03
    dock_xy_jitter_m: float = 0.004


@dataclass(frozen=True)
class PinPlasticityCfg:
    """Elasto-plastic revolute joint parameters for the bent CPU socket pin."""

    joint_ke: float = 0.05
    joint_kd: float = 0.005
    joint_armature: float = 1.5e-4
    yield_force_n: float = 0.05
    fracture_force_n: float = 40.0
    plastic_blend_rate: float = 0.55


@dataclass(frozen=True)
class RubricCfg:
    """Deterministic verification tolerances for bent CPU socket pin restoration."""

    max_pin_angle_err_rad: float = 0.065  # ~3.7 deg from vertical
    max_tip_xy_err_m: float = 0.0025
    max_tip_z_err_m: float = 0.0020
    min_straighten_force_n: float = 0.05
    max_safe_pin_force_n: float = 40.0
    max_neighbor_contact_force_n: float = 2.5
    max_smd_contact_force_n: float = 3.0
    max_tool_dock_dist_m: float = 0.035


@dataclass(frozen=True)
class TaskCfg:
    """Top-level configuration bundle for ``pcb_repair/bent_cpu_socket_pin_restoration``."""

    sim: SingleFR3SimCfg = SingleFR3SimCfg()
    workcell: WorkcellPoseCfg = WorkcellPoseCfg()
    randomization: ResetRandomizationCfg = ResetRandomizationCfg()
    plasticity: PinPlasticityCfg = PinPlasticityCfg()
    rubric: RubricCfg = RubricCfg()
    robot: DualFR3WorkcellCfg = DUAL_FR3_DEFAULT_CFG
    mount: FR3ArmMountCfg = SINGLE_FR3_MOUNT
    max_episode_steps: int = 500
