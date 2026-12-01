"""Dual-arm Franka Research 3 (FR3) workcell configuration.

Uses Newton's official ``franka_emika_panda/urdf/fr3_franka_hand.urdf`` asset
with verified joint limits, gravity compensation, and symmetric facing bases so
both arms share a common benchtop dexterous manipulation zone.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class FR3ArmMountCfg:
    """Mounting pose and default ready posture for one FR3 arm."""

    name: str
    base_pos: tuple[float, float, float]
    base_yaw_rad: float
    ready_arm_q: tuple[float, float, float, float, float, float, float]
    ready_gripper_width: float = 0.035


@dataclass(frozen=True)
class DualFR3WorkcellCfg:
    """Shared dual-arm FR3 electronics repair workcell parameters."""

    newton_asset_name: str = "franka_emika_panda"
    urdf_relpath: str = "urdf/fr3_franka_hand.urdf"
    left_arm: FR3ArmMountCfg = FR3ArmMountCfg(
        name="fr3_left",
        base_pos=(-0.48, 0.0, 0.0),
        base_yaw_rad=0.0,
        ready_arm_q=(0.0, -0.55, 0.0, -2.20, 0.0, 1.65, 0.785),
    )
    right_arm: FR3ArmMountCfg = FR3ArmMountCfg(
        name="fr3_right",
        base_pos=(0.48, 0.0, 0.0),
        base_yaw_rad=math.pi,
        ready_arm_q=(0.0, -0.55, 0.0, -2.20, 0.0, 1.65, 0.785),
    )
    arm_kp: tuple[float, ...] = (3500.0, 3500.0, 3000.0, 3000.0, 1800.0, 1800.0, 1800.0)
    arm_kd: tuple[float, ...] = (350.0, 350.0, 300.0, 300.0, 180.0, 180.0, 180.0)
    arm_effort_limit: tuple[float, ...] = (87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0)
    arm_armature: tuple[float, ...] = (0.3, 0.3, 0.3, 0.3, 0.11, 0.11, 0.11)
    gripper_kp: float = 400.0
    gripper_kd: float = 30.0
    gripper_effort_limit: float = 80.0
    gripper_armature: float = 0.12
    finger_friction_mu: float = 1.6
    tcp_body_offset: int = 11  # fr3_hand_tcp in fr3_franka_hand.urdf
    left_finger_body_offset: int = 12
    right_finger_body_offset: int = 13


DUAL_FR3_DEFAULT_CFG = DualFR3WorkcellCfg()
