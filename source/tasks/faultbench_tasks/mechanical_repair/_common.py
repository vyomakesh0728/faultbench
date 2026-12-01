"""Shared math, trajectory, and Single-arm FR3 helpers for Mechanical Repair tasks."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import newton
import numpy as np
import warp as wp

from faultbench.core.types import RobotCommand
from faultbench.sim.dual_fr3 import (
    FR3ArmHandles,
    _add_single_fr3,
    resolve_fr3_urdf_path,
)
from faultbench_assets.robots.dual_fr3_cfg import (
    DUAL_FR3_DEFAULT_CFG,
    DualFR3WorkcellCfg,
    FR3ArmMountCfg,
)


SINGLE_FR3_DEFAULT_MOUNT = FR3ArmMountCfg(
    name="fr3",
    base_pos=(-0.44, 0.0, 0.0),
    base_yaw_rad=0.0,
    ready_arm_q=(0.0, -0.55, 0.0, -2.20, 0.0, 1.65, 0.785),
    ready_gripper_width=0.035,
)


def add_single_fr3_to_builder(
    builder: newton.ModelBuilder,
    mount: FR3ArmMountCfg = SINGLE_FR3_DEFAULT_MOUNT,
    cfg: DualFR3WorkcellCfg = DUAL_FR3_DEFAULT_CFG,
) -> FR3ArmHandles:
    """Register MuJoCo attributes and add a single 7-DOF FR3 + Franka Hand arm."""
    newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
    urdf_path = resolve_fr3_urdf_path(cfg)
    return _add_single_fr3(builder, urdf_path, mount, cfg)


def make_single_fr3_command(
    joint_q: tuple[float, ...],
    gripper_width: float,
    *,
    tool_action: float = 0.0,
    arm_id: str = "fr3",
) -> RobotCommand:
    """Create a validated 7-DOF Single-arm FR3 ``RobotCommand``."""
    if len(joint_q) != 7:
        raise ValueError(f"FR3 requires 7 joint targets, got {len(joint_q)}")
    gw = float(max(0.0, min(0.04, gripper_width)))
    return RobotCommand.single_arm(
        joint_q=tuple(float(v) for v in joint_q),
        gripper_width=gw,
        robot_type="single_fr3",
        arm_id=arm_id,
        tool_action=float(tool_action),
    )


@dataclass(frozen=True)
class BodyPose:
    """Read-only rigid-body pose in world coordinates."""

    pos: tuple[float, float, float]
    quat_xyzw: tuple[float, float, float, float]
    yaw_rad: float
    tilt_rad: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "pos": [round(float(v), 5) for v in self.pos],
            "quat_xyzw": [round(float(v), 5) for v in self.quat_xyzw],
            "yaw_rad": round(float(self.yaw_rad), 5),
            "tilt_rad": round(float(self.tilt_rad), 5),
        }


def quat_to_yaw_and_tilt(q_xyzw: np.ndarray) -> tuple[float, float]:
    """Extract yaw [rad] about world Z and tilt angle [rad] of body local +Z from world +Z."""
    x, y, z, w = float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2]), float(q_xyzw[3])
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    cos_tilt = max(-1.0, min(1.0, 1.0 - 2.0 * (x * x + y * y)))
    tilt = math.acos(cos_tilt)
    return float(yaw), float(tilt)


def pose_from_body_q(row: np.ndarray) -> BodyPose:
    """Build a ``BodyPose`` from a 7-element Newton ``body_q`` row."""
    yaw, tilt = quat_to_yaw_and_tilt(row[3:7])
    return BodyPose(
        pos=(float(row[0]), float(row[1]), float(row[2])),
        quat_xyzw=(float(row[3]), float(row[4]), float(row[5]), float(row[6])),
        yaw_rad=yaw,
        tilt_rad=tilt,
    )


def quat_rotate_vec(q_xyzw: np.ndarray, v: np.ndarray) -> np.ndarray:
    qv = q_xyzw[:3]
    qw = float(q_xyzw[3])
    t = 2.0 * np.cross(qv, v)
    return v + qw * t + np.cross(qv, t)


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ],
        dtype=np.float64,
    )


def quat_conj(q: np.ndarray) -> np.ndarray:
    return np.array([-q[0], -q[1], -q[2], q[3]], dtype=np.float64)


def smoothstep(t: float) -> float:
    """C1 cubic smoothstep on [0, 1]."""
    u = max(0.0, min(1.0, float(t)))
    return u * u * (3.0 - 2.0 * u)


def lerp_tuple(a: tuple[float, ...], b: tuple[float, ...], alpha: float) -> tuple[float, ...]:
    u = smoothstep(alpha)
    return tuple((1.0 - u) * float(x) + u * float(y) for x, y in zip(a, b))


def find_fr3_finger_bodies(model: newton.Model, tcp_idx: int) -> tuple[int, int]:
    """Locate FR3 left/right finger body indices near ``tcp_idx`` by label."""
    body_labels = [str(lbl) for lbl in model.body_label]
    lo = max(0, tcp_idx - 4)
    hi = min(len(body_labels), tcp_idx + 8)
    lf = next(i for i in range(lo, hi) if "leftfinger" in body_labels[i].lower())
    rf = next(i for i in range(lo, hi) if "rightfinger" in body_labels[i].lower())
    return (lf, rf)


def yaw_xform(x: float, y: float, z: float, yaw_rad: float = 0.0) -> wp.transform:
    rot = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), float(yaw_rad))
    return wp.transform(wp.vec3(float(x), float(y), float(z)), rot)
