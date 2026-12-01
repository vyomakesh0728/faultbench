"""Shared Newton simulation, single-FR3 builder, IK trajectory, and math helpers
for FaultBench Networking & Connectivity tasks (#16, #17, #18).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import newton
import numpy as np
import warp as wp

from faultbench.core.types import ArmCommand, DualArmCommand, RobotCommand
from faultbench.sim.dual_fr3 import (
    DualFR3Handles,
    FR3ArmHandles,
    FR3Kinematics,
    _add_single_fr3,
    quat_from_z_down_yaw,
    resolve_fr3_urdf_path,
)
from faultbench_assets.robots.dual_fr3_cfg import (
    DUAL_FR3_DEFAULT_CFG,
    DualFR3WorkcellCfg,
    FR3ArmMountCfg,
)


SINGLE_FR3_DEFAULT_MOUNT = FR3ArmMountCfg(
    name="fr3_arm",
    base_pos=(-0.46, 0.0, 0.0),
    base_yaw_rad=0.0,
    ready_arm_q=(0.0, -0.55, 0.0, -2.20, 0.0, 1.65, 0.785),
    ready_gripper_width=0.038,
)


def add_single_fr3_to_builder(
    builder: newton.ModelBuilder,
    mount: FR3ArmMountCfg = SINGLE_FR3_DEFAULT_MOUNT,
    cfg: DualFR3WorkcellCfg = DUAL_FR3_DEFAULT_CFG,
) -> FR3ArmHandles:
    """Register MuJoCo attributes and add one FR3 arm + Franka Hand to a Newton ModelBuilder."""
    newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
    urdf_path = resolve_fr3_urdf_path(cfg)
    return _add_single_fr3(builder, urdf_path, mount, cfg)


def yaw_xform(x: float, y: float, z: float, yaw_rad: float = 0.0) -> wp.transform:
    """Construct a Warp rigid transform with world-Z yaw rotation."""
    rot = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), float(yaw_rad))
    return wp.transform(wp.vec3(float(x), float(y), float(z)), rot)


def quat_to_yaw_and_tilt(q_xyzw: np.ndarray) -> tuple[float, float]:
    """Extract yaw [rad] about world Z and tilt angle [rad] of local +Z from world +Z."""
    x, y, z, w = float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2]), float(q_xyzw[3])
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    cos_tilt = max(-1.0, min(1.0, 1.0 - 2.0 * (x * x + y * y)))
    tilt = math.acos(cos_tilt)
    return float(yaw), float(tilt)


def quat_rotate_vec(q_xyzw: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate a 3D vector by an xyzw quaternion."""
    qv = q_xyzw[:3]
    qw = float(q_xyzw[3])
    t = 2.0 * np.cross(qv, v)
    return v + qw * t + np.cross(qv, t)


def wrap_angle(rad: float) -> float:
    """Wrap angle to [-pi, pi]."""
    return float((rad + math.pi) % (2.0 * math.pi) - math.pi)


def find_arm_finger_bodies(model: newton.Model, tcp_body_idx: int) -> tuple[int, int]:
    """Locate (left_finger, right_finger) body indices near a FR3 TCP body by label."""
    body_labels = [str(lbl) for lbl in model.body_label]
    lo = max(0, tcp_body_idx - 4)
    hi = min(len(body_labels), tcp_body_idx + 8)
    lf = next(i for i in range(lo, hi) if "leftfinger" in body_labels[i].lower())
    rf = next(i for i in range(lo, hi) if "rightfinger" in body_labels[i].lower())
    return (lf, rf)


def set_condim_range(
    builder: newton.ModelBuilder,
    shape_start: int,
    shape_end: int,
    condim: int = 4,
) -> None:
    """Assign MuJoCo torsional friction condim to a contiguous range of shapes."""
    condim_attr = builder.custom_attributes.get("mujoco:condim")
    if condim_attr is None:
        return
    if condim_attr.values is None:
        condim_attr.values = {}
    for s_idx in range(shape_start, shape_end):
        condim_attr.values[s_idx] = condim


def cosine_blend(t: float) -> float:
    """Smooth C1 ease-in/ease-out interpolation weight in [0, 1]."""
    clamped = max(0.0, min(1.0, float(t)))
    return 0.5 * (1.0 - math.cos(math.pi * clamped))


def lerp_q(q0: tuple[float, ...], q1: tuple[float, ...], alpha: float) -> tuple[float, ...]:
    """Linearly interpolate two joint vectors."""
    return tuple(float(a + alpha * (b - a)) for a, b in zip(q0, q1))


@dataclass(frozen=True)
class SingleArmSegment:
    """One smoothly interpolated joint-space motion segment for a single FR3 arm."""

    phase: str
    q_start: tuple[float, ...]
    q_end: tuple[float, ...]
    grip_start: float
    grip_end: float
    steps: int
    tool_action: float = 0.0


class SingleArmTrajectoryBuilder:
    """Deterministic IK-backed trajectory builder for single-arm FR3 scripted policies."""

    def __init__(
        self,
        kinematics: FR3Kinematics,
        mount: FR3ArmMountCfg,
    ) -> None:
        self._kin = kinematics
        self._mount = mount
        self._q: tuple[float, ...] = mount.ready_arm_q
        self._grip: float = mount.ready_gripper_width
        self._segments: list[SingleArmSegment] = []

    @property
    def current_q(self) -> tuple[float, ...]:
        return self._q

    @property
    def current_grip(self) -> float:
        return self._grip

    def move_pose(
        self,
        phase: str,
        pos_world: tuple[float, float, float],
        yaw_rad: float = 0.0,
        pitch_rad: float = 0.0,
        steps: int = 24,
        grip: float | None = None,
        tool_action: float = 0.0,
    ) -> None:
        quat = quat_from_z_down_yaw(yaw_rad, pitch_rad)
        res = self._kin.solve_world_ik(
            target_pos_world=pos_world,
            target_quat_world=quat,
            mount=self._mount,
            seed_q=self._q,
            iterations=40,
        )
        g_end = self._grip if grip is None else float(grip)
        self._segments.append(
            SingleArmSegment(
                phase=phase,
                q_start=self._q,
                q_end=res.arm_q,
                grip_start=self._grip,
                grip_end=g_end,
                steps=max(1, int(steps)),
                tool_action=float(tool_action),
            )
        )
        self._q = res.arm_q
        self._grip = g_end

    def move_q(
        self,
        phase: str,
        q_target: tuple[float, ...],
        steps: int = 20,
        grip: float | None = None,
        tool_action: float = 0.0,
    ) -> None:
        g_end = self._grip if grip is None else float(grip)
        self._segments.append(
            SingleArmSegment(
                phase=phase,
                q_start=self._q,
                q_end=q_target,
                grip_start=self._grip,
                grip_end=g_end,
                steps=max(1, int(steps)),
                tool_action=float(tool_action),
            )
        )
        self._q = q_target
        self._grip = g_end

    def set_gripper(
        self,
        phase: str,
        grip: float,
        steps: int = 12,
        tool_action: float = 0.0,
    ) -> None:
        self._segments.append(
            SingleArmSegment(
                phase=phase,
                q_start=self._q,
                q_end=self._q,
                grip_start=self._grip,
                grip_end=float(grip),
                steps=max(1, int(steps)),
                tool_action=float(tool_action),
            )
        )
        self._grip = float(grip)

    def hold(self, phase: str, steps: int = 8, tool_action: float = 0.0) -> None:
        self._segments.append(
            SingleArmSegment(
                phase=phase,
                q_start=self._q,
                q_end=self._q,
                grip_start=self._grip,
                grip_end=self._grip,
                steps=max(1, int(steps)),
                tool_action=float(tool_action),
            )
        )

    def build_commands(self, arm_id: str = "fr3_arm") -> list[tuple[str, RobotCommand]]:
        """Expand all queued segments into per-step RobotCommand actions."""
        out: list[tuple[str, RobotCommand]] = []
        for seg in self._segments:
            for k in range(1, seg.steps + 1):
                a = cosine_blend(k / seg.steps)
                q = lerp_q(seg.q_start, seg.q_end, a)
                g = float(seg.grip_start + a * (seg.grip_end - seg.grip_start))
                cmd = RobotCommand.single_arm(
                    joint_q=q,
                    gripper_width=g,
                    robot_type="single_fr3",
                    arm_id=arm_id,
                    tool_action=seg.tool_action,
                )
                out.append((seg.phase, cmd))
        return out


@dataclass(frozen=True)
class DualArmSegment:
    """One smoothly interpolated joint-space motion segment for dual FR3 arms."""

    phase: str
    lq_start: tuple[float, float, float, float, float, float, float]
    lq_end: tuple[float, float, float, float, float, float, float]
    lg_start: float
    lg_end: float
    rq_start: tuple[float, float, float, float, float, float, float]
    rq_end: tuple[float, float, float, float, float, float, float]
    rg_start: float
    rg_end: float
    steps: int


class DualArmTrajectoryBuilder:
    """Deterministic IK-backed trajectory builder for dual-arm FR3 scripted policies."""

    def __init__(
        self,
        kinematics: FR3Kinematics,
        robot_cfg: DualFR3WorkcellCfg = DUAL_FR3_DEFAULT_CFG,
    ) -> None:
        self._kin = kinematics
        self._cfg = robot_cfg
        self._lq = robot_cfg.left_arm.ready_arm_q
        self._lg = robot_cfg.left_arm.ready_gripper_width
        self._rq = robot_cfg.right_arm.ready_arm_q
        self._rg = robot_cfg.right_arm.ready_gripper_width
        self._segments: list[DualArmSegment] = []

    def move_both(
        self,
        phase: str,
        left_pos: tuple[float, float, float] | None = None,
        left_yaw: float = 0.0,
        left_pitch: float = 0.0,
        left_grip: float | None = None,
        right_pos: tuple[float, float, float] | None = None,
        right_yaw: float = 0.0,
        right_pitch: float = 0.0,
        right_grip: float | None = None,
        steps: int = 24,
    ) -> None:
        lq_end = self._lq
        if left_pos is not None:
            lquat = quat_from_z_down_yaw(left_yaw, left_pitch)
            lq_end = self._kin.solve_world_ik(
                left_pos, lquat, self._cfg.left_arm, seed_q=self._lq, iterations=40
            ).arm_q
        rq_end = self._rq
        if right_pos is not None:
            rquat = quat_from_z_down_yaw(right_yaw, right_pitch)
            rq_end = self._kin.solve_world_ik(
                right_pos, rquat, self._cfg.right_arm, seed_q=self._rq, iterations=40
            ).arm_q
        lg_end = self._lg if left_grip is None else float(left_grip)
        rg_end = self._rg if right_grip is None else float(right_grip)

        self._segments.append(
            DualArmSegment(
                phase=phase,
                lq_start=self._lq,
                lq_end=lq_end,
                lg_start=self._lg,
                lg_end=lg_end,
                rq_start=self._rq,
                rq_end=rq_end,
                rg_start=self._rg,
                rg_end=rg_end,
                steps=max(1, int(steps)),
            )
        )
        self._lq = lq_end
        self._lg = lg_end
        self._rq = rq_end
        self._rg = rg_end

    def move_ready(self, phase: str, steps: int = 24) -> None:
        self._segments.append(
            DualArmSegment(
                phase=phase,
                lq_start=self._lq,
                lq_end=self._cfg.left_arm.ready_arm_q,
                lg_start=self._lg,
                lg_end=self._cfg.left_arm.ready_gripper_width,
                rq_start=self._rq,
                rq_end=self._cfg.right_arm.ready_arm_q,
                rg_start=self._rg,
                rg_end=self._cfg.right_arm.ready_gripper_width,
                steps=max(1, int(steps)),
            )
        )
        self._lq = self._cfg.left_arm.ready_arm_q
        self._lg = self._cfg.left_arm.ready_gripper_width
        self._rq = self._cfg.right_arm.ready_arm_q
        self._rg = self._cfg.right_arm.ready_gripper_width

    def hold(self, phase: str, steps: int = 8) -> None:
        self.move_both(phase=phase, steps=steps)

    def build_commands(self) -> list[tuple[str, DualArmCommand]]:
        out: list[tuple[str, DualArmCommand]] = []
        for seg in self._segments:
            for k in range(1, seg.steps + 1):
                a = cosine_blend(k / seg.steps)
                lq = lerp_q(seg.lq_start, seg.lq_end, a)
                rq = lerp_q(seg.rq_start, seg.rq_end, a)
                lg = float(seg.lg_start + a * (seg.lg_end - seg.lg_start))
                rg = float(seg.rg_start + a * (seg.rg_end - seg.rg_start))
                cmd = DualArmCommand(
                    left_arm_q=lq,  # type: ignore[arg-type]
                    left_gripper_width=lg,
                    right_arm_q=rq,  # type: ignore[arg-type]
                    right_gripper_width=rg,
                )
                out.append((seg.phase, cmd))
        return out


__all__ = [
    "DualArmSegment",
    "DualArmTrajectoryBuilder",
    "DualFR3Handles",
    "FR3ArmHandles",
    "FR3Kinematics",
    "SINGLE_FR3_DEFAULT_MOUNT",
    "SingleArmSegment",
    "SingleArmTrajectoryBuilder",
    "add_single_fr3_to_builder",
    "cosine_blend",
    "find_arm_finger_bodies",
    "lerp_q",
    "quat_from_z_down_yaw",
    "quat_rotate_vec",
    "quat_to_yaw_and_tilt",
    "set_condim_range",
    "wrap_angle",
    "yaw_xform",
]
