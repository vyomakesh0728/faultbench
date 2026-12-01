"""Shared physics, geometry, single-arm FR3 builder, and IK trajectory helpers for Liquid Cooling tasks."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import newton
import numpy as np
import warp as wp

from faultbench.core.types import DualArmCommand, RobotCommand
from faultbench.sim.dual_fr3 import (
    FR3ArmHandles,
    FR3Kinematics,
    quat_from_z_down_yaw,
    resolve_fr3_urdf_path,
)
from faultbench_assets.robots.dual_fr3_cfg import (
    DUAL_FR3_DEFAULT_CFG,
    DualFR3WorkcellCfg,
    FR3ArmMountCfg,
)


SINGLE_FR3_DEFAULT_MOUNT = FR3ArmMountCfg(
    name="fr3_single",
    base_pos=(-0.44, 0.0, 0.0),
    base_yaw_rad=0.0,
    ready_arm_q=(0.0, -0.52, 0.0, -2.18, 0.0, 1.66, 0.785),
    ready_gripper_width=0.035,
)


@dataclass(frozen=True)
class SimCfg:
    """Newton SolverMuJoCo stepping parameters shared across liquid cooling tasks."""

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
class BodyPose:
    """World-frame rigid body pose with derived yaw and tilt angles."""

    pos: tuple[float, float, float]
    quat_xyzw: tuple[float, float, float, float]
    yaw_rad: float
    tilt_rad: float

    def to_canonical_dict(self) -> dict[str, Any]:
        return {
            "pos": [round(v, 5) for v in self.pos],
            "quat": [round(v, 5) for v in self.quat_xyzw],
            "yaw": round(self.yaw_rad, 5),
            "tilt": round(self.tilt_rad, 5),
        }


def yaw_xform(x: float, y: float, z: float, yaw_rad: float = 0.0) -> wp.transform:
    """Construct a Warp transform with Z-axis yaw rotation."""
    rot = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), float(yaw_rad))
    return wp.transform(wp.vec3(float(x), float(y), float(z)), rot)


def quat_to_yaw_and_tilt(q_xyzw: np.ndarray) -> tuple[float, float]:
    """Extract world-Z yaw [rad] and tilt angle from vertical [rad] from xyzw quaternion."""
    x, y, z, w = float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2]), float(q_xyzw[3])
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    cos_tilt = max(-1.0, min(1.0, 1.0 - 2.0 * (x * x + y * y)))
    tilt = math.acos(cos_tilt)
    return float(yaw), float(tilt)


def read_body_pose(body_q: np.ndarray, body_idx: int) -> BodyPose:
    """Read a typed ``BodyPose`` from Newton ``state.body_q`` numpy array."""
    tf = body_q[body_idx]
    yaw, tilt = quat_to_yaw_and_tilt(tf[3:7])
    return BodyPose(
        pos=(float(tf[0]), float(tf[1]), float(tf[2])),
        quat_xyzw=(float(tf[3]), float(tf[4]), float(tf[5]), float(tf[6])),
        yaw_rad=yaw,
        tilt_rad=tilt,
    )


def wrap_angle(angle_rad: float) -> float:
    """Wrap angle to [-pi, pi]."""
    return float((angle_rad + math.pi) % (2.0 * math.pi) - math.pi)


def cosine_blend(alpha: float) -> float:
    """Smooth C1 cosine interpolation in [0, 1]."""
    a = max(0.0, min(1.0, float(alpha)))
    return 0.5 - 0.5 * math.cos(math.pi * a)


def local_to_world_xy(
    origin_xy: tuple[float, float],
    yaw_rad: float,
    local_x: float,
    local_y: float,
) -> tuple[float, float]:
    """Transform a 2D point from fixture-local coordinates to world XY."""
    c = math.cos(yaw_rad)
    s = math.sin(yaw_rad)
    return (
        float(origin_xy[0] + c * local_x - s * local_y),
        float(origin_xy[1] + s * local_x + c * local_y),
    )


def find_arm_fingers(model: newton.Model, tcp_body_idx: int) -> tuple[int, int]:
    """Resolve FR3 left/right finger body indices by label near ``tcp_body_idx``."""
    labels = [str(lbl) for lbl in model.body_label]
    lo = max(0, tcp_body_idx - 4)
    hi = min(len(labels), tcp_body_idx + 8)
    lf = next(i for i in range(lo, hi) if "leftfinger" in labels[i].lower())
    rf = next(i for i in range(lo, hi) if "rightfinger" in labels[i].lower())
    return (lf, rf)


def add_single_fr3_to_builder(
    builder: newton.ModelBuilder,
    mount: FR3ArmMountCfg = SINGLE_FR3_DEFAULT_MOUNT,
    cfg: DualFR3WorkcellCfg = DUAL_FR3_DEFAULT_CFG,
) -> FR3ArmHandles:
    """Register MuJoCo attributes and add one FR3 + Franka Hand arm to ``builder``."""
    newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
    urdf_path = resolve_fr3_urdf_path(cfg)

    body_start = builder.body_count
    q_start = len(builder.joint_q)
    dof_start = builder.joint_dof_count
    shape_start = builder.shape_count

    builder.add_urdf(
        urdf_path,
        xform=yaw_xform(mount.base_pos[0], mount.base_pos[1], mount.base_pos[2], mount.base_yaw_rad),
        floating=False,
        enable_self_collisions=False,
        parse_visuals_as_colliders=False,
        joint_damping_mode="passive",
    )

    body_end = builder.body_count
    q_end = len(builder.joint_q)
    dof_end = builder.joint_dof_count
    shape_end = builder.shape_count

    if q_end - q_start != 9 or dof_end - dof_start != 9:
        raise RuntimeError(f"Unexpected FR3 DOF count: q={q_end - q_start}, dof={dof_end - dof_start}")

    init_q = list(mount.ready_arm_q) + [mount.ready_gripper_width, mount.ready_gripper_width]
    builder.joint_q[q_start:q_end] = init_q
    builder.joint_target_q[dof_start:dof_end] = init_q
    builder.joint_target_ke[dof_start:dof_end] = list(cfg.arm_kp) + [cfg.gripper_kp, cfg.gripper_kp]
    builder.joint_target_kd[dof_start:dof_end] = list(cfg.arm_kd) + [cfg.gripper_kd, cfg.gripper_kd]
    builder.joint_effort_limit[dof_start:dof_end] = list(cfg.arm_effort_limit) + [
        cfg.gripper_effort_limit,
        cfg.gripper_effort_limit,
    ]
    builder.joint_armature[dof_start:dof_end] = list(cfg.arm_armature) + [
        cfg.gripper_armature,
        cfg.gripper_armature,
    ]

    if "mujoco:jnt_actgravcomp" in builder.custom_attributes:
        gravcomp_jnt = builder.custom_attributes["mujoco:jnt_actgravcomp"]
        if gravcomp_jnt.values is None:
            gravcomp_jnt.values = {}
        for dof_idx in range(dof_start, dof_start + 7):
            gravcomp_jnt.values[dof_idx] = True

    if "mujoco:gravcomp" in builder.custom_attributes:
        gravcomp_body = builder.custom_attributes["mujoco:gravcomp"]
        if gravcomp_body.values is None:
            gravcomp_body.values = {}
        for body_idx in range(body_start + 2, body_end):
            gravcomp_body.values[body_idx] = 1.0

    left_finger_body = body_start + cfg.left_finger_body_offset
    right_finger_body = body_start + cfg.right_finger_body_offset
    condim_attr = builder.custom_attributes.get("mujoco:condim")
    if condim_attr is not None and condim_attr.values is None:
        condim_attr.values = {}

    for s_idx in range(shape_start, shape_end):
        if builder.shape_body[s_idx] in (left_finger_body, right_finger_body):
            builder.shape_material_mu[s_idx] = cfg.finger_friction_mu
            if condim_attr is not None:
                condim_attr.values[s_idx] = 4

    return FR3ArmHandles(
        name=mount.name,
        mount=mount,
        body_start=body_start,
        body_end=body_end,
        tcp_body_idx=body_start + cfg.tcp_body_offset,
        left_finger_body_idx=left_finger_body,
        right_finger_body_idx=right_finger_body,
        q_start=q_start,
        q_end=q_end,
        dof_start=dof_start,
        dof_end=dof_end,
        shape_start=shape_start,
        shape_end=shape_end,
    )


def create_mujoco_solver(model: newton.Model, sim_cfg: SimCfg) -> newton.solvers.SolverMuJoCo:
    """Create a deterministic Newton SolverMuJoCo matching the FaultBench reference settings."""
    use_cpu = sim_cfg.use_mujoco_cpu or (wp.get_device().is_cpu)
    return newton.solvers.SolverMuJoCo(
        model,
        use_mujoco_cpu=use_cpu,
        use_mujoco_contacts=True,
        solver="newton",
        integrator="implicitfast",
        iterations=sim_cfg.solver_iterations,
        ls_iterations=sim_cfg.ls_iterations,
        nconmax=sim_cfg.nconmax,
        njmax=sim_cfg.njmax,
        cone="elliptic",
        impratio=100.0,
    )


def set_condim_for_range(builder: newton.ModelBuilder, s0: int, s1: int, condim: int = 4) -> None:
    """Assign MuJoCo contact dimensionality (e.g., condim=4 torsional friction) to shapes [s0, s1)."""
    condim_attr = builder.custom_attributes.get("mujoco:condim")
    if condim_attr is None:
        return
    if condim_attr.values is None:
        condim_attr.values = {}
    for s_idx in range(s0, s1):
        condim_attr.values[s_idx] = condim


@dataclass(frozen=True)
class DualArmWaypoint:
    """Synchronized dual-FR3 Cartesian waypoint segment."""

    name: str
    left_pos: tuple[float, float, float] | None
    left_yaw: float
    left_grip: float
    right_pos: tuple[float, float, float] | None
    right_yaw: float
    right_grip: float
    duration_steps: int
    left_pitch: float = 0.0
    right_pitch: float = 0.0


@dataclass(frozen=True)
class SingleArmWaypoint:
    """Single-FR3 Cartesian waypoint segment."""

    name: str
    pos: tuple[float, float, float] | None
    yaw: float
    grip: float
    duration_steps: int
    pitch: float = 0.0
    tool_action: float = 0.0


class DualArmWaypointRunner:
    """Smooth cosine-interpolated joint-space runner for ``DualArmWaypoint`` sequences."""

    def __init__(self, robot_cfg: DualFR3WorkcellCfg, kin: FR3Kinematics) -> None:
        self._cfg = robot_cfg
        self._kin = kin
        self._waypoints: list[DualArmWaypoint] = []
        self._idx = 0
        self._step = 0
        self._start_lq = np.array(robot_cfg.left_arm.ready_arm_q, dtype=np.float64)
        self._start_rq = np.array(robot_cfg.right_arm.ready_arm_q, dtype=np.float64)
        self._start_lg = robot_cfg.left_arm.ready_gripper_width
        self._start_rg = robot_cfg.right_arm.ready_gripper_width
        self._target_lq = self._start_lq.copy()
        self._target_rq = self._start_rq.copy()
        self._target_lg = self._start_lg
        self._target_rg = self._start_rg
        self._done = False
        self._phase_name = "INIT"

    @property
    def is_done(self) -> bool:
        return self._done

    @property
    def phase_name(self) -> str:
        return self._phase_name

    def load(
        self,
        waypoints: list[DualArmWaypoint],
        cur_left_q: tuple[float, ...],
        cur_left_g: float,
        cur_right_q: tuple[float, ...],
        cur_right_g: float,
    ) -> None:
        self._waypoints = list(waypoints)
        self._idx = 0
        self._step = 0
        self._done = len(self._waypoints) == 0
        self._start_lq = np.array(cur_left_q, dtype=np.float64)
        self._start_rq = np.array(cur_right_q, dtype=np.float64)
        self._start_lg = float(cur_left_g)
        self._start_rg = float(cur_right_g)
        if not self._done:
            self._prepare_current()

    def _prepare_current(self) -> None:
        wp_cur = self._waypoints[self._idx]
        self._phase_name = wp_cur.name
        self._step = 0
        if wp_cur.left_pos is None:
            self._target_lq = np.array(self._cfg.left_arm.ready_arm_q, dtype=np.float64)
        else:
            q_des = quat_from_z_down_yaw(wp_cur.left_yaw, wp_cur.left_pitch)
            ik_res = self._kin.solve_world_ik(
                wp_cur.left_pos, q_des, self._cfg.left_arm, seed_q=tuple(self._start_lq.tolist())
            )
            self._target_lq = np.array(ik_res.arm_q, dtype=np.float64)
        if wp_cur.right_pos is None:
            self._target_rq = np.array(self._cfg.right_arm.ready_arm_q, dtype=np.float64)
        else:
            q_des = quat_from_z_down_yaw(wp_cur.right_yaw, wp_cur.right_pitch)
            ik_res = self._kin.solve_world_ik(
                wp_cur.right_pos, q_des, self._cfg.right_arm, seed_q=tuple(self._start_rq.tolist())
            )
            self._target_rq = np.array(ik_res.arm_q, dtype=np.float64)
        self._target_lg = float(wp_cur.left_grip)
        self._target_rg = float(wp_cur.right_grip)

    def next_command(self) -> DualArmCommand:
        if self._done:
            return DualArmCommand(
                left_arm_q=tuple(float(v) for v in self._target_lq),  # type: ignore[arg-type]
                left_gripper_width=self._target_lg,
                right_arm_q=tuple(float(v) for v in self._target_rq),  # type: ignore[arg-type]
                right_gripper_width=self._target_rg,
            )
        wp_cur = self._waypoints[self._idx]
        self._step += 1
        alpha = cosine_blend(self._step / max(1, wp_cur.duration_steps))
        lq = (1.0 - alpha) * self._start_lq + alpha * self._target_lq
        rq = (1.0 - alpha) * self._start_rq + alpha * self._target_rq
        lg = (1.0 - alpha) * self._start_lg + alpha * self._target_lg
        rg = (1.0 - alpha) * self._start_rg + alpha * self._target_rg

        if self._step >= wp_cur.duration_steps:
            self._start_lq = self._target_lq.copy()
            self._start_rq = self._target_rq.copy()
            self._start_lg = self._target_lg
            self._start_rg = self._target_rg
            self._idx += 1
            if self._idx >= len(self._waypoints):
                self._done = True
                self._phase_name = "DONE"
            else:
                self._prepare_current()

        return DualArmCommand(
            left_arm_q=tuple(float(v) for v in lq),  # type: ignore[arg-type]
            left_gripper_width=float(np.clip(lg, 0.0, 0.04)),
            right_arm_q=tuple(float(v) for v in rq),  # type: ignore[arg-type]
            right_gripper_width=float(np.clip(rg, 0.0, 0.04)),
        )


class SingleArmWaypointRunner:
    """Smooth cosine-interpolated joint-space runner for ``SingleArmWaypoint`` sequences."""

    def __init__(self, mount: FR3ArmMountCfg, kin: FR3Kinematics) -> None:
        self._mount = mount
        self._kin = kin
        self._waypoints: list[SingleArmWaypoint] = []
        self._idx = 0
        self._step = 0
        self._start_q = np.array(mount.ready_arm_q, dtype=np.float64)
        self._start_g = mount.ready_gripper_width
        self._target_q = self._start_q.copy()
        self._target_g = self._start_g
        self._tool_action = 0.0
        self._done = False
        self._phase_name = "INIT"

    @property
    def is_done(self) -> bool:
        return self._done

    @property
    def phase_name(self) -> str:
        return self._phase_name

    def load(
        self,
        waypoints: list[SingleArmWaypoint],
        cur_q: tuple[float, ...],
        cur_g: float,
    ) -> None:
        self._waypoints = list(waypoints)
        self._idx = 0
        self._step = 0
        self._done = len(self._waypoints) == 0
        self._start_q = np.array(cur_q, dtype=np.float64)
        self._start_g = float(cur_g)
        if not self._done:
            self._prepare_current()

    def _prepare_current(self) -> None:
        wp_cur = self._waypoints[self._idx]
        self._phase_name = wp_cur.name
        self._step = 0
        if wp_cur.pos is None:
            self._target_q = np.array(self._mount.ready_arm_q, dtype=np.float64)
        else:
            q_des = quat_from_z_down_yaw(wp_cur.yaw, wp_cur.pitch)
            ik_res = self._kin.solve_world_ik(
                wp_cur.pos, q_des, self._mount, seed_q=tuple(self._start_q.tolist())
            )
            self._target_q = np.array(ik_res.arm_q, dtype=np.float64)
        self._target_g = float(wp_cur.grip)
        self._tool_action = float(wp_cur.tool_action)

    def next_command(self) -> RobotCommand:
        if self._done:
            return RobotCommand.single_arm(
                joint_q=tuple(float(v) for v in self._target_q),
                gripper_width=float(np.clip(self._target_g, 0.0, 0.04)),
                robot_type="single_fr3",
                arm_id="fr3",
                tool_action=self._tool_action,
            )
        wp_cur = self._waypoints[self._idx]
        self._step += 1
        alpha = cosine_blend(self._step / max(1, wp_cur.duration_steps))
        q = (1.0 - alpha) * self._start_q + alpha * self._target_q
        g = (1.0 - alpha) * self._start_g + alpha * self._target_g
        tool_act = float(wp_cur.tool_action)

        if self._step >= wp_cur.duration_steps:
            self._start_q = self._target_q.copy()
            self._start_g = self._target_g
            self._idx += 1
            if self._idx >= len(self._waypoints):
                self._done = True
                self._phase_name = "DONE"
            else:
                self._prepare_current()

        return RobotCommand.single_arm(
            joint_q=tuple(float(v) for v in q),
            gripper_width=float(np.clip(g, 0.0, 0.04)),
            robot_type="single_fr3",
            arm_id="fr3",
            tool_action=tool_act,
        )
