"""Shared Single-arm FR3 Newton builder, kinematics, and geometry helpers for PCB repair tasks."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import newton
import numpy as np
import warp as wp
from shapely.affinity import rotate, translate
from shapely.geometry import Polygon, box

from faultbench.core.types import ActionCommand, ArmCommand, DualArmCommand, RobotCommand
from faultbench.sim.dual_fr3 import (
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


SINGLE_FR3_MOUNT = FR3ArmMountCfg(
    name="fr3_arm",
    base_pos=(-0.48, 0.0, 0.0),
    base_yaw_rad=0.0,
    ready_arm_q=(0.0, -0.55, 0.0, -2.20, 0.0, 1.65, 0.785),
    ready_gripper_width=0.035,
)


@dataclass(frozen=True)
class SingleFR3SimCfg:
    """Standard Newton SolverMuJoCo stepping parameters for single-FR3 PCB repair tasks."""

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
    """Rigid-body world pose extracted from Newton state buffers."""

    pos: tuple[float, float, float]
    quat_xyzw: tuple[float, float, float, float]
    yaw_rad: float
    tilt_rad: float

    def to_canonical_dict(self) -> dict[str, Any]:
        return {
            "pos": [round(v, 5) for v in self.pos],
            "quat_xyzw": [round(v, 5) for v in self.quat_xyzw],
            "yaw_rad": round(self.yaw_rad, 5),
            "tilt_rad": round(self.tilt_rad, 5),
        }


def yaw_xform(x: float, y: float, z: float, yaw_rad: float = 0.0) -> wp.transform:
    """Create a Warp transform with translation (x, y, z) and rotation about world Z."""
    rot = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), float(yaw_rad))
    return wp.transform(wp.vec3(float(x), float(y), float(z)), rot)


def quat_to_yaw_and_tilt(q_xyzw: np.ndarray) -> tuple[float, float]:
    """Extract yaw [rad] and tilt from world +Z [rad] from an xyzw quaternion."""
    x, y, z, w = float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2]), float(q_xyzw[3])
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    cos_tilt = max(-1.0, min(1.0, 1.0 - 2.0 * (x * x + y * y)))
    tilt = math.acos(cos_tilt)
    return float(yaw), float(tilt)


def body_pose_from_state(body_q: np.ndarray, body_idx: int) -> BodyPose:
    """Read a typed BodyPose from a Newton ``state.body_q`` numpy array."""
    row = body_q[body_idx]
    yaw, tilt = quat_to_yaw_and_tilt(row[3:7])
    return BodyPose(
        pos=(float(row[0]), float(row[1]), float(row[2])),
        quat_xyzw=(float(row[3]), float(row[4]), float(row[5]), float(row[6])),
        yaw_rad=yaw,
        tilt_rad=tilt,
    )


def oriented_rect_polygon(
    center_xy: tuple[float, float],
    size_xy: tuple[float, float],
    yaw_rad: float = 0.0,
) -> Polygon:
    """Build a 2D Shapely oriented rectangle polygon."""
    hx, hy = 0.5 * size_xy[0], 0.5 * size_xy[1]
    rect = box(-hx, -hy, hx, hy)
    if abs(yaw_rad) > 1e-9:
        rect = rotate(rect, yaw_rad, origin=(0.0, 0.0), use_radians=True)
    return translate(rect, xoff=center_xy[0], yoff=center_xy[1])


def angle_diff_pi_symmetric(a: float, b: float) -> float:
    """Smallest angular difference modulo pi [rad]."""
    diff = (a - b + 0.5 * math.pi) % math.pi - 0.5 * math.pi
    return abs(diff)


def add_single_fr3_to_builder(
    builder: newton.ModelBuilder,
    mount: FR3ArmMountCfg = SINGLE_FR3_MOUNT,
    cfg: DualFR3WorkcellCfg = DUAL_FR3_DEFAULT_CFG,
) -> FR3ArmHandles:
    """Register MuJoCo attributes and add a single FR3 arm + Franka Hand to ``builder``."""
    newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
    urdf_path = resolve_fr3_urdf_path(cfg)
    return _add_single_fr3(builder, urdf_path, mount, cfg)


def find_arm_finger_bodies(model: newton.Model, tcp_idx: int) -> tuple[int, int]:
    """Locate the left and right finger body indices for an FR3 arm by label."""
    body_labels = [str(lbl) for lbl in model.body_label]
    lo = max(0, tcp_idx - 4)
    hi = min(len(body_labels), tcp_idx + 8)
    lf = next(i for i in range(lo, hi) if "leftfinger" in body_labels[i].lower())
    rf = next(i for i in range(lo, hi) if "rightfinger" in body_labels[i].lower())
    return (lf, rf)


def extract_single_arm_command(command: ActionCommand) -> ArmCommand:
    """Extract the single-arm FR3 command from a RobotCommand (or legacy DualArmCommand)."""
    if isinstance(command, RobotCommand):
        arm = command.arms[0]
        if len(arm.joint_q) != 7:
            raise ValueError(f"Expected 7-DOF FR3 joint_q, got {len(arm.joint_q)}")
        return arm
    if isinstance(command, DualArmCommand):
        return ArmCommand("arm", command.left_arm_q, command.left_gripper_width, 0.0)
    raise TypeError(f"Unsupported command type: {type(command).__name__}")


def apply_single_fr3_targets(
    control: newton.Control,
    arm_handles: FR3ArmHandles,
    arm_cmd: ArmCommand,
) -> float:
    """Write 7-DOF arm + 2-finger gripper targets into ``control.joint_target_q``."""
    targets = control.joint_target_q.numpy()
    grip = 0.035 if arm_cmd.gripper_width is None else float(np.clip(arm_cmd.gripper_width, 0.0, 0.04))
    targets[arm_handles.dof_start : arm_handles.dof_start + 7] = arm_cmd.joint_q
    targets[arm_handles.dof_start + 7 : arm_handles.dof_start + 9] = (grip, grip)
    control.joint_target_q.assign(targets)
    return grip


def make_single_fr3_ready_command(
    mount: FR3ArmMountCfg = SINGLE_FR3_MOUNT,
    tool_action: float = 0.0,
) -> RobotCommand:
    """Create the default ready-pose RobotCommand for a single FR3 arm."""
    return RobotCommand.single_arm(
        joint_q=mount.ready_arm_q,
        gripper_width=mount.ready_gripper_width,
        robot_type="single_fr3",
        arm_id="arm",
        tool_action=tool_action,
    )


def build_mujoco_solver(
    model: newton.Model,
    sim_cfg: SingleFR3SimCfg,
) -> newton.solvers.SolverMuJoCo:
    """Construct the standard FaultBench Newton SolverMuJoCo instance."""
    use_cpu = sim_cfg.use_mujoco_cpu or wp.get_device().is_cpu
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


def add_static_box(
    builder: newton.ModelBuilder,
    center: tuple[float, float, float],
    half_extents: tuple[float, float, float],
    color: list[float],
    label: str,
    yaw_rad: float = 0.0,
    mu: float = 0.9,
) -> int:
    """Add a static box shape attached to the world (-1) and return its shape index."""
    s_idx = builder.shape_count
    builder.add_shape_box(
        body=-1,
        xform=yaw_xform(center[0], center[1], center[2], yaw_rad),
        hx=half_extents[0],
        hy=half_extents[1],
        hz=half_extents[2],
        cfg=newton.ModelBuilder.ShapeConfig(mu=mu, ke=4.0e4, kd=3.0e2),
        color=color,
        label=label,
    )
    return s_idx


def add_dynamic_box_body(
    builder: newton.ModelBuilder,
    center: tuple[float, float, float],
    half_extents: tuple[float, float, float],
    mass: float,
    color: list[float],
    label: str,
    yaw_rad: float = 0.0,
    mu: float = 1.5,
    condim_attr: Any | None = None,
) -> int:
    """Add a free-floating dynamic box rigid body with torsional friction (condim=4)."""
    hx, hy, hz = half_extents
    ix = max(1.0e-6, (1.0 / 12.0) * mass * ((2.0 * hy) ** 2 + (2.0 * hz) ** 2))
    iy = max(1.0e-6, (1.0 / 12.0) * mass * ((2.0 * hx) ** 2 + (2.0 * hz) ** 2))
    iz = max(1.0e-6, (1.0 / 12.0) * mass * ((2.0 * hx) ** 2 + (2.0 * hy) ** 2))
    inertia = wp.mat33(ix, 0.0, 0.0, 0.0, iy, 0.0, 0.0, 0.0, iz)
    xf = yaw_xform(center[0], center[1], center[2], yaw_rad)
    b_idx = builder.add_link(
        xform=xf,
        mass=mass,
        inertia=inertia,
        label=label,
    )
    s_idx = builder.shape_count
    builder.add_shape_box(
        body=b_idx,
        hx=hx,
        hy=hy,
        hz=hz,
        cfg=newton.ModelBuilder.ShapeConfig(mu=mu, ke=4.0e4, kd=3.0e2),
        color=color,
        label=f"{label}_shape",
    )
    if condim_attr is not None and condim_attr.values is not None:
        condim_attr.values[s_idx] = 4
    j_free = builder.add_joint_free(
        parent=-1,
        child=b_idx,
        parent_xform=xf,
        label=f"{label}_free",
    )
    builder.add_articulation([j_free], label=f"{label}_art")
    return b_idx


def add_dynamic_tool_body(
    builder: newton.ModelBuilder,
    center: tuple[float, float, float],
    handle_half_extents: tuple[float, float, float],
    tip_half_extents: tuple[float, float, float],
    tip_z_offset: float,
    mass: float,
    handle_color: list[float],
    tip_color: list[float],
    label: str,
    yaw_rad: float = 0.0,
    mu: float = 1.8,
    tip_mu: float = 0.8,
    condim_attr: Any | None = None,
) -> tuple[int, int]:
    """Add a graspable vertical micro-tool (handle + precision tip) and return (body_idx, tip_shape_idx)."""
    hx, hy, hz = handle_half_extents
    ix = max(3.0e-6, (1.0 / 12.0) * mass * ((2.0 * hy) ** 2 + (2.0 * hz) ** 2))
    iy = max(3.0e-6, (1.0 / 12.0) * mass * ((2.0 * hx) ** 2 + (2.0 * hz) ** 2))
    iz = max(2.0e-6, (1.0 / 12.0) * mass * ((2.0 * hx) ** 2 + (2.0 * hy) ** 2))
    inertia = wp.mat33(ix, 0.0, 0.0, 0.0, iy, 0.0, 0.0, 0.0, iz)
    xf = yaw_xform(center[0], center[1], center[2], yaw_rad)
    b_idx = builder.add_link(
        xform=xf,
        mass=mass,
        inertia=inertia,
        label=label,
    )
    s_handle = builder.shape_count
    builder.add_shape_box(
        body=b_idx,
        hx=hx,
        hy=hy,
        hz=hz,
        cfg=newton.ModelBuilder.ShapeConfig(mu=mu, ke=4.0e4, kd=3.0e2),
        color=handle_color,
        label=f"{label}_handle",
    )
    s_tip = builder.shape_count
    builder.add_shape_box(
        body=b_idx,
        xform=wp.transform(wp.vec3(0.0, 0.0, tip_z_offset), wp.quat_identity()),
        hx=tip_half_extents[0],
        hy=tip_half_extents[1],
        hz=tip_half_extents[2],
        cfg=newton.ModelBuilder.ShapeConfig(mu=tip_mu, ke=4.0e4, kd=3.0e2),
        color=tip_color,
        label=f"{label}_tip",
    )
    if condim_attr is not None and condim_attr.values is not None:
        condim_attr.values[s_handle] = 4
        condim_attr.values[s_tip] = 4
    j_free = builder.add_joint_free(
        parent=-1,
        child=b_idx,
        parent_xform=xf,
        label=f"{label}_free",
    )
    builder.add_articulation([j_free], label=f"{label}_art")
    return b_idx, s_tip


@dataclass(frozen=True)
class SingleFR3Waypoint:
    """Single-arm FR3 waypoint segment for deterministic scripted policies."""

    name: str
    pos: tuple[float, float, float] | None  # None -> ready posture
    yaw: float
    grip: float
    duration_steps: int
    pitch: float = 0.0
    tool_action: float = 0.0


class SingleFR3WaypointPolicy:
    """Base deterministic waypoint-interpolating controller emitting ``RobotCommand``."""

    def __init__(
        self,
        name: str,
        mount: FR3ArmMountCfg = SINGLE_FR3_MOUNT,
        robot_cfg: DualFR3WorkcellCfg = DUAL_FR3_DEFAULT_CFG,
        kinematics: FR3Kinematics | None = None,
    ) -> None:
        self.name = name
        self._mount = mount
        self._robot_cfg = robot_cfg
        self._kin = kinematics if kinematics is not None else FR3Kinematics(robot_cfg)
        self._waypoints: list[SingleFR3Waypoint] = []
        self._wp_idx = 0
        self._wp_step = 0
        self._start_q = np.array(mount.ready_arm_q, dtype=np.float64)
        self._target_q = self._start_q.copy()
        self._start_g = float(mount.ready_gripper_width)
        self._target_g = float(mount.ready_gripper_width)
        self._done = False
        self._phase_name = "INIT"

    @property
    def is_done(self) -> bool:
        return self._done

    @property
    def phase_name(self) -> str:
        return self._phase_name

    def _build_plan(self, snapshot: Any) -> list[SingleFR3Waypoint]:
        raise NotImplementedError

    def reset(self, env: Any) -> None:
        self._waypoints = []
        self._wp_idx = 0
        self._wp_step = 0
        self._start_q = np.array(self._mount.ready_arm_q, dtype=np.float64)
        self._target_q = self._start_q.copy()
        self._start_g = float(self._mount.ready_gripper_width)
        self._target_g = float(self._mount.ready_gripper_width)
        self._done = False
        self._phase_name = "INIT"

    def _load_waypoint(self, idx: int, current_q: np.ndarray, current_g: float) -> None:
        wp_item = self._waypoints[idx]
        self._wp_idx = idx
        self._wp_step = 0
        self._phase_name = wp_item.name
        self._start_q = current_q.copy()
        self._start_g = float(current_g)
        self._target_g = float(wp_item.grip)

        if wp_item.pos is None:
            self._target_q = np.array(self._mount.ready_arm_q, dtype=np.float64)
        else:
            quat = quat_from_z_down_yaw(wp_item.yaw, wp_item.pitch)
            ik_res = self._kin.solve_world_ik(
                wp_item.pos,
                quat,
                self._mount,
                seed_q=tuple(float(v) for v in current_q),
                iterations=48,
            )
            self._target_q = np.array(ik_res.arm_q, dtype=np.float64)

    def act(self, snapshot: Any) -> RobotCommand:
        if not self._waypoints:
            self._waypoints = self._build_plan(snapshot)
            cur_q = np.array(snapshot.arm_q, dtype=np.float64)
            cur_g = float(snapshot.gripper_width)
            self._load_waypoint(0, cur_q, cur_g)

        if self._done:
            return RobotCommand.single_arm(
                joint_q=tuple(float(v) for v in self._target_q),
                gripper_width=self._target_g,
                robot_type="single_fr3",
                arm_id="arm",
                tool_action=0.0,
            )

        wp_item = self._waypoints[self._wp_idx]
        self._wp_step += 1
        alpha = min(1.0, self._wp_step / max(1, wp_item.duration_steps))
        # Smoothstep interpolation for gentle acceleration and zero solver shock
        smooth = alpha * alpha * (3.0 - 2.0 * alpha)
        q_cmd = (1.0 - smooth) * self._start_q + smooth * self._target_q
        g_cmd = (1.0 - smooth) * self._start_g + smooth * self._target_g

        cmd = RobotCommand.single_arm(
            joint_q=tuple(float(v) for v in q_cmd),
            gripper_width=float(np.clip(g_cmd, 0.0, 0.04)),
            robot_type="single_fr3",
            arm_id="arm",
            tool_action=float(wp_item.tool_action),
        )

        if self._wp_step >= wp_item.duration_steps:
            if self._wp_idx + 1 < len(self._waypoints):
                self._load_waypoint(self._wp_idx + 1, self._target_q, self._target_g)
            else:
                self._done = True
                self._phase_name = "COMPLETE"

        return cmd
