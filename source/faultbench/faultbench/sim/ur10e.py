"""Single-arm 6-DOF Universal Robots UR10e Newton builder and analytic IK solver.

Loads Newton's ``universal_robots_ur10/usd/ur10_instanceable.usda`` asset with
MuJoCo gravity compensation, high-payload PD joint position targets, and an
optional end-effector tool tip mounted on ``wrist_3_link`` (local +Y flange axis).
Designed to pair directly with 6-DOF ``RobotCommand`` actions from
``faultbench.core.types``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import newton
import newton.ik as ik
import newton.utils
import numpy as np
import warp as wp

from faultbench.core.types import RobotCommand


@dataclass(frozen=True)
class UR10eMountCfg:
    """Mounting pose and default ready posture for a 6-DOF UR10e arm."""

    name: str = "ur10e"
    base_pos: tuple[float, float, float] = (-0.62, 0.0, 0.0)
    base_yaw_rad: float = 0.0
    ready_arm_q: tuple[float, float, float, float, float, float] = (
        0.0,
        -1.25,
        1.75,
        -2.07,
        -1.5708,
        0.0,
    )


@dataclass(frozen=True)
class UR10eCfg:
    """Configuration for a 6-DOF UR10e high-payload server-rack repair arm."""

    newton_asset_name: str = "universal_robots_ur10"
    usd_relpath: str = "usd/ur10_instanceable.usda"
    mount: UR10eMountCfg = UR10eMountCfg()
    arm_kp: tuple[float, ...] = (5500.0, 5500.0, 4500.0, 2600.0, 2200.0, 1800.0)
    arm_kd: tuple[float, ...] = (500.0, 500.0, 420.0, 240.0, 200.0, 160.0)
    arm_effort_limit: tuple[float, ...] = (330.0, 330.0, 150.0, 56.0, 56.0, 56.0)
    arm_armature: tuple[float, ...] = (0.45, 0.45, 0.35, 0.18, 0.15, 0.12)
    # In ur10_instanceable.usda (with collapse_fixed_joints=True), wrist_3_link is body offset 6
    # and the tool flange axis points along wrist_3_link local +Y (flange face at +0.0922 m).
    wrist_body_offset: int = 6
    tcp_local_offset: tuple[float, float, float] = (0.0, 0.145, 0.0)
    attach_tool_pusher: bool = True
    tool_friction_mu: float = 1.2


UR10E_DEFAULT_CFG = UR10eCfg()


@dataclass(frozen=True)
class UR10eHandles:
    """Typed Newton index table for a 6-DOF UR10e arm."""

    name: str
    mount: UR10eMountCfg
    body_start: int
    body_end: int
    wrist_body_idx: int
    tcp_local_offset: tuple[float, float, float]
    q_start: int
    q_end: int  # 6 revolute DOFs
    dof_start: int
    dof_end: int
    shape_start: int
    shape_end: int
    tool_shape_label: str | None = None


@dataclass(frozen=True)
class UR10eIKResult:
    """Result of a 6-DOF UR10e inverse kinematics solve."""

    arm_q: tuple[float, float, float, float, float, float]
    pos_error_m: float
    rot_error_rad: float
    converged: bool


def resolve_ur10e_usd_path(cfg: UR10eCfg = UR10E_DEFAULT_CFG) -> Path:
    """Resolve (and cache if needed) the official UR10 USD asset from newton-assets."""
    asset_dir = newton.utils.download_asset(cfg.newton_asset_name)
    usd_path = Path(asset_dir) / cfg.usd_relpath
    if not usd_path.exists():
        raise FileNotFoundError(f"Expected UR10e USD asset at {usd_path}")
    return usd_path


def _mount_xform(mount: UR10eMountCfg) -> wp.transform:
    pos = wp.vec3(*mount.base_pos)
    rot = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), float(mount.base_yaw_rad))
    return wp.transform(pos, rot)


def ur10e_quat_from_tool_down_yaw(
    yaw_rad: float = 0.0,
    pitch_rad: float = 0.0,
) -> tuple[float, float, float, float]:
    """Return a Warp xyzw quaternion for ``wrist_3_link`` with tool (+Y) pointing down (-world Z).

    At ``yaw_rad=0, pitch_rad=0``:
      - local ``+Y`` (tool axis) -> ``(0, 0, -1)``
      - local ``+Z`` -> ``(1, 0, 0)``
      - local ``+X`` -> ``(0, -1, 0)``
    """
    # Base rotation mapping local +Y -> -Z, +Z -> +X, +X -> -Y:
    # Matches the wrist_3 orientation at ready_arm_q = (0, -1.25, 1.75, -2.07, -1.5708, 0).
    q_base = wp.quat(-0.5, 0.5, -0.5, 0.5)
    q_yaw = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), float(yaw_rad))
    q_pitch = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), float(pitch_rad))
    q = q_pitch * q_yaw * q_base
    return (float(q[0]), float(q[1]), float(q[2]), float(q[3]))


def make_ur10e_command(
    joint_q: tuple[float, float, float, float, float, float],
    *,
    tool_action: float = 0.0,
    arm_id: str = "ur10e",
) -> RobotCommand:
    """Create a validated 6-DOF ``RobotCommand`` for a UR10e arm."""
    if len(joint_q) != 6:
        raise ValueError(f"UR10e requires 6 joint targets, got {len(joint_q)}")
    return RobotCommand.single_arm(
        joint_q=tuple(float(v) for v in joint_q),
        gripper_width=None,
        robot_type="ur10e",
        arm_id=arm_id,
        tool_action=float(tool_action),
    )


def add_ur10e_to_builder(
    builder: newton.ModelBuilder,
    cfg: UR10eCfg = UR10E_DEFAULT_CFG,
    mount: UR10eMountCfg | None = None,
) -> UR10eHandles:
    """Register MuJoCo attributes and add a 6-DOF UR10e arm to a Newton ModelBuilder."""
    newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
    active_mount = mount if mount is not None else cfg.mount
    usd_path = resolve_ur10e_usd_path(cfg)

    body_start = builder.body_count
    q_start = len(builder.joint_q)
    dof_start = builder.joint_dof_count
    shape_start = builder.shape_count

    builder.add_usd(
        str(usd_path),
        xform=_mount_xform(active_mount),
        collapse_fixed_joints=True,
        enable_self_collisions=False,
    )

    body_end = builder.body_count
    q_end = len(builder.joint_q)
    dof_end = builder.joint_dof_count

    if q_end - q_start != 6 or dof_end - dof_start != 6:
        raise RuntimeError(
            f"Unexpected UR10e DOF count for {active_mount.name}: q={q_end - q_start}, dof={dof_end - dof_start}"
        )

    init_q = list(active_mount.ready_arm_q)
    builder.joint_q[q_start:q_end] = init_q
    builder.joint_target_q[dof_start:dof_end] = init_q
    builder.joint_target_ke[dof_start:dof_end] = list(cfg.arm_kp)
    builder.joint_target_kd[dof_start:dof_end] = list(cfg.arm_kd)
    builder.joint_effort_limit[dof_start:dof_end] = list(cfg.arm_effort_limit)
    builder.joint_armature[dof_start:dof_end] = list(cfg.arm_armature)

    if "mujoco:jnt_actgravcomp" in builder.custom_attributes:
        gravcomp_jnt = builder.custom_attributes["mujoco:jnt_actgravcomp"]
        if gravcomp_jnt.values is None:
            gravcomp_jnt.values = {}
        for dof_idx in range(dof_start, dof_end):
            gravcomp_jnt.values[dof_idx] = True

    if "mujoco:gravcomp" in builder.custom_attributes:
        gravcomp_body = builder.custom_attributes["mujoco:gravcomp"]
        if gravcomp_body.values is None:
            gravcomp_body.values = {}
        for body_idx in range(body_start + 1, body_end):
            gravcomp_body.values[body_idx] = 1.0

    wrist_body_idx = body_start + cfg.wrist_body_offset
    tool_label: str | None = None
    if cfg.attach_tool_pusher:
        tool_label = f"/{active_mount.name}/RailServiceTool"
        tool_cfg = newton.ModelBuilder.ShapeConfig(
            mu=cfg.tool_friction_mu,
            ke=5.0e4,
            kd=4.0e2,
        )
        # Compact heavy-duty rack-rail engagement collar + probe tip along wrist_3 +Y
        builder.add_shape_box(
            body=wrist_body_idx,
            xform=wp.transform(wp.vec3(0.0, 0.118, 0.0), wp.quat_identity()),
            hx=0.018,
            hy=0.026,
            hz=0.018,
            cfg=tool_cfg,
            color=[0.20, 0.24, 0.28],
            label=f"/{active_mount.name}/ToolMount",
        )
        s_tip = builder.shape_count
        builder.add_shape_box(
            body=wrist_body_idx,
            xform=wp.transform(wp.vec3(*cfg.tcp_local_offset), wp.quat_identity()),
            hx=0.014,
            hy=0.012,
            hz=0.014,
            cfg=tool_cfg,
            color=[0.88, 0.52, 0.14],
            label=tool_label,
        )
        condim_attr = builder.custom_attributes.get("mujoco:condim")
        if condim_attr is not None:
            if condim_attr.values is None:
                condim_attr.values = {}
            condim_attr.values[s_tip] = 4

    shape_end = builder.shape_count
    return UR10eHandles(
        name=active_mount.name,
        mount=active_mount,
        body_start=body_start,
        body_end=body_end,
        wrist_body_idx=wrist_body_idx,
        tcp_local_offset=cfg.tcp_local_offset,
        q_start=q_start,
        q_end=q_end,
        dof_start=dof_start,
        dof_end=dof_end,
        shape_start=shape_start,
        shape_end=shape_end,
        tool_shape_label=tool_label,
    )


class UR10eKinematics:
    """Fast, deterministic analytic IK & FK solver for a 6-DOF UR10e arm."""

    def __init__(self, cfg: UR10eCfg = UR10E_DEFAULT_CFG) -> None:
        self._cfg = cfg
        usd_path = resolve_ur10e_usd_path(cfg)
        builder = newton.ModelBuilder()
        builder.add_usd(
            str(usd_path),
            collapse_fixed_joints=True,
            enable_self_collisions=False,
        )
        self._model = builder.finalize()
        self._state = self._model.state()
        self._wrist_idx = cfg.wrist_body_offset
        self._tcp_offset = wp.vec3(*cfg.tcp_local_offset)
        self._lower = self._model.joint_limit_lower.numpy()[:6].astype(np.float64)
        self._upper = self._model.joint_limit_upper.numpy()[:6].astype(np.float64)

        self._pos_obj = ik.IKObjectivePosition(
            link_index=self._wrist_idx,
            link_offset=self._tcp_offset,
            target_positions=wp.array([wp.vec3(0.6, 0.0, 0.4)], dtype=wp.vec3),
            weight=1.0,
        )
        self._rot_obj = ik.IKObjectiveRotation(
            link_index=self._wrist_idx,
            link_offset_rotation=wp.quat_identity(),
            target_rotations=wp.array([wp.vec4(-0.5, 0.5, -0.5, 0.5)], dtype=wp.vec4),
            weight=0.5,
        )
        self._lim_obj = ik.IKObjectiveJointLimit(
            joint_limit_lower=self._model.joint_limit_lower,
            joint_limit_upper=self._model.joint_limit_upper,
            weight=10.0,
        )
        self._ik_solver = ik.IKSolver(
            model=self._model,
            n_problems=1,
            objectives=[self._pos_obj, self._rot_obj, self._lim_obj],
            lambda_initial=0.05,
            jacobian_mode=ik.IKJacobianType.ANALYTIC,
        )
        self._joint_q_buf = wp.zeros((1, self._model.joint_coord_count), dtype=wp.float32)

    def forward_kinematics_world(
        self,
        arm_q: tuple[float, ...],
        mount: UR10eMountCfg | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute world-frame TCP position (3,) and wrist xyzw quaternion (4,)."""
        active_mount = mount if mount is not None else self._cfg.mount
        q_full = np.array(list(arm_q), dtype=np.float32)
        self._model.joint_q.assign(q_full)
        newton.eval_fk(self._model, self._model.joint_q, self._model.joint_qd, self._state)
        local_bq = self._state.body_q.numpy()[self._wrist_idx]
        local_wrist_tf = wp.transform(
            wp.vec3(float(local_bq[0]), float(local_bq[1]), float(local_bq[2])),
            wp.quat(float(local_bq[3]), float(local_bq[4]), float(local_bq[5]), float(local_bq[6])),
        )
        local_tcp_tf = local_wrist_tf * wp.transform(self._tcp_offset, wp.quat_identity())
        world_tf = _mount_xform(active_mount) * local_tcp_tf
        p = wp.transform_get_translation(world_tf)
        q = wp.transform_get_rotation(world_tf)
        return np.array([p[0], p[1], p[2]], dtype=np.float64), np.array([q[0], q[1], q[2], q[3]], dtype=np.float64)

    def _solve_local(
        self,
        local_pos: wp.vec3,
        local_quat: wp.quat,
        seed_q: tuple[float, ...],
        iterations: int,
    ) -> UR10eIKResult:
        self._pos_obj.set_target_position(0, local_pos)
        self._rot_obj.set_target_rotation(
            0, wp.vec4(local_quat[0], local_quat[1], local_quat[2], local_quat[3])
        )
        q_init = np.array([list(seed_q)], dtype=np.float32)
        self._joint_q_buf.assign(q_init)
        self._ik_solver.step(self._joint_q_buf, self._joint_q_buf, iterations=iterations)

        solved = self._joint_q_buf.numpy()[0, :6].astype(np.float64)
        solved = np.clip(solved, self._lower + 1e-3, self._upper - 1e-3)

        # Verify actual FK error at TCP offset
        q_full = np.array(solved.tolist(), dtype=np.float32)
        self._model.joint_q.assign(q_full)
        newton.eval_fk(self._model, self._model.joint_q, self._model.joint_qd, self._state)
        bq = self._state.body_q.numpy()[self._wrist_idx]
        wrist_tf = wp.transform(
            wp.vec3(float(bq[0]), float(bq[1]), float(bq[2])),
            wp.quat(float(bq[3]), float(bq[4]), float(bq[5]), float(bq[6])),
        )
        tcp_tf = wrist_tf * wp.transform(self._tcp_offset, wp.quat_identity())
        p_act = wp.transform_get_translation(tcp_tf)
        q_act_wp = wp.transform_get_rotation(tcp_tf)

        pos_err = float(
            np.linalg.norm(
                np.array([p_act[0], p_act[1], p_act[2]], dtype=np.float64)
                - np.array([local_pos[0], local_pos[1], local_pos[2]], dtype=np.float64)
            )
        )
        q_act = np.array([q_act_wp[0], q_act_wp[1], q_act_wp[2], q_act_wp[3]], dtype=np.float64)
        q_des = np.array([local_quat[0], local_quat[1], local_quat[2], local_quat[3]], dtype=np.float64)
        dot = float(np.clip(abs(np.dot(q_act, q_des)), 0.0, 1.0))
        rot_err = float(2.0 * math.acos(dot))
        return UR10eIKResult(
            arm_q=tuple(float(v) for v in solved),  # type: ignore[arg-type]
            pos_error_m=pos_err,
            rot_error_rad=rot_err,
            converged=(pos_err < 3.0e-3 and rot_err < 0.06),
        )

    def solve_world_ik(
        self,
        target_pos_world: tuple[float, float, float] | np.ndarray,
        target_quat_world: tuple[float, float, float, float] | np.ndarray,
        mount: UR10eMountCfg | None = None,
        seed_q: tuple[float, ...] | None = None,
        iterations: int = 36,
    ) -> UR10eIKResult:
        """Solve 6-DOF world-frame TCP inverse kinematics for the UR10e arm."""
        active_mount = mount if mount is not None else self._cfg.mount
        world_tf = wp.transform(
            wp.vec3(float(target_pos_world[0]), float(target_pos_world[1]), float(target_pos_world[2])),
            wp.quat(
                float(target_quat_world[0]),
                float(target_quat_world[1]),
                float(target_quat_world[2]),
                float(target_quat_world[3]),
            ),
        )
        local_tf = wp.transform_inverse(_mount_xform(active_mount)) * world_tf
        local_pos = wp.transform_get_translation(local_tf)
        local_quat = wp.transform_get_rotation(local_tf)

        initial = seed_q if seed_q is not None else active_mount.ready_arm_q
        best = self._solve_local(local_pos, local_quat, initial, iterations=iterations)
        if not best.converged and seed_q is not None:
            fallback = self._solve_local(local_pos, local_quat, active_mount.ready_arm_q, iterations=iterations * 2)
            if fallback.pos_error_m + 0.1 * fallback.rot_error_rad < best.pos_error_m + 0.1 * best.rot_error_rad:
                best = fallback
        return best
