"""Dual-arm Franka Research 3 (FR3) Newton builder and analytic IK solver.

Each arm is loaded from Newton's ``franka_emika_panda/urdf/fr3_franka_hand.urdf``
asset with MuJoCo gravity compensation, PD joint position targets, and torsional
finger friction (``condim=4``). Inverse kinematics runs on a dedicated single-arm
FR3 model in each arm's local base frame so both arms solve cleanly without
cross-coupling.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import warp as wp
import newton
import newton.ik as ik
import newton.utils

from faultbench_assets.robots.dual_fr3_cfg import (
    DUAL_FR3_DEFAULT_CFG,
    DualFR3WorkcellCfg,
    FR3ArmMountCfg,
)


@dataclass(frozen=True)
class FR3ArmHandles:
    """Typed Newton index table for a single FR3 arm + Franka Hand."""

    name: str
    mount: FR3ArmMountCfg
    body_start: int
    body_end: int
    tcp_body_idx: int
    left_finger_body_idx: int
    right_finger_body_idx: int
    q_start: int
    q_end: int  # 9 DOFs: 7 arm revolute + 2 prismatic fingers
    dof_start: int
    dof_end: int
    shape_start: int
    shape_end: int


@dataclass(frozen=True)
class DualFR3Handles:
    """Typed Newton index table for the dual-arm FR3 workcell."""

    left: FR3ArmHandles
    right: FR3ArmHandles


@dataclass(frozen=True)
class FR3IKResult:
    """Result of a single-arm FR3 inverse kinematics solve."""

    arm_q: tuple[float, float, float, float, float, float, float]
    pos_error_m: float
    rot_error_rad: float
    converged: bool


def resolve_fr3_urdf_path(cfg: DualFR3WorkcellCfg = DUAL_FR3_DEFAULT_CFG) -> Path:
    """Resolve (and cache if needed) the official FR3 + Franka Hand URDF from newton-assets."""
    asset_dir = newton.utils.download_asset(cfg.newton_asset_name)
    urdf_path = Path(asset_dir) / cfg.urdf_relpath
    if not urdf_path.exists():
        raise FileNotFoundError(f"Expected FR3 URDF at {urdf_path}")
    return urdf_path


def quat_from_z_down_yaw(yaw_rad: float, pitch_rad: float = 0.0) -> tuple[float, float, float, float]:
    """Return a Warp xyzw quaternion with TCP +Z pointing downward (-world Z).

    ``yaw_rad`` rotates about world Z (``0`` aligns finger pinching along world Y).
    Positive ``pitch_rad`` tilts the tool Z-axis toward -X so the wrist leans
    away toward +X (useful for collision-free bimanual right-arm approach).
    """
    q_pitch = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), float(pitch_rad))
    q_yaw = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), float(yaw_rad))
    q_down = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), math.pi)
    q = q_pitch * q_yaw * q_down
    return (float(q[0]), float(q[1]), float(q[2]), float(q[3]))


def _mount_xform(mount: FR3ArmMountCfg) -> wp.transform:
    pos = wp.vec3(*mount.base_pos)
    rot = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), float(mount.base_yaw_rad))
    return wp.transform(pos, rot)


def _add_single_fr3(
    builder: newton.ModelBuilder,
    urdf_path: Path,
    mount: FR3ArmMountCfg,
    cfg: DualFR3WorkcellCfg,
) -> FR3ArmHandles:
    body_start = builder.body_count
    q_start = len(builder.joint_q)
    dof_start = builder.joint_dof_count
    shape_start = builder.shape_count

    builder.add_urdf(
        urdf_path,
        xform=_mount_xform(mount),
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
        raise RuntimeError(
            f"Unexpected FR3 DOF count for {mount.name}: q={q_end - q_start}, dof={dof_end - dof_start}"
        )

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

    # MuJoCo gravity compensation on the 7 arm joints and arm/hand bodies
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


def add_dual_fr3_to_builder(
    builder: newton.ModelBuilder,
    cfg: DualFR3WorkcellCfg = DUAL_FR3_DEFAULT_CFG,
) -> DualFR3Handles:
    """Register MuJoCo attributes and add both FR3 arms to a Newton ModelBuilder."""
    newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
    urdf_path = resolve_fr3_urdf_path(cfg)
    left = _add_single_fr3(builder, urdf_path, cfg.left_arm, cfg)
    right = _add_single_fr3(builder, urdf_path, cfg.right_arm, cfg)
    return DualFR3Handles(left=left, right=right)


class FR3Kinematics:
    """Fast, deterministic analytic IK & FK solver for a single FR3 arm in its base frame."""

    def __init__(self, cfg: DualFR3WorkcellCfg = DUAL_FR3_DEFAULT_CFG) -> None:
        self._cfg = cfg
        urdf_path = resolve_fr3_urdf_path(cfg)
        builder = newton.ModelBuilder()
        builder.add_urdf(
            urdf_path,
            floating=False,
            enable_self_collisions=False,
            parse_visuals_as_colliders=False,
            joint_damping_mode="passive",
        )
        self._model = builder.finalize()
        self._state = self._model.state()
        self._tcp_idx = cfg.tcp_body_offset
        self._lower = self._model.joint_limit_lower.numpy()[:7].astype(np.float64)
        self._upper = self._model.joint_limit_upper.numpy()[:7].astype(np.float64)

        self._pos_obj = ik.IKObjectivePosition(
            link_index=self._tcp_idx,
            link_offset=wp.vec3(0.0, 0.0, 0.0),
            target_positions=wp.array([wp.vec3(0.4, 0.0, 0.4)], dtype=wp.vec3),
            weight=1.0,
        )
        self._rot_obj = ik.IKObjectiveRotation(
            link_index=self._tcp_idx,
            link_offset_rotation=wp.quat_identity(),
            target_rotations=wp.array([wp.vec4(1.0, 0.0, 0.0, 0.0)], dtype=wp.vec4),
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
        mount: FR3ArmMountCfg,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute world-frame TCP position (3,) and xyzw quaternion (4,) for an arm."""
        q_full = np.array(list(arm_q) + [0.02, 0.02], dtype=np.float32)
        self._model.joint_q.assign(q_full)
        newton.eval_fk(self._model, self._model.joint_q, self._model.joint_qd, self._state)
        local_bq = self._state.body_q.numpy()[self._tcp_idx]
        local_tf = wp.transform(
            wp.vec3(float(local_bq[0]), float(local_bq[1]), float(local_bq[2])),
            wp.quat(float(local_bq[3]), float(local_bq[4]), float(local_bq[5]), float(local_bq[6])),
        )
        world_tf = _mount_xform(mount) * local_tf
        p = wp.transform_get_translation(world_tf)
        q = wp.transform_get_rotation(world_tf)
        return np.array([p[0], p[1], p[2]], dtype=np.float64), np.array([q[0], q[1], q[2], q[3]], dtype=np.float64)

    def _solve_local(
        self,
        local_pos: wp.vec3,
        local_quat: wp.quat,
        seed_q: tuple[float, ...],
        iterations: int,
    ) -> FR3IKResult:
        self._pos_obj.set_target_position(0, local_pos)
        self._rot_obj.set_target_rotation(
            0, wp.vec4(local_quat[0], local_quat[1], local_quat[2], local_quat[3])
        )
        q_init = np.array([list(seed_q) + [0.02, 0.02]], dtype=np.float32)
        self._joint_q_buf.assign(q_init)
        self._ik_solver.step(self._joint_q_buf, self._joint_q_buf, iterations=iterations)

        solved = self._joint_q_buf.numpy()[0, :7].astype(np.float64)
        solved = np.clip(solved, self._lower + 1e-3, self._upper - 1e-3)

        # Verify actual FK error
        q_full = np.array(solved.tolist() + [0.02, 0.02], dtype=np.float32)
        self._model.joint_q.assign(q_full)
        newton.eval_fk(self._model, self._model.joint_q, self._model.joint_qd, self._state)
        bq = self._state.body_q.numpy()[self._tcp_idx]
        pos_err = float(np.linalg.norm(bq[:3] - np.array([local_pos[0], local_pos[1], local_pos[2]])))
        q_act = np.array(bq[3:7], dtype=np.float64)
        q_des = np.array([local_quat[0], local_quat[1], local_quat[2], local_quat[3]], dtype=np.float64)
        dot = float(np.clip(abs(np.dot(q_act, q_des)), 0.0, 1.0))
        rot_err = float(2.0 * math.acos(dot))
        return FR3IKResult(
            arm_q=tuple(float(v) for v in solved),  # type: ignore[arg-type]
            pos_error_m=pos_err,
            rot_error_rad=rot_err,
            converged=(pos_err < 2.5e-3 and rot_err < 0.05),
        )

    def solve_world_ik(
        self,
        target_pos_world: tuple[float, float, float] | np.ndarray,
        target_quat_world: tuple[float, float, float, float] | np.ndarray,
        mount: FR3ArmMountCfg,
        seed_q: tuple[float, ...] | None = None,
        iterations: int = 32,
    ) -> FR3IKResult:
        """Solve 6-DOF world-frame TCP inverse kinematics for the specified FR3 arm."""
        world_tf = wp.transform(
            wp.vec3(float(target_pos_world[0]), float(target_pos_world[1]), float(target_pos_world[2])),
            wp.quat(
                float(target_quat_world[0]),
                float(target_quat_world[1]),
                float(target_quat_world[2]),
                float(target_quat_world[3]),
            ),
        )
        local_tf = wp.transform_inverse(_mount_xform(mount)) * world_tf
        local_pos = wp.transform_get_translation(local_tf)
        local_quat = wp.transform_get_rotation(local_tf)

        initial = seed_q if seed_q is not None else mount.ready_arm_q
        best = self._solve_local(local_pos, local_quat, initial, iterations=iterations)
        if not best.converged and seed_q is not None:
            fallback = self._solve_local(local_pos, local_quat, mount.ready_arm_q, iterations=iterations * 2)
            if fallback.pos_error_m + 0.1 * fallback.rot_error_rad < best.pos_error_m + 0.1 * best.rot_error_rad:
                best = fallback
        return best
