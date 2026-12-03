"""Newton scene assembly for GPU heatsink fin straightening (Task #3, P3).

Builds a single-arm FR3 workcell with a vapor-chamber GPU heatsink fixture,
7 revolute-jointed elasto-plastic aluminum cooling fins, a slotted CNC tool
cradle, and a dynamic fin-straightening blade tool.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import newton
import warp as wp

from faultbench.sim.dual_fr3 import FR3ArmHandles, _add_single_fr3, resolve_fr3_urdf_path
from faultbench_tasks.gpu_thermal.heatsink_fin_straightening.cfg import TaskCfg
from faultbench_tasks.gpu_thermal.heatsink_fin_straightening.domain import EpisodeSpec

# Offset from tool body origin (handle grasp center) to the bottom tip of the reshaping blade [m]
TOOL_GRASP_HEIGHT_ABOVE_TIP_M: float = 0.048
BLADE_THICKNESS_X_M: float = 0.0026


@dataclass(frozen=True)
class FinHandle:
    """Newton body/joint handles for one articulated heatsink fin."""

    fin_index: int
    body_idx: int
    joint_idx: int
    q_idx: int
    dof_idx: int
    shape_label: str


@dataclass(frozen=True)
class HeatsinkSceneHandles:
    """Handle table mapping logical domain entities to Newton model indices."""

    robot: FR3ArmHandles
    tool_body_idx: int
    fins: tuple[FinHandle, ...]


def _rot2(x: float, y: float, yaw: float) -> tuple[float, float]:
    c = math.cos(yaw)
    s = math.sin(yaw)
    return (c * x - s * y, s * x + c * y)


def _yaw_quat(yaw_rad: float) -> wp.quat:
    return wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), float(yaw_rad))


def _add_heatsink_fixture(
    builder: newton.ModelBuilder,
    episode: EpisodeSpec,
    cfg: TaskCfg,
) -> None:
    """Add static ESD aluminum fixture, vapor-chamber baseplate, and copper heatpipes."""
    hx, hy = episode.heatsink_xy
    q_hs = _yaw_quat(episode.heatsink_yaw_rad)
    base_cfg = newton.ModelBuilder.ShapeConfig(mu=0.85, ke=5.0e4, kd=4.0e2)

    # Anodized ESD fixture base (z = 0..0.020)
    builder.add_shape_box(
        body=-1,
        xform=wp.transform(wp.vec3(hx, hy, 0.010), q_hs),
        hx=0.095,
        hy=0.068,
        hz=0.010,
        cfg=base_cfg,
        color=[0.18, 0.20, 0.23],
        label="/Heatsink/FixtureBase",
    )
    # Aluminum vapor-chamber baseplate (z = 0.020..baseplate_top_z)
    plate_h = episode.baseplate_top_z - 0.020
    builder.add_shape_box(
        body=-1,
        xform=wp.transform(wp.vec3(hx, hy, 0.020 + 0.5 * plate_h), q_hs),
        hx=0.078,
        hy=0.044,
        hz=0.5 * plate_h,
        cfg=base_cfg,
        color=[0.52, 0.56, 0.60],
        label="/Heatsink/VaporChamberBase",
    )
    # Decorative copper heatpipes along X
    for idx, ly in enumerate((-0.024, 0.0, 0.024)):
        rx, ry = _rot2(0.0, ly, episode.heatsink_yaw_rad)
        builder.add_shape_box(
            body=-1,
            xform=wp.transform(wp.vec3(hx + rx, hy + ry, 0.026), q_hs),
            hx=0.082,
            hy=0.004,
            hz=0.003,
            cfg=base_cfg,
            color=[0.76, 0.45, 0.22],
            label=f"/Heatsink/CopperPipe_{idx}",
        )


def _add_slotted_tool_cradle(
    builder: newton.ModelBuilder,
    xy: tuple[float, float],
    cradle_top_z: float,
) -> None:
    """Add a slotted CNC tool cradle that holds the thin straightening blade upright."""
    cx, cy = xy
    cfg = newton.ModelBuilder.ShapeConfig(mu=0.95, ke=5.0e4, kd=4.0e2)
    # Floor block (z = 0..cradle_top_z)
    builder.add_shape_box(
        body=-1,
        xform=wp.transform(wp.vec3(cx, cy, 0.5 * cradle_top_z), wp.quat_identity()),
        hx=0.036,
        hy=0.032,
        hz=0.5 * cradle_top_z,
        cfg=cfg,
        color=[0.22, 0.24, 0.28],
        label="/ToolCradle/Floor",
    )
    # 4-walled CNC pocket holding the straightening blade securely upright (inner pocket: +-12.5 mm X, +-20 mm Y)
    for side, sign in (("West", -1.0), ("East", 1.0)):
        builder.add_shape_box(
            body=-1,
            xform=wp.transform(wp.vec3(cx + sign * 0.0215, cy, cradle_top_z + 0.013), wp.quat_identity()),
            hx=0.0090,
            hy=0.028,
            hz=0.013,
            cfg=cfg,
            color=[0.30, 0.33, 0.38],
            label=f"/ToolCradle/Rail{side}",
        )
    for side, sign in (("South", -1.0), ("North", 1.0)):
        builder.add_shape_box(
            body=-1,
            xform=wp.transform(wp.vec3(cx, cy + sign * 0.024, cradle_top_z + 0.013), wp.quat_identity()),
            hx=0.0125,
            hy=0.004,
            hz=0.013,
            cfg=cfg,
            color=[0.28, 0.31, 0.36],
            label=f"/ToolCradle/Wall{side}",
        )


def _add_straightener_tool(
    builder: newton.ModelBuilder,
    xy: tuple[float, float],
    cradle_top_z: float,
    condim_attr: object | None,
) -> int:
    """Build the dynamic fin-straightening blade tool (origin at handle grasp center)."""
    origin_z = cradle_top_z + TOOL_GRASP_HEIGHT_ABOVE_TIP_M + 0.0002
    inertia = wp.mat33(2.2e-5, 0.0, 0.0, 0.0, 2.2e-5, 0.0, 0.0, 0.0, 1.0e-5)
    handle_cfg = newton.ModelBuilder.ShapeConfig(mu=1.85, ke=4.0e4, kd=3.0e2)
    blade_cfg = newton.ModelBuilder.ShapeConfig(mu=0.45, ke=3.0e4, kd=2.5e2)

    body = builder.add_link(
        xform=wp.transform(wp.vec3(xy[0], xy[1], origin_z), wp.quat_identity()),
        mass=0.040,
        inertia=inertia,
        label="/StraightenerTool",
    )
    j_free = builder.add_joint_free(
        parent=-1,
        child=body,
        parent_xform=wp.transform(wp.vec3(xy[0], xy[1], origin_z), wp.quat_identity()),
        label="/StraightenerTool/FreeRoot",
    )
    builder.add_articulation([j_free], label="/StraightenerTool_Artic")
    s0 = builder.shape_count
    # Graspable anodized handle (14mm x 14mm x 42mm) centered at local z = 0.0
    builder.add_shape_box(
        body=body,
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()),
        hx=0.007,
        hy=0.007,
        hz=0.021,
        cfg=handle_cfg,
        color=[0.88, 0.30, 0.16],
        label="/StraightenerTool/Handle",
    )
    # Thin hardened reshaping blade extending downward (3.6mm x 28mm x 27mm, bottom at local z=-0.048)
    builder.add_shape_box(
        body=body,
        xform=wp.transform(wp.vec3(0.0, 0.0, -0.0345), wp.quat_identity()),
        hx=0.5 * BLADE_THICKNESS_X_M,
        hy=0.014,
        hz=0.0135,
        cfg=blade_cfg,
        color=[0.78, 0.82, 0.86],
        label="/StraightenerTool/Blade",
    )
    s1 = builder.shape_count
    if condim_attr is not None and condim_attr.values is not None:
        for s_idx in range(s0, s1):
            condim_attr.values[s_idx] = 4
    return body


def _add_heatsink_fins(
    builder: newton.ModelBuilder,
    episode: EpisodeSpec,
    cfg: TaskCfg,
) -> tuple[FinHandle, ...]:
    """Build 7 revolute-jointed aluminum heatsink fins with seeded plastic bend on target fin."""
    fcfg = cfg.fin
    hx, hy = episode.heatsink_xy
    q_hs = _yaw_quat(episode.heatsink_yaw_rad)
    fin_shape_cfg = newton.ModelBuilder.ShapeConfig(mu=0.45, ke=3.0e4, kd=2.5e2)
    inertia = wp.mat33(6.0e-6, 0.0, 0.0, 0.0, 3.0e-6, 0.0, 0.0, 0.0, 5.0e-6)

    handles: list[FinHandle] = []
    hinge_z = episode.baseplate_top_z + 0.0012
    half_h = 0.5 * fcfg.fin_height_m

    for i, local_x in enumerate(episode.fin_base_local_x):
        rx, ry = _rot2(local_x, 0.0, episode.heatsink_yaw_rad)
        wx, wy = hx + rx, hy + ry
        is_target = i == episode.target_fin_index
        init_angle = episode.initial_bend_rad if is_target else 0.0
        color = [0.92, 0.72, 0.24] if is_target else [0.76, 0.80, 0.84]
        label = f"/Heatsink/Fin_{i}"

        # Initial world pose of fin link (rotated around heatsink local Y by init_angle)
        q_bend = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), float(init_angle))
        q_world = q_hs * q_bend
        local_center_dx = half_h * math.sin(init_angle)
        local_center_dz = half_h * math.cos(init_angle)
        crx, cry = _rot2(local_center_dx, 0.0, episode.heatsink_yaw_rad)

        link = builder.add_link(
            xform=wp.transform(wp.vec3(wx + crx, wy + cry, hinge_z + local_center_dz), q_world),
            mass=fcfg.fin_mass_kg,
            inertia=inertia,
            label=label,
        )
        builder.add_shape_box(
            body=link,
            hx=0.5 * fcfg.fin_thickness_m,
            hy=0.5 * fcfg.fin_width_y_m,
            hz=half_h,
            cfg=fin_shape_cfg,
            color=color,
            label=label,
        )

        q_idx = len(builder.joint_q)
        dof_idx = builder.joint_dof_count
        joint = builder.add_joint_revolute(
            parent=-1,
            child=link,
            parent_xform=wp.transform(wp.vec3(wx, wy, hinge_z), q_hs),
            child_xform=wp.transform(wp.vec3(0.0, 0.0, -half_h), wp.quat_identity()),
            axis=wp.vec3(0.0, 1.0, 0.0),
            limit_lower=-0.65,
            limit_upper=0.65,
            target_ke=fcfg.joint_stiffness,
            target_kd=fcfg.joint_damping,
            armature=fcfg.joint_armature,
            label=f"{label}/BaseHinge",
        )
        builder.joint_q[q_idx] = float(init_angle)
        builder.joint_target_q[q_idx] = float(init_angle)
        builder.add_articulation([joint], label=f"{label}_Artic")

        handles.append(
            FinHandle(
                fin_index=i,
                body_idx=link,
                joint_idx=joint,
                q_idx=q_idx,
                dof_idx=dof_idx,
                shape_label=label,
            )
        )
    return tuple(handles)


def build_heatsink_straightening_model(
    episode: EpisodeSpec,
    cfg: TaskCfg,
) -> tuple[newton.Model, HeatsinkSceneHandles]:
    """Assemble the single-FR3 + articulated GPU heatsink + straightener tool Newton model."""
    builder = newton.ModelBuilder()
    newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
    urdf_path = resolve_fr3_urdf_path(cfg.robot_cfg)
    robot = _add_single_fr3(builder, urdf_path, cfg.arm_mount, cfg.robot_cfg)
    builder.add_ground_plane()

    _add_heatsink_fixture(builder, episode, cfg)
    _add_slotted_tool_cradle(builder, episode.tool_cradle_xy, episode.cradle_top_z)

    condim_attr = builder.custom_attributes.get("mujoco:condim")
    if condim_attr is not None and condim_attr.values is None:
        condim_attr.values = {}

    tool_body = _add_straightener_tool(builder, episode.tool_cradle_xy, episode.cradle_top_z, condim_attr)
    fins = _add_heatsink_fins(builder, episode, cfg)

    model = builder.finalize()
    q_starts = model.joint_q_start.numpy()
    dof_starts = model.joint_qd_start.numpy()
    resolved_fins = tuple(
        FinHandle(
            fin_index=fh.fin_index,
            body_idx=fh.body_idx,
            joint_idx=fh.joint_idx,
            q_idx=int(q_starts[fh.joint_idx]),
            dof_idx=int(dof_starts[fh.joint_idx]),
            shape_label=fh.shape_label,
        )
        for fh in fins
    )
    handles = HeatsinkSceneHandles(
        robot=robot,
        tool_body_idx=tool_body,
        fins=resolved_fins,
    )
    return model, handles
