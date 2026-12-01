"""Newton scene builder for Task #11: Jammed Server Rail Recovery (Single-arm UR10e 6-DOF)."""

from __future__ import annotations

from dataclasses import dataclass

import newton
import warp as wp

from faultbench.sim.ur10e import UR10eHandles, add_ur10e_to_builder
from faultbench_tasks.mechanical_repair.jammed_server_rail_recovery.cfg import TaskCfg
from faultbench_tasks.mechanical_repair.jammed_server_rail_recovery.domain import (
    EpisodeSpec,
    JamVariant,
)


@dataclass(frozen=True)
class JammedRailSceneHandles:
    """Typed Newton index table for Task #11."""

    robot: UR10eHandles
    rail_sled_body_idx: int
    rail_prismatic_joint_idx: int
    jam_latch_body_idx: int
    sled_shape_label: str
    rack_frame_shape_label: str


def build_jammed_rail_model(
    episode: EpisodeSpec,
    cfg: TaskCfg,
) -> tuple[newton.Model, JammedRailSceneHandles]:
    """Assemble 6-DOF UR10e + 2U server rack + prismatic sliding rail sled + jammed latch."""
    builder = newton.ModelBuilder()
    robot = add_ur10e_to_builder(builder, cfg=cfg.robot)
    builder.add_ground_plane()

    condim_attr = builder.custom_attributes.get("mujoco:condim")
    if condim_attr is not None and condim_attr.values is None:
        condim_attr.values = {}

    static_cfg = newton.ModelBuilder.ShapeConfig(mu=0.6, ke=5.0e4, kd=3.5e2)
    rx, ry = episode.rack_xy

    # Static 2U server rack base & twin side rail channels
    frame_label = "/ServerRack/OuterFrame"
    builder.add_shape_box(
        body=-1,
        xform=wp.transform(wp.vec3(rx, ry, 0.025), wp.quat_identity()),
        hx=0.145,
        hy=0.250,
        hz=0.025,
        cfg=static_cfg,
        color=[0.18, 0.20, 0.24],
        label=frame_label,
    )
    for side_name, sx in (("LeftChannel", rx - 0.125), ("RightChannel", rx + 0.125)):
        builder.add_shape_box(
            body=-1,
            xform=wp.transform(wp.vec3(sx, ry, 0.075), wp.quat_identity()),
            hx=0.015,
            hy=0.245,
            hz=0.025,
            cfg=static_cfg,
            color=[0.46, 0.49, 0.54],
            label=f"/ServerRack/{side_name}",
        )

    # Dynamic Prismatic Server Rail Sled (slides along world +Y)
    sled_z = 0.088
    sled_inertia = wp.mat33(0.018, 0.0, 0.0, 0.0, 0.014, 0.0, 0.0, 0.0, 0.024)
    sled_cfg = newton.ModelBuilder.ShapeConfig(mu=0.85, ke=5.0e4, kd=3.5e2)
    sled_body = builder.add_link(
        xform=wp.transform(wp.vec3(rx, ry + cfg.rail.rail_init_q_m, sled_z), wp.quat_identity()),
        mass=1.8,
        inertia=sled_inertia,
        label="/ServerRack/RailSled",
    )
    sled_label = "/ServerRack/RailSledChassis"
    builder.add_shape_box(
        body=sled_body,
        hx=0.092,
        hy=0.085,
        hz=0.022,
        cfg=sled_cfg,
        color=[0.24, 0.34, 0.46],
        label=sled_label,
    )
    # Raised central engagement pocket (front + back bumpers on sled top so UR10e tool can push & pull)
    builder.add_shape_box(
        body=sled_body,
        xform=wp.transform(wp.vec3(0.0, 0.030, 0.036), wp.quat_identity()),
        hx=0.032,
        hy=0.008,
        hz=0.018,
        cfg=sled_cfg,
        color=[0.84, 0.58, 0.18],
        label="/ServerRack/SledHandleFront",
    )
    builder.add_shape_box(
        body=sled_body,
        xform=wp.transform(wp.vec3(0.0, -0.030, 0.036), wp.quat_identity()),
        hx=0.032,
        hy=0.008,
        hz=0.018,
        cfg=sled_cfg,
        color=[0.84, 0.58, 0.18],
        label="/ServerRack/SledHandleRear",
    )

    j_rail = builder.add_joint_prismatic(
        parent=-1,
        child=sled_body,
        parent_xform=wp.transform(wp.vec3(rx, ry, sled_z), wp.quat_identity()),
        child_xform=wp.transform_identity(),
        axis=wp.vec3(0.0, 1.0, 0.0),
        limit_lower=cfg.rail.rail_limit_lower_m,
        limit_upper=cfg.rail.rail_limit_upper_m,
        target_ke=0.0,
        target_kd=18.0,
        armature=0.15,
        label="/ServerRack/RailSlideJoint",
    )
    q_idx = len(builder.joint_q) - 1
    builder.joint_q[q_idx] = cfg.rail.rail_init_q_m
    builder.add_articulation([j_rail], label="/ServerRack/RailArticulation")

    # Dynamic Jammed Retention Latch / Debris Wedge resting on the rail channel
    jx, jy = episode.jam_latch_init_xy
    jz = 0.114
    latch_inertia = wp.mat33(6.0e-6, 0.0, 0.0, 0.0, 6.0e-6, 0.0, 0.0, 0.0, 6.0e-6)
    latch_cfg = newton.ModelBuilder.ShapeConfig(mu=0.9, ke=4.5e4, kd=3.5e2)
    latch_color = (
        [0.88, 0.22, 0.18]
        if episode.jam_variant == JamVariant.LATCH_BIND
        else [0.92, 0.44, 0.12]
    )
    latch_body = builder.add_link(
        xform=wp.transform(wp.vec3(jx, jy, jz), wp.quat_identity()),
        mass=0.055,
        inertia=latch_inertia,
        label="/ServerRack/JamLatch",
    )
    s0 = builder.shape_count
    builder.add_shape_box(
        body=latch_body,
        hx=0.014,
        hy=0.016,
        hz=0.014,
        cfg=latch_cfg,
        color=latch_color,
        label="/ServerRack/JamLatchBody",
    )
    if condim_attr is not None and condim_attr.values is not None:
        condim_attr.values[s0] = 4
    j_latch = builder.add_joint_free(
        parent=-1,
        child=latch_body,
        parent_xform=wp.transform(wp.vec3(jx, jy, jz), wp.quat_identity()),
        label="/ServerRack/JamLatchFreeRoot",
    )
    builder.add_articulation([j_latch], label="/ServerRack/JamLatchArticulation")

    model = builder.finalize()
    handles = JammedRailSceneHandles(
        robot=robot,
        rail_sled_body_idx=sled_body,
        rail_prismatic_joint_idx=j_rail,
        jam_latch_body_idx=latch_body,
        sled_shape_label=sled_label,
        rack_frame_shape_label=frame_label,
    )
    return model, handles
