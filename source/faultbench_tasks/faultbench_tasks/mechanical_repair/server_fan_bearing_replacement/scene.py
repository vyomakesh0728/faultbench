"""Newton scene builder for Task #12: Server Fan Bearing Replacement (Dual-arm FR3)."""

from __future__ import annotations

from dataclasses import dataclass

import newton
import warp as wp

from faultbench.sim.dual_fr3 import DualFR3Handles, add_dual_fr3_to_builder
from faultbench_tasks.mechanical_repair.server_fan_bearing_replacement.cfg import TaskCfg
from faultbench_tasks.mechanical_repair.server_fan_bearing_replacement.domain import (
    BearingFaultVariant,
    EpisodeSpec,
)


@dataclass(frozen=True)
class FanBearingSceneHandles:
    """Typed Newton index table for Task #12."""

    robots: DualFR3Handles
    worn_bearing_body_idx: int
    fresh_bearing_body_idx: int
    fan_rotor_body_idx: int
    fan_rotor_joint_idx: int
    housing_shape_label: str
    bore_shape_label: str


def build_fan_bearing_model(
    episode: EpisodeSpec,
    cfg: TaskCfg,
) -> tuple[newton.Model, FanBearingSceneHandles]:
    """Assemble Dual-arm FR3 + server fan housing + revolute rotor + worn & fresh bearings."""
    builder = newton.ModelBuilder()
    robots = add_dual_fr3_to_builder(builder, cfg=cfg.robot)
    builder.add_ground_plane()

    condim_attr = builder.custom_attributes.get("mujoco:condim")
    if condim_attr is not None and condim_attr.values is None:
        condim_attr.values = {}

    static_cfg = newton.ModelBuilder.ShapeConfig(mu=1.0, ke=5.0e4, kd=3.5e2)
    cx, cy = episode.fan_cradle_xy

    # Static fan housing cradle + central bearing bore pedestal
    housing_label = "/FanModule/Housing"
    builder.add_shape_box(
        body=-1,
        xform=wp.transform(wp.vec3(cx, cy, 0.010), wp.quat_identity()),
        hx=0.068,
        hy=0.068,
        hz=0.010,
        cfg=static_cfg,
        color=[0.18, 0.20, 0.24],
        label=housing_label,
    )
    # Left stabilization ear on housing for Left FR3 arm to hold down (clear of rotor & right wrist)
    builder.add_shape_box(
        body=-1,
        xform=wp.transform(wp.vec3(cx - 0.088, cy - 0.025, 0.026), wp.quat_identity()),
        hx=0.014,
        hy=0.022,
        hz=0.008,
        cfg=static_cfg,
        color=[0.36, 0.42, 0.48],
        label="/FanModule/StabilizeTab",
    )
    bore_label = "/FanModule/BearingBore"
    builder.add_shape_box(
        body=-1,
        xform=wp.transform(wp.vec3(cx, cy, 0.026), wp.quat_identity()),
        hx=0.015,
        hy=0.015,
        hz=0.006,
        cfg=static_cfg,
        color=[0.50, 0.54, 0.58],
        label=bore_label,
    )

    # Fresh bearing tray
    tx, ty = episode.fresh_tray_xy
    builder.add_shape_box(
        body=-1,
        xform=wp.transform(wp.vec3(tx, ty, 0.006), wp.quat_identity()),
        hx=0.042,
        hy=0.040,
        hz=0.006,
        cfg=static_cfg,
        color=[0.22, 0.30, 0.36],
        label="/Workcell/FreshBearingTray",
    )

    # Scrap bin (base + 4 walls)
    sx, sy = episode.scrap_bin_xy
    builder.add_shape_box(
        body=-1,
        xform=wp.transform(wp.vec3(sx, sy, 0.004), wp.quat_identity()),
        hx=0.048,
        hy=0.044,
        hz=0.004,
        cfg=static_cfg,
        color=[0.24, 0.26, 0.30],
        label="/Workcell/ScrapBinBase",
    )
    for w_name, wx, wy, hx, hy in (
        ("North", sx, sy + 0.042, 0.048, 0.003),
        ("South", sx, sy - 0.042, 0.048, 0.003),
        ("East", sx + 0.046, sy, 0.003, 0.044),
        ("West", sx - 0.046, sy, 0.003, 0.044),
    ):
        builder.add_shape_box(
            body=-1,
            xform=wp.transform(wp.vec3(wx, wy, 0.012), wp.quat_identity()),
            hx=hx,
            hy=hy,
            hz=0.008,
            cfg=static_cfg,
            color=[0.32, 0.34, 0.38],
            label=f"/Workcell/ScrapBinWall{w_name}",
        )

    # Dynamic Revolute Server Fan Rotor Ring (rotates freely around +Z when fresh bearing is seated)
    rotor_z = 0.032
    rotor_inertia = wp.mat33(8.0e-5, 0.0, 0.0, 0.0, 8.0e-5, 0.0, 0.0, 0.0, 1.5e-4)
    rotor_cfg = newton.ModelBuilder.ShapeConfig(mu=0.8, ke=4.5e4, kd=3.5e2)
    rotor_body = builder.add_link(
        xform=wp.transform(wp.vec3(cx, cy, rotor_z), wp.quat_identity()),
        mass=0.045,
        inertia=rotor_inertia,
        label="/FanModule/Rotor",
    )
    # 4 impeller paddles clear of central bore (r=0.015) and stabilization tab (x=-0.066)
    for b_idx, (bx_off, by_off, bhx, bhy, col) in enumerate(
        (
            (0.038, 0.0, 0.010, 0.005, [0.92, 0.62, 0.16]),
            (-0.038, 0.0, 0.010, 0.005, [0.24, 0.28, 0.34]),
            (0.0, 0.038, 0.005, 0.010, [0.24, 0.28, 0.34]),
            (0.0, -0.038, 0.005, 0.010, [0.24, 0.28, 0.34]),
        )
    ):
        builder.add_shape_box(
            body=rotor_body,
            xform=wp.transform(wp.vec3(bx_off, by_off, 0.0), wp.quat_identity()),
            hx=bhx,
            hy=bhy,
            hz=0.008,
            cfg=rotor_cfg,
            color=col,
            label=f"/FanModule/RotorBlade_{b_idx}",
        )
    j_rotor = builder.add_joint_revolute(
        parent=-1,
        child=rotor_body,
        parent_xform=wp.transform(wp.vec3(cx, cy, rotor_z), wp.quat_identity()),
        child_xform=wp.transform_identity(),
        axis=wp.vec3(0.0, 0.0, 1.0),
        limit_lower=-12.56,
        limit_upper=12.56,
        target_ke=0.0,
        target_kd=0.002,
        armature=1.0e-3,
        label="/FanModule/RotorJoint",
    )
    builder.add_articulation([j_rotor], label="/FanModule/RotorArticulation")

    # Dynamic Worn/Seized Press-Fit Bearing seated in central bore
    bearing_inertia = wp.mat33(2.4e-6, 0.0, 0.0, 0.0, 2.4e-6, 0.0, 0.0, 0.0, 3.0e-6)
    bearing_cfg = newton.ModelBuilder.ShapeConfig(mu=1.55, ke=4.5e4, kd=3.5e2)
    worn_z = episode.bore_top_z + 0.009
    worn_color = (
        [0.64, 0.32, 0.16]
        if episode.fault_variant == BearingFaultVariant.SEIZED_RACE
        else [0.56, 0.38, 0.20]
    )
    worn_body = builder.add_link(
        xform=wp.transform(wp.vec3(cx, cy, worn_z), wp.quat_identity()),
        mass=0.016,
        inertia=bearing_inertia,
        label="/WornBearing/Body",
    )
    s0 = builder.shape_count
    builder.add_shape_box(
        body=worn_body,
        hx=0.010,
        hy=0.010,
        hz=0.009,
        cfg=bearing_cfg,
        color=worn_color,
        label="/WornBearing/Race",
    )
    if condim_attr is not None and condim_attr.values is not None:
        condim_attr.values[s0] = 4
    j_worn = builder.add_joint_free(
        parent=-1,
        child=worn_body,
        parent_xform=wp.transform(wp.vec3(cx, cy, worn_z), wp.quat_identity()),
        label="/WornBearing/FreeRoot",
    )
    builder.add_articulation([j_worn], label="/WornBearing")

    # Dynamic Fresh Replacement Bearing on supply tray
    fresh_z = 0.012 + 0.009
    fresh_body = builder.add_link(
        xform=wp.transform(wp.vec3(tx, ty, fresh_z), wp.quat_identity()),
        mass=0.016,
        inertia=bearing_inertia,
        label="/FreshBearing/Body",
    )
    s1 = builder.shape_count
    builder.add_shape_box(
        body=fresh_body,
        hx=0.010,
        hy=0.010,
        hz=0.009,
        cfg=bearing_cfg,
        color=[0.26, 0.74, 0.90],
        label="/FreshBearing/Race",
    )
    if condim_attr is not None and condim_attr.values is not None:
        condim_attr.values[s1] = 4
    j_fresh = builder.add_joint_free(
        parent=-1,
        child=fresh_body,
        parent_xform=wp.transform(wp.vec3(tx, ty, fresh_z), wp.quat_identity()),
        label="/FreshBearing/FreeRoot",
    )
    builder.add_articulation([j_fresh], label="/FreshBearing")

    model = builder.finalize()
    handles = FanBearingSceneHandles(
        robots=robots,
        worn_bearing_body_idx=worn_body,
        fresh_bearing_body_idx=fresh_body,
        fan_rotor_body_idx=rotor_body,
        fan_rotor_joint_idx=j_rotor,
        housing_shape_label=housing_label,
        bore_shape_label=bore_label,
    )
    return model, handles
