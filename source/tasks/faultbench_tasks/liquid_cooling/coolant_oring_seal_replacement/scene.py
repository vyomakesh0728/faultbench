"""Newton scene assembly for Coolant O-Ring Seal Replacement (Task #13)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import newton
import warp as wp

from faultbench.sim.dual_fr3 import DualFR3Handles, add_dual_fr3_to_builder
from faultbench_tasks.liquid_cooling._common import set_condim_for_range, yaw_xform
from faultbench_tasks.liquid_cooling.coolant_oring_seal_replacement.cfg import TaskCfg
from faultbench_tasks.liquid_cooling.coolant_oring_seal_replacement.domain import (
    EpisodeSpec,
    SealDamageVariant,
    SealSpec,
    _PORT_LAYOUTS,
    _VALVE_LOCAL_XY,
)


@dataclass(frozen=True)
class FreshSealHandles:
    """Newton handles for one 2-layer compliant elastomer O-ring seal."""

    seal_id: str
    spec: SealSpec
    bot_body_idx: int
    top_body_idx: int
    comp_joint_idx: int


@dataclass(frozen=True)
class OringSceneHandles:
    """Complete handle table mapping logical entities to Newton indices."""

    robots: DualFR3Handles
    damaged_seal_body_idx: int
    fresh_seals: tuple[FreshSealHandles, ...]
    valve_body_idx: int
    valve_joint_idx: int
    target_port_shape_label: str
    transducer_shape_label: str


def _add_octagonal_ring_shapes(
    builder: newton.ModelBuilder,
    body_idx: int,
    outer_diam_m: float,
    thickness_z_m: float,
    radial_width_m: float,
    color: list[float],
    shape_cfg: newton.ModelBuilder.ShapeConfig,
    label_prefix: str,
    skip_segment: int | None = None,
) -> None:
    """Add 4 box segments arranged in a hollow square-torus O-ring (fast, low contact count)."""
    n_seg = 4
    r_mid = 0.5 * outer_diam_m - 0.5 * radial_width_m
    seg_len = 2.0 * r_mid * 0.94
    for i in range(n_seg):
        if skip_segment is not None and i == skip_segment:
            continue
        theta = (2.0 * math.pi * i) / n_seg
        cx = r_mid * math.cos(theta)
        cy = r_mid * math.sin(theta)
        q = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), theta)
        builder.add_shape_box(
            body=body_idx,
            xform=wp.transform(wp.vec3(cx, cy, 0.0), q),
            hx=0.5 * radial_width_m,
            hy=0.5 * seg_len,
            hz=0.5 * thickness_z_m,
            cfg=shape_cfg,
            color=color,
            label=f"{label_prefix}/Seg_{i}",
        )


def _add_compliant_fresh_seal(
    builder: newton.ModelBuilder,
    seal_id: str,
    spec: SealSpec,
    slot_xy: tuple[float, float],
    surface_z: float,
    cfg: TaskCfg,
) -> FreshSealHandles:
    """Build a 2-layer spring-damped compliant elastomer O-ring articulation."""
    od = spec.outer_diameter_m
    cs = spec.cross_section_m
    half_cs = 0.5 * cs
    radial_w = 0.0044
    sx, sy = slot_xy
    z_bot = surface_z + 0.5 * half_cs + 0.0002
    z_top = z_bot + half_cs + 0.0006

    inertia = wp.mat33(1.8e-6, 0.0, 0.0, 0.0, 1.8e-6, 0.0, 0.0, 0.0, 2.6e-6)
    shape_cfg = newton.ModelBuilder.ShapeConfig(mu=1.55, ke=3.5e4, kd=2.8e2)
    rgb = list(spec.rgb)

    b_bot = builder.add_link(
        xform=wp.transform(wp.vec3(sx, sy, z_bot), wp.quat_identity()),
        mass=0.0055,
        inertia=inertia,
        label=f"/{seal_id}/BottomRing",
    )
    s0 = builder.shape_count
    _add_octagonal_ring_shapes(
        builder, b_bot, od, half_cs, radial_w, rgb, shape_cfg, f"/{seal_id}/Bottom"
    )

    b_top = builder.add_link(
        xform=wp.transform(wp.vec3(sx, sy, z_top), wp.quat_identity()),
        mass=0.0055,
        inertia=inertia,
        label=f"/{seal_id}/TopRing",
    )
    top_rgb = [min(1.0, c * 1.12) for c in rgb]
    _add_octagonal_ring_shapes(
        builder, b_top, od, half_cs, radial_w, top_rgb, shape_cfg, f"/{seal_id}/Top"
    )
    s1 = builder.shape_count
    set_condim_for_range(builder, s0, s1, 4)

    j_free = builder.add_joint_free(
        parent=-1,
        child=b_bot,
        parent_xform=wp.transform(wp.vec3(sx, sy, z_bot), wp.quat_identity()),
        label=f"/{seal_id}/FreeRoot",
    )
    j_comp = builder.add_joint_prismatic(
        parent=b_bot,
        child=b_top,
        parent_xform=wp.transform(wp.vec3(0.0, 0.0, half_cs + 0.0006), wp.quat_identity()),
        child_xform=wp.transform_identity(),
        axis=wp.vec3(0.0, 0.0, 1.0),
        limit_lower=-0.38 * cs,
        limit_upper=0.04 * cs,
        target_ke=cfg.physics.seal_compliance_ke,
        target_kd=cfg.physics.seal_compliance_kd,
        armature=cfg.physics.seal_compliance_armature,
        label=f"/{seal_id}/ComplianceZ",
    )
    builder.add_articulation([j_free, j_comp], label=f"/{seal_id}")
    return FreshSealHandles(
        seal_id=seal_id,
        spec=spec,
        bot_body_idx=b_bot,
        top_body_idx=b_top,
        comp_joint_idx=j_comp,
    )


def _add_damaged_seal(
    builder: newton.ModelBuilder,
    episode: EpisodeSpec,
) -> int:
    """Build the initial worn/damaged O-ring resting on the target coolant port."""
    variant = episode.damage_variant
    od = episode.required_seal.outer_diameter_m
    cs = episode.required_seal.cross_section_m
    skip_seg: int | None = None
    if variant == SealDamageVariant.CRACKED:
        color = [0.22, 0.22, 0.24]
        skip_seg = 0
    elif variant == SealDamageVariant.FLATTENED:
        color = [0.42, 0.36, 0.22]
        cs = 0.0056
    else:  # SWOLLEN
        color = [0.46, 0.24, 0.16]
        od = min(0.032, od + 0.003)

    dx, dy = episode.damaged_seal_init_xy
    dz = episode.target_port.surface_z + 0.5 * cs + 0.0002
    inertia = wp.mat33(1.8e-6, 0.0, 0.0, 0.0, 1.8e-6, 0.0, 0.0, 0.0, 2.8e-6)
    shape_cfg = newton.ModelBuilder.ShapeConfig(mu=1.45, ke=3.5e4, kd=2.8e2)

    b_dmg = builder.add_body(
        xform=yaw_xform(dx, dy, dz, episode.damaged_seal_init_yaw_rad),
        mass=0.007,
        inertia=inertia,
        label="/DamagedSeal",
    )
    s0 = builder.shape_count
    _add_octagonal_ring_shapes(
        builder,
        b_dmg,
        outer_diam_m=od,
        thickness_z_m=cs,
        radial_width_m=0.0044,
        color=color,
        shape_cfg=shape_cfg,
        label_prefix="/DamagedSeal",
        skip_segment=skip_seg,
    )
    s1 = builder.shape_count
    set_condim_for_range(builder, s0, s1, 4)
    return b_dmg


def build_oring_replacement_model(
    episode: EpisodeSpec,
    cfg: TaskCfg,
) -> tuple[newton.Model, OringSceneHandles]:
    """Assemble the dual-FR3 coolant manifold, pressure-test valve, and O-ring Newton model."""
    builder = newton.ModelBuilder()
    robots = add_dual_fr3_to_builder(builder, cfg.robot)
    builder.add_ground_plane()

    static_cfg = newton.ModelBuilder.ShapeConfig(mu=0.9, ke=5.0e4, kd=3.5e2)
    mx, my = episode.manifold_xy
    myaw = episode.manifold_yaw_rad
    top_z = cfg.workcell.manifold_top_z
    man_tf = yaw_xform(mx, my, 0.0, myaw)

    # 1. Static Coolant Manifold Block
    builder.add_shape_box(
        body=-1,
        xform=man_tf * wp.transform(wp.vec3(0.0, 0.0, 0.5 * (top_z - 0.002)), wp.quat_identity()),
        hx=0.082,
        hy=0.056,
        hz=0.5 * (top_z - 0.002),
        cfg=static_cfg,
        color=[0.52, 0.56, 0.62],
        label="/CoolantManifold/Body",
    )
    # Coolant supply/return brass fittings on rear edge
    for fx, col in ((-0.055, [0.16, 0.45, 0.85]), (0.055, [0.85, 0.24, 0.18])):
        builder.add_shape_cylinder(
            body=-1,
            xform=man_tf * wp.transform(wp.vec3(fx, 0.056, 0.020), wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), math.pi / 2)),
            radius=0.009,
            half_height=0.012,
            cfg=static_cfg,
            color=col,
            label=f"/CoolantManifold/Fitting_{'In' if fx < 0 else 'Out'}",
        )

    # Three port gland seat pads on top of manifold (target port highlighted with machined brass pad)
    target_port_label = f"/CoolantManifold/{episode.target_port.port_id}"
    for port_id, (plx, ply) in _PORT_LAYOUTS:
        is_target = port_id == episode.target_port.port_id
        seat_color = [0.76, 0.62, 0.24] if is_target else [0.34, 0.38, 0.43]
        builder.add_shape_box(
            body=-1,
            xform=man_tf * wp.transform(wp.vec3(plx, ply, top_z - 0.001), wp.quat_identity()),
            hx=0.019,
            hy=0.019,
            hz=0.001,
            cfg=newton.ModelBuilder.ShapeConfig(mu=1.4, ke=5.0e4, kd=3.5e2),
            color=seat_color,
            label=f"/CoolantManifold/{port_id}",
        )

    # Sensitive pressure transducer electronics block (keepout monitored by SensorContact)
    transducer_label = "/CoolantManifold/PressureTransducer"
    builder.add_shape_box(
        body=-1,
        xform=man_tf * wp.transform(wp.vec3(0.000, 0.066, top_z + 0.012), wp.quat_identity()),
        hx=0.018,
        hy=0.010,
        hz=0.012,
        cfg=static_cfg,
        color=[0.12, 0.18, 0.26],
        label=transducer_label,
    )

    # 2. Articulated Quarter-Turn Pressure-Test Valve on right side of manifold
    vx, vy = episode.valve_world_xy
    vz = episode.valve_z
    # Static valve pedestal
    builder.add_shape_cylinder(
        body=-1,
        xform=wp.transform(wp.vec3(vx, vy, 0.5 * top_z), wp.quat_identity()),
        radius=0.016,
        half_height=0.5 * top_z,
        cfg=static_cfg,
        color=[0.35, 0.39, 0.44],
        label="/PressureTestValve/Base",
    )
    b_valve = builder.add_link(
        xform=yaw_xform(vx, vy, vz, myaw),
        mass=0.045,
        inertia=wp.mat33(2.0e-5, 0.0, 0.0, 0.0, 2.0e-5, 0.0, 0.0, 0.0, 2.5e-5),
        label="/PressureTestValve/Handle",
    )
    sv0 = builder.shape_count
    # Grip paddle: 42 mm long along X, 12 mm thick along Y, 22 mm tall along Z
    builder.add_shape_box(
        body=b_valve,
        xform=wp.transform_identity(),
        hx=0.021,
        hy=0.006,
        hz=0.011,
        cfg=newton.ModelBuilder.ShapeConfig(mu=1.6, ke=4.0e4, kd=3.0e2),
        color=[0.90, 0.22, 0.16],
        label="/PressureTestValve/HandleBar",
    )
    sv1 = builder.shape_count
    set_condim_for_range(builder, sv0, sv1, 4)

    j_valve = builder.add_joint_revolute(
        parent=-1,
        child=b_valve,
        parent_xform=yaw_xform(vx, vy, vz, myaw),
        child_xform=wp.transform_identity(),
        axis=wp.vec3(0.0, 0.0, 1.0),
        limit_lower=-0.10,
        limit_upper=1.65,
        target_ke=0.0,
        target_kd=cfg.physics.valve_damping,
        armature=cfg.physics.valve_armature,
        label="/PressureTestValve/RevoluteZ",
    )
    builder.add_articulation([j_valve], label="/PressureTestValve")

    # 3. Fresh O-Ring Supply Tray
    tx, ty = episode.tray_xy
    tray_z = cfg.workcell.supply_tray_top_z
    builder.add_shape_box(
        body=-1,
        xform=wp.transform(wp.vec3(tx, ty, 0.5 * tray_z), wp.quat_identity()),
        hx=0.038,
        hy=0.105,
        hz=0.5 * tray_z,
        cfg=static_cfg,
        color=[0.24, 0.28, 0.33],
        label="/SupplyTray/Base",
    )

    # 4. Scrap Bin (open-top box with low perimeter walls)
    bx, by = episode.scrap_bin_xy
    bf_z = cfg.workcell.scrap_bin_floor_z
    builder.add_shape_box(
        body=-1,
        xform=wp.transform(wp.vec3(bx, by, 0.5 * bf_z), wp.quat_identity()),
        hx=0.048,
        hy=0.042,
        hz=0.5 * bf_z,
        cfg=static_cfg,
        color=[0.28, 0.26, 0.26],
        label="/ScrapBin/Floor",
    )
    for wx, wy, hx, hy, tag in (
        (0.0, -0.040, 0.048, 0.004, "South"),
        (0.0, 0.040, 0.048, 0.004, "North"),
        (-0.046, 0.0, 0.004, 0.042, "West"),
        (0.046, 0.0, 0.004, 0.042, "East"),
    ):
        builder.add_shape_box(
            body=-1,
            xform=wp.transform(wp.vec3(bx + wx, by + wy, bf_z + 0.012), wp.quat_identity()),
            hx=hx,
            hy=hy,
            hz=0.012,
            cfg=static_cfg,
            color=[0.42, 0.22, 0.20],
            label=f"/ScrapBin/Wall{tag}",
        )

    # 5. Dynamic Damaged O-Ring Seal + 3 Compliant Fresh O-Ring Seals
    dmg_body = _add_damaged_seal(builder, episode)
    fresh_handles = tuple(
        _add_compliant_fresh_seal(
            builder, slot.seal_id, slot.spec, slot.world_xy, slot.surface_z, cfg
        )
        for slot in episode.tray_slots
    )

    model = builder.finalize()
    handles = OringSceneHandles(
        robots=robots,
        damaged_seal_body_idx=dmg_body,
        fresh_seals=fresh_handles,
        valve_body_idx=b_valve,
        valve_joint_idx=j_valve,
        target_port_shape_label=target_port_label,
        transducer_shape_label=transducer_label,
    )
    return model, handles
