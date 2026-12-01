"""Newton scene assembly for Cold Plate Unclogging (Task #14)."""

from __future__ import annotations

from dataclasses import dataclass

import newton
import warp as wp

from faultbench.sim.dual_fr3 import DualFR3Handles, add_dual_fr3_to_builder
from faultbench_tasks.liquid_cooling._common import set_condim_for_range, yaw_xform
from faultbench_tasks.liquid_cooling.cold_plate_unclogging.cfg import TaskCfg
from faultbench_tasks.liquid_cooling.cold_plate_unclogging.domain import EpisodeSpec


@dataclass(frozen=True)
class ColdPlateSceneHandles:
    """Complete handle table mapping logical entities to Newton indices."""

    robots: DualFR3Handles
    cover_body_idx: int
    debris_body_idx: int
    tool_body_idx: int
    valve_body_idx: int
    valve_joint_idx: int
    fin_bed_shape_label: str


def build_cold_plate_model(
    episode: EpisodeSpec,
    cfg: TaskCfg,
) -> tuple[newton.Model, ColdPlateSceneHandles]:
    """Assemble the dual-FR3 GPU cold plate, debris plug, scraper tool, cover, and flow valve."""
    builder = newton.ModelBuilder()
    robots = add_dual_fr3_to_builder(builder, cfg.robot)
    builder.add_ground_plane()

    static_cfg = newton.ModelBuilder.ShapeConfig(mu=0.85, ke=5.0e4, kd=3.5e2)
    cx, cy = episode.cold_plate_xy
    cyaw = episode.cold_plate_yaw_rad
    floor_z = cfg.workcell.cold_plate_floor_z
    cp_tf = yaw_xform(cx, cy, 0.0, cyaw)

    # 1. Copper Cold Plate Baseplate
    builder.add_shape_box(
        body=-1,
        xform=cp_tf * wp.transform(wp.vec3(0.0, 0.0, 0.5 * (floor_z - 0.002)), wp.quat_identity()),
        hx=0.064,
        hy=0.044,
        hz=0.5 * (floor_z - 0.002),
        cfg=static_cfg,
        color=[0.74, 0.42, 0.24],
        label="/ColdPlate/CopperBase",
    )

    # Delicate Microchannel Fin Bed (monitored by SensorContact for fin damage)
    fin_bed_label = "/ColdPlate/MicrochannelFinBed"
    builder.add_shape_box(
        body=-1,
        xform=cp_tf * wp.transform(wp.vec3(0.0, 0.0, floor_z - 0.001), wp.quat_identity()),
        hx=0.054,
        hy=0.036,
        hz=0.001,
        cfg=newton.ModelBuilder.ShapeConfig(mu=0.35, ke=4.5e4, kd=3.0e2),
        color=[0.84, 0.54, 0.30],
        label=fin_bed_label,
    )

    # Microchannel lane divider walls (open on -Y front drain side so debris sweeps out cleanly)
    wall_h = 0.011
    wall_z = floor_z + 0.5 * wall_h
    for wx, tag in ((-0.052, "OuterWest"), (-0.017, "DivWest"), (0.017, "DivEast"), (0.052, "OuterEast")):
        builder.add_shape_box(
            body=-1,
            xform=cp_tf * wp.transform(wp.vec3(wx, 0.002, wall_z), wp.quat_identity()),
            hx=0.003,
            hy=0.038,
            hz=0.5 * wall_h,
            cfg=static_cfg,
            color=[0.56, 0.34, 0.20],
            label=f"/ColdPlate/Wall_{tag}",
        )
    # Rear manifold wall (+Y)
    builder.add_shape_box(
        body=-1,
        xform=cp_tf * wp.transform(wp.vec3(0.0, 0.040, wall_z), wp.quat_identity()),
        hx=0.055,
        hy=0.004,
        hz=0.5 * wall_h,
        cfg=static_cfg,
        color=[0.46, 0.48, 0.52],
        label="/ColdPlate/RearWall",
    )

    # Debris Catch Tray right in front (-Y) of the cold plate drain side
    builder.add_shape_box(
        body=-1,
        xform=cp_tf * wp.transform(wp.vec3(0.0, -0.075, 0.005), wp.quat_identity()),
        hx=0.062,
        hy=0.030,
        hz=0.005,
        cfg=static_cfg,
        color=[0.24, 0.26, 0.30],
        label="/DebrisCatchTray/Floor",
    )

    # 2. Articulated Quarter-Turn Flow-Test Valve on right side of cold plate
    vx, vy = episode.valve_world_xy
    vz = episode.valve_z
    builder.add_shape_cylinder(
        body=-1,
        xform=wp.transform(wp.vec3(vx, vy, 0.5 * (vz - 0.011)), wp.quat_identity()),
        radius=0.015,
        half_height=0.5 * (vz - 0.011),
        cfg=static_cfg,
        color=[0.35, 0.39, 0.44],
        label="/FlowTestValve/Base",
    )
    b_valve = builder.add_link(
        xform=yaw_xform(vx, vy, vz, cyaw),
        mass=0.045,
        inertia=wp.mat33(2.0e-5, 0.0, 0.0, 0.0, 2.0e-5, 0.0, 0.0, 0.0, 2.5e-5),
        label="/FlowTestValve/Handle",
    )
    sv0 = builder.shape_count
    builder.add_shape_box(
        body=b_valve,
        xform=wp.transform_identity(),
        hx=0.021,
        hy=0.006,
        hz=0.011,
        cfg=newton.ModelBuilder.ShapeConfig(mu=1.6, ke=4.0e4, kd=3.0e2),
        color=[0.16, 0.58, 0.88],
        label="/FlowTestValve/HandleBar",
    )
    set_condim_for_range(builder, sv0, builder.shape_count, 4)
    j_valve = builder.add_joint_revolute(
        parent=-1,
        child=b_valve,
        parent_xform=yaw_xform(vx, vy, vz, cyaw),
        child_xform=wp.transform_identity(),
        axis=wp.vec3(0.0, 0.0, 1.0),
        limit_lower=-0.10,
        limit_upper=1.65,
        target_ke=0.0,
        target_kd=cfg.physics.valve_damping,
        armature=cfg.physics.valve_armature,
        label="/FlowTestValve/RevoluteZ",
    )
    builder.add_articulation([j_valve], label="/FlowTestValve")

    # 3. Cover Staging Pad (left) & Tool Cradle (right)
    stx, sty = episode.cover_stage_xy
    builder.add_shape_box(
        body=-1,
        xform=wp.transform(wp.vec3(stx, sty, 0.5 * cfg.workcell.cover_stage_z), wp.quat_identity()),
        hx=0.068,
        hy=0.052,
        hz=0.5 * cfg.workcell.cover_stage_z,
        cfg=static_cfg,
        color=[0.26, 0.30, 0.36],
        label="/CoverStage/Pad",
    )
    tcx, tcy = episode.tool_cradle_xy
    builder.add_shape_box(
        body=-1,
        xform=wp.transform(wp.vec3(tcx, tcy, 0.5 * cfg.workcell.tool_cradle_z), wp.quat_identity()),
        hx=0.036,
        hy=0.044,
        hz=0.5 * cfg.workcell.tool_cradle_z,
        cfg=static_cfg,
        color=[0.28, 0.32, 0.36],
        label="/ToolCradle/Base",
    )

    # 4. Dynamic Removable Cold Plate Access Cover (resting on channel walls at z = floor_z + wall_h)
    cover_plate_h = 0.005
    cover_z = floor_z + wall_h + 0.5 * cover_plate_h + 0.0002
    b_cover = builder.add_body(
        xform=yaw_xform(cx, cy, cover_z, cyaw),
        mass=0.032,
        inertia=wp.mat33(2.5e-5, 0.0, 0.0, 0.0, 2.5e-5, 0.0, 0.0, 0.0, 4.0e-5),
        label="/ColdPlateCover",
    )
    sc0 = builder.shape_count
    builder.add_shape_box(
        body=b_cover,
        xform=wp.transform_identity(),
        hx=0.056,
        hy=0.042,
        hz=0.5 * cover_plate_h,
        cfg=newton.ModelBuilder.ShapeConfig(mu=1.2, ke=4.0e4, kd=3.0e2),
        color=[0.74, 0.86, 0.94],
        label="/ColdPlateCover/Plate",
    )
    # Central grip handle boss on top of cover (16 mm wide along Y for clean FR3 grasp)
    builder.add_shape_box(
        body=b_cover,
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.5 * cover_plate_h + 0.008), wp.quat_identity()),
        hx=0.016,
        hy=0.008,
        hz=0.008,
        cfg=newton.ModelBuilder.ShapeConfig(mu=1.6, ke=4.0e4, kd=3.0e2),
        color=[0.22, 0.44, 0.72],
        label="/ColdPlateCover/Handle",
    )
    set_condim_for_range(builder, sc0, builder.shape_count, 4)

    # 5. Dynamic Clog / Debris Plug inside the clogged microchannel lane
    dx, dy = episode.debris_init_world_xy
    deb_h = 0.0095
    deb_z = floor_z + 0.5 * deb_h + 0.0002
    b_debris = builder.add_body(
        xform=yaw_xform(dx, dy, deb_z, cyaw),
        mass=0.009,
        inertia=wp.mat33(1.5e-6, 0.0, 0.0, 0.0, 1.5e-6, 0.0, 0.0, 0.0, 1.8e-6),
        label="/ClogDebris",
    )
    sd0 = builder.shape_count
    builder.add_shape_box(
        body=b_debris,
        xform=wp.transform_identity(),
        hx=0.010,
        hy=0.011,
        hz=0.5 * deb_h,
        cfg=newton.ModelBuilder.ShapeConfig(mu=0.35, ke=3.5e4, kd=2.8e2),
        color=list(episode.debris_variant.rgb),
        label="/ClogDebris/Plug",
    )
    set_condim_for_range(builder, sd0, builder.shape_count, 4)

    # 6. Dynamic Unclogging Scraper Tool resting upright in the Tool Cradle
    # Base flange + vertical grip shaft + lower narrow nylon scraper tip (-Z)
    tool_base_z = cfg.workcell.tool_cradle_z + 0.026
    b_tool = builder.add_body(
        xform=wp.transform(wp.vec3(tcx, tcy, tool_base_z), wp.quat_identity()),
        mass=0.028,
        inertia=wp.mat33(1.2e-5, 0.0, 0.0, 0.0, 1.2e-5, 0.0, 0.0, 0.0, 8.0e-6),
        label="/UncloggingTool",
    )
    st0 = builder.shape_count
    # Wide flat stable stand base at z_local = -0.024 .. -0.020 (actually let's put the scraper blade at bottom
    # and give it a flat bottom edge so it stands stably upright on the cradle!)
    # Upper grip handle (14 mm thick along Y, 24 mm long along X, 22 mm tall)
    builder.add_shape_box(
        body=b_tool,
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.012), wp.quat_identity()),
        hx=0.012,
        hy=0.007,
        hz=0.012,
        cfg=newton.ModelBuilder.ShapeConfig(mu=1.7, ke=4.0e4, kd=3.0e2),
        color=[0.92, 0.56, 0.14],
        label="/UncloggingTool/Handle",
    )
    # Lower channel scraper blade (16 mm wide along X fits cleanly inside 28 mm lane, 10 mm along Y, 26 mm tall)
    builder.add_shape_box(
        body=b_tool,
        xform=wp.transform(wp.vec3(0.0, 0.0, -0.013), wp.quat_identity()),
        hx=0.008,
        hy=0.005,
        hz=0.013,
        cfg=newton.ModelBuilder.ShapeConfig(mu=1.1, ke=4.0e4, kd=3.0e2),
        color=[0.78, 0.78, 0.82],
        label="/UncloggingTool/ScraperBlade",
    )
    set_condim_for_range(builder, st0, builder.shape_count, 4)

    model = builder.finalize()
    handles = ColdPlateSceneHandles(
        robots=robots,
        cover_body_idx=b_cover,
        debris_body_idx=b_debris,
        tool_body_idx=b_tool,
        valve_body_idx=b_valve,
        valve_joint_idx=j_valve,
        fin_bed_shape_label=fin_bed_label,
    )
    return model, handles
