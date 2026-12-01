"""Newton scene assembly for Coolant Leak Detection & Isolation (Task #15, Single-arm FR3)."""

from __future__ import annotations

from dataclasses import dataclass

import newton
import warp as wp

from faultbench.sim.dual_fr3 import FR3ArmHandles
from faultbench_tasks.liquid_cooling._common import (
    add_single_fr3_to_builder,
    set_condim_for_range,
    yaw_xform,
)
from faultbench_tasks.liquid_cooling.coolant_leak_detection_isolation.cfg import TaskCfg
from faultbench_tasks.liquid_cooling.coolant_leak_detection_isolation.domain import (
    CoolingBranch,
    EpisodeSpec,
)


@dataclass(frozen=True)
class LeakSceneHandles:
    """Complete handle table mapping logical entities to Newton indices."""

    robot: FR3ArmHandles
    probe_body_idx: int
    valve_body_indices: tuple[int, int, int]
    valve_joint_indices: tuple[int, int, int]
    electronics_shape_label: str


def build_leak_isolation_model(
    episode: EpisodeSpec,
    cfg: TaskCfg,
) -> tuple[newton.Model, LeakSceneHandles]:
    """Assemble the single-arm FR3 server rack cooling manifold, 3 valves, and leak probe."""
    builder = newton.ModelBuilder()
    robot = add_single_fr3_to_builder(builder, cfg.arm_mount, cfg.robot_cfg)
    builder.add_ground_plane()

    static_cfg = newton.ModelBuilder.ShapeConfig(mu=0.9, ke=5.0e4, kd=3.5e2)
    mx, my = episode.manifold_xy
    myaw = episode.manifold_yaw_rad
    top_z = cfg.workcell.manifold_top_z
    man_tf = yaw_xform(mx, my, 0.0, myaw)

    # 1. Server Rack Coolant Distribution Manifold Base
    builder.add_shape_box(
        body=-1,
        xform=man_tf * wp.transform(wp.vec3(0.0, 0.0, 0.5 * top_z), wp.quat_identity()),
        hx=0.072,
        hy=0.145,
        hz=0.5 * top_z,
        cfg=static_cfg,
        color=[0.32, 0.36, 0.42],
        label="/CoolingRack/ManifoldBase",
    )

    # Sensitive Server PSU / Electronics Bay Keepout on rear (+X) edge of rack
    electronics_label = "/CoolingRack/ServerElectronicsBay"
    builder.add_shape_box(
        body=-1,
        xform=man_tf * wp.transform(wp.vec3(0.095, 0.0, 0.028), wp.quat_identity()),
        hx=0.018,
        hy=0.135,
        hz=0.028,
        cfg=static_cfg,
        color=[0.14, 0.20, 0.28],
        label=electronics_label,
    )

    # 2. Three Parallel Cooling Branches (quick-disconnect fittings + articulated ball valves)
    valve_bodies: list[int] = []
    valve_joints: list[int] = []
    valve_colors = [
        [0.86, 0.24, 0.18],
        [0.18, 0.58, 0.86],
        [0.20, 0.68, 0.38],
    ]
    for idx, br_geom in enumerate(episode.branches):
        is_leaking = br_geom.branch == episode.leaking_branch
        fx, fy = br_geom.fitting_world_xy
        # Quick-disconnect fitting collar
        builder.add_shape_cylinder(
            body=-1,
            xform=wp.transform(wp.vec3(fx, fy, top_z + 0.005), wp.quat_identity()),
            radius=0.013,
            half_height=0.005,
            cfg=static_cfg,
            color=[0.74, 0.62, 0.28],
            label=f"/CoolingRack/{br_geom.branch.value}/Fitting",
        )
        # Subtle moisture pool visual marker under the leaking fitting
        if is_leaking:
            builder.add_shape_cylinder(
                body=-1,
                xform=wp.transform(wp.vec3(fx - 0.014, fy, top_z + 0.001), wp.quat_identity()),
                radius=0.009,
                half_height=0.001,
                cfg=static_cfg,
                color=[0.18, 0.72, 0.92],
                label=f"/CoolingRack/{br_geom.branch.value}/LeakMoisture",
            )

        # Articulated quarter-turn isolation ball valve
        vx, vy = br_geom.valve_world_xy
        vz = br_geom.valve_z
        builder.add_shape_cylinder(
            body=-1,
            xform=wp.transform(wp.vec3(vx, vy, top_z + 0.0035), wp.quat_identity()),
            radius=0.012,
            half_height=0.0035,
            cfg=static_cfg,
            color=[0.44, 0.48, 0.52],
            label=f"/Valve/{br_geom.branch.value}/Stem",
        )
        b_val = builder.add_link(
            xform=yaw_xform(vx, vy, vz, myaw),
            mass=0.045,
            inertia=wp.mat33(2.0e-5, 0.0, 0.0, 0.0, 2.0e-5, 0.0, 0.0, 0.0, 2.5e-5),
            label=f"/Valve/{br_geom.branch.value}/Handle",
        )
        sv0 = builder.shape_count
        builder.add_shape_box(
            body=b_val,
            xform=wp.transform_identity(),
            hx=0.020,
            hy=0.006,
            hz=0.011,
            cfg=newton.ModelBuilder.ShapeConfig(mu=1.6, ke=4.0e4, kd=3.0e2),
            color=valve_colors[idx],
            label=f"/Valve/{br_geom.branch.value}/HandleBar",
        )
        set_condim_for_range(builder, sv0, builder.shape_count, 4)
        j_val = builder.add_joint_revolute(
            parent=-1,
            child=b_val,
            parent_xform=yaw_xform(vx, vy, vz, myaw),
            child_xform=wp.transform_identity(),
            axis=wp.vec3(0.0, 0.0, 1.0),
            limit_lower=-0.10,
            limit_upper=1.65,
            target_ke=0.0,
            target_kd=cfg.hydraulics.valve_damping,
            armature=cfg.hydraulics.valve_armature,
            label=f"/Valve/{br_geom.branch.value}/RevoluteZ",
        )
        builder.add_articulation([j_val], label=f"/Valve/{br_geom.branch.value}")
        valve_bodies.append(b_val)
        valve_joints.append(j_val)

    # 3. Probe Dock & Dynamic Moisture/Acoustic Leak-Detection Probe Wand
    px, py = episode.probe_dock_xy
    dock_z = cfg.workcell.probe_dock_z
    builder.add_shape_box(
        body=-1,
        xform=wp.transform(wp.vec3(px, py, 0.5 * dock_z), wp.quat_identity()),
        hx=0.032,
        hy=0.032,
        hz=0.5 * dock_z,
        cfg=static_cfg,
        color=[0.24, 0.28, 0.34],
        label="/ProbeDock/Base",
    )

    probe_z = dock_z + 0.026
    b_probe = builder.add_body(
        xform=wp.transform(wp.vec3(px, py, probe_z), wp.quat_identity()),
        mass=0.026,
        inertia=wp.mat33(1.2e-5, 0.0, 0.0, 0.0, 1.2e-5, 0.0, 0.0, 0.0, 8.0e-6),
        label="/LeakSensorProbe",
    )
    sp0 = builder.shape_count
    # Upper grip handle (14 mm thick along Y)
    builder.add_shape_box(
        body=b_probe,
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.012), wp.quat_identity()),
        hx=0.012,
        hy=0.007,
        hz=0.012,
        cfg=newton.ModelBuilder.ShapeConfig(mu=1.7, ke=4.0e4, kd=3.0e2),
        color=[0.94, 0.78, 0.16],
        label="/LeakSensorProbe/Handle",
    )
    # Lower moisture/acoustic sensor wand tip (bottom at z_local = -0.026)
    builder.add_shape_box(
        body=b_probe,
        xform=wp.transform(wp.vec3(0.0, 0.0, -0.013), wp.quat_identity()),
        hx=0.007,
        hy=0.007,
        hz=0.013,
        cfg=newton.ModelBuilder.ShapeConfig(mu=1.1, ke=4.0e4, kd=3.0e2),
        color=[0.14, 0.80, 0.88],
        label="/LeakSensorProbe/SensorTip",
    )
    set_condim_for_range(builder, sp0, builder.shape_count, 4)

    model = builder.finalize()
    handles = LeakSceneHandles(
        robot=robot,
        probe_body_idx=b_probe,
        valve_body_indices=(valve_bodies[0], valve_bodies[1], valve_bodies[2]),
        valve_joint_indices=(valve_joints[0], valve_joints[1], valve_joints[2]),
        electronics_shape_label=electronics_label,
    )
    return model, handles
