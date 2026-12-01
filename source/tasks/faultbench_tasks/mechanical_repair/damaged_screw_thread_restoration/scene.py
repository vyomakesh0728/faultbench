"""Newton scene builder for Task #10: Damaged Screw Thread Restoration (Single-arm FR3)."""

from __future__ import annotations

from dataclasses import dataclass

import newton
import warp as wp

from faultbench.sim.dual_fr3 import FR3ArmHandles
from faultbench_tasks.mechanical_repair._common import add_single_fr3_to_builder
from faultbench_tasks.mechanical_repair.damaged_screw_thread_restoration.cfg import TaskCfg
from faultbench_tasks.mechanical_repair.damaged_screw_thread_restoration.domain import (
    EpisodeSpec,
    ThreadDamageVariant,
)


@dataclass(frozen=True)
class ThreadRestorationSceneHandles:
    """Typed Newton index table for Task #10."""

    robot: FR3ArmHandles
    tap_body_idx: int
    fastener_body_idx: int
    chassis_shape_label: str
    boss_shape_label: str


def build_thread_restoration_model(
    episode: EpisodeSpec,
    cfg: TaskCfg,
) -> tuple[newton.Model, ThreadRestorationSceneHandles]:
    """Assemble Single-arm FR3 + server chassis block + damaged boss + tap + replacement fastener."""
    builder = newton.ModelBuilder()
    robot = add_single_fr3_to_builder(builder, mount=cfg.mount, cfg=cfg.robot)
    builder.add_ground_plane()

    condim_attr = builder.custom_attributes.get("mujoco:condim")
    if condim_attr is not None and condim_attr.values is None:
        condim_attr.values = {}

    static_cfg = newton.ModelBuilder.ShapeConfig(mu=1.0, ke=5.0e4, kd=3.5e2)
    cx, cy = episode.chassis_xy
    bx, by = episode.target_boss.world_xy

    chassis_label = "/ChassisBlock/Base"
    builder.add_shape_box(
        body=-1,
        xform=wp.transform(wp.vec3(cx, cy, 0.012), wp.quat_identity()),
        hx=0.090,
        hy=0.068,
        hz=0.012,
        cfg=static_cfg,
        color=[0.30, 0.34, 0.40],
        label=chassis_label,
    )

    boss_label = "/ChassisBlock/ThreadedBoss"
    boss_color = (
        [0.78, 0.56, 0.22]
        if episode.damage_variant == ThreadDamageVariant.GALLED_ENTRY
        else [0.72, 0.46, 0.20]
    )
    builder.add_shape_box(
        body=-1,
        xform=wp.transform(wp.vec3(bx, by, 0.028), wp.quat_identity()),
        hx=0.014,
        hy=0.014,
        hz=0.004,
        cfg=static_cfg,
        color=boss_color,
        label=boss_label,
    )

    # Tap holder stand
    hx, hy = episode.tap_holder_xy
    builder.add_shape_box(
        body=-1,
        xform=wp.transform(wp.vec3(hx, hy, 0.007), wp.quat_identity()),
        hx=0.040,
        hy=0.036,
        hz=0.007,
        cfg=static_cfg,
        color=[0.24, 0.28, 0.34],
        label="/Workcell/TapHolder",
    )

    # Replacement fastener tray
    fx, fy = episode.fastener_tray_xy
    builder.add_shape_box(
        body=-1,
        xform=wp.transform(wp.vec3(fx, fy, 0.007), wp.quat_identity()),
        hx=0.045,
        hy=0.040,
        hz=0.007,
        cfg=static_cfg,
        color=[0.22, 0.32, 0.38],
        label="/Workcell/FastenerTray",
    )

    # Dynamic M4 Thread-Chaser Tap Tool
    tap_z = 0.014 + 0.032
    tap_inertia = wp.mat33(1.2e-5, 0.0, 0.0, 0.0, 1.2e-5, 0.0, 0.0, 0.0, 4.0e-6)
    prop_cfg = newton.ModelBuilder.ShapeConfig(mu=1.55, ke=4.5e4, kd=3.5e2)
    tap_body = builder.add_link(
        xform=wp.transform(wp.vec3(hx, hy, tap_z), wp.quat_identity()),
        mass=0.048,
        inertia=tap_inertia,
        label="/ThreadTap/Body",
    )
    s0 = builder.shape_count
    builder.add_shape_box(
        body=tap_body,
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.006), wp.quat_identity()),
        hx=0.011,
        hy=0.011,
        hz=0.024,
        cfg=prop_cfg,
        color=[0.18, 0.56, 0.86],
        label="/ThreadTap/Handle",
    )
    builder.add_shape_box(
        body=tap_body,
        xform=wp.transform(wp.vec3(0.0, 0.0, -0.024), wp.quat_identity()),
        hx=0.0045,
        hy=0.0045,
        hz=0.008,
        cfg=prop_cfg,
        color=[0.84, 0.86, 0.90],
        label="/ThreadTap/FlutedTip",
    )
    if condim_attr is not None and condim_attr.values is not None:
        for s_idx in range(s0, builder.shape_count):
            condim_attr.values[s_idx] = 4
    j_tap = builder.add_joint_free(
        parent=-1,
        child=tap_body,
        parent_xform=wp.transform(wp.vec3(hx, hy, tap_z), wp.quat_identity()),
        label="/ThreadTap/FreeRoot",
    )
    builder.add_articulation([j_tap], label="/ThreadTap")

    # Dynamic Replacement M4 Fastener / GO-Gauge Screw
    fast_z = 0.014 + 0.010
    fast_inertia = wp.mat33(2.2e-6, 0.0, 0.0, 0.0, 2.2e-6, 0.0, 0.0, 0.0, 1.8e-6)
    fast_body = builder.add_link(
        xform=wp.transform(wp.vec3(fx, fy, fast_z), wp.quat_identity()),
        mass=0.014,
        inertia=fast_inertia,
        label="/ReplacementFastener/Body",
    )
    s1 = builder.shape_count
    builder.add_shape_box(
        body=fast_body,
        hx=0.009,
        hy=0.009,
        hz=0.009,
        cfg=prop_cfg,
        color=[0.24, 0.80, 0.48],
        label="/ReplacementFastener/Head",
    )
    if condim_attr is not None and condim_attr.values is not None:
        condim_attr.values[s1] = 4
    j_fast = builder.add_joint_free(
        parent=-1,
        child=fast_body,
        parent_xform=wp.transform(wp.vec3(fx, fy, fast_z), wp.quat_identity()),
        label="/ReplacementFastener/FreeRoot",
    )
    builder.add_articulation([j_fast], label="/ReplacementFastener")

    model = builder.finalize()
    handles = ThreadRestorationSceneHandles(
        robot=robot,
        tap_body_idx=tap_body,
        fastener_body_idx=fast_body,
        chassis_shape_label=chassis_label,
        boss_shape_label=boss_label,
    )
    return model, handles
