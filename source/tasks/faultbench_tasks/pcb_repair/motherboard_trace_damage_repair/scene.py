"""Newton scene assembly for Task #7: motherboard trace damage repair."""

from __future__ import annotations

import math
from dataclasses import dataclass

import newton
import warp as wp

from faultbench.sim.dual_fr3 import FR3ArmHandles
from faultbench_tasks.pcb_repair._common import (
    add_dynamic_tool_body,
    add_single_fr3_to_builder,
    add_static_box,
)
from faultbench_tasks.pcb_repair.motherboard_trace_damage_repair.cfg import TaskCfg
from faultbench_tasks.pcb_repair.motherboard_trace_damage_repair.domain import EpisodeSpec


@dataclass(frozen=True)
class TraceSceneHandles:
    """Complete handle table for motherboard trace damage repair."""

    arm: FR3ArmHandles
    pen_body_idx: int
    pen_tip_shape_idx: int
    trace_corridor_label: str
    adjacent_rail_label: str


def build_trace_repair_model(
    episode: EpisodeSpec,
    cfg: TaskCfg,
) -> tuple[newton.Model, TraceSceneHandles]:
    """Assemble single-FR3 + motherboard PCB + severed copper trace + conductive pen."""
    builder = newton.ModelBuilder()
    arm = add_single_fr3_to_builder(builder, cfg.mount, cfg.robot)
    builder.add_ground_plane()

    condim_attr = builder.custom_attributes.get("mujoco:condim")
    if condim_attr is not None and condim_attr.values is None:
        condim_attr.values = {}

    px, py = episode.pcb_xy
    pyaw = episode.pcb_yaw_rad
    pcb_top = cfg.workcell.pcb_top_z

    # Motherboard substrate
    add_static_box(
        builder,
        center=(px, py, 0.5 * pcb_top),
        half_extents=(0.085, 0.068, 0.5 * pcb_top),
        color=[0.06, 0.28, 0.16],
        label="/motherboard/pcb",
        yaw_rad=pyaw,
    )

    # Start and end copper via pads + trace corridor bed (contact-monitored)
    mid_x = 0.5 * (episode.trace_nodes_xy[0][0] + episode.trace_nodes_xy[-1][0])
    mid_y = 0.5 * (episode.trace_nodes_xy[0][1] + episode.trace_nodes_xy[-1][1])
    corridor_lbl = "/motherboard/trace_corridor"
    add_static_box(
        builder,
        center=(mid_x, mid_y, pcb_top + 0.0005),
        half_extents=(0.024, 0.008, 0.0005),
        color=[0.05, 0.21, 0.12],
        label=corridor_lbl,
        yaw_rad=pyaw,
        mu=0.12,
    )
    for idx, (vx, vy) in enumerate((episode.trace_nodes_xy[0], episode.trace_nodes_xy[-1])):
        add_static_box(
            builder,
            center=(vx, vy, pcb_top + 0.0004),
            half_extents=(0.0035, 0.0035, 0.0004),
            color=[0.90, 0.74, 0.22],
            label=f"/motherboard/via_pad_{idx}",
            yaw_rad=pyaw,
        )

    # Visual-only severed trace dark gap indicator + conductive silver-ink bridge segments (no collision)
    vis_cfg = newton.ModelBuilder.ShapeConfig(has_shape_collision=False)
    rot_q = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), float(pyaw))
    builder.add_shape_box(
        body=-1,
        xform=wp.transform(wp.vec3(mid_x, mid_y, pcb_top + 0.00105), rot_q),
        hx=0.017,
        hy=0.0022,
        hz=0.00025,
        cfg=vis_cfg,
        color=[0.18, 0.12, 0.09],
        label="/motherboard/trace_break_gap",
    )
    n_nodes = len(episode.trace_nodes_xy)
    seg_hx = 0.020 / max(1, n_nodes)
    for idx, (nx, ny) in enumerate(episode.trace_nodes_xy):
        builder.add_shape_box(
            body=-1,
            xform=wp.transform(wp.vec3(nx, ny, pcb_top + 0.0014), rot_q),
            hx=seg_hx,
            hy=0.0024,
            hz=0.00045,
            cfg=vis_cfg,
            color=[0.88, 0.92, 0.98],
            label=f"/motherboard/trace_seg_{idx}",
        )

    # Adjacent ground/power rail keep-out trace (contact & short-circuit monitored)
    rail_lbl = "/motherboard/adjacent_gnd_rail"
    rx, ry = episode.adjacent_rail_world_xy
    add_static_box(
        builder,
        center=(rx, ry, pcb_top + 0.0012),
        half_extents=(0.032, 0.0035, 0.0012),
        color=[0.78, 0.22, 0.18],
        label=rail_lbl,
        yaw_rad=pyaw,
    )

    # Tool dock with 4-wall cradle collar
    dx, dy = episode.tool_dock_xy
    add_static_box(
        builder,
        center=(dx, dy, 0.005),
        half_extents=(0.032, 0.032, 0.005),
        color=[0.28, 0.32, 0.38],
        label="/pen_dock/base",
    )
    for cname, ox, oy, chx, chy in (
        ("north", 0.0, 0.0155, 0.020, 0.004),
        ("south", 0.0, -0.0155, 0.020, 0.004),
        ("west", -0.0155, 0.0, 0.004, 0.012),
        ("east", 0.0155, 0.0, 0.004, 0.012),
    ):
        add_static_box(
            builder,
            center=(dx + ox, dy + oy, 0.025),
            half_extents=(chx, chy, 0.015),
            color=[0.36, 0.40, 0.46],
            label=f"/pen_dock/cradle_{cname}",
        )

    # Dynamic conductive silver-ink dispenser pen
    pen_body, tip_shape = add_dynamic_tool_body(
        builder,
        center=(dx, dy, 0.0565),
        handle_half_extents=(0.010, 0.010, 0.028),
        tip_half_extents=(0.0024, 0.0024, 0.009),
        tip_z_offset=-0.037,
        mass=0.045,
        handle_color=[0.52, 0.26, 0.78],
        tip_color=[0.84, 0.86, 0.90],
        label="/tools/conductive_pen",
        mu=1.8,
        tip_mu=0.05,
        condim_attr=condim_attr,
    )

    model = builder.finalize()
    handles = TraceSceneHandles(
        arm=arm,
        pen_body_idx=pen_body,
        pen_tip_shape_idx=tip_shape,
        trace_corridor_label=corridor_lbl,
        adjacent_rail_label=rail_lbl,
    )
    return model, handles
