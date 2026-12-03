"""Newton scene assembly for Task #6: PCB contamination and corrosion removal."""

from __future__ import annotations

import math
from dataclasses import dataclass

import newton
import warp as wp

from faultbench.sim.dual_fr3 import FR3ArmHandles
from faultbench_tasks.pcb_repair._common import (
    add_dynamic_box_body,
    add_dynamic_tool_body,
    add_single_fr3_to_builder,
    add_static_box,
)
from faultbench_tasks.pcb_repair.pcb_contamination_corrosion_removal.cfg import TaskCfg
from faultbench_tasks.pcb_repair.pcb_contamination_corrosion_removal.domain import (
    ContaminationType,
    EpisodeSpec,
)

_CONTAM_COLORS: dict[ContaminationType, list[float]] = {
    ContaminationType.FLUX_RESIDUE: [0.76, 0.62, 0.18],
    ContaminationType.ELECTROLYTE_CORROSION: [0.22, 0.68, 0.56],
    ContaminationType.OXIDE_SCALE: [0.64, 0.36, 0.18],
}


@dataclass(frozen=True)
class CorrosionSceneHandles:
    """Complete handle table for PCB contamination & corrosion removal."""

    arm: FR3ArmHandles
    swab_body_idx: int
    swab_tip_shape_idx: int
    debris_body_idx: int
    zone_shape_label: str
    smd_keepout_labels: tuple[str, ...]


def build_corrosion_removal_model(
    episode: EpisodeSpec,
    cfg: TaskCfg,
) -> tuple[newton.Model, CorrosionSceneHandles]:
    """Assemble single-FR3 + contaminated PCB + delicate SMD keep-outs + IPA swab tool."""
    builder = newton.ModelBuilder()
    arm = add_single_fr3_to_builder(builder, cfg.mount, cfg.robot)
    builder.add_ground_plane()

    condim_attr = builder.custom_attributes.get("mujoco:condim")
    if condim_attr is not None and condim_attr.values is None:
        condim_attr.values = {}

    px, py = episode.pcb_xy
    pyaw = episode.pcb_yaw_rad
    pcb_top = cfg.workcell.pcb_top_z
    c, s = math.cos(pyaw), math.sin(pyaw)

    # Main PCB substrate
    add_static_box(
        builder,
        center=(px, py, 0.5 * pcb_top),
        half_extents=(0.085, 0.068, 0.5 * pcb_top),
        color=[0.07, 0.30, 0.19],
        label="/pcb/board",
        yaw_rad=pyaw,
    )

    # Contaminated/corroded surface patch base (contact-monitored clean PCB mask underneath)
    zone_lbl = "/pcb/contam_zone"
    zx, zy = episode.zone_center_xy
    add_static_box(
        builder,
        center=(zx, zy, pcb_top + 0.0006),
        half_extents=(cfg.workcell.zone_half_extents_xy[0], cfg.workcell.zone_half_extents_xy[1], 0.0006),
        color=[0.08, 0.34, 0.21],
        label=zone_lbl,
        yaw_rad=pyaw,
        mu=0.7,
    )

    # Visual-only per-cell corrosion patches (fade out cleanly as scrubbed, zero physics collision)
    vis_cfg = newton.ModelBuilder.ShapeConfig(has_shape_collision=False)
    rot_q = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), float(pyaw))
    cell_color = _CONTAM_COLORS[episode.contamination_type]
    n_side = max(1, int(round(math.sqrt(len(episode.grid_cell_xys)))))
    cell_hx = 0.92 * (cfg.workcell.zone_half_extents_xy[0] / n_side)
    cell_hy = 0.92 * (cfg.workcell.zone_half_extents_xy[1] / n_side)
    for idx, (cx, cy) in enumerate(episode.grid_cell_xys):
        builder.add_shape_box(
            body=-1,
            xform=wp.transform(wp.vec3(cx, cy, pcb_top + 0.0014), rot_q),
            hx=cell_hx,
            hy=cell_hy,
            hz=0.0004,
            cfg=vis_cfg,
            color=cell_color,
            label=f"/pcb/contam_cell_{idx}",
        )

    # Delicate keep-out QFP / SMD component packages flanking the cleaning zone
    smd_labels: list[str] = []
    for name, lx, ly, hx, hy in (
        ("smd_west", -0.056, 0.0, 0.015, 0.045),
        ("smd_east", 0.056, 0.0, 0.015, 0.045),
    ):
        wx = px + c * lx - s * ly
        wy = py + s * lx + c * ly
        lbl = f"/pcb/{name}"
        add_static_box(
            builder,
            center=(wx, wy, pcb_top + 0.0055),
            half_extents=(hx, hy, 0.0055),
            color=[0.16, 0.17, 0.20],
            label=lbl,
            yaw_rad=pyaw,
        )
        smd_labels.append(lbl)

    # Loose corrosion flake resting on the contaminated zone
    debris_body = add_dynamic_box_body(
        builder,
        center=(zx, zy, pcb_top + 0.0032),
        half_extents=(0.004, 0.004, 0.0018),
        mass=0.002,
        color=[0.72, 0.78, 0.65],
        label="/pcb/corrosion_flake",
        yaw_rad=pyaw,
        mu=0.45,
        condim_attr=condim_attr,
    )

    # Tool dock with 4-wall cradle collar
    dx, dy = episode.tool_dock_xy
    add_static_box(
        builder,
        center=(dx, dy, 0.005),
        half_extents=(0.032, 0.032, 0.005),
        color=[0.28, 0.32, 0.38],
        label="/swab_dock/base",
    )
    for cname, ox, oy, chx, chy in (
        ("north", 0.0, 0.017, 0.022, 0.004),
        ("south", 0.0, -0.017, 0.022, 0.004),
        ("west", -0.017, 0.0, 0.004, 0.013),
        ("east", 0.017, 0.0, 0.004, 0.013),
    ):
        add_static_box(
            builder,
            center=(dx + ox, dy + oy, 0.030),
            half_extents=(chx, chy, 0.020),
            color=[0.36, 0.40, 0.46],
            label=f"/swab_dock/cradle_{cname}",
        )

    # Dynamic IPA cleaning swab / ESD brush tool
    swab_body, tip_shape = add_dynamic_tool_body(
        builder,
        center=(dx, dy, 0.0565),
        handle_half_extents=(0.010, 0.010, 0.028),
        tip_half_extents=(0.0045, 0.0045, 0.009),
        tip_z_offset=-0.037,
        mass=0.045,
        handle_color=[0.18, 0.68, 0.76],
        tip_color=[0.92, 0.94, 0.96],
        label="/tools/ipa_swab",
        mu=1.8,
        condim_attr=condim_attr,
    )

    model = builder.finalize()
    handles = CorrosionSceneHandles(
        arm=arm,
        swab_body_idx=swab_body,
        swab_tip_shape_idx=tip_shape,
        debris_body_idx=debris_body,
        zone_shape_label=zone_lbl,
        smd_keepout_labels=tuple(smd_labels),
    )
    return model, handles
