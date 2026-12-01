"""Newton scene assembly for Task #8: GPU PCB warpage inspection."""

from __future__ import annotations

from dataclasses import dataclass

import newton

from faultbench.sim.dual_fr3 import FR3ArmHandles
from faultbench_tasks.pcb_repair._common import (
    add_dynamic_box_body,
    add_dynamic_tool_body,
    add_single_fr3_to_builder,
    add_static_box,
)
from faultbench_tasks.pcb_repair.gpu_pcb_warpage_inspection.cfg import TaskCfg
from faultbench_tasks.pcb_repair.gpu_pcb_warpage_inspection.domain import (
    LABEL_COLORS,
    EpisodeSpec,
)


@dataclass(frozen=True)
class WarpageSceneHandles:
    """Complete handle table for GPU PCB warpage inspection."""

    arm: FR3ArmHandles
    scanner_body_idx: int
    scanner_tip_shape_idx: int
    marker_body_idx: int
    tile_shape_labels: tuple[str, ...]


def build_warpage_inspection_model(
    episode: EpisodeSpec,
    cfg: TaskCfg,
) -> tuple[newton.Model, WarpageSceneHandles]:
    """Assemble single-FR3 + warped 3x3 GPU PCB fixture + optical scanner + classification station."""
    builder = newton.ModelBuilder()
    arm = add_single_fr3_to_builder(builder, cfg.mount, cfg.robot)
    builder.add_ground_plane()

    condim_attr = builder.custom_attributes.get("mujoco:condim")
    if condim_attr is not None and condim_attr.values is None:
        condim_attr.values = {}

    px, py = episode.pcb_xy
    pyaw = episode.pcb_yaw_rad

    # Metrology granite base under GPU PCB standoffs
    add_static_box(
        builder,
        center=(px, py, 0.005),
        half_extents=(0.082, 0.064, 0.005),
        color=[0.20, 0.22, 0.25],
        label="/metrology/granite_base",
        yaw_rad=pyaw,
    )

    # 3x3 physical warped GPU PCB surface tiles (each at its exact true warpage Z height)
    tile_labels: list[str] = []
    for tile in episode.tiles:
        lbl = f"/gpu_pcb/tile_{tile.tile_idx}"
        tx, ty = tile.world_xy
        # Shade slightly by warpage height for clear visual feedback
        dz_norm = max(-1.0, min(1.0, tile.true_dz_m / 0.003))
        color = [
            0.10 + max(0.0, dz_norm) * 0.25,
            0.34 - abs(dz_norm) * 0.08,
            0.22 + max(0.0, -dz_norm) * 0.25,
        ]
        tile_h = tile.surface_z_m - 0.010
        add_static_box(
            builder,
            center=(tx, ty, 0.010 + 0.5 * tile_h),
            half_extents=(0.017, 0.012, 0.5 * tile_h),
            color=color,
            label=lbl,
            yaw_rad=pyaw,
        )
        tile_labels.append(lbl)

    # Defect classification pads
    for lbl, (lx, ly) in episode.label_pad_xys:
        add_static_box(
            builder,
            center=(lx, ly, 0.004),
            half_extents=(0.017, 0.017, 0.004),
            color=LABEL_COLORS[lbl],
            label=f"/class_station/pad_{lbl.value}",
        )

    # Marker start pad
    mx, my = episode.marker_start_xy
    add_static_box(
        builder,
        center=(mx, my, 0.004),
        half_extents=(0.018, 0.018, 0.004),
        color=[0.30, 0.34, 0.40],
        label="/class_station/marker_home",
    )

    # Dynamic defect classification marker token
    marker_body = add_dynamic_box_body(
        builder,
        center=(mx, my, 0.008 + 0.007 + 0.0002),
        half_extents=(0.010, 0.010, 0.007),
        mass=0.015,
        color=[0.95, 0.95, 0.98],
        label="/props/defect_marker",
        mu=1.6,
        condim_attr=condim_attr,
    )

    # Optical scanner dock with 4-wall cradle collar
    dx, dy = episode.scanner_dock_xy
    add_static_box(
        builder,
        center=(dx, dy, 0.005),
        half_extents=(0.032, 0.032, 0.005),
        color=[0.28, 0.32, 0.38],
        label="/scanner_dock/base",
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
            label=f"/scanner_dock/cradle_{cname}",
        )

    # Dynamic optical laser-profilometer scanner head
    scanner_body, tip_shape = add_dynamic_tool_body(
        builder,
        center=(dx, dy, 0.0565),
        handle_half_extents=(0.010, 0.010, 0.028),
        tip_half_extents=(0.004, 0.004, 0.009),
        tip_z_offset=-0.037,
        mass=0.045,
        handle_color=[0.16, 0.46, 0.82],
        tip_color=[0.92, 0.18, 0.22],
        label="/tools/laser_scanner",
        mu=1.8,
        condim_attr=condim_attr,
    )

    model = builder.finalize()
    handles = WarpageSceneHandles(
        arm=arm,
        scanner_body_idx=scanner_body,
        scanner_tip_shape_idx=tip_shape,
        marker_body_idx=marker_body,
        tile_shape_labels=tuple(tile_labels),
    )
    return model, handles
