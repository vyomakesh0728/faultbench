"""Newton scene assembly for Task #5: capacitor replacement and microsoldering."""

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
from faultbench_tasks.pcb_repair.capacitor_replacement_microsoldering.cfg import TaskCfg
from faultbench_tasks.pcb_repair.capacitor_replacement_microsoldering.domain import (
    CAP_RATING_COLORS,
    CapacitorRating,
    EpisodeSpec,
)


@dataclass(frozen=True)
class FreshCapHandle:
    """Newton body handle for a fresh replacement capacitor."""

    cap_id: str
    rating: CapacitorRating
    body_idx: int


@dataclass(frozen=True)
class CapacitorSceneHandles:
    """Complete handle table for capacitor replacement & microsoldering."""

    arm: FR3ArmHandles
    damaged_cap_body_idx: int
    fresh_caps: tuple[FreshCapHandle, ...]
    iron_body_idx: int
    iron_tip_shape_idx: int
    anode_pad_label: str
    cathode_pad_label: str
    ic_keepout_labels: tuple[str, ...]


def build_capacitor_repair_model(
    episode: EpisodeSpec,
    cfg: TaskCfg,
) -> tuple[newton.Model, CapacitorSceneHandles]:
    """Assemble single-FR3 + power-stage PCB + SMD capacitors + micro-soldering iron."""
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

    # Power-stage PCB board
    add_static_box(
        builder,
        center=(px, py, 0.5 * pcb_top),
        half_extents=(0.080, 0.065, 0.5 * pcb_top),
        color=[0.08, 0.34, 0.20],
        label="/pcb/board",
        yaw_rad=pyaw,
    )

    # Target anode & cathode copper solder pads
    anode_lbl = "/pcb/anode_pad"
    cathode_lbl = "/pcb/cathode_pad"
    add_static_box(
        builder,
        center=(episode.anode_pad_xy[0], episode.anode_pad_xy[1], pcb_top + 0.0005),
        half_extents=(0.005, 0.009, 0.0005),
        color=[0.88, 0.72, 0.24],
        label=anode_lbl,
        yaw_rad=pyaw,
    )
    add_static_box(
        builder,
        center=(episode.cathode_pad_xy[0], episode.cathode_pad_xy[1], pcb_top + 0.0005),
        half_extents=(0.005, 0.009, 0.0005),
        color=[0.88, 0.72, 0.24],
        label=cathode_lbl,
        yaw_rad=pyaw,
    )

    # Visual-only metallic solder joint fillets (alpha driven by live solder telemetry, no collision)
    vis_cfg = newton.ModelBuilder.ShapeConfig(has_shape_collision=False)
    rot_q = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), float(pyaw))
    for fillet_lbl, pad_xy in (
        ("/pcb/anode_solder_fillet", episode.anode_pad_xy),
        ("/pcb/cathode_solder_fillet", episode.cathode_pad_xy),
    ):
        builder.add_shape_box(
            body=-1,
            xform=wp.transform(wp.vec3(pad_xy[0], pad_xy[1], pcb_top + 0.0022), rot_q),
            hx=0.0056,
            hy=0.0096,
            hz=0.0014,
            cfg=vis_cfg,
            color=[0.86, 0.90, 0.95],
            label=fillet_lbl,
        )

    # Adjacent keep-out MOSFET / controller IC blocks (clear of open FR3 jaws during cap pick/place)
    ic_labels: list[str] = []
    for name, lx, ly, hx, hy in (
        ("power_ic_north", 0.0, 0.056, 0.024, 0.008),
        ("power_ic_south", 0.0, -0.056, 0.024, 0.008),
    ):
        wx = px + c * lx - s * ly
        wy = py + s * lx + c * ly
        lbl = f"/pcb/{name}"
        add_static_box(
            builder,
            center=(wx, wy, pcb_top + 0.005),
            half_extents=(hx, hy, 0.005),
            color=[0.16, 0.17, 0.19],
            label=lbl,
            yaw_rad=pyaw,
        )
        ic_labels.append(lbl)

    # Supply tray base
    tx, ty = episode.tray_xy
    tray_top = 0.010
    add_static_box(
        builder,
        center=(tx, ty, 0.5 * tray_top),
        half_extents=(0.080, 0.032, 0.5 * tray_top),
        color=[0.26, 0.28, 0.33],
        label="/supply_tray/base",
    )

    # Scrap bin
    bx, by = episode.scrap_bin_xy
    add_static_box(
        builder,
        center=(bx, by, 0.004),
        half_extents=(0.045, 0.035, 0.004),
        color=[0.42, 0.18, 0.18],
        label="/scrap_bin/floor",
    )

    # Soldering iron dock with 4-wall cradle collar
    ix, iy = episode.iron_dock_xy
    add_static_box(
        builder,
        center=(ix, iy, 0.005),
        half_extents=(0.030, 0.030, 0.005),
        color=[0.28, 0.32, 0.38],
        label="/iron_dock/base",
    )
    for cname, ox, oy, chx, chy in (
        ("north", 0.0, 0.0155, 0.020, 0.004),
        ("south", 0.0, -0.0155, 0.020, 0.004),
        ("west", -0.0155, 0.0, 0.004, 0.012),
        ("east", 0.0155, 0.0, 0.004, 0.012),
    ):
        add_static_box(
            builder,
            center=(ix + ox, iy + oy, 0.025),
            half_extents=(chx, chy, 0.015),
            color=[0.36, 0.40, 0.46],
            label=f"/iron_dock/cradle_{cname}",
        )

    # Dynamic damaged capacitor on target site
    chx, chy, chz = cfg.workcell.cap_half_extents
    sx, sy = episode.target_site_xy
    damaged_body = add_dynamic_box_body(
        builder,
        center=(sx, sy, pcb_top + 0.001 + chz + 0.0002),
        half_extents=(chx, chy, chz),
        mass=0.008,
        color=[0.32, 0.26, 0.22],
        label="/caps/damaged_cap",
        yaw_rad=pyaw,
        mu=1.6,
        condim_attr=condim_attr,
    )

    # Dynamic fresh replacement capacitors on supply tray
    fresh_handles: list[FreshCapHandle] = []
    for slot in episode.tray_slots:
        b_idx = add_dynamic_box_body(
            builder,
            center=(slot.world_xy[0], slot.world_xy[1], tray_top + chz + 0.0002),
            half_extents=(chx, chy, chz),
            mass=0.008,
            color=CAP_RATING_COLORS[slot.rating],
            label=f"/caps/{slot.cap_id}",
            yaw_rad=0.0,
            mu=1.6,
            condim_attr=condim_attr,
        )
        fresh_handles.append(FreshCapHandle(cap_id=slot.cap_id, rating=slot.rating, body_idx=b_idx))

    # Dynamic micro-soldering iron tool
    iron_body, tip_shape = add_dynamic_tool_body(
        builder,
        center=(ix, iy, 0.0565),
        handle_half_extents=(0.010, 0.010, 0.028),
        tip_half_extents=(0.0026, 0.0026, 0.009),
        tip_z_offset=-0.037,
        mass=0.045,
        handle_color=[0.88, 0.42, 0.12],
        tip_color=[0.78, 0.80, 0.84],
        label="/tools/soldering_iron",
        mu=1.8,
        condim_attr=condim_attr,
    )

    model = builder.finalize()
    handles = CapacitorSceneHandles(
        arm=arm,
        damaged_cap_body_idx=damaged_body,
        fresh_caps=tuple(fresh_handles),
        iron_body_idx=iron_body,
        iron_tip_shape_idx=tip_shape,
        anode_pad_label=anode_lbl,
        cathode_pad_label=cathode_lbl,
        ic_keepout_labels=tuple(ic_labels),
    )
    return model, handles
