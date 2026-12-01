"""Newton scene builder for Task #9: Stripped Screw Extraction (Single-arm FR3)."""

from __future__ import annotations

from dataclasses import dataclass

import newton
import warp as wp

from faultbench.sim.dual_fr3 import FR3ArmHandles
from faultbench_tasks.mechanical_repair._common import add_single_fr3_to_builder
from faultbench_tasks.mechanical_repair.stripped_screw_extraction.cfg import TaskCfg
from faultbench_tasks.mechanical_repair.stripped_screw_extraction.domain import (
    EpisodeSpec,
    StripVariant,
    ToolKind,
)


@dataclass(frozen=True)
class StrippedScrewSceneHandles:
    """Typed Newton index table for Task #9."""

    robot: FR3ArmHandles
    screw_body_idx: int
    extractor_body_idx: int
    standard_driver_body_idx: int
    pcb_shape_label: str
    smd_keepout_shape_label: str
    standoff_shape_label: str


def _add_tool_body(
    builder: newton.ModelBuilder,
    label: str,
    xy: tuple[float, float],
    surface_z: float,
    handle_color: list[float],
    tip_color: list[float],
    condim_attr: object | None,
) -> int:
    """Add a dynamic graspable driver/extractor tool resting upright on the rack."""
    body_z = surface_z + 0.032
    inertia = wp.mat33(1.2e-5, 0.0, 0.0, 0.0, 1.2e-5, 0.0, 0.0, 0.0, 4.0e-6)
    shape_cfg = newton.ModelBuilder.ShapeConfig(mu=1.55, ke=4.5e4, kd=3.5e2)
    b_idx = builder.add_link(
        xform=wp.transform(wp.vec3(xy[0], xy[1], body_z), wp.quat_identity()),
        mass=0.045,
        inertia=inertia,
        label=f"/{label}/Body",
    )
    s0 = builder.shape_count
    # Grip handle block
    builder.add_shape_box(
        body=b_idx,
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.006), wp.quat_identity()),
        hx=0.011,
        hy=0.011,
        hz=0.024,
        cfg=shape_cfg,
        color=handle_color,
        label=f"/{label}/Handle",
    )
    # Narrow metallic bit tip extending downward
    builder.add_shape_box(
        body=b_idx,
        xform=wp.transform(wp.vec3(0.0, 0.0, -0.024), wp.quat_identity()),
        hx=0.005,
        hy=0.005,
        hz=0.008,
        cfg=shape_cfg,
        color=tip_color,
        label=f"/{label}/BitTip",
    )
    if condim_attr is not None and condim_attr.values is not None:
        for s_idx in range(s0, builder.shape_count):
            condim_attr.values[s_idx] = 4

    j_free = builder.add_joint_free(
        parent=-1,
        child=b_idx,
        parent_xform=wp.transform(wp.vec3(xy[0], xy[1], body_z), wp.quat_identity()),
        label=f"/{label}/FreeRoot",
    )
    builder.add_articulation([j_free], label=f"/{label}")
    return b_idx


def build_stripped_screw_model(
    episode: EpisodeSpec,
    cfg: TaskCfg,
) -> tuple[newton.Model, StrippedScrewSceneHandles]:
    """Assemble Single-arm FR3 + server PCB + standoff + stripped screw + tool rack."""
    builder = newton.ModelBuilder()
    robot = add_single_fr3_to_builder(builder, mount=cfg.mount, cfg=cfg.robot)
    builder.add_ground_plane()

    condim_attr = builder.custom_attributes.get("mujoco:condim")
    if condim_attr is not None and condim_attr.values is not None:
        pass
    elif condim_attr is not None:
        condim_attr.values = {}

    static_cfg = newton.ModelBuilder.ShapeConfig(mu=1.0, ke=5.0e4, kd=3.5e2)
    px, py = episode.pcb_xy

    # Server PCB fixture base + substrate
    pcb_label = "/ServerPcb/Substrate"
    builder.add_shape_box(
        body=-1,
        xform=wp.transform(wp.vec3(px, py, 0.010), wp.quat_identity()),
        hx=0.095,
        hy=0.070,
        hz=0.010,
        cfg=static_cfg,
        color=[0.10, 0.38, 0.20],
        label=pcb_label,
    )

    # Sensitive SMD keepout bank adjacent to screw sites
    smd_label = "/ServerPcb/SmdKeepout"
    builder.add_shape_box(
        body=-1,
        xform=wp.transform(wp.vec3(px, py + 0.056, 0.026), wp.quat_identity()),
        hx=0.075,
        hy=0.010,
        hz=0.006,
        cfg=static_cfg,
        color=[0.18, 0.18, 0.22],
        label=smd_label,
    )

    # Threaded brass standoff collar at active site
    sx, sy = episode.target_site.world_xy
    standoff_label = "/ServerPcb/StandoffCollar"
    builder.add_shape_box(
        body=-1,
        xform=wp.transform(wp.vec3(sx, sy, 0.025), wp.quat_identity()),
        hx=0.012,
        hy=0.012,
        hz=0.005,
        cfg=static_cfg,
        color=[0.82, 0.66, 0.24],
        label=standoff_label,
    )

    # Tool rack base
    rx, ry = episode.tool_rack_xy
    builder.add_shape_box(
        body=-1,
        xform=wp.transform(wp.vec3(rx, ry, 0.007), wp.quat_identity()),
        hx=0.085,
        hy=0.036,
        hz=0.007,
        cfg=static_cfg,
        color=[0.28, 0.30, 0.34],
        label="/Workcell/ToolRack",
    )

    # Scrap tray (base + 4 low rim walls)
    tx, ty = episode.scrap_tray_xy
    builder.add_shape_box(
        body=-1,
        xform=wp.transform(wp.vec3(tx, ty, 0.004), wp.quat_identity()),
        hx=0.055,
        hy=0.045,
        hz=0.004,
        cfg=static_cfg,
        color=[0.24, 0.26, 0.30],
        label="/Workcell/ScrapTrayBase",
    )
    for w_name, wx, wy, hx, hy in (
        ("North", tx, ty + 0.043, 0.055, 0.003),
        ("South", tx, ty - 0.043, 0.055, 0.003),
        ("East", tx + 0.053, ty, 0.003, 0.045),
        ("West", tx - 0.053, ty, 0.003, 0.045),
    ):
        builder.add_shape_box(
            body=-1,
            xform=wp.transform(wp.vec3(wx, wy, 0.012), wp.quat_identity()),
            hx=hx,
            hy=hy,
            hz=0.008,
            cfg=static_cfg,
            color=[0.32, 0.34, 0.38],
            label=f"/Workcell/ScrapTrayWall{w_name}",
        )

    # Dynamic stripped screw seated on standoff
    screw_z = episode.target_site.standoff_top_z + 0.009
    screw_inertia = wp.mat33(2.0e-6, 0.0, 0.0, 0.0, 2.0e-6, 0.0, 0.0, 0.0, 1.5e-6)
    screw_cfg = newton.ModelBuilder.ShapeConfig(mu=1.55, ke=4.5e4, kd=3.5e2)
    screw_color = (
        [0.72, 0.74, 0.78]
        if episode.strip_variant == StripVariant.CAM_OUT_PHILLIPS
        else [0.58, 0.62, 0.68]
    )
    screw_body = builder.add_link(
        xform=wp.transform(wp.vec3(sx, sy, screw_z), wp.quat_identity()),
        mass=0.012,
        inertia=screw_inertia,
        label="/StrippedScrew/Body",
    )
    s0 = builder.shape_count
    builder.add_shape_box(
        body=screw_body,
        hx=0.0085,
        hy=0.0085,
        hz=0.0085,
        cfg=screw_cfg,
        color=screw_color,
        label="/StrippedScrew/Head",
    )
    if condim_attr is not None and condim_attr.values is not None:
        condim_attr.values[s0] = 4
    j_screw = builder.add_joint_free(
        parent=-1,
        child=screw_body,
        parent_xform=wp.transform(wp.vec3(sx, sy, screw_z), wp.quat_identity()),
        label="/StrippedScrew/FreeRoot",
    )
    builder.add_articulation([j_screw], label="/StrippedScrew")

    # Dynamic driver tools on the tool rack
    std_slot = episode.tool_slot(ToolKind.STANDARD_DRIVER)
    ext_slot = episode.tool_slot(ToolKind.LEFT_HAND_EXTRACTOR)
    std_body = _add_tool_body(
        builder,
        "StandardDriver",
        std_slot.world_xy,
        std_slot.surface_z,
        handle_color=[0.20, 0.46, 0.84],
        tip_color=[0.74, 0.76, 0.80],
        condim_attr=condim_attr,
    )
    ext_body = _add_tool_body(
        builder,
        "LeftHandExtractor",
        ext_slot.world_xy,
        ext_slot.surface_z,
        handle_color=[0.92, 0.46, 0.12],
        tip_color=[0.88, 0.72, 0.22],
        condim_attr=condim_attr,
    )

    model = builder.finalize()
    handles = StrippedScrewSceneHandles(
        robot=robot,
        screw_body_idx=screw_body,
        extractor_body_idx=ext_body,
        standard_driver_body_idx=std_body,
        pcb_shape_label=pcb_label,
        smd_keepout_shape_label=smd_label,
        standoff_shape_label=standoff_label,
    )
    return model, handles
