"""Newton scene assembly for GPU thermal paste replacement (Task #1, P2).

Builds a single-arm FR3 workcell with the reusable OpenUSD GPU PCB assembly,
machined tool cradles, a dynamic microfiber wiping swab tool, and a dynamic
thermal paste syringe dispenser tool.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import newton
import warp as wp

from faultbench.sim.dual_fr3 import FR3ArmHandles, _add_single_fr3, resolve_fr3_urdf_path
from faultbench_assets.catalog import get_default_catalog
from faultbench_tasks.gpu_thermal.thermal_paste_replacement.cfg import TaskCfg
from faultbench_tasks.gpu_thermal.thermal_paste_replacement.domain import EpisodeSpec

# Offset from tool body origin (handle grasp center) to the bottom tip [m]
TOOL_GRASP_HEIGHT_ABOVE_TIP_M: float = 0.032


@dataclass(frozen=True)
class ThermalPasteSceneHandles:
    """Handle table mapping logical domain entities to Newton model indices."""

    robot: FR3ArmHandles
    wipe_tool_body_idx: int
    syringe_tool_body_idx: int
    die_shape_label: str
    vrm_west_shape_label: str
    vrm_east_shape_label: str


def _yaw_xform(x: float, y: float, z: float, yaw_rad: float = 0.0) -> wp.transform:
    rot = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), float(yaw_rad))
    return wp.transform(wp.vec3(float(x), float(y), float(z)), rot)


def _add_tool_cradle(
    builder: newton.ModelBuilder,
    name: str,
    xy: tuple[float, float],
    height_m: float,
    color: list[float],
) -> None:
    shape_cfg = newton.ModelBuilder.ShapeConfig(mu=1.0, ke=5.0e4, kd=4.0e2)
    builder.add_shape_box(
        body=-1,
        xform=wp.transform(wp.vec3(xy[0], xy[1], 0.5 * height_m), wp.quat_identity()),
        hx=0.032,
        hy=0.032,
        hz=0.5 * height_m,
        cfg=shape_cfg,
        color=color,
        label=f"/{name}/Base",
    )


def _add_wipe_tool(
    builder: newton.ModelBuilder,
    xy: tuple[float, float],
    cradle_top_z: float,
    condim_attr: object | None,
) -> int:
    """Build the dynamic microfiber IPA wiping swab tool (origin at handle grasp center)."""
    origin_z = cradle_top_z + TOOL_GRASP_HEIGHT_ABOVE_TIP_M + 0.0002
    inertia = wp.mat33(1.8e-5, 0.0, 0.0, 0.0, 1.8e-5, 0.0, 0.0, 0.0, 1.0e-5)
    handle_cfg = newton.ModelBuilder.ShapeConfig(mu=1.85, ke=4.0e4, kd=3.0e2)
    pad_cfg = newton.ModelBuilder.ShapeConfig(mu=0.18, ke=1.0e4, kd=1.8e2)

    body = builder.add_body(
        xform=wp.transform(wp.vec3(xy[0], xy[1], origin_z), wp.quat_identity()),
        mass=0.035,
        inertia=inertia,
        label="/WipeTool",
    )
    s0 = builder.shape_count
    # Graspable vertical handle (20mm x 14mm x 48mm) centered at z=0.0 in body frame
    builder.add_shape_box(
        body=body,
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()),
        hx=0.010,
        hy=0.007,
        hz=0.024,
        cfg=handle_cfg,
        color=[0.90, 0.44, 0.14],
        label="/WipeTool/Handle",
    )
    # Ergonomic top collar flange snug above finger pads so downward wiping force never slips handle upward
    builder.add_shape_box(
        body=body,
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.014), wp.quat_identity()),
        hx=0.011,
        hy=0.014,
        hz=0.003,
        cfg=handle_cfg,
        color=[0.78, 0.36, 0.10],
        label="/WipeTool/TopFlange",
    )
    # Soft blue microfiber wiping pad at bottom (22mm x 22mm x 8mm, bottom at local z=-0.032)
    builder.add_shape_box(
        body=body,
        xform=wp.transform(wp.vec3(0.0, 0.0, -0.028), wp.quat_identity()),
        hx=0.011,
        hy=0.011,
        hz=0.004,
        cfg=pad_cfg,
        color=[0.22, 0.65, 0.92],
        label="/WipeTool/WipePad",
    )
    s1 = builder.shape_count
    if condim_attr is not None and condim_attr.values is not None:
        for s_idx in range(s0, s1):
            condim_attr.values[s_idx] = 4
    return body


def _add_syringe_tool(
    builder: newton.ModelBuilder,
    xy: tuple[float, float],
    cradle_top_z: float,
    condim_attr: object | None,
) -> int:
    """Build the dynamic thermal paste syringe dispenser tool (origin at handle grasp center)."""
    origin_z = cradle_top_z + TOOL_GRASP_HEIGHT_ABOVE_TIP_M + 0.0002
    inertia = wp.mat33(2.0e-5, 0.0, 0.0, 0.0, 2.0e-5, 0.0, 0.0, 0.0, 1.1e-5)
    handle_cfg = newton.ModelBuilder.ShapeConfig(mu=1.85, ke=4.0e4, kd=3.0e2)
    nozzle_cfg = newton.ModelBuilder.ShapeConfig(mu=1.00, ke=3.0e4, kd=2.5e2)

    body = builder.add_body(
        xform=wp.transform(wp.vec3(xy[0], xy[1], origin_z), wp.quat_identity()),
        mass=0.038,
        inertia=inertia,
        label="/SyringeTool",
    )
    s0 = builder.shape_count
    # Graspable white syringe barrel (20mm x 14mm x 48mm) centered at z=0.0
    builder.add_shape_box(
        body=body,
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()),
        hx=0.010,
        hy=0.007,
        hz=0.024,
        cfg=handle_cfg,
        color=[0.90, 0.92, 0.94],
        label="/SyringeTool/Barrel",
    )
    # Stable flanged dispensing nozzle collar at bottom (16mm x 16mm x 8mm, bottom at local z=-0.032)
    builder.add_shape_box(
        body=body,
        xform=wp.transform(wp.vec3(0.0, 0.0, -0.028), wp.quat_identity()),
        hx=0.008,
        hy=0.008,
        hz=0.004,
        cfg=nozzle_cfg,
        color=[0.16, 0.72, 0.62],
        label="/SyringeTool/Nozzle",
    )
    # Plunger thumb cap at top (visual & inertial detail)
    builder.add_shape_box(
        body=body,
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.028), wp.quat_identity()),
        hx=0.006,
        hy=0.006,
        hz=0.004,
        cfg=nozzle_cfg,
        color=[0.22, 0.25, 0.30],
        label="/SyringeTool/Plunger",
    )
    s1 = builder.shape_count
    if condim_attr is not None and condim_attr.values is not None:
        for s_idx in range(s0, s1):
            condim_attr.values[s_idx] = 4
    return body


def build_thermal_paste_model(
    episode: EpisodeSpec,
    cfg: TaskCfg,
) -> tuple[newton.Model, ThermalPasteSceneHandles]:
    """Assemble the single-FR3 + GPU PCB + wiping & syringe tools Newton model."""
    catalog = get_default_catalog()
    catalog.ensure_built()

    builder = newton.ModelBuilder()
    newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
    urdf_path = resolve_fr3_urdf_path(cfg.robot_cfg)
    robot = _add_single_fr3(builder, urdf_path, cfg.arm_mount, cfg.robot_cfg)
    builder.add_ground_plane()

    # Static GPU PCB assembly from OpenUSD
    builder.add_usd(
        str(catalog.get("gpu_pcb_assembly").path),
        xform=_yaw_xform(episode.pcb_xy[0], episode.pcb_xy[1], 0.0, episode.pcb_yaw_rad),
    )

    # Visual-only 6x6 thermal paste film cells on top of the GPU die (no collision, driven by paste_grid)
    n_grid = cfg.paste.grid_size
    die_w, die_h = episode.die_size_xy
    cell_hx = 0.48 * (die_w / n_grid)
    cell_hy = 0.48 * (die_h / n_grid)
    vis_cfg = newton.ModelBuilder.ShapeConfig(has_shape_collision=False)
    cos_y = math.cos(episode.pcb_yaw_rad)
    sin_y = math.sin(episode.pcb_yaw_rad)
    rot_q = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), float(episode.pcb_yaw_rad))
    for r in range(n_grid):
        ly = -0.5 * die_h + (r + 0.5) * (die_h / n_grid)
        for c in range(n_grid):
            lx = -0.5 * die_w + (c + 0.5) * (die_w / n_grid)
            wx = episode.pcb_xy[0] + cos_y * lx - sin_y * ly
            wy = episode.pcb_xy[1] + sin_y * lx + cos_y * ly
            builder.add_shape_box(
                body=-1,
                xform=wp.transform(wp.vec3(wx, wy, episode.die_top_z + 0.0007), rot_q),
                hx=cell_hx,
                hy=cell_hy,
                hz=0.0005,
                cfg=vis_cfg,
                color=[0.62, 0.44, 0.24],
                label=f"/GpuDiePaste/Cell_{r}_{c}",
            )

    # Static tool cradles
    _add_tool_cradle(builder, "WipeCradle", episode.wipe_cradle_xy, episode.cradle_top_z, [0.22, 0.24, 0.28])
    _add_tool_cradle(builder, "SyringeCradle", episode.syringe_cradle_xy, episode.cradle_top_z, [0.22, 0.24, 0.28])

    condim_attr = builder.custom_attributes.get("mujoco:condim")
    if condim_attr is not None and condim_attr.values is None:
        condim_attr.values = {}

    wipe_body = _add_wipe_tool(builder, episode.wipe_cradle_xy, episode.cradle_top_z, condim_attr)
    syringe_body = _add_syringe_tool(builder, episode.syringe_cradle_xy, episode.cradle_top_z, condim_attr)

    model = builder.finalize()
    handles = ThermalPasteSceneHandles(
        robot=robot,
        wipe_tool_body_idx=wipe_body,
        syringe_tool_body_idx=syringe_body,
        die_shape_label="/GpuPcbAssembly/GpuDie",
        vrm_west_shape_label="/GpuPcbAssembly/VrmBankWest",
        vrm_east_shape_label="/GpuPcbAssembly/VrmBankEast",
    )
    return model, handles
