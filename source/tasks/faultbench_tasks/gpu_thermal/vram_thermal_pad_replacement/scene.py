"""Newton scene assembly for VRAM thermal pad replacement.

Loads static OpenUSD hardware/workcell assemblies and damaged thermal pad CAD
variants directly via ``add_usd``, and builds each fresh replacement pad as a
2-layer compliant compressible articulation paired with a 4-segment hinged
flexible PET release liner articulation (validated in Newton SolverMuJoCo).
"""

from __future__ import annotations

from dataclasses import dataclass

import newton
import warp as wp

from faultbench.sim.dual_fr3 import DualFR3Handles, add_dual_fr3_to_builder
from faultbench_assets.catalog import get_default_catalog
from faultbench_assets.consumables.thermal_pads import (
    PAD_FOOTPRINT_XY,
    RELEASE_LINER_SPEC,
    THICKNESS_VISUALS,
)
from faultbench_tasks.gpu_thermal.vram_thermal_pad_replacement.cfg import TaskCfg
from faultbench_tasks.gpu_thermal.vram_thermal_pad_replacement.domain import (
    EpisodeSpec,
    ThicknessSpec,
)

# 3 thin flexible PET film segments over the 24 mm pad + 1 protruding pull-tab segment
LINER_SEGMENT_LENGTHS: tuple[float, ...] = (0.0076, 0.0076, 0.0076, RELEASE_LINER_SPEC.tab_length_x)
LINER_SEGMENT_LOCAL_X: tuple[float, ...] = (
    -0.0076,
    0.0000,
    0.0076,
    0.0115 + 0.5 * RELEASE_LINER_SPEC.tab_length_x,
)


@dataclass(frozen=True)
class FreshPadHandles:
    """Newton body/joint handles for one 2-layer compliant pad and its 4-segment flexible liner."""

    pad_id: str
    thickness: ThicknessSpec
    pad_body_idx: int          # bottom compliant layer (root of pad articulation)
    pad_top_body_idx: int      # top compliant layer (prismatic Z compliance)
    pad_comp_joint_idx: int    # prismatic joint index for Z compression telemetry
    liner_body_idx: int        # seg 0 (root of flexible liner)
    liner_seg_body_indices: tuple[int, ...]   # (seg0, seg1, seg2, tab_seg3)
    liner_hinge_joint_indices: tuple[int, ...]  # 3 revolute hinge joints


@dataclass(frozen=True)
class VramSceneHandles:
    """Complete handle table mapping logical domain entities to Newton model indices."""

    robots: DualFR3Handles
    damaged_pad_body_idx: int
    fresh_pads: tuple[FreshPadHandles, ...]
    die_shape_label: str
    vrm_west_shape_label: str
    vrm_east_shape_label: str
    target_vram_shape_label: str


def _yaw_xform(x: float, y: float, z: float, yaw_rad: float = 0.0) -> wp.transform:
    rot = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), float(yaw_rad))
    return wp.transform(wp.vec3(float(x), float(y), float(z)), rot)


def _add_compliant_fresh_pad(
    builder: newton.ModelBuilder,
    pad_id: str,
    thickness: ThicknessSpec,
    slot_xy: tuple[float, float],
    surface_z: float,
    cfg: TaskCfg,
    condim_attr: object | None,
) -> tuple[int, int, int]:
    """Build a 2-layer spring-damped compressible silicone pad articulation."""
    t_key = thickness.value.replace(".", "p")
    pad_t, rgb = THICKNESS_VISUALS[t_key]
    half_t = 0.5 * pad_t
    hx, hy = 0.5 * PAD_FOOTPRINT_XY[0], 0.5 * PAD_FOOTPRINT_XY[1]
    sx, sy = slot_xy

    z_bot = surface_z + 0.5 * half_t + 0.0001
    z_top = z_bot + half_t

    inertia = wp.mat33(1.2e-6, 0.0, 0.0, 0.0, 1.2e-6, 0.0, 0.0, 0.0, 1.8e-6)
    shape_cfg = newton.ModelBuilder.ShapeConfig(mu=1.45, ke=4.0e4, kd=3.0e2)

    b_bot = builder.add_link(
        xform=wp.transform(wp.vec3(sx, sy, z_bot), wp.quat_identity()),
        mass=0.0040,
        inertia=inertia,
        label=f"/{pad_id}/BottomLayer",
    )
    s0 = builder.shape_count
    builder.add_shape_box(
        body=b_bot,
        hx=hx,
        hy=hy,
        hz=0.5 * half_t,
        cfg=shape_cfg,
        color=list(rgb),
        label=f"/{pad_id}/BottomBox",
    )

    b_top = builder.add_link(
        xform=wp.transform(wp.vec3(sx, sy, z_top), wp.quat_identity()),
        mass=0.0040,
        inertia=inertia,
        label=f"/{pad_id}/TopLayer",
    )
    builder.add_shape_box(
        body=b_top,
        hx=hx,
        hy=hy,
        hz=0.5 * half_t,
        cfg=shape_cfg,
        color=[min(1.0, c * 1.06) for c in rgb],
        label=f"/{pad_id}/TopBox",
    )
    s1 = builder.shape_count
    if condim_attr is not None and condim_attr.values is not None:
        for s_idx in range(s0, s1):
            condim_attr.values[s_idx] = 4

    j_free = builder.add_joint_free(
        parent=-1,
        child=b_bot,
        parent_xform=wp.transform(wp.vec3(sx, sy, z_bot), wp.quat_identity()),
        label=f"/{pad_id}/FreeRoot",
    )
    j_comp = builder.add_joint_prismatic(
        parent=b_bot,
        child=b_top,
        parent_xform=wp.transform(wp.vec3(0.0, 0.0, half_t), wp.quat_identity()),
        child_xform=wp.transform_identity(),
        axis=wp.vec3(0.0, 0.0, 1.0),
        limit_lower=-0.40 * pad_t,
        limit_upper=0.05 * pad_t,
        target_ke=cfg.peel.pad_compliance_ke,
        target_kd=cfg.peel.pad_compliance_kd,
        armature=cfg.peel.pad_compliance_armature,
        label=f"/{pad_id}/ComplianceZ",
    )
    builder.add_articulation([j_free, j_comp], label=f"/{pad_id}")
    return b_bot, b_top, j_comp


def _add_flexible_release_liner(
    builder: newton.ModelBuilder,
    pad_id: str,
    thickness: ThicknessSpec,
    slot_xy: tuple[float, float],
    surface_z: float,
    cfg: TaskCfg,
    condim_attr: object | None,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Build a 4-segment hinged flexible PET release liner articulation."""
    sx, sy = slot_xy
    lin_z = surface_z + thickness.thickness_m + 0.5 * RELEASE_LINER_SPEC.film_thickness_z + 0.0003
    hy = 0.5 * RELEASE_LINER_SPEC.width_y
    inertia = wp.mat33(1.5e-7, 0.0, 0.0, 0.0, 1.5e-7, 0.0, 0.0, 0.0, 2.0e-7)
    shape_cfg = newton.ModelBuilder.ShapeConfig(mu=1.35, ke=4.0e4, kd=3.0e2)
    tab_shape_cfg = newton.ModelBuilder.ShapeConfig(mu=1.85, ke=4.0e4, kd=3.0e2)

    links: list[int] = []
    joints: list[int] = []
    hinge_joints: list[int] = []

    for i, (sl, lx) in enumerate(zip(LINER_SEGMENT_LENGTHS, LINER_SEGMENT_LOCAL_X)):
        is_tab = i == len(LINER_SEGMENT_LENGTHS) - 1
        hz = 0.5 * (RELEASE_LINER_SPEC.tab_grip_thickness_z if is_tab else RELEASE_LINER_SPEC.film_thickness_z)
        z_center = lin_z + (hz - 0.5 * RELEASE_LINER_SPEC.film_thickness_z if is_tab else 0.0)
        color = [0.96, 0.48, 0.14] if is_tab else [0.96, 0.80, 0.22]
        seg_label = f"/{pad_id}_liner/PullTab" if is_tab else f"/{pad_id}_liner/FilmSeg_{i}"

        lk = builder.add_link(
            xform=wp.transform(wp.vec3(sx + lx, sy, z_center), wp.quat_identity()),
            mass=0.0004 if is_tab else 0.0010,
            inertia=inertia,
            label=seg_label,
        )
        s0 = builder.shape_count
        builder.add_shape_box(
            body=lk,
            hx=0.5 * sl,
            hy=hy * (0.9 if is_tab else 1.0),
            hz=hz,
            cfg=tab_shape_cfg if is_tab else shape_cfg,
            color=color,
            label=seg_label,
        )
        if condim_attr is not None and condim_attr.values is not None:
            condim_attr.values[s0] = 4

        links.append(lk)
        if i == 0:
            joints.append(
                builder.add_joint_free(
                    parent=-1,
                    child=lk,
                    parent_xform=wp.transform(wp.vec3(sx + lx, sy, z_center), wp.quat_identity()),
                    label=f"/{pad_id}_liner/FreeRoot",
                )
            )
        else:
            prev_sl = LINER_SEGMENT_LENGTHS[i - 1]
            j_h = builder.add_joint_revolute(
                parent=links[i - 1],
                child=lk,
                parent_xform=wp.transform(wp.vec3(0.5 * prev_sl, 0.0, 0.0), wp.quat_identity()),
                child_xform=wp.transform(wp.vec3(-0.5 * sl, 0.0, 0.0), wp.quat_identity()),
                axis=wp.vec3(0.0, -1.0, 0.0),  # +angle curls PET film upward (+Z)
                limit_lower=0.0,
                limit_upper=1.65,
                target_ke=cfg.peel.hinge_stiffness,
                target_kd=cfg.peel.hinge_damping,
                armature=cfg.peel.hinge_armature,
                label=f"/{pad_id}_liner/Hinge_{i}",
            )
            joints.append(j_h)
            hinge_joints.append(j_h)

    builder.add_articulation(joints, label=f"/{pad_id}_liner")
    return tuple(links), tuple(hinge_joints)


def build_vram_replacement_model(
    episode: EpisodeSpec,
    cfg: TaskCfg,
) -> tuple[newton.Model, VramSceneHandles]:
    """Assemble the full dual-FR3 + OpenUSD + flexible-liner + compliant-pad Newton model."""
    catalog = get_default_catalog()
    catalog.ensure_built()

    builder = newton.ModelBuilder()
    robots = add_dual_fr3_to_builder(builder, cfg.robot)
    builder.add_ground_plane()

    # Static workcell fixtures & high-detail GPU PCB loaded directly from OpenUSD (.usda)
    builder.add_usd(
        str(catalog.get("gpu_pcb_assembly").path),
        xform=_yaw_xform(episode.pcb_xy[0], episode.pcb_xy[1], 0.0, episode.pcb_yaw_rad),
    )
    builder.add_usd(
        str(catalog.get("supply_tray").path),
        xform=_yaw_xform(episode.tray_xy[0], episode.tray_xy[1], 0.0, 0.0),
    )
    builder.add_usd(
        str(catalog.get("peel_anvil").path),
        xform=_yaw_xform(episode.peel_anvil_xy[0], episode.peel_anvil_xy[1], 0.0, 0.0),
    )
    builder.add_usd(
        str(catalog.get("scrap_bin").path),
        xform=_yaw_xform(episode.scrap_bin_xy[0], episode.scrap_bin_xy[1], 0.0, 0.0),
    )

    condim_attr = builder.custom_attributes.get("mujoco:condim")
    if condim_attr is not None and condim_attr.values is None:
        condim_attr.values = {}

    # Damaged old thermal pad resting on the target VRAM site (OpenUSD mesh + guide colliders)
    dmg_body_idx = builder.body_count
    dmg_shape_start = builder.shape_count
    dmg_z = episode.target_site.surface_z + 0.0010
    builder.add_usd(
        str(catalog.get(episode.damage_variant.asset_id).path),
        xform=_yaw_xform(
            episode.damaged_pad_init_xy[0],
            episode.damaged_pad_init_xy[1],
            dmg_z,
            episode.damaged_pad_init_yaw_rad,
        ),
    )
    for s_idx in range(dmg_shape_start, builder.shape_count):
        builder.shape_material_mu[s_idx] = 1.35
        if condim_attr is not None:
            condim_attr.values[s_idx] = 4

    # Three 2-layer compliant fresh pads + 4-segment flexible hinged release liners on supply tray
    fresh_handles: list[FreshPadHandles] = []
    for slot in episode.tray_slots:
        b_bot, b_top, j_comp = _add_compliant_fresh_pad(
            builder, slot.pad_id, slot.thickness, slot.world_xy, slot.surface_z, cfg, condim_attr
        )
        lin_links, lin_hinges = _add_flexible_release_liner(
            builder, slot.pad_id, slot.thickness, slot.world_xy, slot.surface_z, cfg, condim_attr
        )
        fresh_handles.append(
            FreshPadHandles(
                pad_id=slot.pad_id,
                thickness=slot.thickness,
                pad_body_idx=b_bot,
                pad_top_body_idx=b_top,
                pad_comp_joint_idx=j_comp,
                liner_body_idx=lin_links[0],
                liner_seg_body_indices=lin_links,
                liner_hinge_joint_indices=lin_hinges,
            )
        )

    model = builder.finalize()
    handles = VramSceneHandles(
        robots=robots,
        damaged_pad_body_idx=dmg_body_idx,
        fresh_pads=tuple(fresh_handles),
        die_shape_label="/GpuPcbAssembly/GpuDie",
        vrm_west_shape_label="/GpuPcbAssembly/VrmBankWest",
        vrm_east_shape_label="/GpuPcbAssembly/VrmBankEast",
        target_vram_shape_label=f"/GpuPcbAssembly/{episode.target_site.site_id}",
    )
    return model, handles
