"""Newton scene assembly for VRAM thermal pad replacement from reusable OpenUSD assets."""

from __future__ import annotations

from dataclasses import dataclass

import newton
import warp as wp

from faultbench.sim.dual_fr3 import DualFR3Handles, add_dual_fr3_to_builder
from faultbench_assets.catalog import get_default_catalog
from faultbench_assets.consumables.thermal_pads import RELEASE_LINER_SPEC
from faultbench_tasks.gpu_thermal.vram_thermal_pad_replacement.cfg import TaskCfg
from faultbench_tasks.gpu_thermal.vram_thermal_pad_replacement.domain import (
    EpisodeSpec,
    ThicknessSpec,
)


@dataclass(frozen=True)
class FreshPadHandles:
    """Newton body/shape handles for one fresh thermal pad and its paired release liner."""

    pad_id: str
    thickness: ThicknessSpec
    pad_body_idx: int
    liner_body_idx: int
    pad_shape_start: int
    pad_shape_end: int
    liner_shape_start: int
    liner_shape_end: int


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


def build_vram_replacement_model(
    episode: EpisodeSpec,
    cfg: TaskCfg,
) -> tuple[newton.Model, VramSceneHandles]:
    """Assemble the full dual-FR3 + OpenUSD VRAM thermal pad replacement Newton model."""
    catalog = get_default_catalog()
    catalog.ensure_built()

    builder = newton.ModelBuilder()
    robots = add_dual_fr3_to_builder(builder, cfg.robot)
    builder.add_ground_plane()

    # Static workcell fixtures & GPU PCB loaded directly from OpenUSD (.usda)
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

    # Damaged old thermal pad resting on the target VRAM site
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

    # Three fresh thermal pads + paired protective release liner films on the supply tray
    fresh_handles: list[FreshPadHandles] = []
    liner_usd_path = str(catalog.get("release_liner_film").path)

    for slot in episode.tray_slots:
        pad_body_idx = builder.body_count
        pad_shape_start = builder.shape_count
        pad_z = slot.surface_z + 0.5 * slot.thickness.thickness_m + 0.0001
        builder.add_usd(
            str(catalog.get(slot.thickness.asset_id).path),
            xform=_yaw_xform(slot.world_xy[0], slot.world_xy[1], pad_z, slot.world_yaw_rad),
        )
        pad_shape_end = builder.shape_count
        for s_idx in range(pad_shape_start, pad_shape_end):
            builder.shape_material_mu[s_idx] = 1.45
            builder.shape_material_ke[s_idx] = 1.5e4  # compliant silicone contact
            builder.shape_material_kd[s_idx] = 2.0e2
            if condim_attr is not None:
                condim_attr.values[s_idx] = 4

        liner_body_idx = builder.body_count
        liner_shape_start = builder.shape_count
        liner_z = (
            slot.surface_z
            + slot.thickness.thickness_m
            + 0.5 * RELEASE_LINER_SPEC.film_thickness_z
            + 0.0003
        )
        builder.add_usd(
            liner_usd_path,
            xform=_yaw_xform(slot.world_xy[0], slot.world_xy[1], liner_z, slot.world_yaw_rad),
        )
        liner_shape_end = builder.shape_count
        for s_idx in range(liner_shape_start, liner_shape_end):
            builder.shape_material_mu[s_idx] = 1.35
            if condim_attr is not None:
                condim_attr.values[s_idx] = 4

        fresh_handles.append(
            FreshPadHandles(
                pad_id=slot.pad_id,
                thickness=slot.thickness,
                pad_body_idx=pad_body_idx,
                liner_body_idx=liner_body_idx,
                pad_shape_start=pad_shape_start,
                pad_shape_end=pad_shape_end,
                liner_shape_start=liner_shape_start,
                liner_shape_end=liner_shape_end,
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
