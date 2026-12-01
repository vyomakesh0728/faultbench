"""Newton scene assembly for Task #17: Damaged Cable Retermination & Crimping (Dual-arm FR3)."""

from __future__ import annotations

from dataclasses import dataclass

import newton
import warp as wp

from faultbench.sim.dual_fr3 import DualFR3Handles, add_dual_fr3_to_builder
from faultbench_tasks.networking.common import set_condim_range, yaw_xform
from faultbench_tasks.networking.damaged_cable_retermination_crimping.cfg import TaskCfg
from faultbench_tasks.networking.damaged_cable_retermination_crimping.domain import (
    CableDamageVariant,
    EpisodeSpec,
    PinoutStandard,
)

TRUNK_HALF_EXTENTS: tuple[float, float, float] = (0.036, 0.008, 0.007)
JACKET_HALF_EXTENTS: tuple[float, float, float] = (0.012, 0.008, 0.007)
DAMAGED_END_HALF_EXTENTS: tuple[float, float, float] = (0.011, 0.009, 0.008)
PLUG_HALF_EXTENTS: tuple[float, float, float] = (0.012, 0.009, 0.008)


@dataclass(frozen=True)
class PlugHandle:
    plug_id: str
    pinout: PinoutStandard
    body_idx: int


@dataclass(frozen=True)
class CableCrimpSceneHandles:
    robots: DualFR3Handles
    cable_trunk_body_idx: int
    jacket_sleeve_body_idx: int
    damaged_end_body_idx: int
    plugs: tuple[PlugHandle, ...]
    crimper_head_body_idx: int
    crimper_joint_idx: int
    cutter_anvil_shape_label: str
    crimper_anvil_shape_label: str


def _add_static_box(
    builder: newton.ModelBuilder,
    pos: tuple[float, float, float],
    half_extents: tuple[float, float, float],
    color: list[float],
    label: str,
    mu: float = 0.9,
) -> None:
    cfg = newton.ModelBuilder.ShapeConfig(mu=mu, ke=4.0e4, kd=3.0e2)
    builder.add_shape_box(
        body=-1,
        xform=yaw_xform(pos[0], pos[1], pos[2], 0.0),
        hx=half_extents[0],
        hy=half_extents[1],
        hz=half_extents[2],
        cfg=cfg,
        color=color,
        label=label,
    )


def build_cable_crimp_model(
    episode: EpisodeSpec,
    cfg: TaskCfg,
) -> tuple[newton.Model, CableCrimpSceneHandles]:
    """Assemble the Dual-FR3 cable cutting, stripping, and crimping workcell in Newton."""
    builder = newton.ModelBuilder()
    robots = add_dual_fr3_to_builder(builder, cfg.robot)
    builder.add_ground_plane()

    # ESD workcell mat (top at z = 0.008 m)
    _add_static_box(
        builder,
        pos=(0.0, 0.0, 0.004),
        half_extents=(0.28, 0.28, 0.004),
        color=[0.13, 0.20, 0.26],
        label="/Workcell/EsdMat",
        mu=1.0,
    )

    # Cable work fixture / clamp deck (top at z = 0.020 m)
    cx, cy = episode.clamp_xy
    _add_static_box(
        builder,
        pos=(cx - 0.045, cy, 0.014),
        half_extents=(0.070, 0.026, 0.006),
        color=[0.26, 0.29, 0.34],
        label="/CableClamp/Deck",
        mu=1.1,
    )

    # Cutter anvil right under damaged cable end (sensed by SensorContact)
    cutter_label = "/Workcell/CutterAnvil"
    _add_static_box(
        builder,
        pos=(episode.cutter_xy[0], episode.cutter_xy[1], 0.014),
        half_extents=(0.018, 0.024, 0.006),
        color=[0.62, 0.65, 0.70],
        label=cutter_label,
        mu=1.0,
    )

    # Scrap bin (top at z = 0.014 m)
    sx, sy = episode.scrap_bin_xy
    _add_static_box(
        builder,
        pos=(sx, sy, 0.011),
        half_extents=(0.050, 0.042, 0.003),
        color=[0.36, 0.16, 0.16],
        label="/ScrapBin/Deck",
    )

    # Modular plug pinout tray (top at z = 0.016 m)
    tx, ty = episode.plug_tray_xy
    _add_static_box(
        builder,
        pos=(tx, ty, 0.012),
        half_extents=(0.062, 0.036, 0.004),
        color=[0.22, 0.25, 0.30],
        label="/PlugTray/Deck",
        mu=1.1,
    )
    _add_static_box(
        builder,
        pos=(tx, ty, 0.019),
        half_extents=(0.003, 0.030, 0.003),
        color=[0.44, 0.48, 0.54],
        label="/PlugTray/Divider",
    )

    # Benchtop Crimping Press: open cable/plug nest + side-mounted articulated press die
    cnx, cny = episode.crimper_nest_xy
    clx, cly = episode.crimper_lever_xy
    _add_static_box(
        builder,
        pos=(cnx, cny, 0.014),
        half_extents=(0.028, 0.024, 0.006),
        color=[0.18, 0.34, 0.48],
        label="/Crimper/CableNest",
        mu=1.2,
    )
    crimper_anvil_label = "/Crimper/DieAnvil"
    _add_static_box(
        builder,
        pos=(clx, cly, 0.021),
        half_extents=(0.022, 0.022, 0.011),
        color=[0.78, 0.56, 0.16],
        label=crimper_anvil_label,
        mu=1.0,
    )

    # Articulated prismatic Crimper Press Head above DieAnvil (rest z=0.048, bottom at 0.038, touches anvil at -6mm)
    crimp_head_inertia = wp.mat33(1.0e-5, 0.0, 0.0, 0.0, 1.0e-5, 0.0, 0.0, 0.0, 1.0e-5)
    crimp_head_body = builder.add_link(
        xform=yaw_xform(clx, cly, 0.048, 0.0),
        mass=0.08,
        inertia=crimp_head_inertia,
        label="/Crimper/PressHead",
    )
    builder.add_shape_box(
        body=crimp_head_body,
        hx=0.016,
        hy=0.016,
        hz=0.010,
        cfg=newton.ModelBuilder.ShapeConfig(mu=1.2, ke=4.0e4, kd=3.0e2),
        color=[0.88, 0.44, 0.14],
        label="/Crimper/PressHeadBox",
    )
    j_crimp = builder.add_joint_prismatic(
        parent=-1,
        child=crimp_head_body,
        parent_xform=yaw_xform(clx, cly, 0.048, 0.0),
        child_xform=wp.transform_identity(),
        axis=wp.vec3(0.0, 0.0, 1.0),
        limit_lower=-0.020,
        limit_upper=0.002,
        target_ke=cfg.cable_physics.crimper_ke,
        target_kd=cfg.cable_physics.crimper_kd,
        armature=cfg.cable_physics.crimper_armature,
        label="/Crimper/PressSlideZ",
    )
    builder.add_articulation([j_crimp], label="/CrimperPress")

    # Dynamic cable components along +X on clamp deck (zero initial overlap!)
    base_z = episode.clamp_surface_z
    part_inertia = wp.mat33(3.0e-6, 0.0, 0.0, 0.0, 3.0e-6, 0.0, 0.0, 0.0, 4.0e-6)
    grip_cfg = newton.ModelBuilder.ShapeConfig(mu=1.55, ke=4.0e4, kd=3.0e2)

    # 1. Insulated Cable Trunk (72mm long Ethernet cable trunk)
    trunk_x = cx - 0.056
    trunk_z = base_z + TRUNK_HALF_EXTENTS[2] + 0.0002
    trunk_body = builder.add_link(
        xform=yaw_xform(trunk_x, cy, trunk_z, 0.0),
        mass=0.024,
        inertia=part_inertia,
        label="/Cable/Trunk",
    )
    s0 = builder.shape_count
    builder.add_shape_box(
        body=trunk_body,
        hx=TRUNK_HALF_EXTENTS[0],
        hy=TRUNK_HALF_EXTENTS[1],
        hz=TRUNK_HALF_EXTENTS[2],
        cfg=grip_cfg,
        color=[0.16, 0.34, 0.68],
        label="/Cable/TrunkBody",
    )
    set_condim_range(builder, s0, builder.shape_count, condim=4)
    j_trunk = builder.add_joint_free(
        parent=-1,
        child=trunk_body,
        parent_xform=yaw_xform(trunk_x, cy, trunk_z, 0.0),
        label="/Cable/TrunkFreeRoot",
    )
    builder.add_articulation([j_trunk], label="/CableTrunk")

    # 2. Removable Outer Jacket Sleeve (stripped bimanually)
    jacket_x = cx - 0.005
    jacket_z = base_z + JACKET_HALF_EXTENTS[2] + 0.0002
    jacket_body = builder.add_link(
        xform=yaw_xform(jacket_x, cy, jacket_z, 0.0),
        mass=0.008,
        inertia=part_inertia,
        label="/Cable/JacketSleeve",
    )
    s0 = builder.shape_count
    builder.add_shape_box(
        body=jacket_body,
        hx=JACKET_HALF_EXTENTS[0],
        hy=JACKET_HALF_EXTENTS[1],
        hz=JACKET_HALF_EXTENTS[2],
        cfg=grip_cfg,
        color=[0.92, 0.72, 0.16],
        label="/Cable/JacketBody",
    )
    set_condim_range(builder, s0, builder.shape_count, condim=4)
    j_jacket = builder.add_joint_free(
        parent=-1,
        child=jacket_body,
        parent_xform=yaw_xform(jacket_x, cy, jacket_z, 0.0),
        label="/Cable/JacketFreeRoot",
    )
    builder.add_articulation([j_jacket], label="/CableJacket")

    # 3. Damaged Cable End (cut at cutter anvil and discarded)
    dmg_x = episode.cutter_xy[0]
    dmg_z = base_z + DAMAGED_END_HALF_EXTENTS[2] + 0.0002
    dmg_colors = {
        CableDamageVariant.FRAYED_JACKET: [0.90, 0.24, 0.18],
        CableDamageVariant.CRUSHED_PLUG: [0.82, 0.16, 0.36],
        CableDamageVariant.KINKED_PAIR: [0.92, 0.42, 0.14],
    }
    dmg_body = builder.add_link(
        xform=yaw_xform(dmg_x, cy, dmg_z, 0.0),
        mass=0.010,
        inertia=part_inertia,
        label="/Cable/DamagedEnd",
    )
    s0 = builder.shape_count
    builder.add_shape_box(
        body=dmg_body,
        hx=DAMAGED_END_HALF_EXTENTS[0],
        hy=DAMAGED_END_HALF_EXTENTS[1],
        hz=DAMAGED_END_HALF_EXTENTS[2],
        cfg=grip_cfg,
        color=dmg_colors[episode.damage_variant],
        label="/Cable/DamagedEndBody",
    )
    set_condim_range(builder, s0, builder.shape_count, condim=4)
    j_dmg = builder.add_joint_free(
        parent=-1,
        child=dmg_body,
        parent_xform=yaw_xform(dmg_x, cy, dmg_z, 0.0),
        label="/Cable/DamagedEndFreeRoot",
    )
    builder.add_articulation([j_dmg], label="/CableDamagedEnd")

    # 4. Fresh Modular RJ45 Plugs on Plug Tray (T568A emerald, T568B cyan)
    plug_colors = {
        PinoutStandard.T568A: [0.16, 0.80, 0.48],
        PinoutStandard.T568B: [0.16, 0.64, 0.94],
    }
    plug_handles: list[PlugHandle] = []
    for slot in episode.plug_slots:
        pz = slot.surface_z + PLUG_HALF_EXTENTS[2] + 0.0002
        b_idx = builder.add_link(
            xform=yaw_xform(slot.world_xy[0], slot.world_xy[1], pz, 0.0),
            mass=0.010,
            inertia=part_inertia,
            label=f"/{slot.plug_id}/Body",
        )
        s0 = builder.shape_count
        builder.add_shape_box(
            body=b_idx,
            hx=PLUG_HALF_EXTENTS[0],
            hy=PLUG_HALF_EXTENTS[1],
            hz=PLUG_HALF_EXTENTS[2],
            cfg=grip_cfg,
            color=plug_colors[slot.pinout],
            label=f"/{slot.plug_id}/Housing",
        )
        set_condim_range(builder, s0, builder.shape_count, condim=4)
        j_p = builder.add_joint_free(
            parent=-1,
            child=b_idx,
            parent_xform=yaw_xform(slot.world_xy[0], slot.world_xy[1], pz, 0.0),
            label=f"/{slot.plug_id}/FreeRoot",
        )
        builder.add_articulation([j_p], label=f"/{slot.plug_id}")
        plug_handles.append(PlugHandle(plug_id=slot.plug_id, pinout=slot.pinout, body_idx=b_idx))

    model = builder.finalize()
    handles = CableCrimpSceneHandles(
        robots=robots,
        cable_trunk_body_idx=trunk_body,
        jacket_sleeve_body_idx=jacket_body,
        damaged_end_body_idx=dmg_body,
        plugs=tuple(plug_handles),
        crimper_head_body_idx=crimp_head_body,
        crimper_joint_idx=j_crimp,
        cutter_anvil_shape_label=cutter_label,
        crimper_anvil_shape_label=crimper_anvil_label,
    )
    return model, handles
