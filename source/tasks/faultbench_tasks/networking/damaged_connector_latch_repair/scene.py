"""Newton scene assembly for Task #16: Damaged Connector Latch Repair (Single-arm FR3)."""

from __future__ import annotations

from dataclasses import dataclass

import newton
import warp as wp

from faultbench_tasks.networking.common import (
    FR3ArmHandles,
    add_single_fr3_to_builder,
    set_condim_range,
    yaw_xform,
)
from faultbench_tasks.networking.damaged_connector_latch_repair.cfg import TaskCfg
from faultbench_tasks.networking.damaged_connector_latch_repair.domain import (
    ConnectorType,
    EpisodeSpec,
    LatchDamageVariant,
)

CONNECTOR_HALF_EXTENTS: tuple[float, float, float] = (0.018, 0.011, 0.009)
LATCH_HALF_EXTENTS: dict[ConnectorType, tuple[float, float, float]] = {
    ConnectorType.RJ45_CAT6A: (0.011, 0.007, 0.004),
    ConnectorType.QSFP_DD: (0.012, 0.008, 0.004),
}


@dataclass(frozen=True)
class SpareLatchHandle:
    latch_id: str
    connector_type: ConnectorType
    body_idx: int


@dataclass(frozen=True)
class LatchRepairSceneHandles:
    arm: FR3ArmHandles
    connector_body_idx: int
    damaged_latch_body_idx: int
    spare_latches: tuple[SpareLatchHandle, ...]
    target_port_shape_label: str
    keepout_port_shape_label: str


def _add_static_box(
    builder: newton.ModelBuilder,
    pos: tuple[float, float, float],
    half_extents: tuple[float, float, float],
    color: list[float],
    label: str,
    yaw_rad: float = 0.0,
    mu: float = 0.9,
) -> None:
    cfg = newton.ModelBuilder.ShapeConfig(mu=mu, ke=4.0e4, kd=3.0e2)
    builder.add_shape_box(
        body=-1,
        xform=yaw_xform(pos[0], pos[1], pos[2], yaw_rad),
        hx=half_extents[0],
        hy=half_extents[1],
        hz=half_extents[2],
        cfg=cfg,
        color=color,
        label=label,
    )


def build_latch_repair_model(
    episode: EpisodeSpec,
    cfg: TaskCfg,
) -> tuple[newton.Model, LatchRepairSceneHandles]:
    """Assemble the Single-FR3 networking connector latch repair scene in Newton."""
    builder = newton.ModelBuilder()
    arm = add_single_fr3_to_builder(builder, cfg.arm_mount, cfg.robot_cfg)
    builder.add_ground_plane()

    # ESD benchtop mat (top at z = 0.008 m)
    _add_static_box(
        builder,
        pos=(0.04, 0.0, 0.004),
        half_extents=(0.24, 0.28, 0.004),
        color=[0.14, 0.22, 0.28],
        label="/Workcell/EsdMat",
        mu=1.0,
    )

    # Connector repair cradle / jig (top deck at z = 0.020 m)
    cx, cy = episode.cradle_xy
    _add_static_box(
        builder,
        pos=(cx, cy, 0.014),
        half_extents=(0.032, 0.026, 0.006),
        color=[0.28, 0.30, 0.34],
        label="/Cradle/Deck",
        yaw_rad=episode.cradle_yaw_rad,
        mu=1.1,
    )

    # Spare latch tray (top deck at z = 0.016 m)
    tx, ty = episode.spare_tray_xy
    _add_static_box(
        builder,
        pos=(tx, ty, 0.012),
        half_extents=(0.068, 0.036, 0.004),
        color=[0.22, 0.25, 0.30],
        label="/SpareTray/Deck",
        mu=1.1,
    )
    # Tray divider ridge
    _add_static_box(
        builder,
        pos=(tx, ty, 0.019),
        half_extents=(0.003, 0.030, 0.003),
        color=[0.42, 0.46, 0.52],
        label="/SpareTray/Divider",
    )

    # Scrap bin for broken latch (top deck at z = 0.014 m)
    sx, sy = episode.scrap_bin_xy
    _add_static_box(
        builder,
        pos=(sx, sy, 0.011),
        half_extents=(0.048, 0.042, 0.003),
        color=[0.35, 0.16, 0.16],
        label="/ScrapBin/Deck",
    )

    # Network Switch Port Module (static chassis + target socket + adjacent keepout port)
    mx, my = episode.switch_module_xy
    _add_static_box(
        builder,
        pos=(mx + 0.036, my, 0.024),
        half_extents=(0.012, 0.064, 0.016),
        color=[0.18, 0.20, 0.24],
        label="/SwitchModule/BackChassis",
    )

    tpx, tpy = episode.target_port_xy
    target_port_label = "/SwitchModule/TargetPortSocket"
    # Target port socket floor (sensed by SensorContact for mating force)
    _add_static_box(
        builder,
        pos=(tpx, tpy, 0.014),
        half_extents=(0.022, 0.015, 0.006),
        color=[0.12, 0.45, 0.26],
        label=target_port_label,
        mu=1.2,
    )
    # Gold contact pins accent flush inside target port back edge
    _add_static_box(
        builder,
        pos=(tpx + 0.021, tpy, 0.022),
        half_extents=(0.002, 0.011, 0.002),
        color=[0.88, 0.72, 0.20],
        label="/SwitchModule/TargetGoldPins",
    )

    kpx, kpy = episode.keepout_port_xy
    keepout_port_label = "/SwitchModule/AdjacentKeepoutPort"
    # Adjacent occupied SFP/RJ45 keepout bezel (monitored by SensorContact for no_port_damage)
    _add_static_box(
        builder,
        pos=(kpx, kpy, 0.024),
        half_extents=(0.022, 0.016, 0.016),
        color=[0.78, 0.24, 0.20],
        label=keepout_port_label,
    )

    # Dynamic body 1: Network Connector Plug resting on cradle
    conn_hx, conn_hy, conn_hz = CONNECTOR_HALF_EXTENTS
    conn_z = episode.cradle_surface_z + conn_hz + 0.0002
    conn_inertia = wp.mat33(6.0e-6, 0.0, 0.0, 0.0, 6.0e-6, 0.0, 0.0, 0.0, 8.0e-6)
    conn_shape_cfg = newton.ModelBuilder.ShapeConfig(mu=1.45, ke=4.0e4, kd=3.0e2)

    conn_body = builder.add_link(
        xform=yaw_xform(cx, cy, conn_z, episode.cradle_yaw_rad),
        mass=0.022,
        inertia=conn_inertia,
        label="/ConnectorPlug/Body",
    )
    s0 = builder.shape_count
    conn_color = [0.20, 0.24, 0.30] if episode.connector_type == ConnectorType.RJ45_CAT6A else [0.26, 0.28, 0.36]
    builder.add_shape_box(
        body=conn_body,
        hx=conn_hx,
        hy=conn_hy,
        hz=conn_hz,
        cfg=conn_shape_cfg,
        color=conn_color,
        label="/ConnectorPlug/Housing",
    )
    # Strain-relief boot accent on -X end
    builder.add_shape_box(
        body=conn_body,
        xform=wp.transform(wp.vec3(-conn_hx - 0.005, 0.0, 0.0), wp.quat_identity()),
        hx=0.005,
        hy=0.007,
        hz=0.006,
        cfg=conn_shape_cfg,
        color=[0.12, 0.14, 0.18],
        label="/ConnectorPlug/StrainBoot",
    )
    set_condim_range(builder, s0, builder.shape_count, condim=4)
    j_conn = builder.add_joint_free(
        parent=-1,
        child=conn_body,
        parent_xform=yaw_xform(cx, cy, conn_z, episode.cradle_yaw_rad),
        label="/ConnectorPlug/FreeRoot",
    )
    builder.add_articulation([j_conn], label="/ConnectorPlug")

    # Dynamic body 2: Damaged Retention Latch resting on top of connector
    dmg_hx, dmg_hy, dmg_hz = LATCH_HALF_EXTENTS[episode.connector_type]
    dmg_z = episode.cradle_surface_z + 2.0 * conn_hz + dmg_hz + 0.0004
    latch_inertia = wp.mat33(1.5e-6, 0.0, 0.0, 0.0, 1.5e-6, 0.0, 0.0, 0.0, 2.0e-6)
    latch_shape_cfg = newton.ModelBuilder.ShapeConfig(mu=1.55, ke=4.0e4, kd=3.0e2)

    dmg_colors = {
        LatchDamageVariant.SNAPPED_TAB: [0.92, 0.24, 0.18],
        LatchDamageVariant.BENT_CLIP: [0.95, 0.50, 0.12],
        LatchDamageVariant.CRACKED_HINGE: [0.82, 0.18, 0.42],
    }
    dmg_body = builder.add_link(
        xform=yaw_xform(cx, cy, dmg_z, episode.cradle_yaw_rad),
        mass=0.006,
        inertia=latch_inertia,
        label="/DamagedLatch/Body",
    )
    s0 = builder.shape_count
    builder.add_shape_box(
        body=dmg_body,
        hx=dmg_hx,
        hy=dmg_hy,
        hz=dmg_hz,
        cfg=latch_shape_cfg,
        color=dmg_colors[episode.damage_variant],
        label="/DamagedLatch/Clip",
    )
    set_condim_range(builder, s0, builder.shape_count, condim=4)
    j_dmg = builder.add_joint_free(
        parent=-1,
        child=dmg_body,
        parent_xform=yaw_xform(cx, cy, dmg_z, episode.cradle_yaw_rad),
        label="/DamagedLatch/FreeRoot",
    )
    builder.add_articulation([j_dmg], label="/DamagedLatch")

    # Dynamic bodies 3 & 4: Spare replacement latches on the supply tray
    spare_colors = {
        ConnectorType.RJ45_CAT6A: [0.16, 0.62, 0.94],
        ConnectorType.QSFP_DD: [0.16, 0.82, 0.52],
    }
    spare_handles: list[SpareLatchHandle] = []
    for slot in episode.spare_slots:
        lhx, lhy, lhz = LATCH_HALF_EXTENTS[slot.connector_type]
        lz = slot.surface_z + lhz + 0.0002
        b_idx = builder.add_link(
            xform=yaw_xform(slot.world_xy[0], slot.world_xy[1], lz, 0.0),
            mass=0.006,
            inertia=latch_inertia,
            label=f"/{slot.latch_id}/Body",
        )
        s0 = builder.shape_count
        builder.add_shape_box(
            body=b_idx,
            hx=lhx,
            hy=lhy,
            hz=lhz,
            cfg=latch_shape_cfg,
            color=spare_colors[slot.connector_type],
            label=f"/{slot.latch_id}/Clip",
        )
        set_condim_range(builder, s0, builder.shape_count, condim=4)
        j_sp = builder.add_joint_free(
            parent=-1,
            child=b_idx,
            parent_xform=yaw_xform(slot.world_xy[0], slot.world_xy[1], lz, 0.0),
            label=f"/{slot.latch_id}/FreeRoot",
        )
        builder.add_articulation([j_sp], label=f"/{slot.latch_id}")
        spare_handles.append(
            SpareLatchHandle(
                latch_id=slot.latch_id,
                connector_type=slot.connector_type,
                body_idx=b_idx,
            )
        )

    model = builder.finalize()
    handles = LatchRepairSceneHandles(
        arm=arm,
        connector_body_idx=conn_body,
        damaged_latch_body_idx=dmg_body,
        spare_latches=tuple(spare_handles),
        target_port_shape_label=target_port_label,
        keepout_port_shape_label=keepout_port_label,
    )
    return model, handles
