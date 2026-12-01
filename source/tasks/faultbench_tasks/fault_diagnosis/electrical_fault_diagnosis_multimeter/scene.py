"""Newton scene assembly for Task #19: Electrical fault diagnosis using multimeter probes.

Builds the Dual-arm FR3 workcell, server power distribution motherboard with gold test
points and exposed live short-hazard busbars, multimeter diagnostic confirmation console,
probe dock cradles, and two dynamic rigid-body multimeter probes (black COM & red V/Ohm).
"""

from __future__ import annotations

from dataclasses import dataclass

import newton
import warp as wp

from faultbench.sim.dual_fr3 import DualFR3Handles, add_dual_fr3_to_builder
from faultbench_tasks.fault_diagnosis.electrical_fault_diagnosis_multimeter.cfg import TaskCfg
from faultbench_tasks.fault_diagnosis.electrical_fault_diagnosis_multimeter.domain import (
    DIAG_PAD_LOCAL_X,
    GND_LOCAL_XY,
    PCB_SIZE_XYZ,
    RAIL_LOCAL_XY,
    EpisodeSpec,
    VoltageRail,
)

# Probe rigid-body geometry constants [m]
PROBE_INIT_Z: float = 0.078
PROBE_HANDLE_HALF_XYZ: tuple[float, float, float] = (0.011, 0.010, 0.028)
PROBE_COLLAR_LOCAL_Z: float = -0.032
PROBE_TIP_LOCAL_Z: float = -0.050
PROBE_TIP_HALF_Z: float = 0.016
PROBE_TIP_BOTTOM_LOCAL_Z: float = PROBE_TIP_LOCAL_Z - PROBE_TIP_HALF_Z  # -0.066 m below body origin


@dataclass(frozen=True)
class MultimeterSceneHandles:
    """Handle table mapping logical domain entities to Newton model indices and shape labels."""

    robots: DualFR3Handles
    black_probe_body_idx: int
    red_probe_body_idx: int
    gnd_shape_label: str
    rail_shape_labels: dict[VoltageRail, str]
    short_bus_shape_labels: tuple[str, ...]
    diag_pad_shape_labels: dict[VoltageRail, str]


def _yaw_xform(x: float, y: float, z: float, yaw_rad: float = 0.0) -> wp.transform:
    rot = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), float(yaw_rad))
    return wp.transform(wp.vec3(float(x), float(y), float(z)), rot)


def _add_probe_dock(
    builder: newton.ModelBuilder,
    dock_xy: tuple[float, float],
    name: str,
    accent_rgb: list[float],
) -> None:
    """Build a static slotted cradle that holds a multimeter probe upright by its collar."""
    dx, dy = dock_xy
    cfg = newton.ModelBuilder.ShapeConfig(mu=1.0, ke=4.0e4, kd=3.0e2)
    # Base plate
    builder.add_shape_box(
        body=-1,
        xform=wp.transform(wp.vec3(dx, dy, 0.005), wp.quat_identity()),
        hx=0.032,
        hy=0.028,
        hz=0.005,
        cfg=cfg,
        color=[0.22, 0.24, 0.28],
        label=f"/{name}/Base",
    )
    # Two X-flanking support pillars (top z = 0.042m) leaving 24mm central slot for probe tip
    for side, sx in (("West", -0.018), ("East", 0.018)):
        builder.add_shape_box(
            body=-1,
            xform=wp.transform(wp.vec3(dx + sx, dy, 0.0235), wp.quat_identity()),
            hx=0.006,
            hy=0.022,
            hz=0.0185,
            cfg=cfg,
            color=accent_rgb,
            label=f"/{name}/Pillar{side}",
        )


def _add_multimeter_probe(
    builder: newton.ModelBuilder,
    dock_xy: tuple[float, float],
    probe_id: str,
    handle_rgb: list[float],
    condim_attr: object | None,
) -> int:
    """Build a dynamic rigid-body multimeter probe (handle + collar + brass tip)."""
    dx, dy = dock_xy
    inertia = wp.mat33(1.4e-5, 0.0, 0.0, 0.0, 1.4e-5, 0.0, 0.0, 0.0, 4.0e-6)
    handle_cfg = newton.ModelBuilder.ShapeConfig(mu=1.8, ke=4.0e4, kd=3.0e2)
    tip_cfg = newton.ModelBuilder.ShapeConfig(mu=0.9, ke=4.0e4, kd=3.0e2)

    body = builder.add_link(
        xform=wp.transform(wp.vec3(dx, dy, PROBE_INIT_Z), wp.quat_identity()),
        mass=0.035,
        inertia=inertia,
        label=f"/{probe_id}",
    )
    s0 = builder.shape_count
    # Insulated grip handle
    builder.add_shape_box(
        body=body,
        xform=wp.transform_identity(),
        hx=PROBE_HANDLE_HALF_XYZ[0],
        hy=PROBE_HANDLE_HALF_XYZ[1],
        hz=PROBE_HANDLE_HALF_XYZ[2],
        cfg=handle_cfg,
        color=handle_rgb,
        label=f"/{probe_id}/Handle",
    )
    # Finger guard / dock support collar
    builder.add_shape_box(
        body=body,
        xform=wp.transform(wp.vec3(0.0, 0.0, PROBE_COLLAR_LOCAL_Z), wp.quat_identity()),
        hx=0.020,
        hy=0.014,
        hz=0.004,
        cfg=tip_cfg,
        color=[0.18, 0.18, 0.20],
        label=f"/{probe_id}/Collar",
    )
    # Conductive brass probe tip
    builder.add_shape_box(
        body=body,
        xform=wp.transform(wp.vec3(0.0, 0.0, PROBE_TIP_LOCAL_Z), wp.quat_identity()),
        hx=0.003,
        hy=0.003,
        hz=PROBE_TIP_HALF_Z,
        cfg=tip_cfg,
        color=[0.88, 0.74, 0.30],
        label=f"/{probe_id}/Tip",
    )
    s1 = builder.shape_count
    if condim_attr is not None and condim_attr.values is not None:
        for s_idx in range(s0, s1):
            condim_attr.values[s_idx] = 4

    j_free = builder.add_joint_free(
        parent=-1,
        child=body,
        parent_xform=wp.transform(wp.vec3(dx, dy, PROBE_INIT_Z), wp.quat_identity()),
        label=f"/{probe_id}/FreeRoot",
    )
    builder.add_articulation([j_free], label=f"/{probe_id}_art")
    return body


def build_multimeter_diagnosis_model(
    episode: EpisodeSpec,
    cfg: TaskCfg,
) -> tuple[newton.Model, MultimeterSceneHandles]:
    """Assemble the Dual-FR3 + server motherboard + multimeter probes Newton model."""
    builder = newton.ModelBuilder()
    robots = add_dual_fr3_to_builder(builder, cfg.robot)
    builder.add_ground_plane()

    condim_attr = builder.custom_attributes.get("mujoco:condim")
    if condim_attr is not None and condim_attr.values is None:
        condim_attr.values = {}

    static_cfg = newton.ModelBuilder.ShapeConfig(mu=1.0, ke=4.0e4, kd=3.0e2)

    # 1. Server Power Distribution Motherboard (static fixture with seeded XY/yaw)
    pcb_tf = _yaw_xform(episode.pcb_xy[0], episode.pcb_xy[1], 0.0, episode.pcb_yaw_rad)
    builder.add_shape_box(
        body=-1,
        xform=pcb_tf * wp.transform(wp.vec3(0.0, 0.0, 0.5 * PCB_SIZE_XYZ[2]), wp.quat_identity()),
        hx=0.5 * PCB_SIZE_XYZ[0],
        hy=0.5 * PCB_SIZE_XYZ[1],
        hz=0.5 * PCB_SIZE_XYZ[2],
        cfg=static_cfg,
        color=[0.08, 0.34, 0.22],
        label="/ServerPcb/Substrate",
    )
    # Decorative voltage regulator heatsink & power connector on PCB back edge
    builder.add_shape_box(
        body=-1,
        xform=pcb_tf * wp.transform(wp.vec3(-0.088, 0.056, 0.024), wp.quat_identity()),
        hx=0.028,
        hy=0.014,
        hz=0.006,
        cfg=static_cfg,
        color=[0.20, 0.22, 0.26],
        label="/ServerPcb/PowerConnector",
    )

    # GND reference pad (left side of PCB)
    gnd_label = "/ServerPcb/TP_GND"
    builder.add_shape_box(
        body=-1,
        xform=pcb_tf * wp.transform(wp.vec3(GND_LOCAL_XY[0], GND_LOCAL_XY[1], 0.020), wp.quat_identity()),
        hx=0.013,
        hy=0.013,
        hz=0.002,
        cfg=static_cfg,
        color=[0.16, 0.16, 0.18],
        label=gnd_label,
    )

    # 4 Voltage Rail test points (gold pads)
    rail_labels: dict[VoltageRail, str] = {}
    for rail in VoltageRail:
        lx, ly = RAIL_LOCAL_XY[rail]
        lbl = f"/ServerPcb/{rail.value}"
        rail_labels[rail] = lbl
        builder.add_shape_box(
            body=-1,
            xform=pcb_tf * wp.transform(wp.vec3(lx, ly, 0.020), wp.quat_identity()),
            hx=0.011,
            hy=0.011,
            hz=0.002,
            cfg=static_cfg,
            color=[0.90, 0.74, 0.22],
            label=lbl,
        )

    # Exposed live copper short-circuit hazard busbars between columns
    short_labels: list[str] = []
    for bus_name, bx in (("SH_BUS_CENTER", 0.054), ("SH_BUS_WEST", -0.034)):
        lbl = f"/ServerPcb/{bus_name}"
        short_labels.append(lbl)
        builder.add_shape_box(
            body=-1,
            xform=pcb_tf * wp.transform(wp.vec3(bx, 0.0, 0.0205), wp.quat_identity()),
            hx=0.006,
            hy=0.058,
            hz=0.0025,
            cfg=static_cfg,
            color=[0.84, 0.34, 0.14],
            label=lbl,
        )

    # 2. Digital Multimeter & Physical Fault-Localization Diagnostic Console
    cx, cy = episode.console_xy
    builder.add_shape_box(
        body=-1,
        xform=wp.transform(wp.vec3(cx, cy, 0.014), wp.quat_identity()),
        hx=0.100,
        hy=0.042,
        hz=0.014,
        cfg=static_cfg,
        color=[0.92, 0.72, 0.12],  # Classic multimeter yellow housing
        label="/MultimeterConsole/Housing",
    )
    builder.add_shape_box(
        body=-1,
        xform=wp.transform(wp.vec3(cx, cy - 0.016, 0.029), wp.quat_identity()),
        hx=0.068,
        hy=0.016,
        hz=0.002,
        cfg=static_cfg,
        color=[0.18, 0.26, 0.22],  # LCD screen bezel
        label="/MultimeterConsole/Display",
    )
    diag_labels: dict[VoltageRail, str] = {}
    diag_colors = {
        VoltageRail.RAIL_12V: [0.22, 0.56, 0.88],
        VoltageRail.RAIL_5V: [0.22, 0.72, 0.44],
        VoltageRail.RAIL_3V3: [0.76, 0.42, 0.84],
        VoltageRail.RAIL_VCORE: [0.88, 0.44, 0.22],
    }
    for rail in VoltageRail:
        px = cx + DIAG_PAD_LOCAL_X[rail]
        py = cy + 0.020
        lbl = f"/MultimeterConsole/{rail.diag_pad_id}"
        diag_labels[rail] = lbl
        builder.add_shape_box(
            body=-1,
            xform=wp.transform(wp.vec3(px, py, 0.030), wp.quat_identity()),
            hx=0.013,
            hy=0.013,
            hz=0.002,
            cfg=static_cfg,
            color=diag_colors[rail],
            label=lbl,
        )

    # 3. Probe Docks & Dynamic Rigid-Body Multimeter Probes
    _add_probe_dock(builder, episode.left_dock_xy, "BlackProbeDock", [0.16, 0.16, 0.18])
    _add_probe_dock(builder, episode.right_dock_xy, "RedProbeDock", [0.78, 0.18, 0.16])

    black_probe_body = _add_multimeter_probe(
        builder, episode.left_dock_xy, "probe_black", [0.14, 0.14, 0.16], condim_attr
    )
    red_probe_body = _add_multimeter_probe(
        builder, episode.right_dock_xy, "probe_red", [0.85, 0.14, 0.14], condim_attr
    )

    model = builder.finalize()
    handles = MultimeterSceneHandles(
        robots=robots,
        black_probe_body_idx=black_probe_body,
        red_probe_body_idx=red_probe_body,
        gnd_shape_label=gnd_label,
        rail_shape_labels=rail_labels,
        short_bus_shape_labels=tuple(short_labels),
        diag_pad_shape_labels=diag_labels,
    )
    return model, handles
