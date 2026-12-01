"""Newton scene assembly for Task #18: Optical Fiber Inspection & Scratch Detection (Single-arm FR3)."""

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
from faultbench_tasks.networking.optical_fiber_inspection_scratch_detection.cfg import TaskCfg
from faultbench_tasks.networking.optical_fiber_inspection_scratch_detection.domain import (
    DefectClass,
    EpisodeSpec,
    FiberConnectorType,
)

SCOPE_HALF_EXTENTS: tuple[float, float, float] = (0.011, 0.011, 0.022)
SCOPE_LENS_TIP_LOCAL_Z: float = -0.026  # bottom tip of optical lens hood in scope body frame


@dataclass(frozen=True)
class FiberInspectionSceneHandles:
    arm: FR3ArmHandles
    scope_body_idx: int
    ferrule_shape_labels: tuple[str, ...]
    button_shape_labels: tuple[tuple[DefectClass, str], ...]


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


def build_fiber_inspection_model(
    episode: EpisodeSpec,
    cfg: TaskCfg,
) -> tuple[newton.Model, FiberInspectionSceneHandles]:
    """Assemble the Single-FR3 optical fiber ferrule inspection workcell in Newton."""
    builder = newton.ModelBuilder()
    arm = add_single_fr3_to_builder(builder, cfg.arm_mount, cfg.robot_cfg)
    builder.add_ground_plane()

    # ESD optics mat (top at z = 0.008 m)
    _add_static_box(
        builder,
        pos=(0.02, 0.0, 0.004),
        half_extents=(0.24, 0.28, 0.004),
        color=[0.12, 0.18, 0.24],
        label="/Workcell/OpticsMat",
        mu=1.0,
    )

    # Fiber Patch Panel / Ferrule Inspection Stage (base top at z = 0.024 m)
    px, py = episode.fiber_panel_xy
    panel_color = [0.20, 0.24, 0.30] if episode.fiber_type == FiberConnectorType.LC_DUPLEX else [0.18, 0.28, 0.26]
    _add_static_box(
        builder,
        pos=(px, py, 0.016),
        half_extents=(0.036, 0.088, 0.008),
        color=panel_color,
        label="/FiberPanel/Base",
    )

    # 3 Ceramic Fiber Ferrules (each monitored by SensorContact for non-contact safety)
    ferrule_labels: list[str] = []
    defect_marker_colors = {
        DefectClass.CORE_SCRATCH: [0.95, 0.22, 0.18],
        DefectClass.CLADDING_CHIP: [0.96, 0.62, 0.12],
        DefectClass.CONTAMINATION: [0.76, 0.24, 0.88],
    }
    for port in episode.ports:
        fx, fy = port.world_xy
        # Bulkhead adapter sleeve
        _add_static_box(
            builder,
            pos=(fx, fy, 0.028),
            half_extents=(0.012, 0.012, 0.004),
            color=[0.14, 0.44, 0.78] if episode.fiber_type == FiberConnectorType.LC_DUPLEX else [0.16, 0.62, 0.36],
            label=f"/FiberPanel/{port.port_id}_Adapter",
        )
        # Delicate ceramic ferrule tip (top at port.top_z = 0.036 m)
        flabel = f"/FiberPanel/{port.port_id}_Ferrule"
        ferrule_labels.append(flabel)
        tip_color = (
            defect_marker_colors[port.defect_class]
            if (port.has_defect and port.defect_class is not None)
            else [0.92, 0.94, 0.96]
        )
        _add_static_box(
            builder,
            pos=(fx, fy, 0.034),
            half_extents=(0.006, 0.006, 0.002),
            color=tip_color,
            label=flabel,
        )

    # Scope Dock Stand (top at z = 0.018 m)
    dx, dy = episode.scope_dock_xy
    _add_static_box(
        builder,
        pos=(dx, dy, 0.013),
        half_extents=(0.028, 0.028, 0.005),
        color=[0.26, 0.28, 0.32],
        label="/ScopeDock/Base",
        mu=1.1,
    )

    # Diagnostic Classification Console (3 tactile color-coded buttons monitored by SensorContact)
    cx, cy = episode.console_xy
    _add_static_box(
        builder,
        pos=(cx, cy, 0.013),
        half_extents=(0.082, 0.028, 0.005),
        color=[0.20, 0.22, 0.26],
        label="/Console/Chassis",
    )
    button_labels: list[tuple[DefectClass, str]] = []
    for btn in episode.buttons:
        bx, by = btn.world_xy
        _add_static_box(
            builder,
            pos=(bx, by, 0.021),
            half_extents=(0.016, 0.016, 0.003),
            color=defect_marker_colors[btn.defect_class],
            label=btn.shape_label,
        )
        button_labels.append((btn.defect_class, btn.shape_label))

    # Dynamic Prop: Handheld Optical Fiber Inspection Scope resting upright in Scope Dock
    shx, shy, shz = SCOPE_HALF_EXTENTS
    scope_z = episode.scope_dock_z + shz + 0.004 + 0.0002  # +0.004 for lens hood extension below body
    scope_inertia = wp.mat33(8.0e-6, 0.0, 0.0, 0.0, 8.0e-6, 0.0, 0.0, 0.0, 5.0e-6)
    scope_cfg = newton.ModelBuilder.ShapeConfig(mu=1.60, ke=4.0e4, kd=3.0e2)

    scope_body = builder.add_link(
        xform=yaw_xform(dx, dy, scope_z, 0.0),
        mass=0.028,
        inertia=scope_inertia,
        label="/OpticalScope/Body",
    )
    s0 = builder.shape_count
    # Main anodized aluminum scope barrel
    builder.add_shape_box(
        body=scope_body,
        hx=shx,
        hy=shy,
        hz=shz,
        cfg=scope_cfg,
        color=[0.22, 0.52, 0.86],
        label="/OpticalScope/Barrel",
    )
    # Lower optical lens hood + LED ring (extends to z = -0.026 in body frame)
    builder.add_shape_box(
        body=scope_body,
        xform=wp.transform(wp.vec3(0.0, 0.0, -shz - 0.002), wp.quat_identity()),
        hx=0.007,
        hy=0.007,
        hz=0.002,
        cfg=scope_cfg,
        color=[0.12, 0.90, 0.96],
        label="/OpticalScope/LensHood",
    )
    set_condim_range(builder, s0, builder.shape_count, condim=4)
    j_scope = builder.add_joint_free(
        parent=-1,
        child=scope_body,
        parent_xform=yaw_xform(dx, dy, scope_z, 0.0),
        label="/OpticalScope/FreeRoot",
    )
    builder.add_articulation([j_scope], label="/OpticalScope")

    model = builder.finalize()
    handles = FiberInspectionSceneHandles(
        arm=arm,
        scope_body_idx=scope_body,
        ferrule_shape_labels=tuple(ferrule_labels),
        button_shape_labels=tuple(button_labels),
    )
    return model, handles
