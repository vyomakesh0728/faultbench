"""Newton scene assembly for Task #20: Multi-fault server diagnosis and restoration.

Builds the Dual-arm FR3 workcell, 2U server blade chassis with DIMM bay, hot-swap fan bay,
prismatic power breaker switch, sensitive CPU keep-out zone, physical POST diagnostic button,
spare trays, quarantine bin, and dynamic server FRU modules.
"""

from __future__ import annotations

from dataclasses import dataclass

import newton
import warp as wp

from faultbench.sim.dual_fr3 import DualFR3Handles, add_dual_fr3_to_builder
from faultbench_tasks.fault_diagnosis.multi_fault_server_diagnosis_restoration.cfg import TaskCfg
from faultbench_tasks.fault_diagnosis.multi_fault_server_diagnosis_restoration.domain import (
    BAY_DIMM_LOCAL_XY,
    BAY_FAN_LOCAL_XY,
    BAY_SURFACE_Z,
    BREAKER_LOCAL_XY,
    BREAKER_TRAVEL_M,
    CHASSIS_SIZE_XYZ,
    CPU_KEEPOUT_LOCAL_XY,
    DIAG_BTN_LOCAL_XY,
    DIMM_SIZE_XYZ,
    FAN_SIZE_XYZ,
    SPARE_TRAY_TOP_Z,
    EpisodeSpec,
)


@dataclass(frozen=True)
class ServerRestorationSceneHandles:
    """Handle table mapping logical server components to Newton model indices and shape labels."""

    robots: DualFR3Handles
    dimm_in_bay_body_idx: int
    spare_dimm_body_idx: int
    fan_in_bay_body_idx: int
    spare_fan_body_idx: int
    breaker_body_idx: int
    breaker_joint_idx: int
    dimm_bay_shape_label: str
    fan_bay_shape_label: str
    cpu_keepout_shape_label: str
    diag_btn_shape_label: str


def _yaw_xform(x: float, y: float, z: float, yaw_rad: float = 0.0) -> wp.transform:
    rot = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), float(yaw_rad))
    return wp.transform(wp.vec3(float(x), float(y), float(z)), rot)


def _add_free_module(
    builder: newton.ModelBuilder,
    name: str,
    pos_xyz: tuple[float, float, float],
    yaw_rad: float,
    size_xyz: tuple[float, float, float],
    mass: float,
    rgb: list[float],
    condim_attr: object | None,
) -> int:
    inertia = wp.mat33(1.2e-5, 0.0, 0.0, 0.0, 1.2e-5, 0.0, 0.0, 0.0, 1.6e-5)
    shape_cfg = newton.ModelBuilder.ShapeConfig(mu=1.7, ke=4.0e4, kd=3.0e2)
    tf = _yaw_xform(pos_xyz[0], pos_xyz[1], pos_xyz[2], yaw_rad)
    body = builder.add_link(xform=tf, mass=mass, inertia=inertia, label=f"/{name}")
    s0 = builder.shape_count
    builder.add_shape_box(
        body=body,
        xform=wp.transform_identity(),
        hx=0.5 * size_xyz[0],
        hy=0.5 * size_xyz[1],
        hz=0.5 * size_xyz[2],
        cfg=shape_cfg,
        color=rgb,
        label=f"/{name}/Body",
    )
    if condim_attr is not None and condim_attr.values is not None:
        condim_attr.values[s0] = 4
    j_free = builder.add_joint_free(parent=-1, child=body, parent_xform=tf, label=f"/{name}/FreeRoot")
    builder.add_articulation([j_free], label=f"/{name}_art")
    return body


def build_server_restoration_model(
    episode: EpisodeSpec,
    cfg: TaskCfg,
) -> tuple[newton.Model, ServerRestorationSceneHandles]:
    """Assemble the Dual-FR3 + 2U server chassis + FRU modules + breaker Newton model."""
    builder = newton.ModelBuilder()
    robots = add_dual_fr3_to_builder(builder, cfg.robot)
    builder.add_ground_plane()

    condim_attr = builder.custom_attributes.get("mujoco:condim")
    if condim_attr is not None and condim_attr.values is None:
        condim_attr.values = {}

    static_cfg = newton.ModelBuilder.ShapeConfig(mu=1.1, ke=4.0e4, kd=3.0e2)
    chassis_tf = _yaw_xform(episode.chassis_xy[0], episode.chassis_xy[1], 0.0, episode.chassis_yaw_rad)

    # 1. 2U Server Blade Chassis Deck
    builder.add_shape_box(
        body=-1,
        xform=chassis_tf * wp.transform(wp.vec3(0.0, 0.0, 0.5 * CHASSIS_SIZE_XYZ[2]), wp.quat_identity()),
        hx=0.5 * CHASSIS_SIZE_XYZ[0],
        hy=0.5 * CHASSIS_SIZE_XYZ[1],
        hz=0.5 * CHASSIS_SIZE_XYZ[2],
        cfg=static_cfg,
        color=[0.18, 0.21, 0.25],
        label="/ServerChassis/Deck",
    )

    # DIMM Bay Socket
    dimm_bay_label = "/ServerChassis/BayDimm"
    builder.add_shape_box(
        body=-1,
        xform=chassis_tf * wp.transform(wp.vec3(BAY_DIMM_LOCAL_XY[0], BAY_DIMM_LOCAL_XY[1], 0.018), wp.quat_identity()),
        hx=0.028,
        hy=0.014,
        hz=0.002,
        cfg=static_cfg,
        color=[0.10, 0.14, 0.20],
        label=dimm_bay_label,
    )

    # Hot-Swap Fan Bay Socket
    fan_bay_label = "/ServerChassis/BayFan"
    builder.add_shape_box(
        body=-1,
        xform=chassis_tf * wp.transform(wp.vec3(BAY_FAN_LOCAL_XY[0], BAY_FAN_LOCAL_XY[1], 0.018), wp.quat_identity()),
        hx=0.024,
        hy=0.015,
        hz=0.002,
        cfg=static_cfg,
        color=[0.12, 0.16, 0.22],
        label=fan_bay_label,
    )

    # Sensitive CPU / Backplane Keep-Out Zone
    cpu_keepout_label = "/ServerChassis/CpuKeepout"
    builder.add_shape_box(
        body=-1,
        xform=chassis_tf * wp.transform(wp.vec3(CPU_KEEPOUT_LOCAL_XY[0], CPU_KEEPOUT_LOCAL_XY[1], 0.022), wp.quat_identity()),
        hx=0.032,
        hy=0.032,
        hz=0.006,
        cfg=static_cfg,
        color=[0.62, 0.68, 0.74],
        label=cpu_keepout_label,
    )

    # Physical Server POST / Diagnostic Run Button
    diag_btn_label = "/ServerChassis/DiagRunBtn"
    builder.add_shape_box(
        body=-1,
        xform=chassis_tf * wp.transform(wp.vec3(DIAG_BTN_LOCAL_XY[0], DIAG_BTN_LOCAL_XY[1], 0.019), wp.quat_identity()),
        hx=0.013,
        hy=0.013,
        hz=0.003,
        cfg=static_cfg,
        color=[0.12, 0.72, 0.88],
        label=diag_btn_label,
    )

    # Breaker Track Base (visual guide from TRIPPED red to ENGAGED green)
    builder.add_shape_box(
        body=-1,
        xform=chassis_tf * wp.transform(wp.vec3(BREAKER_LOCAL_XY[0] + 0.017, BREAKER_LOCAL_XY[1], 0.0175), wp.quat_identity()),
        hx=0.026,
        hy=0.012,
        hz=0.0015,
        cfg=static_cfg,
        color=[0.30, 0.30, 0.32],
        label="/ServerChassis/BreakerTrack",
    )

    # 2. Prismatic Power Breaker Slider (dynamic articulated link, 1.5mm clear above track)
    breaker_init_q = 0.0 if episode.breaker_fault else 0.032
    breaker_parent_tf = chassis_tf * wp.transform(
        wp.vec3(BREAKER_LOCAL_XY[0], BREAKER_LOCAL_XY[1], 0.0345), wp.quat_identity()
    )
    breaker_world_tf = chassis_tf * wp.transform(
        wp.vec3(BREAKER_LOCAL_XY[0] + breaker_init_q, BREAKER_LOCAL_XY[1], 0.0345), wp.quat_identity()
    )
    b_breaker = builder.add_link(
        xform=breaker_world_tf,
        mass=0.025,
        inertia=wp.mat33(6.0e-6, 0.0, 0.0, 0.0, 6.0e-6, 0.0, 0.0, 0.0, 6.0e-6),
        label="/BreakerSlider",
    )
    sb = builder.shape_count
    builder.add_shape_box(
        body=b_breaker,
        xform=wp.transform_identity(),
        hx=0.010,
        hy=0.010,
        hz=0.014,
        cfg=newton.ModelBuilder.ShapeConfig(mu=1.7, ke=4.0e4, kd=3.0e2),
        color=[0.92, 0.24, 0.16] if episode.breaker_fault else [0.18, 0.76, 0.34],
        label="/BreakerSlider/Handle",
    )
    if condim_attr is not None and condim_attr.values is not None:
        condim_attr.values[sb] = 4

    j_breaker = builder.add_joint_prismatic(
        parent=-1,
        child=b_breaker,
        parent_xform=breaker_parent_tf,
        child_xform=wp.transform_identity(),
        axis=wp.vec3(1.0, 0.0, 0.0),
        limit_lower=0.0,
        limit_upper=BREAKER_TRAVEL_M + 0.002,
        target_ke=0.0,
        target_kd=1.5,
        armature=0.02,
        label="/BreakerSlider/SlideX",
    )
    builder.joint_q[builder.joint_q_start[j_breaker]] = breaker_init_q
    builder.add_articulation([j_breaker], label="/BreakerSlider_art")

    # 3. Spare Trays & Quarantine Bin
    for tray_name, txy, rgb in (
        ("LeftSpareTray", episode.left_spare_tray_xy, [0.22, 0.34, 0.26]),
        ("RightSpareTray", episode.right_spare_tray_xy, [0.20, 0.28, 0.38]),
    ):
        builder.add_shape_box(
            body=-1,
            xform=wp.transform(wp.vec3(txy[0], txy[1], 0.5 * SPARE_TRAY_TOP_Z), wp.quat_identity()),
            hx=0.042,
            hy=0.032,
            hz=0.5 * SPARE_TRAY_TOP_Z,
            cfg=static_cfg,
            color=rgb,
            label=f"/{tray_name}/Plate",
        )

    qx, qy = episode.quarantine_bin_xy
    builder.add_shape_box(
        body=-1,
        xform=wp.transform(wp.vec3(qx, qy, 0.004), wp.quat_identity()),
        hx=0.072,
        hy=0.045,
        hz=0.004,
        cfg=static_cfg,
        color=[0.36, 0.20, 0.20],
        label="/QuarantineBin/Floor",
    )
    for w_name, wx, wy, hx, hy in (
        ("North", 0.0, 0.045, 0.072, 0.004),
        ("South", 0.0, -0.045, 0.072, 0.004),
        ("West", -0.072, 0.0, 0.004, 0.045),
        ("East", 0.072, 0.0, 0.004, 0.045),
    ):
        builder.add_shape_box(
            body=-1,
            xform=wp.transform(wp.vec3(qx + wx, qy + wy, 0.018), wp.quat_identity()),
            hx=hx,
            hy=hy,
            hz=0.014,
            cfg=static_cfg,
            color=[0.46, 0.22, 0.22],
            label=f"/QuarantineBin/Wall{w_name}",
        )

    # 4. Dynamic FRU Modules (DIMM in bay + Spare DIMM, Fan in bay + Spare Fan)
    dimm_in_bay_rgb = [0.88, 0.20, 0.18] if episode.dimm_fault else [0.18, 0.72, 0.36]
    fan_in_bay_rgb = [0.92, 0.42, 0.14] if episode.fan_fault else [0.20, 0.56, 0.88]

    dimm_in_bay_body = _add_free_module(
        builder,
        "dimm_in_bay",
        (episode.dimm_bay_xy[0], episode.dimm_bay_xy[1], BAY_SURFACE_Z + 0.5 * DIMM_SIZE_XYZ[2] + 0.0005),
        episode.chassis_yaw_rad,
        DIMM_SIZE_XYZ,
        mass=0.030,
        rgb=dimm_in_bay_rgb,
        condim_attr=condim_attr,
    )
    spare_dimm_body = _add_free_module(
        builder,
        "spare_dimm",
        (episode.left_spare_tray_xy[0], episode.left_spare_tray_xy[1], SPARE_TRAY_TOP_Z + 0.5 * DIMM_SIZE_XYZ[2] + 0.0005),
        0.0,
        DIMM_SIZE_XYZ,
        mass=0.030,
        rgb=[0.18, 0.78, 0.38],
        condim_attr=condim_attr,
    )
    fan_in_bay_body = _add_free_module(
        builder,
        "fan_in_bay",
        (episode.fan_bay_xy[0], episode.fan_bay_xy[1], BAY_SURFACE_Z + 0.5 * FAN_SIZE_XYZ[2] + 0.0005),
        episode.chassis_yaw_rad,
        FAN_SIZE_XYZ,
        mass=0.035,
        rgb=fan_in_bay_rgb,
        condim_attr=condim_attr,
    )
    spare_fan_body = _add_free_module(
        builder,
        "spare_fan",
        (episode.right_spare_tray_xy[0], episode.right_spare_tray_xy[1], SPARE_TRAY_TOP_Z + 0.5 * FAN_SIZE_XYZ[2] + 0.0005),
        0.0,
        FAN_SIZE_XYZ,
        mass=0.035,
        rgb=[0.20, 0.60, 0.92],
        condim_attr=condim_attr,
    )

    model = builder.finalize()
    handles = ServerRestorationSceneHandles(
        robots=robots,
        dimm_in_bay_body_idx=dimm_in_bay_body,
        spare_dimm_body_idx=spare_dimm_body,
        fan_in_bay_body_idx=fan_in_bay_body,
        spare_fan_body_idx=spare_fan_body,
        breaker_body_idx=b_breaker,
        breaker_joint_idx=j_breaker,
        dimm_bay_shape_label=dimm_bay_label,
        fan_bay_shape_label=fan_bay_label,
        cpu_keepout_shape_label=cpu_keepout_label,
        diag_btn_shape_label=diag_btn_label,
    )
    return model, handles
