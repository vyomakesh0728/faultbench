"""Newton scene assembly for Task #4: bent CPU socket pin restoration."""

from __future__ import annotations

import math
from dataclasses import dataclass

import newton
import warp as wp

from faultbench.sim.dual_fr3 import FR3ArmHandles
from faultbench_tasks.pcb_repair._common import (
    add_dynamic_tool_body,
    add_single_fr3_to_builder,
    add_static_box,
    yaw_xform,
)
from faultbench_tasks.pcb_repair.bent_cpu_socket_pin_restoration.cfg import TaskCfg
from faultbench_tasks.pcb_repair.bent_cpu_socket_pin_restoration.domain import EpisodeSpec


@dataclass(frozen=True)
class SocketPinSceneHandles:
    """Handle table mapping logical entities to Newton model indices and labels."""

    arm: FR3ArmHandles
    tool_body_idx: int
    tool_tip_shape_idx: int
    bent_pin_body_idx: int
    bent_pin_joint_idx: int
    bent_pin_dof_idx: int
    bent_pin_q_idx: int
    bent_pin_shape_label: str
    neighbor_pin_shape_labels: tuple[str, ...]
    smd_shape_labels: tuple[str, ...]


def build_socket_pin_model(
    episode: EpisodeSpec,
    cfg: TaskCfg,
) -> tuple[newton.Model, SocketPinSceneHandles]:
    """Assemble the single-FR3 + LGA CPU socket + articulated bent pin + micro-probe scene."""
    builder = newton.ModelBuilder()
    arm = add_single_fr3_to_builder(builder, cfg.mount, cfg.robot)
    builder.add_ground_plane()

    condim_attr = builder.custom_attributes.get("mujoco:condim")
    if condim_attr is not None and condim_attr.values is None:
        condim_attr.values = {}

    sx, sy = episode.socket_xy
    syaw = episode.socket_yaw_rad
    base_z = episode.pin_base_z

    # Motherboard PCB substrate
    add_static_box(
        builder,
        center=(sx, sy, 0.006),
        half_extents=(0.085, 0.085, 0.006),
        color=[0.08, 0.32, 0.18],
        label="/motherboard/pcb",
        yaw_rad=syaw,
    )
    # LGA CPU socket base plate
    add_static_box(
        builder,
        center=(sx, sy, 0.016),
        half_extents=(0.044, 0.044, 0.004),
        color=[0.22, 0.24, 0.27],
        label="/cpu_socket/base",
        yaw_rad=syaw,
    )
    # Socket retention bezel walls (low profile around perimeter)
    c, s = math.cos(syaw), math.sin(syaw)
    for wall_name, lx, ly, hx, hy in (
        ("north", 0.0, 0.041, 0.044, 0.003),
        ("south", 0.0, -0.041, 0.044, 0.003),
        ("west", -0.041, 0.0, 0.003, 0.038),
        ("east", 0.041, 0.0, 0.003, 0.038),
    ):
        wx = sx + c * lx - s * ly
        wy = sy + s * lx + c * ly
        add_static_box(
            builder,
            center=(wx, wy, base_z + 0.003),
            half_extents=(hx, hy, 0.003),
            color=[0.55, 0.58, 0.62],
            label=f"/cpu_socket/wall_{wall_name}",
            yaw_rad=syaw,
        )

    # Keep-out SMD capacitor banks flanking the CPU socket
    smd_labels: list[str] = []
    for smd_name, lx, ly, hx, hy in (
        ("smd_north", 0.0, 0.062, 0.032, 0.007),
        ("smd_south", 0.0, -0.062, 0.032, 0.007),
        ("smd_west", -0.062, 0.0, 0.007, 0.032),
        ("smd_east", 0.062, 0.0, 0.007, 0.032),
    ):
        wx = sx + c * lx - s * ly
        wy = sy + s * lx + c * ly
        lbl = f"/motherboard/{smd_name}"
        add_static_box(
            builder,
            center=(wx, wy, 0.017),
            half_extents=(hx, hy, 0.005),
            color=[0.72, 0.52, 0.24],
            label=lbl,
            yaw_rad=syaw,
        )
        smd_labels.append(lbl)

    # Intact neighbor CPU socket pins (static contact-monitored gold pins)
    neighbor_labels: list[str] = []
    pin_len = episode.pin_length_m
    pin_hw = cfg.workcell.pin_half_width_m
    for idx, (nx, ny) in enumerate(episode.neighbor_pin_xys):
        lbl = f"/cpu_socket/intact_pin_{idx}"
        add_static_box(
            builder,
            center=(nx, ny, base_z + 0.5 * pin_len),
            half_extents=(pin_hw, pin_hw, 0.5 * pin_len),
            color=[0.88, 0.72, 0.22],
            label=lbl,
            yaw_rad=syaw,
        )
        neighbor_labels.append(lbl)

    # Articulated bent CPU socket pin (revolute joint about socket local +Y axis -> bends in local X)
    bx, by = episode.bent_pin_base_xy
    pin_q_idx = len(builder.joint_q)
    pin_dof_idx = builder.joint_dof_count
    pin_inertia = wp.mat33(2.0e-6, 0.0, 0.0, 0.0, 2.0e-6, 0.0, 0.0, 0.0, 1.0e-6)
    pin_body = builder.add_link(
        xform=yaw_xform(bx, by, base_z + 0.5 * pin_len, syaw),
        mass=0.003,
        inertia=pin_inertia,
        label="/cpu_socket/bent_pin",
    )
    bent_pin_shape_label = "/cpu_socket/bent_pin_shape"
    builder.add_shape_box(
        body=pin_body,
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.5 * pin_len + 0.0015), wp.quat_identity()),
        hx=pin_hw,
        hy=pin_hw,
        hz=0.5 * pin_len - 0.0015,
        cfg=newton.ModelBuilder.ShapeConfig(mu=0.6, ke=4.0e4, kd=3.0e2),
        color=[0.95, 0.35, 0.15],
        label=bent_pin_shape_label,
    )
    j_pin = builder.add_joint_revolute(
        parent=-1,
        child=pin_body,
        parent_xform=yaw_xform(bx, by, base_z, syaw),
        child_xform=wp.transform_identity(),
        axis=wp.vec3(0.0, 1.0, 0.0),
        limit_lower=-0.75,
        limit_upper=0.75,
        target_ke=cfg.plasticity.joint_ke,
        target_kd=cfg.plasticity.joint_kd,
        armature=cfg.plasticity.joint_armature,
        label="/cpu_socket/bent_pin_hinge",
    )
    builder.add_articulation([j_pin], label="/cpu_socket/bent_pin_art")
    builder.joint_q[pin_q_idx] = episode.initial_bend_rad
    builder.joint_target_q[pin_dof_idx] = episode.initial_bend_rad

    # Tool dock pad with 4-wall cradle collar so the vertical probe stands stably when docked
    dx, dy = episode.tool_dock_xy
    add_static_box(
        builder,
        center=(dx, dy, 0.005),
        half_extents=(0.032, 0.032, 0.005),
        color=[0.30, 0.34, 0.40],
        label="/tool_dock/base",
    )
    for cname, ox, oy, chx, chy in (
        ("north", 0.0, 0.0155, 0.020, 0.004),
        ("south", 0.0, -0.0155, 0.020, 0.004),
        ("west", -0.0155, 0.0, 0.004, 0.012),
        ("east", 0.0155, 0.0, 0.004, 0.012),
    ):
        add_static_box(
            builder,
            center=(dx + ox, dy + oy, 0.025),
            half_extents=(chx, chy, 0.015),
            color=[0.38, 0.42, 0.48],
            label=f"/tool_dock/cradle_{cname}",
        )

    # Graspable precision micro-probe tool (vertical handle + lower tip)
    # Tip bottom rests at dock top z = 0.010 m: handle center at z = 0.056 m,
    # handle hz = 0.028 (z: 0.028..0.084), tip offset = -0.037, tip hz = 0.009 (z: 0.010..0.028)
    tool_body, tip_shape = add_dynamic_tool_body(
        builder,
        center=(dx, dy, 0.0565),
        handle_half_extents=(0.010, 0.010, 0.028),
        tip_half_extents=(0.0032, 0.0032, 0.009),
        tip_z_offset=-0.037,
        mass=0.045,
        handle_color=[0.18, 0.52, 0.85],
        tip_color=[0.85, 0.88, 0.92],
        label="/tools/micro_probe",
        mu=1.8,
        condim_attr=condim_attr,
    )

    model = builder.finalize()
    handles = SocketPinSceneHandles(
        arm=arm,
        tool_body_idx=tool_body,
        tool_tip_shape_idx=tip_shape,
        bent_pin_body_idx=pin_body,
        bent_pin_joint_idx=j_pin,
        bent_pin_dof_idx=pin_dof_idx,
        bent_pin_q_idx=pin_q_idx,
        bent_pin_shape_label=bent_pin_shape_label,
        neighbor_pin_shape_labels=tuple(neighbor_labels),
        smd_shape_labels=tuple(smd_labels),
    )
    return model, handles
