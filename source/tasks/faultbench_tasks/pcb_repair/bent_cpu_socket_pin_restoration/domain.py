"""Domain dataclasses and deterministic episode sampling for bent CPU socket pin restoration."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any

from faultbench.core.seeding import SeededRNG
from faultbench_tasks.pcb_repair._common import BodyPose
from faultbench_tasks.pcb_repair.bent_cpu_socket_pin_restoration.cfg import TaskCfg


class PinQuadrant(str, Enum):
    """LGA socket quadrant where the bent pin is located."""

    NW = "NW"
    NE = "NE"
    SW = "SW"
    SE = "SE"


class BendDirection(str, Enum):
    """Initial lateral bend direction of the damaged socket pin in socket frame."""

    POS_X = "pos_x"
    NEG_X = "neg_x"


_QUADRANT_LOCAL_XY: dict[PinQuadrant, tuple[float, float]] = {
    PinQuadrant.NW: (-0.018, 0.018),
    PinQuadrant.NE: (0.018, 0.018),
    PinQuadrant.SW: (-0.018, -0.018),
    PinQuadrant.SE: (0.018, -0.018),
}


@dataclass(frozen=True)
class EpisodeSpec:
    """Immutable deterministic episode specification sampled from ``seed``."""

    seed: int
    socket_xy: tuple[float, float]
    socket_yaw_rad: float
    tool_dock_xy: tuple[float, float]
    bent_quadrant: PinQuadrant
    bend_direction: BendDirection
    initial_bend_rad: float
    bent_pin_base_xy: tuple[float, float]
    pin_base_z: float
    pin_length_m: float
    neighbor_pin_xys: tuple[tuple[float, float], ...]

    def to_canonical_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "socket_xy": [round(v, 5) for v in self.socket_xy],
            "socket_yaw_rad": round(self.socket_yaw_rad, 5),
            "tool_dock_xy": [round(v, 5) for v in self.tool_dock_xy],
            "bent_quadrant": self.bent_quadrant.value,
            "bend_direction": self.bend_direction.value,
            "initial_bend_rad": round(self.initial_bend_rad, 5),
            "bent_pin_base_xy": [round(v, 5) for v in self.bent_pin_base_xy],
        }


@dataclass(frozen=True)
class SafetyTelemetry:
    """Cumulative SensorContact force telemetry for socket pin restoration."""

    peak_pin_contact_force_n: float = 0.0
    peak_neighbor_contact_force_n: float = 0.0
    peak_smd_contact_force_n: float = 0.0
    pin_fractured: bool = False

    def to_canonical_dict(self) -> dict[str, Any]:
        return {
            "peak_pin_contact_force_n": round(self.peak_pin_contact_force_n, 4),
            "peak_neighbor_contact_force_n": round(self.peak_neighbor_contact_force_n, 4),
            "peak_smd_contact_force_n": round(self.peak_smd_contact_force_n, 4),
            "pin_fractured": self.pin_fractured,
        }


@dataclass(frozen=True)
class SceneSnapshot:
    """Read-only live simulation snapshot for bent CPU socket pin restoration."""

    step_index: int
    sim_time_s: float
    episode: EpisodeSpec
    arm_q: tuple[float, ...]
    gripper_width: float
    tcp_pos: tuple[float, float, float]
    tool_pose: BodyPose
    bent_pin_angle_rad: float
    bent_pin_target_rad: float
    bent_pin_tip_pos: tuple[float, float, float]
    tool_grasped_ever: bool
    unintended_drops: int
    safety: SafetyTelemetry

    def to_canonical_dict(self) -> dict[str, Any]:
        return {
            "step_index": self.step_index,
            "sim_time_s": round(self.sim_time_s, 6),
            "episode": self.episode.to_canonical_dict(),
            "arm_q": [round(v, 5) for v in self.arm_q],
            "gripper_width": round(self.gripper_width, 5),
            "tcp_pos": [round(v, 5) for v in self.tcp_pos],
            "tool_pose": self.tool_pose.to_canonical_dict(),
            "bent_pin_angle_rad": round(self.bent_pin_angle_rad, 5),
            "bent_pin_target_rad": round(self.bent_pin_target_rad, 5),
            "bent_pin_tip_pos": [round(v, 5) for v in self.bent_pin_tip_pos],
            "tool_grasped_ever": self.tool_grasped_ever,
            "unintended_drops": self.unintended_drops,
            "safety": self.safety.to_canonical_dict(),
        }


def _local_to_world(
    origin_xy: tuple[float, float],
    yaw_rad: float,
    local_xy: tuple[float, float],
) -> tuple[float, float]:
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    wx = origin_xy[0] + c * local_xy[0] - s * local_xy[1]
    wy = origin_xy[1] + s * local_xy[0] + c * local_xy[1]
    return (float(wx), float(wy))


def sample_episode_spec(seed: int, cfg: TaskCfg) -> EpisodeSpec:
    """Deterministically sample a CPU socket pin restoration episode from ``seed``."""
    srng = SeededRNG(seed)
    rng = srng.generator("pose")

    sx = cfg.workcell.socket_xy[0] + float(rng.uniform(-cfg.randomization.socket_xy_jitter_m, cfg.randomization.socket_xy_jitter_m))
    sy = cfg.workcell.socket_xy[1] + float(rng.uniform(-cfg.randomization.socket_xy_jitter_m, cfg.randomization.socket_xy_jitter_m))
    syaw = float(rng.uniform(-cfg.randomization.socket_yaw_jitter_rad, cfg.randomization.socket_yaw_jitter_rad))

    dx = cfg.workcell.tool_dock_xy[0] + float(rng.uniform(-cfg.randomization.dock_xy_jitter_m, cfg.randomization.dock_xy_jitter_m))
    dy = cfg.workcell.tool_dock_xy[1] + float(rng.uniform(-cfg.randomization.dock_xy_jitter_m, cfg.randomization.dock_xy_jitter_m))

    quadrant = srng.choice(tuple(PinQuadrant), "quadrant")
    direction = srng.choice(tuple(BendDirection), "direction")
    mag = float(srng.generator("bend").uniform(0.36, 0.48))
    initial_bend = mag if direction == BendDirection.POS_X else -mag

    bent_xy = _local_to_world((sx, sy), syaw, _QUADRANT_LOCAL_XY[quadrant])
    neighbors = tuple(
        _local_to_world((sx, sy), syaw, _QUADRANT_LOCAL_XY[q])
        for q in PinQuadrant
        if q != quadrant
    )
    return EpisodeSpec(
        seed=seed,
        socket_xy=(sx, sy),
        socket_yaw_rad=syaw,
        tool_dock_xy=(dx, dy),
        bent_quadrant=quadrant,
        bend_direction=direction,
        initial_bend_rad=initial_bend,
        bent_pin_base_xy=bent_xy,
        pin_base_z=cfg.workcell.socket_base_z,
        pin_length_m=cfg.workcell.pin_length_m,
        neighbor_pin_xys=neighbors,
    )
