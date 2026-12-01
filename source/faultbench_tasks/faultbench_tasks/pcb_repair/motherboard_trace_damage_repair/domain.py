"""Domain dataclasses and deterministic episode sampling for motherboard trace damage repair."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any

from faultbench.core.seeding import SeededRNG
from faultbench_tasks.pcb_repair._common import BodyPose
from faultbench_tasks.pcb_repair.motherboard_trace_damage_repair.cfg import TaskCfg


class TraceLane(str, Enum):
    """Damaged copper signal trace lane on the motherboard."""

    PCIE_LANE_A = "pcie_lane_a"
    DDR_BUS_B = "ddr_bus_b"


class BreakProfile(str, Enum):
    """Geometry of the severed trace gap."""

    STRAIGHT_GAP = "straight_gap"
    DOGLEG_GAP = "dogleg_gap"


_LANE_LOCAL_Y: dict[TraceLane, float] = {
    TraceLane.PCIE_LANE_A: 0.020,
    TraceLane.DDR_BUS_B: -0.020,
}


@dataclass(frozen=True)
class EpisodeSpec:
    """Immutable deterministic episode specification sampled from ``seed``."""

    seed: int
    pcb_xy: tuple[float, float]
    pcb_yaw_rad: float
    tool_dock_xy: tuple[float, float]
    lane: TraceLane
    break_profile: BreakProfile
    trace_nodes_xy: tuple[tuple[float, float], ...]
    adjacent_rail_y_local: float
    adjacent_rail_world_xy: tuple[float, float]

    def to_canonical_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "pcb_xy": [round(v, 5) for v in self.pcb_xy],
            "pcb_yaw_rad": round(self.pcb_yaw_rad, 5),
            "lane": self.lane.value,
            "break_profile": self.break_profile.value,
        }


@dataclass(frozen=True)
class TraceTelemetry:
    """Continuity, short-circuit, and contact-force telemetry for trace repair."""

    nodes_bridged: tuple[bool, ...]
    short_circuit_count: int = 0
    peak_trace_force_n: float = 0.0
    peak_rail_contact_force_n: float = 0.0

    @property
    def continuity_ratio(self) -> float:
        return float(sum(1 for b in self.nodes_bridged if b) / max(1, len(self.nodes_bridged)))

    def to_canonical_dict(self) -> dict[str, Any]:
        return {
            "nodes_bridged": list(self.nodes_bridged),
            "continuity_ratio": round(self.continuity_ratio, 4),
            "short_circuit_count": self.short_circuit_count,
            "peak_trace_force_n": round(self.peak_trace_force_n, 4),
            "peak_rail_contact_force_n": round(self.peak_rail_contact_force_n, 4),
        }


@dataclass(frozen=True)
class SceneSnapshot:
    """Read-only live simulation snapshot for motherboard trace damage repair."""

    step_index: int
    sim_time_s: float
    episode: EpisodeSpec
    arm_q: tuple[float, ...]
    gripper_width: float
    tcp_pos: tuple[float, float, float]
    pen_pose: BodyPose
    tool_grasped_ever: bool
    unintended_drops: int
    trace: TraceTelemetry

    def to_canonical_dict(self) -> dict[str, Any]:
        return {
            "step_index": self.step_index,
            "sim_time_s": round(self.sim_time_s, 6),
            "episode": self.episode.to_canonical_dict(),
            "arm_q": [round(v, 5) for v in self.arm_q],
            "gripper_width": round(self.gripper_width, 5),
            "tcp_pos": [round(v, 5) for v in self.tcp_pos],
            "pen_pose": self.pen_pose.to_canonical_dict(),
            "tool_grasped_ever": self.tool_grasped_ever,
            "unintended_drops": self.unintended_drops,
            "trace": self.trace.to_canonical_dict(),
        }


def _local_to_world(
    origin_xy: tuple[float, float],
    yaw_rad: float,
    local_xy: tuple[float, float],
) -> tuple[float, float]:
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    return (
        float(origin_xy[0] + c * local_xy[0] - s * local_xy[1]),
        float(origin_xy[1] + s * local_xy[0] + c * local_xy[1]),
    )


def sample_episode_spec(seed: int, cfg: TaskCfg) -> EpisodeSpec:
    """Deterministically sample a motherboard trace damage repair episode."""
    srng = SeededRNG(seed)
    rng = srng.generator("pose")

    px = cfg.workcell.pcb_xy[0] + float(rng.uniform(-cfg.randomization.pcb_xy_jitter_m, cfg.randomization.pcb_xy_jitter_m))
    py = cfg.workcell.pcb_xy[1] + float(rng.uniform(-cfg.randomization.pcb_xy_jitter_m, cfg.randomization.pcb_xy_jitter_m))
    pyaw = float(rng.uniform(-cfg.randomization.pcb_yaw_jitter_rad, cfg.randomization.pcb_yaw_jitter_rad))

    dx = cfg.workcell.tool_dock_xy[0] + float(rng.uniform(-cfg.randomization.dock_xy_jitter_m, cfg.randomization.dock_xy_jitter_m))
    dy = cfg.workcell.tool_dock_xy[1] + float(rng.uniform(-cfg.randomization.dock_xy_jitter_m, cfg.randomization.dock_xy_jitter_m))

    lane = srng.choice(tuple(TraceLane), "lane")
    profile = srng.choice(tuple(BreakProfile), "profile")
    base_y = _LANE_LOCAL_Y[lane]

    # 8 sequential trace nodes across a 35 mm damaged copper trace span
    nodes: list[tuple[float, float]] = []
    for i in range(8):
        frac = i / 7.0
        lx = -0.0175 + 0.035 * frac
        ly = base_y + (0.004 * math.sin(math.pi * frac) if profile == BreakProfile.DOGLEG_GAP else 0.0)
        nodes.append(_local_to_world((px, py), pyaw, (lx, ly)))

    # Adjacent ground rail runs parallel 17 mm away on the outer side of the trace
    rail_y_local = base_y + (0.017 if base_y >= 0.0 else -0.017)
    rail_world = _local_to_world((px, py), pyaw, (0.0, rail_y_local))

    return EpisodeSpec(
        seed=seed,
        pcb_xy=(px, py),
        pcb_yaw_rad=pyaw,
        tool_dock_xy=(dx, dy),
        lane=lane,
        break_profile=profile,
        trace_nodes_xy=tuple(nodes),
        adjacent_rail_y_local=rail_y_local,
        adjacent_rail_world_xy=rail_world,
    )
