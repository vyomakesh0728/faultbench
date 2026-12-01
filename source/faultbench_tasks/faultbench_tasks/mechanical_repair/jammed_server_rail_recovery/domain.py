"""Domain types, deterministic episode sampling, and snapshots for Task #11."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

from faultbench.core.seeding import SeededRNG
from faultbench_tasks.mechanical_repair._common import BodyPose
from faultbench_tasks.mechanical_repair.jammed_server_rail_recovery.cfg import TaskCfg


class JamVariant(str, Enum):
    """Server rail mechanical jam fault modes."""

    LATCH_BIND = "latch_bind"
    DEBRIS_WEDGE = "debris_wedge"


class RailSide(str, Enum):
    """Side of the 2U server rail where the jam occurs."""

    RAIL_LEFT = "rail_left"
    RAIL_RIGHT = "rail_right"


@dataclass(frozen=True)
class EpisodeSpec:
    """Complete deterministic specification sampled from episode seed."""

    seed: int
    rack_xy: tuple[float, float]
    jam_variant: JamVariant
    rail_side: RailSide
    jam_pos_m: float
    jam_latch_init_xy: tuple[float, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "rack_xy": [round(v, 5) for v in self.rack_xy],
            "jam_variant": self.jam_variant.value,
            "rail_side": self.rail_side.value,
            "jam_pos_m": round(self.jam_pos_m, 5),
            "jam_latch_init_xy": [round(v, 5) for v in self.jam_latch_init_xy],
        }


@dataclass(frozen=True)
class RailTelemetry:
    """Cumulative contact diagnosis, jam clearance, and rail travel telemetry."""

    jam_diagnosed: bool = False
    jam_cleared: bool = False
    current_rail_q_m: float = -0.06
    min_rail_q_m: float = -0.06
    max_rail_q_m: float = -0.06
    effective_friction_n: float = 32.0
    peak_sled_contact_force_n: float = 0.0
    structural_damage: bool = False

    @property
    def travel_span_m(self) -> float:
        return max(0.0, self.max_rail_q_m - self.min_rail_q_m)

    def to_dict(self) -> dict[str, Any]:
        return {
            "jam_diagnosed": bool(self.jam_diagnosed),
            "jam_cleared": bool(self.jam_cleared),
            "current_rail_q_m": round(float(self.current_rail_q_m), 5),
            "min_rail_q_m": round(float(self.min_rail_q_m), 5),
            "max_rail_q_m": round(float(self.max_rail_q_m), 5),
            "travel_span_m": round(float(self.travel_span_m), 5),
            "effective_friction_n": round(float(self.effective_friction_n), 3),
            "peak_sled_contact_force_n": round(float(self.peak_sled_contact_force_n), 3),
            "structural_damage": bool(self.structural_damage),
        }


@dataclass(frozen=True)
class SceneSnapshot:
    """Read-only snapshot of live Newton simulation state for Task #11."""

    step_index: int
    sim_time_s: float
    episode: EpisodeSpec
    arm_q: tuple[float, ...]
    tool_action: float
    wrist_pose: BodyPose
    sled_pose: BodyPose
    jam_latch_pose: BodyPose
    telemetry: RailTelemetry

    def to_canonical_dict(self) -> dict[str, Any]:
        return {
            "step_index": self.step_index,
            "sim_time_s": round(self.sim_time_s, 5),
            "episode": self.episode.to_dict(),
            "arm_q": [round(float(v), 5) for v in self.arm_q],
            "tool_action": round(float(self.tool_action), 4),
            "wrist_pose": self.wrist_pose.to_dict(),
            "sled_pose": self.sled_pose.to_dict(),
            "jam_latch_pose": self.jam_latch_pose.to_dict(),
            "telemetry": self.telemetry.to_dict(),
        }


def sample_episode_spec(seed: int, cfg: TaskCfg) -> EpisodeSpec:
    """Deterministically sample server rail jam variant, side, position, and fixture jitter."""
    rng = SeededRNG(seed).generator("jammed_server_rail_recovery")
    jam_variant = tuple(JamVariant)[int(rng.integers(0, len(JamVariant)))]
    rail_side = tuple(RailSide)[int(rng.integers(0, len(RailSide)))]

    rx = cfg.workcell.rack_xy[0] + float(
        rng.uniform(-cfg.randomization.rack_xy_jitter_m, cfg.randomization.rack_xy_jitter_m)
    )
    ry = cfg.workcell.rack_xy[1] + float(
        rng.uniform(-cfg.randomization.rack_xy_jitter_m, cfg.randomization.rack_xy_jitter_m)
    )
    jam_pos_m = 0.005 + float(
        rng.uniform(-cfg.randomization.jam_pos_jitter_m, cfg.randomization.jam_pos_jitter_m)
    )
    side_x = -0.125 if rail_side == RailSide.RAIL_LEFT else 0.125
    jam_latch_init_xy = (rx + side_x, ry + jam_pos_m + 0.045)

    return EpisodeSpec(
        seed=seed,
        rack_xy=(rx, ry),
        jam_variant=jam_variant,
        rail_side=rail_side,
        jam_pos_m=jam_pos_m,
        jam_latch_init_xy=jam_latch_init_xy,
    )
