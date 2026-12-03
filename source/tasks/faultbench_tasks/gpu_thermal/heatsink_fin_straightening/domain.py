"""Typed domain models for GPU heatsink fin straightening (Task #3, P3)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any

from faultbench.core.seeding import SeededRNG
from faultbench_tasks.gpu_thermal.heatsink_fin_straightening.cfg import TaskCfg


class BendDirection(str, Enum):
    """Initial plastic bend direction of the target cooling fin."""

    POS_X = "pos_x"
    NEG_X = "neg_x"


class BendSeverity(str, Enum):
    """Initial bend severity class."""

    MODERATE = "moderate"
    SEVERE = "severe"


class TaskPhase(str, Enum):
    """State-derived manipulation stage inferred strictly from live physics state."""

    PICK_TOOL = "PICK STRAIGHTENER"
    RESHAPE_FIN = "RESHAPE BENT FIN"
    RETURN_TOOL = "RETURN TOOL"
    COMPLETE = "VERIFIED COMPLETE"


@dataclass(frozen=True)
class BodyPose:
    """Compact world pose representation (meters, radians)."""

    pos: tuple[float, float, float]
    yaw_rad: float
    tilt_rad: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "pos": [round(float(v), 5) for v in self.pos],
            "yaw_rad": round(float(self.yaw_rad), 5),
            "tilt_rad": round(float(self.tilt_rad), 5),
        }


@dataclass(frozen=True)
class FinObservation:
    """Observable elasto-plastic state of one aluminum heatsink fin."""

    fin_index: int
    angle_rad: float
    rest_angle_rad: float
    tip_local_x_m: float
    peak_force_n: float
    fractured: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "fin_index": self.fin_index,
            "angle_rad": round(float(self.angle_rad), 5),
            "rest_angle_rad": round(float(self.rest_angle_rad), 5),
            "tip_local_x_m": round(float(self.tip_local_x_m), 5),
            "peak_force_n": round(float(self.peak_force_n), 4),
            "fractured": self.fractured,
        }


@dataclass(frozen=True)
class EpisodeSpec:
    """Immutable deterministic episode specification sampled from ``seed``."""

    seed: int
    heatsink_xy: tuple[float, float]
    heatsink_yaw_rad: float
    baseplate_top_z: float
    tool_cradle_xy: tuple[float, float]
    cradle_top_z: float
    target_fin_index: int
    bend_direction: BendDirection
    bend_severity: BendSeverity
    initial_bend_rad: float
    fin_base_local_x: tuple[float, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "heatsink_xy": [round(v, 5) for v in self.heatsink_xy],
            "heatsink_yaw_rad": round(self.heatsink_yaw_rad, 5),
            "tool_cradle_xy": [round(v, 5) for v in self.tool_cradle_xy],
            "target_fin_index": self.target_fin_index,
            "bend_direction": self.bend_direction.value,
            "bend_severity": self.bend_severity.value,
            "initial_bend_rad": round(self.initial_bend_rad, 5),
        }


@dataclass(frozen=True)
class SafetyTelemetry:
    """Accumulated contact-force telemetry from Newton SensorContact."""

    peak_fin_contact_force_n: float = 0.0
    peak_target_fin_force_n: float = 0.0
    max_neighbor_angle_rad: float = 0.0

    def to_dict(self) -> dict[str, float]:
        return {
            "peak_fin_contact_force_n": round(float(self.peak_fin_contact_force_n), 4),
            "peak_target_fin_force_n": round(float(self.peak_target_fin_force_n), 4),
            "max_neighbor_angle_rad": round(float(self.max_neighbor_angle_rad), 5),
        }


@dataclass(frozen=True)
class GraspState:
    """Contact-verified grasp state for the single FR3 parallel-jaw gripper."""

    holding: str | None = None
    finger_force_n: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "holding": self.holding,
            "finger_force_n": round(float(self.finger_force_n), 4),
        }


@dataclass(frozen=True)
class DropEvent:
    """Single detected unintended mid-transit tool drop event."""

    step_index: int
    object_id: str
    drop_pos: tuple[float, float, float]
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_index": self.step_index,
            "object_id": self.object_id,
            "drop_pos": [round(float(v), 4) for v in self.drop_pos],
            "reason": self.reason,
        }


@dataclass(frozen=True)
class StageAudit:
    """Cumulative per-stage manipulation audit recorded across the episode."""

    tool_grasped: bool = False
    reshaping_contact_verified: bool = False
    unintended_drops: tuple[DropEvent, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool_grasped": self.tool_grasped,
            "reshaping_contact_verified": self.reshaping_contact_verified,
            "unintended_drops": [d.to_dict() for d in self.unintended_drops],
        }


@dataclass(frozen=True)
class SceneSnapshot:
    """Read-only canonical snapshot of live Newton simulation state."""

    step_index: int
    sim_time_s: float
    episode: EpisodeSpec
    arm_q: tuple[float, ...]
    gripper_width: float
    tcp_pos: tuple[float, float, float]
    tool_pose: BodyPose
    fins: tuple[FinObservation, ...]
    safety: SafetyTelemetry = SafetyTelemetry()
    grasp: GraspState = GraspState()
    stage_audit: StageAudit = StageAudit()

    def to_canonical_dict(self) -> dict[str, Any]:
        return {
            "step_index": self.step_index,
            "sim_time_s": round(float(self.sim_time_s), 5),
            "episode": self.episode.to_dict(),
            "arm_q": [round(float(v), 4) for v in self.arm_q],
            "gripper_width": round(float(self.gripper_width), 4),
            "tcp_pos": [round(float(v), 4) for v in self.tcp_pos],
            "tool_pose": self.tool_pose.to_dict(),
            "fins": [f.to_dict() for f in self.fins],
            "safety": self.safety.to_dict(),
            "grasp": self.grasp.to_dict(),
            "stage_audit": self.stage_audit.to_dict(),
        }


def infer_task_phase(snapshot: SceneSnapshot) -> TaskPhase:
    """Infer current manipulation stage strictly from live physics state."""
    target_fin = snapshot.fins[snapshot.episode.target_fin_index]
    restored = abs(target_fin.rest_angle_rad) <= 0.065 and abs(target_fin.angle_rad) <= 0.065
    cx, cy = snapshot.episode.tool_cradle_xy
    tool_in_cradle = (
        math.hypot(snapshot.tool_pose.pos[0] - cx, snapshot.tool_pose.pos[1] - cy) <= 0.032
        and snapshot.tool_pose.pos[2] >= snapshot.episode.cradle_top_z + 0.025
    )
    if restored:
        if tool_in_cradle and snapshot.grasp.holding is None and snapshot.gripper_width >= 0.025:
            return TaskPhase.COMPLETE
        return TaskPhase.RETURN_TOOL
    if snapshot.grasp.holding == "straightener_tool":
        return TaskPhase.RESHAPE_FIN
    return TaskPhase.PICK_TOOL


def sample_episode_spec(seed: int, cfg: TaskCfg = TaskCfg()) -> EpisodeSpec:
    """Deterministically sample an EpisodeSpec from ``seed``."""
    seeded = SeededRNG(seed)
    pose_rng = seeded.generator("poses")
    fin_rng = seeded.generator("fin_damage")

    r = cfg.randomization
    hx = cfg.workcell.heatsink_xy[0] + float(pose_rng.uniform(-r.heatsink_xy_jitter_m, r.heatsink_xy_jitter_m))
    hy = cfg.workcell.heatsink_xy[1] + float(pose_rng.uniform(-r.heatsink_xy_jitter_m, r.heatsink_xy_jitter_m))
    hyaw = float(pose_rng.uniform(-r.heatsink_yaw_jitter_rad, r.heatsink_yaw_jitter_rad))

    cx = cfg.workcell.tool_cradle_xy[0] + float(pose_rng.uniform(-r.cradle_xy_jitter_m, r.cradle_xy_jitter_m))
    cy = cfg.workcell.tool_cradle_xy[1] + float(pose_rng.uniform(-r.cradle_xy_jitter_m, r.cradle_xy_jitter_m))

    # Choose an interior fin (indices 1..num_fins-2) so spacing on both sides is tested
    interior_indices = tuple(range(1, cfg.fin.num_fins - 1))
    target_idx = int(seeded.choice(interior_indices, "target_fin"))
    direction = seeded.choice(tuple(BendDirection), "bend_direction")
    severity = seeded.choice(tuple(BendSeverity), "bend_severity")

    mag = float(fin_rng.uniform(0.16, 0.21)) if severity == BendSeverity.MODERATE else float(fin_rng.uniform(0.22, 0.26))
    signed_bend = mag if direction == BendDirection.POS_X else -mag

    half_span = 0.5 * (cfg.fin.num_fins - 1) * cfg.fin.fin_pitch_m
    base_xs = tuple(round(-half_span + i * cfg.fin.fin_pitch_m, 5) for i in range(cfg.fin.num_fins))

    return EpisodeSpec(
        seed=seed,
        heatsink_xy=(hx, hy),
        heatsink_yaw_rad=hyaw,
        baseplate_top_z=cfg.workcell.baseplate_top_z_m,
        tool_cradle_xy=(cx, cy),
        cradle_top_z=cfg.workcell.cradle_height_m,
        target_fin_index=target_idx,
        bend_direction=direction,
        bend_severity=severity,
        initial_bend_rad=round(signed_bend, 5),
        fin_base_local_x=base_xs,
    )
