"""Domain types, deterministic episode sampling, and phase inference for Task #14."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any

from faultbench.core.seeding import SeededRNG
from faultbench_tasks.liquid_cooling._common import BodyPose, local_to_world_xy
from faultbench_tasks.liquid_cooling.cold_plate_unclogging.cfg import TaskCfg


class ChannelLane(str, Enum):
    """Three parallel microchannel flow lanes inside the GPU cold plate."""

    LANE_WEST = "lane_west"
    LANE_CENTER = "lane_center"
    LANE_EAST = "lane_east"

    @property
    def local_x_m(self) -> float:
        return {
            ChannelLane.LANE_WEST: -0.034,
            ChannelLane.LANE_CENTER: 0.000,
            ChannelLane.LANE_EAST: 0.034,
        }[self]


class DebrisVariant(str, Enum):
    """Physical clog/debris material types."""

    CORROSION_SCALE = "corrosion_scale"
    BIOFILM_SLUDGE = "biofilm_sludge"
    PARTICULATE_DEBRIS = "particulate_debris"

    @property
    def rgb(self) -> tuple[float, float, float]:
        return {
            DebrisVariant.CORROSION_SCALE: (0.72, 0.34, 0.14),
            DebrisVariant.BIOFILM_SLUDGE: (0.34, 0.48, 0.20),
            DebrisVariant.PARTICULATE_DEBRIS: (0.24, 0.24, 0.28),
        }[self]


class TaskPhase(str, Enum):
    """Logical execution phases for HUD & phase camera selection."""

    DIAGNOSE_FLOW = "diagnose_flow"
    REMOVE_COVER = "remove_cover"
    UNCLOG_CHANNEL = "unclog_channel"
    RESEAT_COVER = "reseat_cover"
    VERIFY_FLOW = "verify_flow"
    COMPLETE = "complete"


@dataclass(frozen=True)
class EpisodeSpec:
    """Complete deterministic episode specification sampled from ``seed``."""

    seed: int
    cold_plate_xy: tuple[float, float]
    cold_plate_yaw_rad: float
    cover_stage_xy: tuple[float, float]
    tool_cradle_xy: tuple[float, float]
    valve_world_xy: tuple[float, float]
    valve_z: float
    clogged_lane: ChannelLane
    debris_variant: DebrisVariant
    debris_init_world_xy: tuple[float, float]
    debris_catch_world_xy: tuple[float, float]

    def to_canonical_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "cold_plate_xy": [round(v, 5) for v in self.cold_plate_xy],
            "cold_plate_yaw_rad": round(self.cold_plate_yaw_rad, 5),
            "clogged_lane": self.clogged_lane.value,
            "debris_variant": self.debris_variant.value,
        }


@dataclass(frozen=True)
class FlowTelemetry:
    """Accumulated contact, tool usage, and hydraulic flow diagnostic telemetry."""

    peak_fin_damage_force_n: float = 0.0
    valve_angle_rad: float = 0.0
    initial_diagnosis_done: bool = False
    initial_diagnosed_flow_lpm: float = 0.0
    tool_contacted_debris: bool = False
    current_flow_lpm: float = 0.0
    current_dp_kpa: float = 0.0

    def to_canonical_dict(self) -> dict[str, Any]:
        return {
            "peak_fin_damage_force_n": round(self.peak_fin_damage_force_n, 4),
            "valve_angle_rad": round(self.valve_angle_rad, 4),
            "initial_diagnosis_done": self.initial_diagnosis_done,
            "initial_diagnosed_flow_lpm": round(self.initial_diagnosed_flow_lpm, 3),
            "tool_contacted_debris": self.tool_contacted_debris,
            "current_flow_lpm": round(self.current_flow_lpm, 3),
            "current_dp_kpa": round(self.current_dp_kpa, 2),
        }


@dataclass(frozen=True)
class SceneSnapshot:
    """Read-only snapshot of live Newton simulation state for Task #14."""

    step_index: int
    sim_time_s: float
    episode: EpisodeSpec
    cover_pose: BodyPose
    debris_pose: BodyPose
    tool_pose: BodyPose
    left_arm_q: tuple[float, ...]
    left_gripper_width: float
    right_arm_q: tuple[float, ...]
    right_gripper_width: float
    left_tcp_pos: tuple[float, float, float]
    right_tcp_pos: tuple[float, float, float]
    telemetry: FlowTelemetry

    def to_canonical_dict(self) -> dict[str, Any]:
        return {
            "step": self.step_index,
            "t": round(self.sim_time_s, 5),
            "ep": self.episode.to_canonical_dict(),
            "cover": self.cover_pose.to_canonical_dict(),
            "debris": self.debris_pose.to_canonical_dict(),
            "tool": self.tool_pose.to_canonical_dict(),
            "lq": [round(v, 5) for v in self.left_arm_q],
            "lg": round(self.left_gripper_width, 5),
            "rq": [round(v, 5) for v in self.right_arm_q],
            "rg": round(self.right_gripper_width, 5),
            "tel": self.telemetry.to_canonical_dict(),
        }


_VALVE_LOCAL_XY: tuple[float, float] = (0.095, 0.005)


def sample_episode_spec(seed: int, cfg: TaskCfg) -> EpisodeSpec:
    """Deterministically sample a seeded Task #14 episode."""
    rng = SeededRNG(seed)
    g_pose = rng.generator("cold_plate_pose")
    cx = cfg.workcell.cold_plate_xy[0] + float(
        g_pose.uniform(-cfg.randomization.cold_plate_xy_jitter_m, cfg.randomization.cold_plate_xy_jitter_m)
    )
    cy = cfg.workcell.cold_plate_xy[1] + float(
        g_pose.uniform(-cfg.randomization.cold_plate_xy_jitter_m, cfg.randomization.cold_plate_xy_jitter_m)
    )
    cyaw = float(
        g_pose.uniform(-cfg.randomization.cold_plate_yaw_jitter_rad, cfg.randomization.cold_plate_yaw_jitter_rad)
    )

    clogged_lane = rng.choice(tuple(ChannelLane), namespace="clogged_lane")
    debris_variant = rng.choice(tuple(DebrisVariant), namespace="debris_variant")

    g_deb = rng.generator("debris_offset")
    deb_local_y = float(g_deb.uniform(-cfg.randomization.debris_y_jitter_m, cfg.randomization.debris_y_jitter_m))
    debris_world = local_to_world_xy((cx, cy), cyaw, clogged_lane.local_x_m, deb_local_y)
    catch_world = local_to_world_xy((cx, cy), cyaw, clogged_lane.local_x_m, -0.075)
    valve_world = local_to_world_xy((cx, cy), cyaw, _VALVE_LOCAL_XY[0], _VALVE_LOCAL_XY[1])

    return EpisodeSpec(
        seed=seed,
        cold_plate_xy=(cx, cy),
        cold_plate_yaw_rad=cyaw,
        cover_stage_xy=cfg.workcell.cover_stage_xy,
        tool_cradle_xy=cfg.workcell.tool_cradle_xy,
        valve_world_xy=valve_world,
        valve_z=cfg.workcell.cold_plate_floor_z + 0.022,
        clogged_lane=clogged_lane,
        debris_variant=debris_variant,
        debris_init_world_xy=debris_world,
        debris_catch_world_xy=catch_world,
    )


def infer_task_phase(snapshot: SceneSnapshot) -> TaskPhase:
    """Infer current logical phase purely from live physics state."""
    ep = snapshot.episode
    tel = snapshot.telemetry
    if not tel.initial_diagnosis_done:
        return TaskPhase.DIAGNOSE_FLOW

    cx, cy = ep.cold_plate_xy
    cov_dist = math.hypot(snapshot.cover_pose.pos[0] - cx, snapshot.cover_pose.pos[1] - cy)
    deb_dist = math.hypot(
        snapshot.debris_pose.pos[0] - ep.debris_init_world_xy[0],
        snapshot.debris_pose.pos[1] - ep.debris_init_world_xy[1],
    )
    if deb_dist < 0.045:
        if cov_dist < 0.040:
            return TaskPhase.REMOVE_COVER
        return TaskPhase.UNCLOG_CHANNEL

    if cov_dist > 0.025:
        return TaskPhase.RESEAT_COVER

    if tel.valve_angle_rad < 1.00:
        return TaskPhase.VERIFY_FLOW

    return TaskPhase.COMPLETE
