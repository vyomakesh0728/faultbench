"""Domain types, deterministic episode sampling, and snapshots for Task #12."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

from faultbench.core.seeding import SeededRNG
from faultbench_tasks.mechanical_repair._common import BodyPose
from faultbench_tasks.mechanical_repair.server_fan_bearing_replacement.cfg import TaskCfg


class BearingFaultVariant(str, Enum):
    """Worn server fan bearing fault modes."""

    SEIZED_RACE = "seized_race"
    PITTED_BALLS = "pitted_balls"


class FanBayVariant(str, Enum):
    """Server fan module bay positions."""

    BAY_A = "bay_a"
    BAY_B = "bay_b"


@dataclass(frozen=True)
class EpisodeSpec:
    """Complete deterministic specification sampled from episode seed."""

    seed: int
    fan_cradle_xy: tuple[float, float]
    fresh_tray_xy: tuple[float, float]
    scrap_bin_xy: tuple[float, float]
    bore_top_z: float
    fan_bay: FanBayVariant
    fault_variant: BearingFaultVariant

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "fan_cradle_xy": [round(v, 5) for v in self.fan_cradle_xy],
            "fresh_tray_xy": [round(v, 5) for v in self.fresh_tray_xy],
            "scrap_bin_xy": [round(v, 5) for v in self.scrap_bin_xy],
            "fan_bay": self.fan_bay.value,
            "fault_variant": self.fault_variant.value,
        }


@dataclass(frozen=True)
class BearingTelemetry:
    """Cumulative press-fit extraction, insertion, and rotor spin telemetry."""

    bimanual_stabilized: bool = False
    worn_bearing_extracted: bool = False
    fresh_bearing_seated: bool = False
    cocked_insertion_fault: bool = False
    rotor_total_rotation_rad: float = 0.0
    peak_rotor_speed_rad_s: float = 0.0
    peak_housing_force_n: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "bimanual_stabilized": bool(self.bimanual_stabilized),
            "worn_bearing_extracted": bool(self.worn_bearing_extracted),
            "fresh_bearing_seated": bool(self.fresh_bearing_seated),
            "cocked_insertion_fault": bool(self.cocked_insertion_fault),
            "rotor_total_rotation_rad": round(float(self.rotor_total_rotation_rad), 4),
            "peak_rotor_speed_rad_s": round(float(self.peak_rotor_speed_rad_s), 4),
            "peak_housing_force_n": round(float(self.peak_housing_force_n), 3),
        }


@dataclass(frozen=True)
class SceneSnapshot:
    """Read-only snapshot of live Newton simulation state for Task #12."""

    step_index: int
    sim_time_s: float
    episode: EpisodeSpec
    left_arm_q: tuple[float, ...]
    right_arm_q: tuple[float, ...]
    left_gripper_width: float
    right_gripper_width: float
    left_tcp_pose: BodyPose
    right_tcp_pose: BodyPose
    worn_bearing_pose: BodyPose
    fresh_bearing_pose: BodyPose
    rotor_angle_rad: float
    holding_worn_bearing: bool
    holding_fresh_bearing: bool
    telemetry: BearingTelemetry

    def to_canonical_dict(self) -> dict[str, Any]:
        return {
            "step_index": self.step_index,
            "sim_time_s": round(self.sim_time_s, 5),
            "episode": self.episode.to_dict(),
            "left_arm_q": [round(float(v), 5) for v in self.left_arm_q],
            "right_arm_q": [round(float(v), 5) for v in self.right_arm_q],
            "left_gripper_width": round(float(self.left_gripper_width), 5),
            "right_gripper_width": round(float(self.right_gripper_width), 5),
            "left_tcp_pose": self.left_tcp_pose.to_dict(),
            "right_tcp_pose": self.right_tcp_pose.to_dict(),
            "worn_bearing_pose": self.worn_bearing_pose.to_dict(),
            "fresh_bearing_pose": self.fresh_bearing_pose.to_dict(),
            "rotor_angle_rad": round(float(self.rotor_angle_rad), 5),
            "holding_worn_bearing": self.holding_worn_bearing,
            "holding_fresh_bearing": self.holding_fresh_bearing,
            "telemetry": self.telemetry.to_dict(),
        }


def sample_episode_spec(seed: int, cfg: TaskCfg) -> EpisodeSpec:
    """Deterministically sample fan bay, bearing fault variant, and bounded fixture jitter."""
    rng = SeededRNG(seed).generator("server_fan_bearing_replacement")
    fan_bay = tuple(FanBayVariant)[int(rng.integers(0, len(FanBayVariant)))]
    fault_variant = tuple(BearingFaultVariant)[int(rng.integers(0, len(BearingFaultVariant)))]

    bay_dy = -0.015 if fan_bay == FanBayVariant.BAY_A else 0.015
    cx = cfg.workcell.fan_cradle_xy[0] + float(
        rng.uniform(-cfg.randomization.cradle_xy_jitter_m, cfg.randomization.cradle_xy_jitter_m)
    )
    cy = cfg.workcell.fan_cradle_xy[1] + bay_dy + float(
        rng.uniform(-cfg.randomization.cradle_xy_jitter_m, cfg.randomization.cradle_xy_jitter_m)
    )
    tx = cfg.workcell.fresh_tray_xy[0] + float(
        rng.uniform(-cfg.randomization.tray_xy_jitter_m, cfg.randomization.tray_xy_jitter_m)
    )
    ty = cfg.workcell.fresh_tray_xy[1] + float(
        rng.uniform(-cfg.randomization.tray_xy_jitter_m, cfg.randomization.tray_xy_jitter_m)
    )

    return EpisodeSpec(
        seed=seed,
        fan_cradle_xy=(cx, cy),
        fresh_tray_xy=(tx, ty),
        scrap_bin_xy=cfg.workcell.scrap_bin_xy,
        bore_top_z=0.032,
        fan_bay=fan_bay,
        fault_variant=fault_variant,
    )
