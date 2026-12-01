"""Domain model, episode sampling, and snapshot schema for Task #17."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np

from faultbench_tasks.networking.damaged_cable_retermination_crimping.cfg import TaskCfg


class PinoutStandard(str, Enum):
    T568A = "T568A"
    T568B = "T568B"


class CableDamageVariant(str, Enum):
    FRAYED_JACKET = "frayed_jacket"
    CRUSHED_PLUG = "crushed_plug"
    KINKED_PAIR = "kinked_pair"


class CableGauge(str, Enum):
    CAT6A_23AWG = "cat6a_23awg"
    CAT6_24AWG = "cat6_24awg"


class TaskPhase(str, Enum):
    CUT_DAMAGED_END = "cut_damaged_end"
    STRIP_JACKET = "strip_jacket"
    SEAT_PLUG = "seat_plug"
    CRIMP_CONNECTOR = "crimp_connector"
    COMPLETE = "complete"


@dataclass(frozen=True)
class BodyPose:
    pos: tuple[float, float, float]
    quat_xyzw: tuple[float, float, float, float]
    yaw_rad: float
    tilt_rad: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "pos": [round(v, 5) for v in self.pos],
            "quat": [round(v, 5) for v in self.quat_xyzw],
            "yaw": round(self.yaw_rad, 5),
            "tilt": round(self.tilt_rad, 5),
        }


@dataclass(frozen=True)
class PlugSlotSpec:
    plug_id: str
    pinout: PinoutStandard
    world_xy: tuple[float, float]
    surface_z: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "plug_id": self.plug_id,
            "pinout": self.pinout.value,
            "world_xy": [round(v, 5) for v in self.world_xy],
            "surface_z": round(self.surface_z, 5),
        }


@dataclass(frozen=True)
class EpisodeSpec:
    seed: int
    required_pinout: PinoutStandard
    damage_variant: CableDamageVariant
    cable_gauge: CableGauge
    clamp_xy: tuple[float, float]
    clamp_surface_z: float
    cutter_xy: tuple[float, float]
    scrap_bin_xy: tuple[float, float]
    plug_tray_xy: tuple[float, float]
    crimper_nest_xy: tuple[float, float]
    crimper_lever_xy: tuple[float, float]
    plug_slots: tuple[PlugSlotSpec, ...]

    def matching_plug_slot(self) -> PlugSlotSpec:
        for slot in self.plug_slots:
            if slot.pinout == self.required_pinout:
                return slot
        raise KeyError(f"No plug slot for {self.required_pinout}")

    def wrong_plug_slot(self) -> PlugSlotSpec:
        for slot in self.plug_slots:
            if slot.pinout != self.required_pinout:
                return slot
        raise KeyError("No wrong plug slot")

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "required_pinout": self.required_pinout.value,
            "damage_variant": self.damage_variant.value,
            "cable_gauge": self.cable_gauge.value,
            "clamp_xy": [round(v, 5) for v in self.clamp_xy],
            "cutter_xy": [round(v, 5) for v in self.cutter_xy],
            "crimper_nest_xy": [round(v, 5) for v in self.crimper_nest_xy],
            "crimper_lever_xy": [round(v, 5) for v in self.crimper_lever_xy],
            "plug_slots": [s.to_dict() for s in self.plug_slots],
        }


@dataclass(frozen=True)
class CableTelemetry:
    damaged_end_severed: bool = False
    peak_cut_force_n: float = 0.0
    jacket_stripped: bool = False
    bimanual_strip_verified: bool = False
    peak_strip_sep_m: float = 0.0
    installed_plug_id: str | None = None
    installed_pinout: PinoutStandard | None = None
    plug_seated: bool = False
    plug_at_crimper_during_press: bool = False
    peak_crimp_force_n: float = 0.0
    peak_crimp_travel_mm: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "damaged_end_severed": self.damaged_end_severed,
            "peak_cut_force_n": round(self.peak_cut_force_n, 4),
            "jacket_stripped": self.jacket_stripped,
            "bimanual_strip_verified": self.bimanual_strip_verified,
            "peak_strip_sep_m": round(self.peak_strip_sep_m, 5),
            "installed_plug_id": self.installed_plug_id,
            "installed_pinout": None if self.installed_pinout is None else self.installed_pinout.value,
            "plug_seated": self.plug_seated,
            "plug_at_crimper_during_press": self.plug_at_crimper_during_press,
            "peak_crimp_force_n": round(self.peak_crimp_force_n, 4),
            "peak_crimp_travel_mm": round(self.peak_crimp_travel_mm, 3),
        }


@dataclass(frozen=True)
class SceneSnapshot:
    step_index: int
    sim_time_s: float
    episode: EpisodeSpec
    left_tcp_pos: tuple[float, float, float]
    right_tcp_pos: tuple[float, float, float]
    cable_trunk_pose: BodyPose
    damaged_end_pose: BodyPose
    jacket_sleeve_pose: BodyPose
    plug_poses: tuple[tuple[str, PinoutStandard, BodyPose], ...]
    crimper_travel_mm: float
    telemetry: CableTelemetry

    def plug_pose_by_id(self, plug_id: str) -> BodyPose:
        for pid, _po, pose in self.plug_poses:
            if pid == plug_id:
                return pose
        raise KeyError(f"Unknown plug_id: {plug_id!r}")

    def to_canonical_dict(self) -> dict[str, Any]:
        return {
            "step": self.step_index,
            "sim_time_s": round(self.sim_time_s, 6),
            "episode": self.episode.to_dict(),
            "left_tcp": [round(v, 5) for v in self.left_tcp_pos],
            "right_tcp": [round(v, 5) for v in self.right_tcp_pos],
            "cable_trunk": self.cable_trunk_pose.to_dict(),
            "damaged_end": self.damaged_end_pose.to_dict(),
            "jacket_sleeve": self.jacket_sleeve_pose.to_dict(),
            "plugs": [
                {"id": pid, "pinout": po.value, "pose": pose.to_dict()}
                for pid, po, pose in self.plug_poses
            ],
            "crimper_travel_mm": round(self.crimper_travel_mm, 3),
            "telemetry": self.telemetry.to_dict(),
        }


def compute_modeled_pull_strength_n(
    telemetry: CableTelemetry,
    required_pinout: PinoutStandard,
    min_crimp_force_n: float,
    max_safe_crimp_force_n: float,
    min_crimp_travel_mm: float,
) -> float:
    """Deterministic physical model of terminated RJ45 cable pull-retention strength [N]."""
    if not telemetry.plug_seated or not telemetry.jacket_stripped:
        return 6.0 if telemetry.plug_seated else 0.0
    if not telemetry.plug_at_crimper_during_press:
        return 12.0
    if telemetry.peak_crimp_force_n < min_crimp_force_n or telemetry.peak_crimp_travel_mm < min_crimp_travel_mm:
        ratio = min(1.0, telemetry.peak_crimp_force_n / max(1e-6, min_crimp_force_n))
        return round(12.0 + 20.0 * ratio, 3)
    if telemetry.peak_crimp_force_n > max_safe_crimp_force_n:
        return 22.0  # Crushed strain relief degrades retention
    pinout_factor = 1.0 if telemetry.installed_pinout == required_pinout else 0.85
    travel_bonus = min(1.0, telemetry.peak_crimp_travel_mm / max(1e-6, min_crimp_travel_mm))
    return round((54.0 + 14.0 * travel_bonus) * pinout_factor, 3)


def sample_episode_spec(seed: int, cfg: TaskCfg) -> EpisodeSpec:
    """Deterministically sample a cable retermination & crimping episode from ``seed``."""
    rng = np.random.default_rng(seed)

    pinouts = (PinoutStandard.T568A, PinoutStandard.T568B)
    damages = (
        CableDamageVariant.FRAYED_JACKET,
        CableDamageVariant.CRUSHED_PLUG,
        CableDamageVariant.KINKED_PAIR,
    )
    gauges = (CableGauge.CAT6A_23AWG, CableGauge.CAT6_24AWG)

    req_pinout = pinouts[int(rng.integers(0, len(pinouts)))]
    damage = damages[int(rng.integers(0, len(damages)))]
    gauge = gauges[int(rng.integers(0, len(gauges)))]

    r = cfg.randomization
    w = cfg.workcell

    clamp_xy = (
        float(w.clamp_xy[0] + rng.uniform(-r.clamp_xy_jitter_m, r.clamp_xy_jitter_m)),
        float(w.clamp_xy[1] + rng.uniform(-r.clamp_xy_jitter_m, r.clamp_xy_jitter_m)),
    )
    tray_xy = (
        float(w.plug_tray_xy[0] + rng.uniform(-r.tray_xy_jitter_m, r.tray_xy_jitter_m)),
        float(w.plug_tray_xy[1] + rng.uniform(-r.tray_xy_jitter_m, r.tray_xy_jitter_m)),
    )
    crimper_nest_xy = (
        float(w.crimper_xy[0] + rng.uniform(-r.crimper_xy_jitter_m, r.crimper_xy_jitter_m)),
        float(w.crimper_xy[1] + rng.uniform(-r.crimper_xy_jitter_m, r.crimper_xy_jitter_m)),
    )
    crimper_lever_xy = (crimper_nest_xy[0] + 0.048, crimper_nest_xy[1])
    cutter_xy = (clamp_xy[0] + 0.022, clamp_xy[1])

    order = [PinoutStandard.T568A, PinoutStandard.T568B]
    if int(rng.integers(0, 2)) == 1:
        order.reverse()

    tray_z = 0.016
    plug_slots = (
        PlugSlotSpec(
            plug_id=f"plug_{order[0].value}",
            pinout=order[0],
            world_xy=(tray_xy[0] - 0.032, tray_xy[1]),
            surface_z=tray_z,
        ),
        PlugSlotSpec(
            plug_id=f"plug_{order[1].value}",
            pinout=order[1],
            world_xy=(tray_xy[0] + 0.032, tray_xy[1]),
            surface_z=tray_z,
        ),
    )

    return EpisodeSpec(
        seed=seed,
        required_pinout=req_pinout,
        damage_variant=damage,
        cable_gauge=gauge,
        clamp_xy=clamp_xy,
        clamp_surface_z=0.020,
        cutter_xy=cutter_xy,
        scrap_bin_xy=w.scrap_bin_xy,
        plug_tray_xy=tray_xy,
        crimper_nest_xy=crimper_nest_xy,
        crimper_lever_xy=crimper_lever_xy,
        plug_slots=plug_slots,
    )


def infer_task_phase(snapshot: SceneSnapshot) -> TaskPhase:
    tel = snapshot.telemetry
    if not tel.damaged_end_severed:
        return TaskPhase.CUT_DAMAGED_END
    if not tel.jacket_stripped:
        return TaskPhase.STRIP_JACKET
    if not tel.plug_seated:
        return TaskPhase.SEAT_PLUG
    if not tel.plug_at_crimper_during_press or tel.peak_crimp_force_n < 1.0:
        return TaskPhase.CRIMP_CONNECTOR
    return TaskPhase.COMPLETE
