"""Domain dataclasses and deterministic episode sampling for capacitor replacement & microsoldering."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any

from faultbench.core.seeding import SeededRNG
from faultbench_tasks.pcb_repair._common import BodyPose
from faultbench_tasks.pcb_repair.capacitor_replacement_microsoldering.cfg import TaskCfg


class CapacitorRating(str, Enum):
    """Supported SMD capacitor ratings in the replacement supply tray."""

    UF_10 = "10uF"
    UF_22 = "22uF"
    UF_47 = "47uF"


class CapSiteId(str, Enum):
    """Target power-stage capacitor footprint sites on the PCB."""

    C101 = "C101"
    C102 = "C102"


CAP_RATING_COLORS: dict[CapacitorRating, list[float]] = {
    CapacitorRating.UF_10: [0.85, 0.68, 0.22],
    CapacitorRating.UF_22: [0.22, 0.56, 0.85],
    CapacitorRating.UF_47: [0.78, 0.28, 0.22],
}

_SITE_LOCAL_XY: dict[CapSiteId, tuple[float, float]] = {
    CapSiteId.C101: (-0.026, 0.000),
    CapSiteId.C102: (0.026, 0.000),
}


@dataclass(frozen=True)
class TrayCapSlot:
    """Single replacement capacitor slot in the benchtop supply tray."""

    cap_id: str
    rating: CapacitorRating
    world_xy: tuple[float, float]


@dataclass(frozen=True)
class EpisodeSpec:
    """Immutable deterministic episode specification sampled from ``seed``."""

    seed: int
    pcb_xy: tuple[float, float]
    pcb_yaw_rad: float
    tray_xy: tuple[float, float]
    iron_dock_xy: tuple[float, float]
    scrap_bin_xy: tuple[float, float]
    target_site_id: CapSiteId
    target_site_xy: tuple[float, float]
    anode_pad_xy: tuple[float, float]
    cathode_pad_xy: tuple[float, float]
    required_rating: CapacitorRating
    tray_slots: tuple[TrayCapSlot, ...]

    def to_canonical_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "pcb_xy": [round(v, 5) for v in self.pcb_xy],
            "pcb_yaw_rad": round(self.pcb_yaw_rad, 5),
            "target_site_id": self.target_site_id.value,
            "target_site_xy": [round(v, 5) for v in self.target_site_xy],
            "required_rating": self.required_rating.value,
        }


@dataclass(frozen=True)
class CapObservation:
    """Observed live pose and rating of one fresh replacement capacitor."""

    cap_id: str
    rating: CapacitorRating
    pose: BodyPose

    def to_canonical_dict(self) -> dict[str, Any]:
        return {
            "cap_id": self.cap_id,
            "rating": self.rating.value,
            "pose": self.pose.to_canonical_dict(),
        }


@dataclass(frozen=True)
class SolderTelemetry:
    """Contact force and reflow telemetry for microsoldering verification."""

    anode_soldered: bool = False
    cathode_soldered: bool = False
    solder_bridge_detected: bool = False
    peak_solder_contact_force_n: float = 0.0
    peak_ic_contact_force_n: float = 0.0

    def to_canonical_dict(self) -> dict[str, Any]:
        return {
            "anode_soldered": self.anode_soldered,
            "cathode_soldered": self.cathode_soldered,
            "solder_bridge_detected": self.solder_bridge_detected,
            "peak_solder_contact_force_n": round(self.peak_solder_contact_force_n, 4),
            "peak_ic_contact_force_n": round(self.peak_ic_contact_force_n, 4),
        }


@dataclass(frozen=True)
class SceneSnapshot:
    """Read-only live simulation snapshot for capacitor replacement & microsoldering."""

    step_index: int
    sim_time_s: float
    episode: EpisodeSpec
    arm_q: tuple[float, ...]
    gripper_width: float
    tcp_pos: tuple[float, float, float]
    damaged_cap_pose: BodyPose
    fresh_caps: tuple[CapObservation, ...]
    iron_pose: BodyPose
    damaged_cap_grasped: bool
    fresh_cap_grasped: bool
    iron_grasped: bool
    unintended_drops: int
    solder: SolderTelemetry

    def to_canonical_dict(self) -> dict[str, Any]:
        return {
            "step_index": self.step_index,
            "sim_time_s": round(self.sim_time_s, 6),
            "episode": self.episode.to_canonical_dict(),
            "arm_q": [round(v, 5) for v in self.arm_q],
            "gripper_width": round(self.gripper_width, 5),
            "tcp_pos": [round(v, 5) for v in self.tcp_pos],
            "damaged_cap_pose": self.damaged_cap_pose.to_canonical_dict(),
            "fresh_caps": [c.to_canonical_dict() for c in self.fresh_caps],
            "iron_pose": self.iron_pose.to_canonical_dict(),
            "damaged_cap_grasped": self.damaged_cap_grasped,
            "fresh_cap_grasped": self.fresh_cap_grasped,
            "iron_grasped": self.iron_grasped,
            "unintended_drops": self.unintended_drops,
            "solder": self.solder.to_canonical_dict(),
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
    """Deterministically sample a capacitor replacement & microsoldering episode."""
    srng = SeededRNG(seed)
    rng = srng.generator("pose")

    px = cfg.workcell.pcb_xy[0] + float(rng.uniform(-cfg.randomization.pcb_xy_jitter_m, cfg.randomization.pcb_xy_jitter_m))
    py = cfg.workcell.pcb_xy[1] + float(rng.uniform(-cfg.randomization.pcb_xy_jitter_m, cfg.randomization.pcb_xy_jitter_m))
    pyaw = float(rng.uniform(-cfg.randomization.pcb_yaw_jitter_rad, cfg.randomization.pcb_yaw_jitter_rad))

    tx = cfg.workcell.tray_xy[0] + float(rng.uniform(-cfg.randomization.tray_xy_jitter_m, cfg.randomization.tray_xy_jitter_m))
    ty = cfg.workcell.tray_xy[1] + float(rng.uniform(-cfg.randomization.tray_xy_jitter_m, cfg.randomization.tray_xy_jitter_m))

    site_id = srng.choice(tuple(CapSiteId), "site")
    required = srng.choice(tuple(CapacitorRating), "rating")

    local_site = _SITE_LOCAL_XY[site_id]
    site_xy = _local_to_world((px, py), pyaw, local_site)
    anode_xy = _local_to_world((px, py), pyaw, (local_site[0] - 0.011, local_site[1]))
    cathode_xy = _local_to_world((px, py), pyaw, (local_site[0] + 0.011, local_site[1]))

    ratings = tuple(CapacitorRating)
    slots = tuple(
        TrayCapSlot(
            cap_id=f"cap_{r.value}",
            rating=r,
            world_xy=(tx + (i - 1) * 0.044, ty),
        )
        for i, r in enumerate(ratings)
    )
    return EpisodeSpec(
        seed=seed,
        pcb_xy=(px, py),
        pcb_yaw_rad=pyaw,
        tray_xy=(tx, ty),
        iron_dock_xy=cfg.workcell.iron_dock_xy,
        scrap_bin_xy=cfg.workcell.scrap_bin_xy,
        target_site_id=site_id,
        target_site_xy=site_xy,
        anode_pad_xy=anode_xy,
        cathode_pad_xy=cathode_xy,
        required_rating=required,
        tray_slots=slots,
    )
