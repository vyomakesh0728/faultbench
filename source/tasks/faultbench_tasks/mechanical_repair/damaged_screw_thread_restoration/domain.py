"""Domain types, deterministic episode sampling, and snapshots for Task #10."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

from faultbench.core.seeding import SeededRNG
from faultbench_tasks.mechanical_repair._common import BodyPose
from faultbench_tasks.mechanical_repair.damaged_screw_thread_restoration.cfg import TaskCfg


class ThreadDamageVariant(str, Enum):
    """Damaged thread bore conditions."""

    GALLED_ENTRY = "galled_entry"
    BURRED_MID_THREAD = "burred_mid_thread"


@dataclass(frozen=True)
class BossSiteSpec:
    """Damaged M4 threaded boss location on the server chassis block."""

    site_id: str
    local_xy: tuple[float, float]
    world_xy: tuple[float, float]
    boss_top_z: float


@dataclass(frozen=True)
class EpisodeSpec:
    """Complete deterministic specification sampled from episode seed."""

    seed: int
    chassis_xy: tuple[float, float]
    tap_holder_xy: tuple[float, float]
    fastener_tray_xy: tuple[float, float]
    target_boss: BossSiteSpec
    damage_variant: ThreadDamageVariant

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "chassis_xy": [round(v, 5) for v in self.chassis_xy],
            "tap_holder_xy": [round(v, 5) for v in self.tap_holder_xy],
            "fastener_tray_xy": [round(v, 5) for v in self.fastener_tray_xy],
            "boss_id": self.target_boss.site_id,
            "boss_xy": [round(v, 5) for v in self.target_boss.world_xy],
            "damage_variant": self.damage_variant.value,
        }


@dataclass(frozen=True)
class RestorationTelemetry:
    """Cumulative physics and alignment telemetry for thread restoration."""

    thread_restoration_progress: float = 0.0
    tap_aligned_steps: int = 0
    cross_thread_damage: bool = False
    peak_tap_tilt_rad: float = 0.0
    peak_boss_force_n: float = 0.0
    peak_chassis_force_n: float = 0.0
    fastener_engaged_in_boss: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "thread_restoration_progress": round(float(self.thread_restoration_progress), 4),
            "tap_aligned_steps": int(self.tap_aligned_steps),
            "cross_thread_damage": bool(self.cross_thread_damage),
            "peak_tap_tilt_rad": round(float(self.peak_tap_tilt_rad), 4),
            "peak_boss_force_n": round(float(self.peak_boss_force_n), 4),
            "peak_chassis_force_n": round(float(self.peak_chassis_force_n), 4),
            "fastener_engaged_in_boss": bool(self.fastener_engaged_in_boss),
        }


@dataclass(frozen=True)
class SceneSnapshot:
    """Read-only snapshot of live Newton simulation state for Task #10."""

    step_index: int
    sim_time_s: float
    episode: EpisodeSpec
    arm_q: tuple[float, ...]
    gripper_width: float
    tcp_pose: BodyPose
    tap_pose: BodyPose
    fastener_pose: BodyPose
    holding_tap: bool
    holding_fastener: bool
    telemetry: RestorationTelemetry

    def to_canonical_dict(self) -> dict[str, Any]:
        return {
            "step_index": self.step_index,
            "sim_time_s": round(self.sim_time_s, 5),
            "episode": self.episode.to_dict(),
            "arm_q": [round(float(v), 5) for v in self.arm_q],
            "gripper_width": round(float(self.gripper_width), 5),
            "tcp_pose": self.tcp_pose.to_dict(),
            "tap_pose": self.tap_pose.to_dict(),
            "fastener_pose": self.fastener_pose.to_dict(),
            "holding_tap": self.holding_tap,
            "holding_fastener": self.holding_fastener,
            "telemetry": self.telemetry.to_dict(),
        }


_BOSS_SITES: tuple[tuple[str, tuple[float, float]], ...] = (
    ("BOSS_NW", (-0.042, 0.028)),
    ("BOSS_NE", (0.042, 0.028)),
    ("BOSS_CENTER", (0.000, -0.022)),
)


def sample_episode_spec(seed: int, cfg: TaskCfg) -> EpisodeSpec:
    """Deterministically sample damaged boss site, thread damage variant, and bounded jitter."""
    rng = SeededRNG(seed).generator("damaged_screw_thread_restoration")
    site_id, local_xy = _BOSS_SITES[int(rng.integers(0, len(_BOSS_SITES)))]
    variants = tuple(ThreadDamageVariant)
    damage_variant = variants[int(rng.integers(0, len(variants)))]

    cx = cfg.workcell.chassis_xy[0] + float(
        rng.uniform(-cfg.randomization.chassis_xy_jitter_m, cfg.randomization.chassis_xy_jitter_m)
    )
    cy = cfg.workcell.chassis_xy[1] + float(
        rng.uniform(-cfg.randomization.chassis_xy_jitter_m, cfg.randomization.chassis_xy_jitter_m)
    )
    hx = cfg.workcell.tap_holder_xy[0] + float(
        rng.uniform(-cfg.randomization.holder_xy_jitter_m, cfg.randomization.holder_xy_jitter_m)
    )
    hy = cfg.workcell.tap_holder_xy[1] + float(
        rng.uniform(-cfg.randomization.holder_xy_jitter_m, cfg.randomization.holder_xy_jitter_m)
    )

    target_boss = BossSiteSpec(
        site_id=site_id,
        local_xy=local_xy,
        world_xy=(cx + local_xy[0], cy + local_xy[1]),
        boss_top_z=0.032,
    )
    return EpisodeSpec(
        seed=seed,
        chassis_xy=(cx, cy),
        tap_holder_xy=(hx, hy),
        fastener_tray_xy=cfg.workcell.fastener_tray_xy,
        target_boss=target_boss,
        damage_variant=damage_variant,
    )
