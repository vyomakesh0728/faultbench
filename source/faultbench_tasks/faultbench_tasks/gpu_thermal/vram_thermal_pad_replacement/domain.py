"""Typed domain models for VRAM thermal pad replacement.

Encodes pad thicknesses, damaged variants, release liner peel lifecycle,
VRAM target sites, seeded episode specifications, and canonical snapshots so
invalid states are unrepresentable and downstream rubric/oracle logic stays
branch-minimal and deterministic.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any

from faultbench.core.seeding import SeededRNG
from faultbench_assets.consumables.thermal_pads import (
    PAD_FOOTPRINT_XY,
    PEEL_ANVIL_SPEC,
    SCRAP_BIN_SPEC,
    SUPPLY_TRAY_SPEC,
)
from faultbench_assets.hardware.gpu_pcb import GPU_PCB_SPEC
from faultbench_tasks.gpu_thermal.vram_thermal_pad_replacement.cfg import TaskCfg


class ThicknessSpec(str, Enum):
    """Nominal silicone thermal pad thickness variants [m]."""

    MM_1_0 = "1.0mm"
    MM_1_5 = "1.5mm"
    MM_2_0 = "2.0mm"

    @property
    def thickness_m(self) -> float:
        return {
            ThicknessSpec.MM_1_0: 0.0010,
            ThicknessSpec.MM_1_5: 0.0015,
            ThicknessSpec.MM_2_0: 0.0020,
        }[self]

    @property
    def asset_id(self) -> str:
        return {
            ThicknessSpec.MM_1_0: "thermal_pad_1p0mm",
            ThicknessSpec.MM_1_5: "thermal_pad_1p5mm",
            ThicknessSpec.MM_2_0: "thermal_pad_2p0mm",
        }[self]


class DamageVariant(str, Enum):
    """Reusable damaged old thermal pad variants loaded from OpenUSD."""

    CRACKED = "cracked"
    TORN = "torn"
    COMPRESSED_DEGRADED = "compressed_degraded"
    MISALIGNED_REMAINDER = "misaligned_remainder"

    @property
    def asset_id(self) -> str:
        return f"damaged_pad_{self.value}"


class LinerFilmState(str, Enum):
    """Monotonic peel lifecycle state for a fresh pad's protective release liner."""

    ATTACHED = "attached"
    PEELING = "peeling"
    DETACHED = "detached"
    DISCARDED = "discarded"


@dataclass(frozen=True)
class BodyPose:
    """Compact world pose representation (meters, radians)."""

    pos: tuple[float, float, float]
    yaw_rad: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "pos": [round(float(v), 5) for v in self.pos],
            "yaw_rad": round(float(self.yaw_rad), 5),
        }


@dataclass(frozen=True)
class KeepOutZone:
    """Axis/yaw-oriented 2D PCB keep-out rectangle (GPU die or VRM bank)."""

    zone_id: str
    world_xy: tuple[float, float]
    world_yaw_rad: float
    size_xy: tuple[float, float]


@dataclass(frozen=True)
class VramSiteSpec:
    """World-frame specification of the target VRAM bank requiring pad replacement."""

    site_id: str
    world_xy: tuple[float, float]
    world_yaw_rad: float
    surface_z: float
    footprint_xy: tuple[float, float] = PAD_FOOTPRINT_XY


@dataclass(frozen=True)
class TraySlotSpec:
    """World-frame specification of one fresh thermal pad slot on the supply tray."""

    slot_index: int
    pad_id: str
    thickness: ThicknessSpec
    world_xy: tuple[float, float]
    world_yaw_rad: float
    surface_z: float


@dataclass(frozen=True)
class EpisodeSpec:
    """Immutable deterministic episode specification sampled from ``seed``."""

    seed: int
    pcb_xy: tuple[float, float]
    pcb_yaw_rad: float
    tray_xy: tuple[float, float]
    peel_anvil_xy: tuple[float, float]
    peel_anvil_top_z: float
    scrap_bin_xy: tuple[float, float]
    scrap_bin_size_xy: tuple[float, float]
    target_site: VramSiteSpec
    required_thickness: ThicknessSpec
    damage_variant: DamageVariant
    damaged_pad_init_xy: tuple[float, float]
    damaged_pad_init_yaw_rad: float
    tray_slots: tuple[TraySlotSpec, ...]
    keepout_zones: tuple[KeepOutZone, ...]

    @property
    def target_pad_slot(self) -> TraySlotSpec:
        for slot in self.tray_slots:
            if slot.thickness == self.required_thickness:
                return slot
        raise RuntimeError(f"Required thickness {self.required_thickness} missing from tray_slots")

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "pcb_xy": [round(v, 5) for v in self.pcb_xy],
            "pcb_yaw_rad": round(self.pcb_yaw_rad, 5),
            "tray_xy": [round(v, 5) for v in self.tray_xy],
            "target_site_id": self.target_site.site_id,
            "required_thickness": self.required_thickness.value,
            "damage_variant": self.damage_variant.value,
            "tray_order": [s.thickness.value for s in self.tray_slots],
        }


@dataclass(frozen=True)
class PadObservation:
    """Observable physics state of one fresh replacement thermal pad and its release liner."""

    pad_id: str
    thickness: ThicknessSpec
    pose: BodyPose
    liner_pose: BodyPose
    liner_state: LinerFilmState
    peel_progress: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "pad_id": self.pad_id,
            "thickness": self.thickness.value,
            "pose": self.pose.to_dict(),
            "liner_pose": self.liner_pose.to_dict(),
            "liner_state": self.liner_state.value,
            "peel_progress": round(float(self.peel_progress), 4),
        }


@dataclass(frozen=True)
class SafetyTelemetry:
    """Accumulated contact-force telemetry measured by Newton SensorContact."""

    peak_die_contact_force_n: float = 0.0
    peak_vrm_contact_force_n: float = 0.0
    peak_seating_force_n: float = 0.0

    def to_dict(self) -> dict[str, float]:
        return {
            "peak_die_contact_force_n": round(float(self.peak_die_contact_force_n), 4),
            "peak_vrm_contact_force_n": round(float(self.peak_vrm_contact_force_n), 4),
            "peak_seating_force_n": round(float(self.peak_seating_force_n), 4),
        }


@dataclass(frozen=True)
class SceneSnapshot:
    """Read-only canonical snapshot of live Newton simulation state."""

    step_index: int
    sim_time_s: float
    episode: EpisodeSpec
    left_arm_q: tuple[float, ...]
    left_gripper_width: float
    right_arm_q: tuple[float, ...]
    right_gripper_width: float
    left_tcp_pos: tuple[float, float, float]
    right_tcp_pos: tuple[float, float, float]
    damaged_pad_pose: BodyPose
    fresh_pads: tuple[PadObservation, ...]
    safety: SafetyTelemetry = SafetyTelemetry()

    def pad_by_thickness(self, thickness: ThicknessSpec) -> PadObservation:
        for pad in self.fresh_pads:
            if pad.thickness == thickness:
                return pad
        raise KeyError(f"No pad with thickness {thickness}")

    def pad_by_id(self, pad_id: str) -> PadObservation:
        for pad in self.fresh_pads:
            if pad.pad_id == pad_id:
                return pad
        raise KeyError(f"No pad with id {pad_id!r}")

    def to_canonical_dict(self) -> dict[str, Any]:
        """Deterministic JSON-serializable state dictionary used for SHA-256 replay verification."""
        return {
            "step_index": self.step_index,
            "sim_time_s": round(float(self.sim_time_s), 5),
            "episode": self.episode.to_dict(),
            "left_arm_q": [round(float(v), 4) for v in self.left_arm_q],
            "left_gripper_width": round(float(self.left_gripper_width), 4),
            "right_arm_q": [round(float(v), 4) for v in self.right_arm_q],
            "right_gripper_width": round(float(self.right_gripper_width), 4),
            "left_tcp_pos": [round(float(v), 4) for v in self.left_tcp_pos],
            "right_tcp_pos": [round(float(v), 4) for v in self.right_tcp_pos],
            "damaged_pad_pose": self.damaged_pad_pose.to_dict(),
            "fresh_pads": [p.to_dict() for p in self.fresh_pads],
            "safety": self.safety.to_dict(),
        }


def _rotate_2d(x: float, y: float, yaw_rad: float) -> tuple[float, float]:
    c = math.cos(yaw_rad)
    s = math.sin(yaw_rad)
    return (c * x - s * y, s * x + c * y)


def sample_episode_spec(seed: int, cfg: TaskCfg = TaskCfg()) -> EpisodeSpec:
    """Deterministically sample an EpisodeSpec from ``seed``."""
    seeded = SeededRNG(seed)
    pose_rng = seeded.generator("poses")
    order_rng = seeded.generator("tray_order")

    r = cfg.randomization
    pcb_dx = float(pose_rng.uniform(-r.pcb_xy_jitter_m, r.pcb_xy_jitter_m))
    pcb_dy = float(pose_rng.uniform(-r.pcb_xy_jitter_m, r.pcb_xy_jitter_m))
    pcb_yaw = float(pose_rng.uniform(-r.pcb_yaw_jitter_rad, r.pcb_yaw_jitter_rad))
    pcb_xy = (cfg.workcell.gpu_pcb_xy[0] + pcb_dx, cfg.workcell.gpu_pcb_xy[1] + pcb_dy)

    tray_dx = float(pose_rng.uniform(-r.tray_xy_jitter_m, r.tray_xy_jitter_m))
    tray_dy = float(pose_rng.uniform(-r.tray_xy_jitter_m, r.tray_xy_jitter_m))
    tray_xy = (cfg.workcell.supply_tray_xy[0] + tray_dx, cfg.workcell.supply_tray_xy[1] + tray_dy)

    target_bank = seeded.choice(GPU_PCB_SPEC.vram_banks, "target_vram_site")
    required_thickness = seeded.choice(tuple(ThicknessSpec), "required_thickness")
    damage_variant = seeded.choice(tuple(DamageVariant), "damage_variant")

    site_rx, site_ry = _rotate_2d(target_bank.local_xy[0], target_bank.local_xy[1], pcb_yaw)
    target_site = VramSiteSpec(
        site_id=target_bank.site_id,
        world_xy=(pcb_xy[0] + site_rx, pcb_xy[1] + site_ry),
        world_yaw_rad=pcb_yaw + target_bank.yaw_rad,
        surface_z=GPU_PCB_SPEC.vram_top_z,
        footprint_xy=PAD_FOOTPRINT_XY,
    )

    dmg_dx = float(pose_rng.uniform(-r.damaged_pad_xy_jitter_m, r.damaged_pad_xy_jitter_m))
    dmg_dy = float(pose_rng.uniform(-r.damaged_pad_xy_jitter_m, r.damaged_pad_xy_jitter_m))
    dmg_dyaw = float(pose_rng.uniform(-r.damaged_pad_yaw_jitter_rad, r.damaged_pad_yaw_jitter_rad))

    # Shuffle the 3 fresh thermal pad thicknesses across the 3 tray slots
    thicknesses = list(ThicknessSpec)
    perm = order_rng.permutation(len(thicknesses))
    tray_slots = []
    for slot_idx, perm_idx in enumerate(perm):
        thick = thicknesses[int(perm_idx)]
        slot_y = tray_xy[1] + SUPPLY_TRAY_SPEC.slot_y_offsets[slot_idx]
        tray_slots.append(
            TraySlotSpec(
                slot_index=slot_idx,
                pad_id=f"pad_{thick.value.replace('.', 'p')}",
                thickness=thick,
                world_xy=(tray_xy[0], slot_y),
                world_yaw_rad=0.0,
                surface_z=SUPPLY_TRAY_SPEC.slot_top_z,
            )
        )

    # Keep-out polygons in world coordinates (GPU die + west/east VRM banks)
    vrm_w_rx, vrm_w_ry = _rotate_2d(-GPU_PCB_SPEC.vrm_bank_x_offset, 0.0, pcb_yaw)
    vrm_e_rx, vrm_e_ry = _rotate_2d(GPU_PCB_SPEC.vrm_bank_x_offset, 0.0, pcb_yaw)
    keepouts = (
        KeepOutZone(
            zone_id="gpu_die",
            world_xy=pcb_xy,
            world_yaw_rad=pcb_yaw,
            size_xy=(GPU_PCB_SPEC.die_size[0], GPU_PCB_SPEC.die_size[1]),
        ),
        KeepOutZone(
            zone_id="vrm_west",
            world_xy=(pcb_xy[0] + vrm_w_rx, pcb_xy[1] + vrm_w_ry),
            world_yaw_rad=pcb_yaw,
            size_xy=(GPU_PCB_SPEC.vrm_bank_size[0], GPU_PCB_SPEC.vrm_bank_size[1]),
        ),
        KeepOutZone(
            zone_id="vrm_east",
            world_xy=(pcb_xy[0] + vrm_e_rx, pcb_xy[1] + vrm_e_ry),
            world_yaw_rad=pcb_yaw,
            size_xy=(GPU_PCB_SPEC.vrm_bank_size[0], GPU_PCB_SPEC.vrm_bank_size[1]),
        ),
    )

    return EpisodeSpec(
        seed=seed,
        pcb_xy=pcb_xy,
        pcb_yaw_rad=pcb_yaw,
        tray_xy=tray_xy,
        peel_anvil_xy=cfg.workcell.peel_anvil_xy,
        peel_anvil_top_z=PEEL_ANVIL_SPEC.top_z,
        scrap_bin_xy=cfg.workcell.scrap_bin_xy,
        scrap_bin_size_xy=(SCRAP_BIN_SPEC.outer_size[0], SCRAP_BIN_SPEC.outer_size[1]),
        target_site=target_site,
        required_thickness=required_thickness,
        damage_variant=damage_variant,
        damaged_pad_init_xy=(target_site.world_xy[0] + dmg_dx, target_site.world_xy[1] + dmg_dy),
        damaged_pad_init_yaw_rad=target_site.world_yaw_rad + dmg_dyaw,
        tray_slots=tuple(tray_slots),
        keepout_zones=keepouts,
    )
