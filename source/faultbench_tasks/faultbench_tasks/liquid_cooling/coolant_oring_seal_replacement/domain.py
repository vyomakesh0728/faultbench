"""Domain types, deterministic episode sampling, and phase inference for Task #13."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any

from faultbench.core.seeding import SeededRNG
from faultbench_tasks.liquid_cooling._common import BodyPose, local_to_world_xy
from faultbench_tasks.liquid_cooling.coolant_oring_seal_replacement.cfg import TaskCfg


class SealSpec(str, Enum):
    """Color-coded elastomer O-ring seal specifications available in the supply tray."""

    VITON_22MM = "viton_22mm"
    EPDM_26MM = "epdm_26mm"
    SILICONE_30MM = "silicone_30mm"

    @property
    def outer_diameter_m(self) -> float:
        return {
            SealSpec.VITON_22MM: 0.022,
            SealSpec.EPDM_26MM: 0.026,
            SealSpec.SILICONE_30MM: 0.030,
        }[self]

    @property
    def cross_section_m(self) -> float:
        return {
            SealSpec.VITON_22MM: 0.0068,
            SealSpec.EPDM_26MM: 0.0072,
            SealSpec.SILICONE_30MM: 0.0076,
        }[self]

    @property
    def rgb(self) -> tuple[float, float, float]:
        return {
            SealSpec.VITON_22MM: (0.12, 0.62, 0.34),
            SealSpec.EPDM_26MM: (0.16, 0.44, 0.86),
            SealSpec.SILICONE_30MM: (0.86, 0.30, 0.18),
        }[self]


class SealDamageVariant(str, Enum):
    """Modeled wear/damage variants for the initial failing O-ring."""

    CRACKED = "cracked"
    FLATTENED = "flattened"
    SWOLLEN = "swollen"


class TaskPhase(str, Enum):
    """Logical execution phases for HUD & phase camera selection."""

    REMOVE_DAMAGED_SEAL = "remove_damaged_seal"
    PICK_FRESH_SEAL = "pick_fresh_seal"
    SEAT_AND_COMPRESS = "seat_and_compress"
    PRESSURE_TEST = "pressure_test"
    COMPLETE = "complete"


@dataclass(frozen=True)
class PortSpec:
    """Coolant manifold flange port gland target specification."""

    port_id: str
    local_xy: tuple[float, float]
    world_xy: tuple[float, float]
    surface_z: float


@dataclass(frozen=True)
class TraySlotSpec:
    """Fresh O-ring supply tray slot specification."""

    slot_index: int
    seal_id: str
    spec: SealSpec
    world_xy: tuple[float, float]
    surface_z: float


@dataclass(frozen=True)
class EpisodeSpec:
    """Complete deterministic episode specification sampled from ``seed``."""

    seed: int
    manifold_xy: tuple[float, float]
    manifold_yaw_rad: float
    tray_xy: tuple[float, float]
    scrap_bin_xy: tuple[float, float]
    target_port: PortSpec
    valve_world_xy: tuple[float, float]
    valve_z: float
    required_seal: SealSpec
    damage_variant: SealDamageVariant
    damaged_seal_init_xy: tuple[float, float]
    damaged_seal_init_yaw_rad: float
    tray_slots: tuple[TraySlotSpec, ...]

    def to_canonical_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "manifold_xy": [round(v, 5) for v in self.manifold_xy],
            "manifold_yaw_rad": round(self.manifold_yaw_rad, 5),
            "target_port": self.target_port.port_id,
            "required_seal": self.required_seal.value,
            "damage_variant": self.damage_variant.value,
        }


@dataclass(frozen=True)
class SealObservation:
    """Live physics observation of one fresh O-ring seal."""

    seal_id: str
    spec: SealSpec
    pose: BodyPose
    compression_mm: float

    def to_canonical_dict(self) -> dict[str, Any]:
        return {
            "seal_id": self.seal_id,
            "spec": self.spec.value,
            "pose": self.pose.to_canonical_dict(),
            "compression_mm": round(self.compression_mm, 4),
        }


@dataclass(frozen=True)
class SafetyTelemetry:
    """Accumulated SensorContact and hydrostatic pressure-test telemetry."""

    peak_manifold_damage_force_n: float = 0.0
    peak_seating_force_n: float = 0.0
    peak_seal_compression_mm: float = 0.0
    valve_angle_rad: float = 0.0
    peak_valve_angle_rad: float = 0.0
    modeled_pressure_kpa: float = 0.0
    modeled_leak_rate_kpa_per_s: float = 0.0
    pressure_test_active: bool = False
    unintended_drops: int = 0

    def to_canonical_dict(self) -> dict[str, Any]:
        return {
            "peak_manifold_damage_force_n": round(self.peak_manifold_damage_force_n, 4),
            "peak_seating_force_n": round(self.peak_seating_force_n, 4),
            "peak_seal_compression_mm": round(self.peak_seal_compression_mm, 4),
            "valve_angle_rad": round(self.valve_angle_rad, 4),
            "peak_valve_angle_rad": round(self.peak_valve_angle_rad, 4),
            "modeled_pressure_kpa": round(self.modeled_pressure_kpa, 3),
            "modeled_leak_rate_kpa_per_s": round(self.modeled_leak_rate_kpa_per_s, 3),
            "pressure_test_active": self.pressure_test_active,
            "unintended_drops": self.unintended_drops,
        }


@dataclass(frozen=True)
class SceneSnapshot:
    """Read-only snapshot of live Newton simulation state for Task #13."""

    step_index: int
    sim_time_s: float
    episode: EpisodeSpec
    damaged_seal_pose: BodyPose
    fresh_seals: tuple[SealObservation, ...]
    left_arm_q: tuple[float, ...]
    left_gripper_width: float
    right_arm_q: tuple[float, ...]
    right_gripper_width: float
    left_tcp_pos: tuple[float, float, float]
    right_tcp_pos: tuple[float, float, float]
    safety: SafetyTelemetry

    def seal_by_spec(self, spec: SealSpec) -> SealObservation:
        for s in self.fresh_seals:
            if s.spec == spec:
                return s
        raise KeyError(f"Unknown seal spec: {spec}")

    def to_canonical_dict(self) -> dict[str, Any]:
        return {
            "step": self.step_index,
            "t": round(self.sim_time_s, 5),
            "ep": self.episode.to_canonical_dict(),
            "damaged": self.damaged_seal_pose.to_canonical_dict(),
            "fresh": [s.to_canonical_dict() for s in self.fresh_seals],
            "lq": [round(v, 5) for v in self.left_arm_q],
            "lg": round(self.left_gripper_width, 5),
            "rq": [round(v, 5) for v in self.right_arm_q],
            "rg": round(self.right_gripper_width, 5),
            "safety": self.safety.to_canonical_dict(),
        }


_PORT_LAYOUTS: tuple[tuple[str, tuple[float, float]], ...] = (
    ("port_west", (-0.045, -0.005)),
    ("port_center", (0.000, -0.005)),
    ("port_east", (0.045, -0.005)),
)

_VALVE_LOCAL_XY: tuple[float, float] = (0.095, -0.010)


def sample_episode_spec(seed: int, cfg: TaskCfg) -> EpisodeSpec:
    """Deterministically sample a seeded Task #13 episode."""
    rng = SeededRNG(seed)
    g_pose = rng.generator("manifold_pose")
    mx = cfg.workcell.manifold_xy[0] + float(
        g_pose.uniform(-cfg.randomization.manifold_xy_jitter_m, cfg.randomization.manifold_xy_jitter_m)
    )
    my = cfg.workcell.manifold_xy[1] + float(
        g_pose.uniform(-cfg.randomization.manifold_xy_jitter_m, cfg.randomization.manifold_xy_jitter_m)
    )
    myaw = float(
        g_pose.uniform(-cfg.randomization.manifold_yaw_jitter_rad, cfg.randomization.manifold_yaw_jitter_rad)
    )

    g_tray = rng.generator("tray_pose")
    tx = cfg.workcell.supply_tray_xy[0] + float(
        g_tray.uniform(-cfg.randomization.tray_xy_jitter_m, cfg.randomization.tray_xy_jitter_m)
    )
    ty = cfg.workcell.supply_tray_xy[1] + float(
        g_tray.uniform(-cfg.randomization.tray_xy_jitter_m, cfg.randomization.tray_xy_jitter_m)
    )

    port_id, port_local = rng.choice(_PORT_LAYOUTS, namespace="target_port")
    port_world = local_to_world_xy((mx, my), myaw, port_local[0], port_local[1])
    target_port = PortSpec(
        port_id=port_id,
        local_xy=port_local,
        world_xy=port_world,
        surface_z=cfg.workcell.manifold_top_z,
    )

    valve_world = local_to_world_xy((mx, my), myaw, _VALVE_LOCAL_XY[0], _VALVE_LOCAL_XY[1])
    required_seal = rng.choice(tuple(SealSpec), namespace="required_seal")
    damage_variant = rng.choice(tuple(SealDamageVariant), namespace="damage_variant")

    g_dmg = rng.generator("damaged_seal")
    dmg_x = port_world[0] + float(
        g_dmg.uniform(-cfg.randomization.damaged_seal_xy_jitter_m, cfg.randomization.damaged_seal_xy_jitter_m)
    )
    dmg_y = port_world[1] + float(
        g_dmg.uniform(-cfg.randomization.damaged_seal_xy_jitter_m, cfg.randomization.damaged_seal_xy_jitter_m)
    )
    dmg_yaw = float(
        g_dmg.uniform(-cfg.randomization.damaged_seal_yaw_jitter_rad, cfg.randomization.damaged_seal_yaw_jitter_rad)
    )

    # Deterministic permutation of supply tray slots
    g_slots = rng.generator("tray_slots")
    specs_list = list(SealSpec)
    perm = g_slots.permutation(len(specs_list))
    slot_offsets_y = (-0.072, 0.000, 0.072)
    tray_slots: list[TraySlotSpec] = []
    for idx, spec_idx in enumerate(perm):
        sp = specs_list[int(spec_idx)]
        tray_slots.append(
            TraySlotSpec(
                slot_index=idx,
                seal_id=f"fresh_{sp.value}",
                spec=sp,
                world_xy=(tx, ty + slot_offsets_y[idx]),
                surface_z=cfg.workcell.supply_tray_top_z,
            )
        )

    return EpisodeSpec(
        seed=seed,
        manifold_xy=(mx, my),
        manifold_yaw_rad=myaw,
        tray_xy=(tx, ty),
        scrap_bin_xy=cfg.workcell.scrap_bin_xy,
        target_port=target_port,
        valve_world_xy=valve_world,
        valve_z=cfg.workcell.manifold_top_z + 0.018,
        required_seal=required_seal,
        damage_variant=damage_variant,
        damaged_seal_init_xy=(dmg_x, dmg_y),
        damaged_seal_init_yaw_rad=dmg_yaw,
        tray_slots=tuple(tray_slots),
    )


def infer_task_phase(snapshot: SceneSnapshot) -> TaskPhase:
    """Infer current logical phase purely from live physics state."""
    ep = snapshot.episode
    px, py = ep.target_port.world_xy
    dx, dy = snapshot.damaged_seal_pose.pos[0], snapshot.damaged_seal_pose.pos[1]
    if math.hypot(dx - px, dy - py) < 0.075:
        return TaskPhase.REMOVE_DAMAGED_SEAL

    req = snapshot.seal_by_spec(ep.required_seal)
    rx, ry = req.pose.pos[0], req.pose.pos[1]
    if math.hypot(rx - px, ry - py) > 0.035:
        return TaskPhase.PICK_FRESH_SEAL

    if snapshot.safety.peak_seal_compression_mm < 0.08:
        return TaskPhase.SEAT_AND_COMPRESS

    if snapshot.safety.valve_angle_rad < 1.05:
        return TaskPhase.PRESSURE_TEST

    return TaskPhase.COMPLETE
