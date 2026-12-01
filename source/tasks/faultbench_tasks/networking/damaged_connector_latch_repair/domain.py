"""Domain model, episode sampling, and snapshot schema for Task #16."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np

from faultbench_tasks.networking.damaged_connector_latch_repair.cfg import TaskCfg


class ConnectorType(str, Enum):
    RJ45_CAT6A = "rj45_cat6a"
    QSFP_DD = "qsfp_dd"


class LatchDamageVariant(str, Enum):
    SNAPPED_TAB = "snapped_tab"
    BENT_CLIP = "bent_clip"
    CRACKED_HINGE = "cracked_hinge"


class PortSlot(str, Enum):
    PORT_A = "port_a"
    PORT_B = "port_b"


class TaskPhase(str, Enum):
    REMOVE_DAMAGED_LATCH = "remove_damaged_latch"
    INSTALL_REPLACEMENT_LATCH = "install_replacement_latch"
    MATE_CONNECTOR = "mate_connector"
    PULL_RETENTION_TEST = "pull_retention_test"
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
class SpareLatchSlot:
    latch_id: str
    connector_type: ConnectorType
    world_xy: tuple[float, float]
    surface_z: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "latch_id": self.latch_id,
            "connector_type": self.connector_type.value,
            "world_xy": [round(v, 5) for v in self.world_xy],
            "surface_z": round(self.surface_z, 5),
        }


@dataclass(frozen=True)
class EpisodeSpec:
    seed: int
    connector_type: ConnectorType
    damage_variant: LatchDamageVariant
    target_port_slot: PortSlot
    cradle_xy: tuple[float, float]
    cradle_yaw_rad: float
    cradle_surface_z: float
    spare_tray_xy: tuple[float, float]
    scrap_bin_xy: tuple[float, float]
    switch_module_xy: tuple[float, float]
    target_port_xy: tuple[float, float]
    keepout_port_xy: tuple[float, float]
    port_floor_z: float
    spare_slots: tuple[SpareLatchSlot, ...]

    def matching_spare_slot(self) -> SpareLatchSlot:
        for slot in self.spare_slots:
            if slot.connector_type == self.connector_type:
                return slot
        raise KeyError(f"No spare latch for {self.connector_type}")

    def wrong_spare_slot(self) -> SpareLatchSlot:
        for slot in self.spare_slots:
            if slot.connector_type != self.connector_type:
                return slot
        raise KeyError("No wrong spare latch slot available")

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "connector_type": self.connector_type.value,
            "damage_variant": self.damage_variant.value,
            "target_port_slot": self.target_port_slot.value,
            "cradle_xy": [round(v, 5) for v in self.cradle_xy],
            "cradle_yaw_rad": round(self.cradle_yaw_rad, 5),
            "target_port_xy": [round(v, 5) for v in self.target_port_xy],
            "keepout_port_xy": [round(v, 5) for v in self.keepout_port_xy],
            "spare_slots": [s.to_dict() for s in self.spare_slots],
        }


@dataclass(frozen=True)
class LatchTelemetry:
    installed_latch_id: str | None = None
    installed_connector_type: ConnectorType | None = None
    latch_snapped: bool = False
    port_detent_engaged: bool = False
    pull_test_attempted: bool = False
    pull_test_max_displacement_m: float = 0.0
    peak_port_mate_force_n: float = 0.0
    peak_keepout_force_n: float = 0.0
    unintended_drops: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "installed_latch_id": self.installed_latch_id,
            "installed_connector_type": (
                None if self.installed_connector_type is None else self.installed_connector_type.value
            ),
            "latch_snapped": self.latch_snapped,
            "port_detent_engaged": self.port_detent_engaged,
            "pull_test_attempted": self.pull_test_attempted,
            "pull_test_max_displacement_m": round(self.pull_test_max_displacement_m, 5),
            "peak_port_mate_force_n": round(self.peak_port_mate_force_n, 4),
            "peak_keepout_force_n": round(self.peak_keepout_force_n, 4),
            "unintended_drops": self.unintended_drops,
        }


@dataclass(frozen=True)
class SceneSnapshot:
    step_index: int
    sim_time_s: float
    episode: EpisodeSpec
    tcp_pos: tuple[float, float, float]
    gripper_width: float
    connector_pose: BodyPose
    damaged_latch_pose: BodyPose
    spare_latch_poses: tuple[tuple[str, ConnectorType, BodyPose], ...]
    telemetry: LatchTelemetry

    def spare_pose_by_id(self, latch_id: str) -> BodyPose:
        for lid, _ctype, pose in self.spare_latch_poses:
            if lid == latch_id:
                return pose
        raise KeyError(f"Unknown spare latch_id: {latch_id!r}")

    def to_canonical_dict(self) -> dict[str, Any]:
        return {
            "step": self.step_index,
            "sim_time_s": round(self.sim_time_s, 6),
            "episode": self.episode.to_dict(),
            "tcp_pos": [round(v, 5) for v in self.tcp_pos],
            "gripper_width": round(self.gripper_width, 5),
            "connector": self.connector_pose.to_dict(),
            "damaged_latch": self.damaged_latch_pose.to_dict(),
            "spare_latches": [
                {"id": lid, "type": ct.value, "pose": pose.to_dict()}
                for lid, ct, pose in self.spare_latch_poses
            ],
            "telemetry": self.telemetry.to_dict(),
        }


def sample_episode_spec(seed: int, cfg: TaskCfg) -> EpisodeSpec:
    """Deterministically sample a connector latch repair episode from ``seed``."""
    rng = np.random.default_rng(seed)

    connector_types = (ConnectorType.RJ45_CAT6A, ConnectorType.QSFP_DD)
    damage_variants = (
        LatchDamageVariant.SNAPPED_TAB,
        LatchDamageVariant.BENT_CLIP,
        LatchDamageVariant.CRACKED_HINGE,
    )
    port_slots = (PortSlot.PORT_A, PortSlot.PORT_B)

    connector_type = connector_types[int(rng.integers(0, len(connector_types)))]
    damage_variant = damage_variants[int(rng.integers(0, len(damage_variants)))]
    target_port_slot = port_slots[int(rng.integers(0, len(port_slots)))]

    r = cfg.randomization
    w = cfg.workcell

    cradle_xy = (
        float(w.cradle_xy[0] + rng.uniform(-r.cradle_xy_jitter_m, r.cradle_xy_jitter_m)),
        float(w.cradle_xy[1] + rng.uniform(-r.cradle_xy_jitter_m, r.cradle_xy_jitter_m)),
    )
    cradle_yaw = float(rng.uniform(-r.cradle_yaw_jitter_rad, r.cradle_yaw_jitter_rad))
    tray_xy = (
        float(w.spare_tray_xy[0] + rng.uniform(-r.tray_xy_jitter_m, r.tray_xy_jitter_m)),
        float(w.spare_tray_xy[1] + rng.uniform(-r.tray_xy_jitter_m, r.tray_xy_jitter_m)),
    )
    switch_xy = (
        float(w.switch_module_xy[0] + rng.uniform(-r.switch_xy_jitter_m, r.switch_xy_jitter_m)),
        float(w.switch_module_xy[1] + rng.uniform(-r.switch_xy_jitter_m, r.switch_xy_jitter_m)),
    )

    port_a_xy = (switch_xy[0], switch_xy[1] - 0.036)
    port_b_xy = (switch_xy[0], switch_xy[1] + 0.036)
    if target_port_slot == PortSlot.PORT_A:
        target_port_xy, keepout_port_xy = port_a_xy, port_b_xy
    else:
        target_port_xy, keepout_port_xy = port_b_xy, port_a_xy

    # Shuffle spare latch order across the two tray slots
    order = [ConnectorType.RJ45_CAT6A, ConnectorType.QSFP_DD]
    if int(rng.integers(0, 2)) == 1:
        order.reverse()

    tray_surface_z = 0.016
    spare_slots = (
        SpareLatchSlot(
            latch_id=f"spare_{order[0].value}",
            connector_type=order[0],
            world_xy=(tray_xy[0] - 0.036, tray_xy[1]),
            surface_z=tray_surface_z,
        ),
        SpareLatchSlot(
            latch_id=f"spare_{order[1].value}",
            connector_type=order[1],
            world_xy=(tray_xy[0] + 0.036, tray_xy[1]),
            surface_z=tray_surface_z,
        ),
    )

    return EpisodeSpec(
        seed=seed,
        connector_type=connector_type,
        damage_variant=damage_variant,
        target_port_slot=target_port_slot,
        cradle_xy=cradle_xy,
        cradle_yaw_rad=cradle_yaw,
        cradle_surface_z=0.020,
        spare_tray_xy=tray_xy,
        scrap_bin_xy=w.scrap_bin_xy,
        switch_module_xy=switch_xy,
        target_port_xy=target_port_xy,
        keepout_port_xy=keepout_port_xy,
        port_floor_z=0.020,
        spare_slots=spare_slots,
    )


def infer_task_phase(snapshot: SceneSnapshot) -> TaskPhase:
    """Infer live task stage purely from physical state."""
    ep = snapshot.episode
    tel = snapshot.telemetry
    dmg_dist = math.hypot(
        snapshot.damaged_latch_pose.pos[0] - ep.cradle_xy[0],
        snapshot.damaged_latch_pose.pos[1] - ep.cradle_xy[1],
    )
    if dmg_dist < 0.055:
        return TaskPhase.REMOVE_DAMAGED_LATCH
    if not tel.latch_snapped:
        return TaskPhase.INSTALL_REPLACEMENT_LATCH
    conn_dist = math.hypot(
        snapshot.connector_pose.pos[0] - ep.target_port_xy[0],
        snapshot.connector_pose.pos[1] - ep.target_port_xy[1],
    )
    if conn_dist > 0.015 or not tel.port_detent_engaged:
        return TaskPhase.MATE_CONNECTOR
    if not tel.pull_test_attempted:
        return TaskPhase.PULL_RETENTION_TEST
    return TaskPhase.COMPLETE
