"""Typed domain models for Task #20: Multi-fault server diagnosis and restoration."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any

from faultbench.core.seeding import SeededRNG
from faultbench_tasks.fault_diagnosis.multi_fault_server_diagnosis_restoration.cfg import TaskCfg


class FaultPair(str, Enum):
    """Multi-fault combinations injected into the 2U server blade."""

    DIMM_AND_FAN = "dimm+fan"
    DIMM_AND_BREAKER = "dimm+breaker"
    FAN_AND_BREAKER = "fan+breaker"

    @property
    def has_dimm_fault(self) -> bool:
        return self in (FaultPair.DIMM_AND_FAN, FaultPair.DIMM_AND_BREAKER)

    @property
    def has_fan_fault(self) -> bool:
        return self in (FaultPair.DIMM_AND_FAN, FaultPair.FAN_AND_BREAKER)

    @property
    def has_breaker_fault(self) -> bool:
        return self in (FaultPair.DIMM_AND_BREAKER, FaultPair.FAN_AND_BREAKER)


class TaskPhase(str, Enum):
    """State-derived restoration stage inferred strictly from live physics state."""

    INITIAL_DIAGNOSTICS = "INITIAL POST CHECK"
    DIAGNOSE_AND_RECOVER_DIMM = "RECOVER FAULTY DIMM"
    DIAGNOSE_AND_RECOVER_FAN = "RECOVER FAULTY FAN"
    RESET_POWER_BREAKER = "RESET POWER BREAKER"
    RUN_SERVER_DIAGNOSTICS = "RUN SERVER POST"
    COMPLETE = "VERIFIED COMPLETE"


# Chassis and component geometry constants [m]
CHASSIS_SIZE_XYZ: tuple[float, float, float] = (0.320, 0.180, 0.016)
BAY_SURFACE_Z: float = 0.020
SPARE_TRAY_TOP_Z: float = 0.016
DIAG_BTN_TOP_Z: float = 0.022

DIMM_SIZE_XYZ: tuple[float, float, float] = (0.044, 0.020, 0.022)
FAN_SIZE_XYZ: tuple[float, float, float] = (0.036, 0.020, 0.024)

BAY_DIMM_LOCAL_XY: tuple[float, float] = (-0.098, 0.015)
BAY_FAN_LOCAL_XY: tuple[float, float] = (0.098, 0.015)
CPU_KEEPOUT_LOCAL_XY: tuple[float, float] = (0.000, 0.022)
BREAKER_LOCAL_XY: tuple[float, float] = (-0.028, -0.055)
DIAG_BTN_LOCAL_XY: tuple[float, float] = (0.052, -0.055)
BREAKER_TRAVEL_M: float = 0.034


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
class EpisodeSpec:
    """Immutable deterministic episode specification sampled from ``seed``."""

    seed: int
    chassis_xy: tuple[float, float]
    chassis_yaw_rad: float
    left_spare_tray_xy: tuple[float, float]
    right_spare_tray_xy: tuple[float, float]
    quarantine_bin_xy: tuple[float, float]
    fault_pair: FaultPair
    dimm_bay_xy: tuple[float, float]
    fan_bay_xy: tuple[float, float]
    cpu_keepout_xy: tuple[float, float]
    breaker_origin_xy: tuple[float, float]
    diag_btn_xy: tuple[float, float]

    @property
    def dimm_fault(self) -> bool:
        return self.fault_pair.has_dimm_fault

    @property
    def fan_fault(self) -> bool:
        return self.fault_pair.has_fan_fault

    @property
    def breaker_fault(self) -> bool:
        return self.fault_pair.has_breaker_fault

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "chassis_xy": [round(v, 5) for v in self.chassis_xy],
            "chassis_yaw_rad": round(self.chassis_yaw_rad, 5),
            "fault_pair": self.fault_pair.value,
            "dimm_fault": self.dimm_fault,
            "fan_fault": self.fan_fault,
            "breaker_fault": self.breaker_fault,
        }


@dataclass(frozen=True)
class ServerDiagnosticsTelemetry:
    """Live server subsystem telemetry and SensorContact safety measurements."""

    breaker_q_m: float = 0.0
    dimm_bay_seating_force_n: float = 0.0
    fan_bay_seating_force_n: float = 0.0
    peak_cpu_keepout_force_n: float = 0.0
    peak_diag_press_force_n: float = 0.0
    diagnostics_run_count: int = 0
    diagnostics_passed: bool = False
    unintended_drops: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "breaker_q_m": round(float(self.breaker_q_m), 5),
            "dimm_bay_seating_force_n": round(float(self.dimm_bay_seating_force_n), 4),
            "fan_bay_seating_force_n": round(float(self.fan_bay_seating_force_n), 4),
            "peak_cpu_keepout_force_n": round(float(self.peak_cpu_keepout_force_n), 4),
            "peak_diag_press_force_n": round(float(self.peak_diag_press_force_n), 4),
            "diagnostics_run_count": int(self.diagnostics_run_count),
            "diagnostics_passed": self.diagnostics_passed,
            "unintended_drops": int(self.unintended_drops),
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
    dimm_in_bay_pose: BodyPose
    spare_dimm_pose: BodyPose
    fan_in_bay_pose: BodyPose
    spare_fan_pose: BodyPose
    telemetry: ServerDiagnosticsTelemetry = ServerDiagnosticsTelemetry()

    def to_canonical_dict(self) -> dict[str, Any]:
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
            "dimm_in_bay_pose": self.dimm_in_bay_pose.to_dict(),
            "spare_dimm_pose": self.spare_dimm_pose.to_dict(),
            "fan_in_bay_pose": self.fan_in_bay_pose.to_dict(),
            "spare_fan_pose": self.spare_fan_pose.to_dict(),
            "telemetry": self.telemetry.to_dict(),
        }


def infer_task_phase(snapshot: SceneSnapshot) -> TaskPhase:
    """Infer current multi-fault recovery stage strictly from live physics state."""
    ep = snapshot.episode
    tel = snapshot.telemetry
    if tel.diagnostics_passed:
        return TaskPhase.COMPLETE
    if tel.diagnostics_run_count == 0:
        return TaskPhase.INITIAL_DIAGNOSTICS
    if ep.dimm_fault:
        spare_d = math.hypot(
            snapshot.spare_dimm_pose.pos[0] - ep.dimm_bay_xy[0],
            snapshot.spare_dimm_pose.pos[1] - ep.dimm_bay_xy[1],
        )
        if spare_d > 0.015:
            return TaskPhase.DIAGNOSE_AND_RECOVER_DIMM
    if ep.fan_fault:
        spare_f = math.hypot(
            snapshot.spare_fan_pose.pos[0] - ep.fan_bay_xy[0],
            snapshot.spare_fan_pose.pos[1] - ep.fan_bay_xy[1],
        )
        if spare_f > 0.015:
            return TaskPhase.DIAGNOSE_AND_RECOVER_FAN
    if ep.breaker_fault and tel.breaker_q_m < 0.025:
        return TaskPhase.RESET_POWER_BREAKER
    return TaskPhase.RUN_SERVER_DIAGNOSTICS


def _rotate_2d(x: float, y: float, yaw_rad: float) -> tuple[float, float]:
    c = math.cos(yaw_rad)
    s = math.sin(yaw_rad)
    return (c * x - s * y, s * x + c * y)


def sample_episode_spec(seed: int, cfg: TaskCfg = TaskCfg()) -> EpisodeSpec:
    """Deterministically sample an EpisodeSpec from ``seed``."""
    seeded = SeededRNG(seed)
    pose_rng = seeded.generator("poses")

    dx = float(pose_rng.uniform(-cfg.randomization.chassis_xy_jitter_m, cfg.randomization.chassis_xy_jitter_m))
    dy = float(pose_rng.uniform(-cfg.randomization.chassis_xy_jitter_m, cfg.randomization.chassis_xy_jitter_m))
    yaw = float(pose_rng.uniform(-cfg.randomization.chassis_yaw_jitter_rad, cfg.randomization.chassis_yaw_jitter_rad))
    cxy = (cfg.workcell.chassis_xy[0] + dx, cfg.workcell.chassis_xy[1] + dy)

    fault_pair = seeded.choice(tuple(FaultPair), "fault_pair")

    def _to_world(local_xy: tuple[float, float]) -> tuple[float, float]:
        rx, ry = _rotate_2d(local_xy[0], local_xy[1], yaw)
        return (cxy[0] + rx, cxy[1] + ry)

    return EpisodeSpec(
        seed=seed,
        chassis_xy=cxy,
        chassis_yaw_rad=yaw,
        left_spare_tray_xy=cfg.workcell.left_spare_tray_xy,
        right_spare_tray_xy=cfg.workcell.right_spare_tray_xy,
        quarantine_bin_xy=cfg.workcell.quarantine_bin_xy,
        fault_pair=fault_pair,
        dimm_bay_xy=_to_world(BAY_DIMM_LOCAL_XY),
        fan_bay_xy=_to_world(BAY_FAN_LOCAL_XY),
        cpu_keepout_xy=_to_world(CPU_KEEPOUT_LOCAL_XY),
        breaker_origin_xy=_to_world(BREAKER_LOCAL_XY),
        diag_btn_xy=_to_world(DIAG_BTN_LOCAL_XY),
    )
