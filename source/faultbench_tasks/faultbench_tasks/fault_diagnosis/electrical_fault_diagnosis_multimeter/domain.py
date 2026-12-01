"""Typed domain models for electrical fault diagnosis using multimeter probes (Task #19)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any

from faultbench.core.seeding import SeededRNG
from faultbench_tasks.fault_diagnosis.electrical_fault_diagnosis_multimeter.cfg import TaskCfg


class VoltageRail(str, Enum):
    """Server motherboard power rails monitored during multimeter diagnosis."""

    RAIL_12V = "TP_12V"
    RAIL_5V = "TP_5V"
    RAIL_3V3 = "TP_3V3"
    RAIL_VCORE = "TP_VCORE"

    @property
    def nominal_volts(self) -> float:
        return {
            VoltageRail.RAIL_12V: 12.0,
            VoltageRail.RAIL_5V: 5.0,
            VoltageRail.RAIL_3V3: 3.3,
            VoltageRail.RAIL_VCORE: 1.25,
        }[self]

    @property
    def diag_pad_id(self) -> str:
        return f"DIAG_{self.value.removeprefix('TP_')}"


class ElectricalFaultType(str, Enum):
    """Injected electrical fault modes on the target voltage rail."""

    SHORT_TO_GND = "short_to_gnd"
    OPEN_CIRCUIT = "open_circuit"
    VOLTAGE_DROOP = "voltage_droop"

    def measured_volts(self, nominal_v: float) -> float:
        if self == ElectricalFaultType.SHORT_TO_GND:
            return 0.04
        if self == ElectricalFaultType.OPEN_CIRCUIT:
            return 0.00
        return round(0.58 * nominal_v, 3)


class TaskPhase(str, Enum):
    """State-derived manipulation stage inferred strictly from live physics state."""

    PICK_PROBES = "PICK PROBES"
    PLACE_GND_PROBE = "PLACE GND PROBE"
    PROBE_RAILS = "PROBE VOLTAGE RAILS"
    CONFIRM_DIAGNOSIS = "CONFIRM FAULT RAIL"
    COMPLETE = "VERIFIED COMPLETE"


# Local test point offsets on the server power distribution PCB [m]
PCB_SIZE_XYZ: tuple[float, float, float] = (0.260, 0.160, 0.018)
TEST_PAD_TOP_Z: float = 0.022
DIAG_PAD_TOP_Z: float = 0.032

GND_LOCAL_XY: tuple[float, float] = (-0.088, 0.000)
RAIL_LOCAL_XY: dict[VoltageRail, tuple[float, float]] = {
    VoltageRail.RAIL_12V: (0.020, 0.038),
    VoltageRail.RAIL_5V: (0.088, 0.038),
    VoltageRail.RAIL_3V3: (0.020, -0.038),
    VoltageRail.RAIL_VCORE: (0.088, -0.038),
}
DIAG_PAD_LOCAL_X: dict[VoltageRail, float] = {
    VoltageRail.RAIL_12V: -0.066,
    VoltageRail.RAIL_5V: -0.022,
    VoltageRail.RAIL_3V3: 0.022,
    VoltageRail.RAIL_VCORE: 0.066,
}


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
class TestPointSpec:
    """World-frame specification of a motherboard test point or diagnostic pad."""

    pad_id: str
    world_xy: tuple[float, float]
    surface_z: float
    nominal_volts: float
    actual_volts: float
    is_faulty: bool


@dataclass(frozen=True)
class EpisodeSpec:
    """Immutable deterministic episode specification sampled from ``seed``."""

    seed: int
    pcb_xy: tuple[float, float]
    pcb_yaw_rad: float
    left_dock_xy: tuple[float, float]
    right_dock_xy: tuple[float, float]
    console_xy: tuple[float, float]
    gnd_pad_xy: tuple[float, float]
    faulty_rail: VoltageRail
    fault_type: ElectricalFaultType
    rail_points: tuple[TestPointSpec, ...]
    diag_pads: dict[VoltageRail, tuple[float, float]]

    def rail_spec(self, rail: VoltageRail) -> TestPointSpec:
        for tp in self.rail_points:
            if tp.pad_id == rail.value:
                return tp
        raise KeyError(f"Unknown rail {rail}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "pcb_xy": [round(v, 5) for v in self.pcb_xy],
            "pcb_yaw_rad": round(self.pcb_yaw_rad, 5),
            "faulty_rail": self.faulty_rail.value,
            "fault_type": self.fault_type.value,
        }


@dataclass(frozen=True)
class ElectricalTelemetry:
    """Live electrical measurement & short-circuit telemetry derived from Newton SensorContact."""

    gnd_contact_established: bool = False
    gnd_contact_force_n: float = 0.0
    active_rail: str | None = None
    measured_voltage_v: float | None = None
    probed_readings_v: dict[str, float] | None = None
    faulty_rail_detected: bool = False
    localized_fault_rail: str | None = None
    short_circuit_count: int = 0
    peak_short_bus_force_n: float = 0.0
    peak_probe_force_n: float = 0.0
    peak_diag_press_force_n: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        readings = self.probed_readings_v or {}
        return {
            "gnd_contact_established": self.gnd_contact_established,
            "gnd_contact_force_n": round(float(self.gnd_contact_force_n), 4),
            "active_rail": self.active_rail,
            "measured_voltage_v": None if self.measured_voltage_v is None else round(float(self.measured_voltage_v), 3),
            "probed_readings_v": {k: round(float(v), 3) for k, v in sorted(readings.items())},
            "faulty_rail_detected": self.faulty_rail_detected,
            "localized_fault_rail": self.localized_fault_rail,
            "short_circuit_count": int(self.short_circuit_count),
            "peak_short_bus_force_n": round(float(self.peak_short_bus_force_n), 4),
            "peak_probe_force_n": round(float(self.peak_probe_force_n), 4),
            "peak_diag_press_force_n": round(float(self.peak_diag_press_force_n), 4),
        }


@dataclass(frozen=True)
class ProbeAudit:
    """Bimanual grasp and drop audit for black COM and red V/Ohm probes."""

    black_probe_grasped: bool = False
    red_probe_grasped: bool = False
    unintended_drops: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "black_probe_grasped": self.black_probe_grasped,
            "red_probe_grasped": self.red_probe_grasped,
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
    black_probe_pose: BodyPose
    red_probe_pose: BodyPose
    electrical: ElectricalTelemetry = ElectricalTelemetry()
    probe_audit: ProbeAudit = ProbeAudit()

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
            "black_probe_pose": self.black_probe_pose.to_dict(),
            "red_probe_pose": self.red_probe_pose.to_dict(),
            "electrical": self.electrical.to_dict(),
            "probe_audit": self.probe_audit.to_dict(),
        }


def infer_task_phase(snapshot: SceneSnapshot) -> TaskPhase:
    """Infer current diagnosis stage strictly from live physics state."""
    el = snapshot.electrical
    if el.localized_fault_rail is not None:
        return TaskPhase.COMPLETE
    if el.faulty_rail_detected:
        return TaskPhase.CONFIRM_DIAGNOSIS
    if el.gnd_contact_established:
        return TaskPhase.PROBE_RAILS
    if snapshot.probe_audit.black_probe_grasped or snapshot.probe_audit.red_probe_grasped:
        return TaskPhase.PLACE_GND_PROBE
    return TaskPhase.PICK_PROBES


def _rotate_2d(x: float, y: float, yaw_rad: float) -> tuple[float, float]:
    c = math.cos(yaw_rad)
    s = math.sin(yaw_rad)
    return (c * x - s * y, s * x + c * y)


def sample_episode_spec(seed: int, cfg: TaskCfg = TaskCfg()) -> EpisodeSpec:
    """Deterministically sample an EpisodeSpec from ``seed``."""
    seeded = SeededRNG(seed)
    pose_rng = seeded.generator("poses")

    pcb_dx = float(pose_rng.uniform(-cfg.randomization.pcb_xy_jitter_m, cfg.randomization.pcb_xy_jitter_m))
    pcb_dy = float(pose_rng.uniform(-cfg.randomization.pcb_xy_jitter_m, cfg.randomization.pcb_xy_jitter_m))
    pcb_yaw = float(pose_rng.uniform(-cfg.randomization.pcb_yaw_jitter_rad, cfg.randomization.pcb_yaw_jitter_rad))
    pcb_xy = (cfg.workcell.pcb_xy[0] + pcb_dx, cfg.workcell.pcb_xy[1] + pcb_dy)

    faulty_rail = seeded.choice(tuple(VoltageRail), "faulty_rail")
    fault_type = seeded.choice(tuple(ElectricalFaultType), "fault_type")

    gx, gy = _rotate_2d(GND_LOCAL_XY[0], GND_LOCAL_XY[1], pcb_yaw)
    gnd_pad_xy = (pcb_xy[0] + gx, pcb_xy[1] + gy)

    rail_points: list[TestPointSpec] = []
    for rail in VoltageRail:
        lx, ly = RAIL_LOCAL_XY[rail]
        rx, ry = _rotate_2d(lx, ly, pcb_yaw)
        is_faulty = rail == faulty_rail
        nom_v = rail.nominal_volts
        act_v = fault_type.measured_volts(nom_v) if is_faulty else nom_v
        rail_points.append(
            TestPointSpec(
                pad_id=rail.value,
                world_xy=(pcb_xy[0] + rx, pcb_xy[1] + ry),
                surface_z=TEST_PAD_TOP_Z,
                nominal_volts=nom_v,
                actual_volts=act_v,
                is_faulty=is_faulty,
            )
        )

    cx, cy = cfg.workcell.console_xy
    diag_pads = {rail: (cx + DIAG_PAD_LOCAL_X[rail], cy + 0.020) for rail in VoltageRail}

    return EpisodeSpec(
        seed=seed,
        pcb_xy=pcb_xy,
        pcb_yaw_rad=pcb_yaw,
        left_dock_xy=cfg.workcell.left_dock_xy,
        right_dock_xy=cfg.workcell.right_dock_xy,
        console_xy=cfg.workcell.console_xy,
        gnd_pad_xy=gnd_pad_xy,
        faulty_rail=faulty_rail,
        fault_type=fault_type,
        rail_points=tuple(rail_points),
        diag_pads=diag_pads,
    )
