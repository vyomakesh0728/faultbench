"""Domain model, episode sampling, and snapshot schema for Task #18."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np

from faultbench_tasks.networking.optical_fiber_inspection_scratch_detection.cfg import TaskCfg


class DefectClass(str, Enum):
    CORE_SCRATCH = "core_scratch"
    CLADDING_CHIP = "cladding_chip"
    CONTAMINATION = "contamination"


class FiberConnectorType(str, Enum):
    LC_DUPLEX = "lc_duplex"
    SC_APC = "sc_apc"


class TaskPhase(str, Enum):
    PICK_SCOPE = "pick_scope"
    SCAN_FERRULES = "scan_ferrules"
    LOCALIZE_DEFECT = "localize_defect"
    CLASSIFY_DEFECT = "classify_defect"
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
class FerrulePortSpec:
    port_id: str
    world_xy: tuple[float, float]
    top_z: float
    has_defect: bool
    defect_class: DefectClass | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "port_id": self.port_id,
            "world_xy": [round(v, 5) for v in self.world_xy],
            "top_z": round(self.top_z, 5),
            "has_defect": self.has_defect,
            "defect_class": None if self.defect_class is None else self.defect_class.value,
        }


@dataclass(frozen=True)
class ConsoleButtonSpec:
    defect_class: DefectClass
    world_xy: tuple[float, float]
    top_z: float
    shape_label: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "defect_class": self.defect_class.value,
            "world_xy": [round(v, 5) for v in self.world_xy],
            "top_z": round(self.top_z, 5),
        }


@dataclass(frozen=True)
class EpisodeSpec:
    seed: int
    fiber_type: FiberConnectorType
    defect_class: DefectClass
    defect_port_id: str
    fiber_panel_xy: tuple[float, float]
    scope_dock_xy: tuple[float, float]
    scope_dock_z: float
    console_xy: tuple[float, float]
    ports: tuple[FerrulePortSpec, ...]
    buttons: tuple[ConsoleButtonSpec, ...]

    def defective_port(self) -> FerrulePortSpec:
        for p in self.ports:
            if p.port_id == self.defect_port_id:
                return p
        raise KeyError(f"Unknown defect port: {self.defect_port_id}")

    def clean_port(self) -> FerrulePortSpec:
        for p in self.ports:
            if p.port_id != self.defect_port_id:
                return p
        raise KeyError("No clean port")

    def button_for_class(self, cls: DefectClass) -> ConsoleButtonSpec:
        for b in self.buttons:
            if b.defect_class == cls:
                return b
        raise KeyError(f"Unknown button class: {cls}")

    def wrong_button(self) -> ConsoleButtonSpec:
        for b in self.buttons:
            if b.defect_class != self.defect_class:
                return b
        raise KeyError("No wrong button")

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "fiber_type": self.fiber_type.value,
            "defect_class": self.defect_class.value,
            "defect_port_id": self.defect_port_id,
            "fiber_panel_xy": [round(v, 5) for v in self.fiber_panel_xy],
            "scope_dock_xy": [round(v, 5) for v in self.scope_dock_xy],
            "console_xy": [round(v, 5) for v in self.console_xy],
            "ports": [p.to_dict() for p in self.ports],
            "buttons": [b.to_dict() for b in self.buttons],
        }


@dataclass(frozen=True)
class InspectionTelemetry:
    scope_picked: bool = False
    ports_scanned: tuple[str, ...] = ()
    best_focus_quality_by_port: tuple[tuple[str, float], ...] = ()
    localization_triggered: bool = False
    localized_port_id: str | None = None
    localization_xy_error_m: float = 9.999
    localization_focus_quality: float = 0.0
    pressed_classes: tuple[DefectClass, ...] = ()
    peak_button_force_n: float = 0.0
    peak_ferrule_contact_force_n: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "scope_picked": self.scope_picked,
            "ports_scanned": list(self.ports_scanned),
            "best_focus_quality": {k: round(v, 4) for k, v in self.best_focus_quality_by_port},
            "localization_triggered": self.localization_triggered,
            "localized_port_id": self.localized_port_id,
            "localization_xy_error_m": round(self.localization_xy_error_m, 5),
            "localization_focus_quality": round(self.localization_focus_quality, 4),
            "pressed_classes": [c.value for c in self.pressed_classes],
            "peak_button_force_n": round(self.peak_button_force_n, 4),
            "peak_ferrule_contact_force_n": round(self.peak_ferrule_contact_force_n, 4),
        }


@dataclass(frozen=True)
class SceneSnapshot:
    step_index: int
    sim_time_s: float
    episode: EpisodeSpec
    tcp_pos: tuple[float, float, float]
    scope_pose: BodyPose
    lens_tip_pos: tuple[float, float, float]
    telemetry: InspectionTelemetry

    def to_canonical_dict(self) -> dict[str, Any]:
        return {
            "step": self.step_index,
            "sim_time_s": round(self.sim_time_s, 6),
            "episode": self.episode.to_dict(),
            "tcp_pos": [round(v, 5) for v in self.tcp_pos],
            "scope_pose": self.scope_pose.to_dict(),
            "lens_tip_pos": [round(v, 5) for v in self.lens_tip_pos],
            "telemetry": self.telemetry.to_dict(),
        }


def sample_episode_spec(seed: int, cfg: TaskCfg) -> EpisodeSpec:
    """Deterministically sample an optical fiber inspection episode from ``seed``."""
    rng = np.random.default_rng(seed)

    fiber_types = (FiberConnectorType.LC_DUPLEX, FiberConnectorType.SC_APC)
    defect_classes = (DefectClass.CORE_SCRATCH, DefectClass.CLADDING_CHIP, DefectClass.CONTAMINATION)
    port_ids = ("port_0", "port_1", "port_2")

    fiber_type = fiber_types[int(rng.integers(0, len(fiber_types)))]
    defect_class = defect_classes[int(rng.integers(0, len(defect_classes)))]
    defect_port_id = port_ids[int(rng.integers(0, len(port_ids)))]

    r = cfg.randomization
    w = cfg.workcell
    panel_xy = (
        float(w.fiber_panel_xy[0] + rng.uniform(-r.panel_xy_jitter_m, r.panel_xy_jitter_m)),
        float(w.fiber_panel_xy[1] + rng.uniform(-r.panel_xy_jitter_m, r.panel_xy_jitter_m)),
    )
    dock_xy = (
        float(w.scope_dock_xy[0] + rng.uniform(-r.dock_xy_jitter_m, r.dock_xy_jitter_m)),
        float(w.scope_dock_xy[1] + rng.uniform(-r.dock_xy_jitter_m, r.dock_xy_jitter_m)),
    )
    console_xy = (
        float(w.console_xy[0] + rng.uniform(-r.console_xy_jitter_m, r.console_xy_jitter_m)),
        float(w.console_xy[1] + rng.uniform(-r.console_xy_jitter_m, r.console_xy_jitter_m)),
    )

    ferrule_top_z = 0.036
    port_offsets_y = (-0.048, 0.0, 0.048)
    ports = tuple(
        FerrulePortSpec(
            port_id=pid,
            world_xy=(panel_xy[0], panel_xy[1] + dy),
            top_z=ferrule_top_z,
            has_defect=(pid == defect_port_id),
            defect_class=defect_class if pid == defect_port_id else None,
        )
        for pid, dy in zip(port_ids, port_offsets_y)
    )

    btn_top_z = 0.024
    btn_offsets_x = (-0.048, 0.0, 0.048)
    buttons = tuple(
        ConsoleButtonSpec(
            defect_class=dcls,
            world_xy=(console_xy[0] + dx, console_xy[1]),
            top_z=btn_top_z,
            shape_label=f"/Console/Button_{dcls.value}",
        )
        for dcls, dx in zip(defect_classes, btn_offsets_x)
    )

    return EpisodeSpec(
        seed=seed,
        fiber_type=fiber_type,
        defect_class=defect_class,
        defect_port_id=defect_port_id,
        fiber_panel_xy=panel_xy,
        scope_dock_xy=dock_xy,
        scope_dock_z=0.018,
        console_xy=console_xy,
        ports=ports,
        buttons=buttons,
    )


def infer_task_phase(snapshot: SceneSnapshot) -> TaskPhase:
    tel = snapshot.telemetry
    if not tel.scope_picked:
        return TaskPhase.PICK_SCOPE
    if len(tel.ports_scanned) < len(snapshot.episode.ports):
        return TaskPhase.SCAN_FERRULES
    if not tel.localization_triggered:
        return TaskPhase.LOCALIZE_DEFECT
    if not tel.pressed_classes:
        return TaskPhase.CLASSIFY_DEFECT
    return TaskPhase.COMPLETE
