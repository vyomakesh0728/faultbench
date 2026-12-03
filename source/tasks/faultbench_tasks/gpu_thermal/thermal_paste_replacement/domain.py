"""Typed domain models for GPU thermal paste replacement (Task #1, P2)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any

from faultbench.core.seeding import SeededRNG
from faultbench_assets.hardware.gpu_pcb import GPU_PCB_SPEC
from faultbench_tasks.gpu_thermal.thermal_paste_replacement.cfg import TaskCfg


class PasteCondition(str, Enum):
    """Initial degraded thermal paste condition on the GPU silicon die."""

    DRIED_CRUST = "dried_crust"
    PUMP_OUT_RING = "pump_out_ring"
    UNEVEN_CLUMPS = "uneven_clumps"


class DispensePattern(str, Enum):
    """Target thermal paste reapplication pattern."""

    FIVE_DOT = "five_dot"
    CROSS_SPREAD = "cross_spread"
    GRID_UNIFORM = "grid_uniform"


class TaskPhase(str, Enum):
    """State-derived manipulation stage inferred strictly from live physics state."""

    PICK_WIPE_TOOL = "PICK WIPE TOOL"
    WIPE_OLD_PASTE = "WIPE OLD PASTE"
    RETURN_WIPE_TOOL = "RETURN WIPE TOOL"
    PICK_SYRINGE = "PICK SYRINGE"
    DISPENSE_FRESH_PASTE = "DISPENSE FRESH PASTE"
    COMPLETE = "VERIFIED COMPLETE"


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
    pcb_xy: tuple[float, float]
    pcb_yaw_rad: float
    die_top_z: float
    die_size_xy: tuple[float, float]
    wipe_cradle_xy: tuple[float, float]
    syringe_cradle_xy: tuple[float, float]
    cradle_top_z: float
    paste_condition: PasteCondition
    dispense_pattern: DispensePattern
    target_thickness_mm: float
    initial_residue_grid: tuple[tuple[float, ...], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "pcb_xy": [round(v, 5) for v in self.pcb_xy],
            "pcb_yaw_rad": round(self.pcb_yaw_rad, 5),
            "wipe_cradle_xy": [round(v, 5) for v in self.wipe_cradle_xy],
            "syringe_cradle_xy": [round(v, 5) for v in self.syringe_cradle_xy],
            "paste_condition": self.paste_condition.value,
            "dispense_pattern": self.dispense_pattern.value,
            "target_thickness_mm": round(self.target_thickness_mm, 4),
        }


@dataclass(frozen=True)
class PasteGridState:
    """Live 2D spatial field of old residue and fresh thermal paste thickness on the GPU die."""

    old_residue: tuple[tuple[float, ...], ...]
    fresh_thickness_mm: tuple[tuple[float, ...], ...]
    off_die_spill_mm: float = 0.0
    contaminated_cells: int = 0

    @property
    def mean_residue(self) -> float:
        vals = [v for row in self.old_residue for v in row]
        return float(sum(vals) / max(1, len(vals)))

    @property
    def max_residue(self) -> float:
        return float(max(v for row in self.old_residue for v in row))

    @property
    def total_fresh_mm(self) -> float:
        return float(sum(v for row in self.fresh_thickness_mm for v in row))

    def coverage_ratio(self, min_cell_thickness_mm: float) -> float:
        vals = [v for row in self.fresh_thickness_mm for v in row]
        covered = sum(1 for v in vals if v >= min_cell_thickness_mm)
        return float(covered / max(1, len(vals)))

    def covered_thickness_stats(self, min_cell_thickness_mm: float) -> tuple[float, float]:
        vals = [v for row in self.fresh_thickness_mm for v in row if v >= min_cell_thickness_mm]
        if not vals:
            return 0.0, 0.0
        mean_v = sum(vals) / len(vals)
        var_v = sum((v - mean_v) ** 2 for v in vals) / len(vals)
        return float(mean_v), float(math.sqrt(var_v))

    def to_dict(self) -> dict[str, Any]:
        return {
            "old_residue": [[round(float(v), 4) for v in row] for row in self.old_residue],
            "fresh_thickness_mm": [[round(float(v), 4) for v in row] for row in self.fresh_thickness_mm],
            "off_die_spill_mm": round(float(self.off_die_spill_mm), 4),
            "contaminated_cells": self.contaminated_cells,
        }


@dataclass(frozen=True)
class SafetyTelemetry:
    """Accumulated contact-force telemetry from Newton SensorContact."""

    peak_die_contact_force_n: float = 0.0
    peak_vrm_contact_force_n: float = 0.0
    peak_wipe_contact_force_n: float = 0.0

    def to_dict(self) -> dict[str, float]:
        return {
            "peak_die_contact_force_n": round(float(self.peak_die_contact_force_n), 4),
            "peak_vrm_contact_force_n": round(float(self.peak_vrm_contact_force_n), 4),
            "peak_wipe_contact_force_n": round(float(self.peak_wipe_contact_force_n), 4),
        }


@dataclass(frozen=True)
class GraspState:
    """Contact-verified grasp state for the single FR3 parallel-jaw gripper."""

    holding: str | None = None
    finger_force_n: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "holding": self.holding,
            "finger_force_n": round(float(self.finger_force_n), 4),
        }


@dataclass(frozen=True)
class DropEvent:
    """Single detected unintended mid-transit tool drop event."""

    step_index: int
    object_id: str
    drop_pos: tuple[float, float, float]
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_index": self.step_index,
            "object_id": self.object_id,
            "drop_pos": [round(float(v), 4) for v in self.drop_pos],
            "reason": self.reason,
        }


@dataclass(frozen=True)
class StageAudit:
    """Cumulative per-stage manipulation audit recorded across the episode."""

    wipe_tool_grasped: bool = False
    wipe_contact_verified: bool = False
    syringe_tool_grasped: bool = False
    dispense_active_verified: bool = False
    unintended_drops: tuple[DropEvent, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "wipe_tool_grasped": self.wipe_tool_grasped,
            "wipe_contact_verified": self.wipe_contact_verified,
            "syringe_tool_grasped": self.syringe_tool_grasped,
            "dispense_active_verified": self.dispense_active_verified,
            "unintended_drops": [d.to_dict() for d in self.unintended_drops],
        }


@dataclass(frozen=True)
class SceneSnapshot:
    """Read-only canonical snapshot of live Newton simulation state."""

    step_index: int
    sim_time_s: float
    episode: EpisodeSpec
    arm_q: tuple[float, ...]
    gripper_width: float
    tcp_pos: tuple[float, float, float]
    wipe_tool_pose: BodyPose
    syringe_tool_pose: BodyPose
    paste_grid: PasteGridState
    safety: SafetyTelemetry = SafetyTelemetry()
    grasp: GraspState = GraspState()
    stage_audit: StageAudit = StageAudit()

    def to_canonical_dict(self) -> dict[str, Any]:
        """Deterministic JSON-serializable state dict for SHA-256 replay verification."""
        return {
            "step_index": self.step_index,
            "sim_time_s": round(float(self.sim_time_s), 5),
            "episode": self.episode.to_dict(),
            "arm_q": [round(float(v), 4) for v in self.arm_q],
            "gripper_width": round(float(self.gripper_width), 4),
            "tcp_pos": [round(float(v), 4) for v in self.tcp_pos],
            "wipe_tool_pose": self.wipe_tool_pose.to_dict(),
            "syringe_tool_pose": self.syringe_tool_pose.to_dict(),
            "paste_grid": self.paste_grid.to_dict(),
            "safety": self.safety.to_dict(),
            "grasp": self.grasp.to_dict(),
            "stage_audit": self.stage_audit.to_dict(),
        }


def infer_task_phase(snapshot: SceneSnapshot) -> TaskPhase:
    """Infer current manipulation stage strictly from live physics state."""
    cov = snapshot.paste_grid.coverage_ratio(0.08)
    res = snapshot.paste_grid.mean_residue
    if cov >= 0.85 and snapshot.grasp.holding is None and snapshot.gripper_width >= 0.025:
        return TaskPhase.COMPLETE
    if snapshot.grasp.holding == "syringe_tool" or cov > 0.05:
        return TaskPhase.DISPENSE_FRESH_PASTE
    if res <= 0.12:
        if snapshot.grasp.holding == "wipe_tool":
            return TaskPhase.RETURN_WIPE_TOOL
        return TaskPhase.PICK_SYRINGE
    if snapshot.grasp.holding == "wipe_tool":
        return TaskPhase.WIPE_OLD_PASTE
    return TaskPhase.PICK_WIPE_TOOL


def _build_initial_residue(
    condition: PasteCondition,
    grid_size: int,
    rng: Any,
) -> tuple[tuple[float, ...], ...]:
    grid: list[tuple[float, ...]] = []
    center = 0.5 * (grid_size - 1)
    for r in range(grid_size):
        row: list[float] = []
        for c in range(grid_size):
            dist = math.hypot(r - center, c - center) / max(1.0, center)
            noise = float(rng.uniform(-0.08, 0.08))
            if condition == PasteCondition.DRIED_CRUST:
                val = 0.82 - 0.12 * dist + noise
            elif condition == PasteCondition.PUMP_OUT_RING:
                val = 0.35 + 0.55 * min(1.0, dist) + noise
            else:  # UNEVEN_CLUMPS
                clump = 0.5 + 0.4 * math.sin(1.4 * r + 0.9 * c)
                val = clump + noise
            row.append(round(max(0.20, min(1.0, val)), 4))
        grid.append(tuple(row))
    return tuple(grid)


def sample_episode_spec(seed: int, cfg: TaskCfg = TaskCfg()) -> EpisodeSpec:
    """Deterministically sample an EpisodeSpec from ``seed``."""
    seeded = SeededRNG(seed)
    pose_rng = seeded.generator("poses")
    paste_rng = seeded.generator("paste_field")

    r = cfg.randomization
    pcb_dx = float(pose_rng.uniform(-r.pcb_xy_jitter_m, r.pcb_xy_jitter_m))
    pcb_dy = float(pose_rng.uniform(-r.pcb_xy_jitter_m, r.pcb_xy_jitter_m))
    pcb_yaw = float(pose_rng.uniform(-r.pcb_yaw_jitter_rad, r.pcb_yaw_jitter_rad))
    pcb_xy = (cfg.workcell.gpu_pcb_xy[0] + pcb_dx, cfg.workcell.gpu_pcb_xy[1] + pcb_dy)

    w_dx = float(pose_rng.uniform(-r.cradle_xy_jitter_m, r.cradle_xy_jitter_m))
    w_dy = float(pose_rng.uniform(-r.cradle_xy_jitter_m, r.cradle_xy_jitter_m))
    wipe_cradle_xy = (cfg.workcell.wipe_cradle_xy[0] + w_dx, cfg.workcell.wipe_cradle_xy[1] + w_dy)

    s_dx = float(pose_rng.uniform(-r.cradle_xy_jitter_m, r.cradle_xy_jitter_m))
    s_dy = float(pose_rng.uniform(-r.cradle_xy_jitter_m, r.cradle_xy_jitter_m))
    syringe_cradle_xy = (cfg.workcell.syringe_cradle_xy[0] + s_dx, cfg.workcell.syringe_cradle_xy[1] + s_dy)

    paste_condition = seeded.choice(tuple(PasteCondition), "paste_condition")
    dispense_pattern = seeded.choice(tuple(DispensePattern), "dispense_pattern")
    target_thickness = float(paste_rng.uniform(0.18, 0.23))
    init_residue = _build_initial_residue(paste_condition, cfg.paste.grid_size, paste_rng)

    return EpisodeSpec(
        seed=seed,
        pcb_xy=pcb_xy,
        pcb_yaw_rad=pcb_yaw,
        die_top_z=GPU_PCB_SPEC.die_top_z,
        die_size_xy=(GPU_PCB_SPEC.die_size[0], GPU_PCB_SPEC.die_size[1]),
        wipe_cradle_xy=wipe_cradle_xy,
        syringe_cradle_xy=syringe_cradle_xy,
        cradle_top_z=cfg.workcell.cradle_height_m,
        paste_condition=paste_condition,
        dispense_pattern=dispense_pattern,
        target_thickness_mm=round(target_thickness, 4),
        initial_residue_grid=init_residue,
    )
