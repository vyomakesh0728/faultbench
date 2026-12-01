"""Domain types, deterministic episode sampling, and phase inference for Task #15."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

from faultbench.core.seeding import SeededRNG
from faultbench_tasks.liquid_cooling._common import BodyPose, local_to_world_xy
from faultbench_tasks.liquid_cooling.coolant_leak_detection_isolation.cfg import TaskCfg


class CoolingBranch(str, Enum):
    """Three parallel server liquid cooling manifold branches."""

    BRANCH_A = "branch_a"
    BRANCH_B = "branch_b"
    BRANCH_C = "branch_c"

    @property
    def local_y_m(self) -> float:
        return {
            CoolingBranch.BRANCH_A: -0.092,
            CoolingBranch.BRANCH_B: 0.000,
            CoolingBranch.BRANCH_C: 0.092,
        }[self]


class LeakSeverity(str, Enum):
    """Seeded leak severity classes."""

    DRIP = "drip"
    SEEP = "seep"
    SPRAY = "spray"

    @property
    def leak_rate_ml_per_s(self) -> float:
        return {
            LeakSeverity.DRIP: 4.5,
            LeakSeverity.SEEP: 8.0,
            LeakSeverity.SPRAY: 14.0,
        }[self]


class TaskPhase(str, Enum):
    """Logical execution phases for HUD & phase camera selection."""

    PICK_PROBE = "pick_probe"
    SCAN_BRANCHES = "scan_branches"
    DOCK_PROBE = "dock_probe"
    ISOLATE_VALVE = "isolate_valve"
    COMPLETE = "complete"


@dataclass(frozen=True)
class BranchGeometry:
    """World-frame coordinates for one cooling branch's fitting and isolation valve."""

    branch: CoolingBranch
    fitting_world_xy: tuple[float, float]
    fitting_z: float
    valve_world_xy: tuple[float, float]
    valve_z: float


@dataclass(frozen=True)
class EpisodeSpec:
    """Complete deterministic episode specification sampled from ``seed``."""

    seed: int
    manifold_xy: tuple[float, float]
    manifold_yaw_rad: float
    probe_dock_xy: tuple[float, float]
    branches: tuple[BranchGeometry, ...]
    leaking_branch: CoolingBranch
    leak_severity: LeakSeverity

    def branch_geom(self, branch: CoolingBranch) -> BranchGeometry:
        for b in self.branches:
            if b.branch == branch:
                return b
        raise KeyError(f"Unknown branch: {branch}")

    def to_canonical_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "manifold_xy": [round(v, 5) for v in self.manifold_xy],
            "manifold_yaw_rad": round(self.manifold_yaw_rad, 5),
            "leaking_branch": self.leaking_branch.value,
            "leak_severity": self.leak_severity.value,
        }


@dataclass(frozen=True)
class LeakTelemetry:
    """Accumulated sensor scan, valve state, pressure stability, and safety telemetry."""

    peak_electronics_force_n: float = 0.0
    valve_angles_rad: tuple[float, float, float] = (0.0, 0.0, 0.0)
    branch_sensor_peaks: tuple[float, float, float] = (0.0, 0.0, 0.0)
    current_sensor_signal: float = 0.0
    detected_branch: str | None = None
    loop_pressure_kpa: float = 128.0
    active_leak_rate_ml_per_s: float = 8.0

    def angle_for(self, branch: CoolingBranch) -> float:
        idx = (CoolingBranch.BRANCH_A, CoolingBranch.BRANCH_B, CoolingBranch.BRANCH_C).index(branch)
        return float(self.valve_angles_rad[idx])

    def to_canonical_dict(self) -> dict[str, Any]:
        return {
            "peak_electronics_force_n": round(self.peak_electronics_force_n, 4),
            "valve_angles_rad": [round(v, 4) for v in self.valve_angles_rad],
            "branch_sensor_peaks": [round(v, 4) for v in self.branch_sensor_peaks],
            "current_sensor_signal": round(self.current_sensor_signal, 4),
            "detected_branch": self.detected_branch,
            "loop_pressure_kpa": round(self.loop_pressure_kpa, 2),
            "active_leak_rate_ml_per_s": round(self.active_leak_rate_ml_per_s, 3),
        }


@dataclass(frozen=True)
class SceneSnapshot:
    """Read-only snapshot of live Newton simulation state for Task #15."""

    step_index: int
    sim_time_s: float
    episode: EpisodeSpec
    probe_pose: BodyPose
    arm_q: tuple[float, ...]
    gripper_width: float
    tcp_pos: tuple[float, float, float]
    telemetry: LeakTelemetry

    def to_canonical_dict(self) -> dict[str, Any]:
        return {
            "step": self.step_index,
            "t": round(self.sim_time_s, 5),
            "ep": self.episode.to_canonical_dict(),
            "probe": self.probe_pose.to_canonical_dict(),
            "q": [round(v, 5) for v in self.arm_q],
            "g": round(self.gripper_width, 5),
            "tel": self.telemetry.to_canonical_dict(),
        }


def sample_episode_spec(seed: int, cfg: TaskCfg) -> EpisodeSpec:
    """Deterministically sample a seeded Task #15 episode."""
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

    leaking_branch = rng.choice(tuple(CoolingBranch), namespace="leaking_branch")
    leak_severity = rng.choice(tuple(LeakSeverity), namespace="leak_severity")

    branches: list[BranchGeometry] = []
    for br in CoolingBranch:
        fit_xy = local_to_world_xy((mx, my), myaw, -0.055, br.local_y_m)
        val_xy = local_to_world_xy((mx, my), myaw, 0.025, br.local_y_m)
        branches.append(
            BranchGeometry(
                branch=br,
                fitting_world_xy=fit_xy,
                fitting_z=cfg.workcell.manifold_top_z + 0.008,
                valve_world_xy=val_xy,
                valve_z=cfg.workcell.manifold_top_z + 0.020,
            )
        )

    return EpisodeSpec(
        seed=seed,
        manifold_xy=(mx, my),
        manifold_yaw_rad=myaw,
        probe_dock_xy=cfg.workcell.probe_dock_xy,
        branches=tuple(branches),
        leaking_branch=leaking_branch,
        leak_severity=leak_severity,
    )


def infer_task_phase(snapshot: SceneSnapshot) -> TaskPhase:
    """Infer current logical phase purely from live physics state."""
    ep = snapshot.episode
    tel = snapshot.telemetry
    if tel.detected_branch is None:
        if snapshot.probe_pose.pos[2] < 0.055:
            return TaskPhase.PICK_PROBE
        return TaskPhase.SCAN_BRANCHES

    if tel.angle_for(ep.leaking_branch) >= 1.10:
        return TaskPhase.COMPLETE

    if snapshot.probe_pose.pos[2] > 0.055:
        return TaskPhase.DOCK_PROBE

    return TaskPhase.ISOLATE_VALVE
