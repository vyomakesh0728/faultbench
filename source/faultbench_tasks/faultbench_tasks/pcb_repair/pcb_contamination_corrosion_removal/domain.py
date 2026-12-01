"""Domain dataclasses and deterministic episode sampling for PCB contamination & corrosion removal."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any

from faultbench.core.seeding import SeededRNG
from faultbench_tasks.pcb_repair._common import BodyPose
from faultbench_tasks.pcb_repair.pcb_contamination_corrosion_removal.cfg import TaskCfg


class ContaminationZone(str, Enum):
    """PCB region affected by contamination/corrosion."""

    NORTH_BANK = "north_bank"
    SOUTH_BANK = "south_bank"


class ContaminationType(str, Enum):
    """Chemical/corrosion residue class requiring IPA swab removal."""

    FLUX_RESIDUE = "flux_residue"
    ELECTROLYTE_CORROSION = "electrolyte_corrosion"
    OXIDE_SCALE = "oxide_scale"


_ZONE_LOCAL_XY: dict[ContaminationZone, tuple[float, float]] = {
    ContaminationZone.NORTH_BANK: (0.0, 0.022),
    ContaminationZone.SOUTH_BANK: (0.0, -0.022),
}


@dataclass(frozen=True)
class EpisodeSpec:
    """Immutable deterministic episode specification sampled from ``seed``."""

    seed: int
    pcb_xy: tuple[float, float]
    pcb_yaw_rad: float
    tool_dock_xy: tuple[float, float]
    zone: ContaminationZone
    contamination_type: ContaminationType
    zone_center_xy: tuple[float, float]
    grid_cell_xys: tuple[tuple[float, float], ...]

    def to_canonical_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "pcb_xy": [round(v, 5) for v in self.pcb_xy],
            "pcb_yaw_rad": round(self.pcb_yaw_rad, 5),
            "zone": self.zone.value,
            "contamination_type": self.contamination_type.value,
            "zone_center_xy": [round(v, 5) for v in self.zone_center_xy],
        }


@dataclass(frozen=True)
class CleaningTelemetry:
    """Contact force and surface residue telemetry."""

    cell_residues: tuple[float, ...]
    peak_wipe_force_n: float = 0.0
    peak_smd_contact_force_n: float = 0.0

    @property
    def mean_residue_ratio(self) -> float:
        return float(sum(self.cell_residues) / max(1, len(self.cell_residues)))

    def to_canonical_dict(self) -> dict[str, Any]:
        return {
            "cell_residues": [round(v, 4) for v in self.cell_residues],
            "mean_residue_ratio": round(self.mean_residue_ratio, 4),
            "peak_wipe_force_n": round(self.peak_wipe_force_n, 4),
            "peak_smd_contact_force_n": round(self.peak_smd_contact_force_n, 4),
        }


@dataclass(frozen=True)
class SceneSnapshot:
    """Read-only live simulation snapshot for PCB contamination & corrosion removal."""

    step_index: int
    sim_time_s: float
    episode: EpisodeSpec
    arm_q: tuple[float, ...]
    gripper_width: float
    tcp_pos: tuple[float, float, float]
    swab_pose: BodyPose
    debris_pose: BodyPose
    tool_grasped_ever: bool
    unintended_drops: int
    cleaning: CleaningTelemetry

    def to_canonical_dict(self) -> dict[str, Any]:
        return {
            "step_index": self.step_index,
            "sim_time_s": round(self.sim_time_s, 6),
            "episode": self.episode.to_canonical_dict(),
            "arm_q": [round(v, 5) for v in self.arm_q],
            "gripper_width": round(self.gripper_width, 5),
            "tcp_pos": [round(v, 5) for v in self.tcp_pos],
            "swab_pose": self.swab_pose.to_canonical_dict(),
            "debris_pose": self.debris_pose.to_canonical_dict(),
            "tool_grasped_ever": self.tool_grasped_ever,
            "unintended_drops": self.unintended_drops,
            "cleaning": self.cleaning.to_canonical_dict(),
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
    """Deterministically sample a PCB contamination & corrosion removal episode."""
    srng = SeededRNG(seed)
    rng = srng.generator("pose")

    px = cfg.workcell.pcb_xy[0] + float(rng.uniform(-cfg.randomization.pcb_xy_jitter_m, cfg.randomization.pcb_xy_jitter_m))
    py = cfg.workcell.pcb_xy[1] + float(rng.uniform(-cfg.randomization.pcb_xy_jitter_m, cfg.randomization.pcb_xy_jitter_m))
    pyaw = float(rng.uniform(-cfg.randomization.pcb_yaw_jitter_rad, cfg.randomization.pcb_yaw_jitter_rad))

    dx = cfg.workcell.tool_dock_xy[0] + float(rng.uniform(-cfg.randomization.dock_xy_jitter_m, cfg.randomization.dock_xy_jitter_m))
    dy = cfg.workcell.tool_dock_xy[1] + float(rng.uniform(-cfg.randomization.dock_xy_jitter_m, cfg.randomization.dock_xy_jitter_m))

    zone = srng.choice(tuple(ContaminationZone), "zone")
    ctype = srng.choice(tuple(ContaminationType), "ctype")

    z_local = _ZONE_LOCAL_XY[zone]
    z_world = _local_to_world((px, py), pyaw, z_local)

    # 3x3 residue grid across the contaminated zone
    cells: list[tuple[float, float]] = []
    for ix in (-0.015, 0.0, 0.015):
        for iy in (-0.012, 0.0, 0.012):
            cells.append(_local_to_world((px, py), pyaw, (z_local[0] + ix, z_local[1] + iy)))

    return EpisodeSpec(
        seed=seed,
        pcb_xy=(px, py),
        pcb_yaw_rad=pyaw,
        tool_dock_xy=(dx, dy),
        zone=zone,
        contamination_type=ctype,
        zone_center_xy=z_world,
        grid_cell_xys=tuple(cells),
    )
