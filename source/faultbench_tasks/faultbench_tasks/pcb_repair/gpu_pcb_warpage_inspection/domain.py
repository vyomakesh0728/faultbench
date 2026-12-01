"""Domain dataclasses and deterministic episode sampling for GPU PCB warpage inspection."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any

from faultbench.core.seeding import SeededRNG
from faultbench_tasks.pcb_repair._common import BodyPose
from faultbench_tasks.pcb_repair.gpu_pcb_warpage_inspection.cfg import TaskCfg


class WarpageDefectLabel(str, Enum):
    """GPU PCB warpage metrology defect classification labels."""

    FLAT_PASS = "flat_pass"
    BOW_DEFECT = "bow_defect"
    TWIST_DEFECT = "twist_defect"
    SADDLE_DEFECT = "saddle_defect"


LABEL_COLORS: dict[WarpageDefectLabel, list[float]] = {
    WarpageDefectLabel.FLAT_PASS: [0.22, 0.72, 0.34],
    WarpageDefectLabel.BOW_DEFECT: [0.88, 0.62, 0.16],
    WarpageDefectLabel.TWIST_DEFECT: [0.85, 0.28, 0.24],
    WarpageDefectLabel.SADDLE_DEFECT: [0.58, 0.30, 0.82],
}


@dataclass(frozen=True)
class MetrologyTileSpec:
    """One tile in the 3x3 GPU PCB warpage deformation grid."""

    tile_idx: int
    u: float  # normalized [-1, 0, 1] along PCB local X
    v: float  # normalized [-1, 0, 1] along PCB local Y
    world_xy: tuple[float, float]
    true_dz_m: float
    surface_z_m: float


@dataclass(frozen=True)
class EpisodeSpec:
    """Immutable deterministic episode specification sampled from ``seed``."""

    seed: int
    pcb_xy: tuple[float, float]
    pcb_yaw_rad: float
    scanner_dock_xy: tuple[float, float]
    marker_start_xy: tuple[float, float]
    true_label: WarpageDefectLabel
    warpage_amplitude_mm: float
    tiles: tuple[MetrologyTileSpec, ...]
    label_pad_xys: tuple[tuple[WarpageDefectLabel, tuple[float, float]], ...]

    def pad_xy_for_label(self, label: WarpageDefectLabel) -> tuple[float, float]:
        for lbl, xy in self.label_pad_xys:
            if lbl == label:
                return xy
        raise KeyError(label)

    def to_canonical_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "pcb_xy": [round(v, 5) for v in self.pcb_xy],
            "pcb_yaw_rad": round(self.pcb_yaw_rad, 5),
            "true_label": self.true_label.value,
            "warpage_amplitude_mm": round(self.warpage_amplitude_mm, 4),
        }


@dataclass(frozen=True)
class MetrologyTelemetry:
    """Observed deformation map and contact safety telemetry."""

    measured_dz_mm: tuple[float | None, ...]
    peak_pcb_contact_force_n: float = 0.0

    @property
    def scanned_count(self) -> int:
        return sum(1 for v in self.measured_dz_mm if v is not None)

    @property
    def coverage_ratio(self) -> float:
        return float(self.scanned_count / max(1, len(self.measured_dz_mm)))

    def to_canonical_dict(self) -> dict[str, Any]:
        return {
            "measured_dz_mm": [None if v is None else round(v, 4) for v in self.measured_dz_mm],
            "coverage_ratio": round(self.coverage_ratio, 4),
            "peak_pcb_contact_force_n": round(self.peak_pcb_contact_force_n, 4),
        }


@dataclass(frozen=True)
class SceneSnapshot:
    """Read-only live simulation snapshot for GPU PCB warpage inspection."""

    step_index: int
    sim_time_s: float
    episode: EpisodeSpec
    arm_q: tuple[float, ...]
    gripper_width: float
    tcp_pos: tuple[float, float, float]
    scanner_pose: BodyPose
    marker_pose: BodyPose
    scanner_grasped: bool
    marker_grasped: bool
    unintended_drops: int
    metrology: MetrologyTelemetry

    def to_canonical_dict(self) -> dict[str, Any]:
        return {
            "step_index": self.step_index,
            "sim_time_s": round(self.sim_time_s, 6),
            "episode": self.episode.to_canonical_dict(),
            "arm_q": [round(v, 5) for v in self.arm_q],
            "gripper_width": round(self.gripper_width, 5),
            "tcp_pos": [round(v, 5) for v in self.tcp_pos],
            "scanner_pose": self.scanner_pose.to_canonical_dict(),
            "marker_pose": self.marker_pose.to_canonical_dict(),
            "scanner_grasped": self.scanner_grasped,
            "marker_grasped": self.marker_grasped,
            "unintended_drops": self.unintended_drops,
            "metrology": self.metrology.to_canonical_dict(),
        }


def classify_deformation_map(measured_dz_mm: tuple[float | None, ...]) -> WarpageDefectLabel:
    """Pure deterministic classifier mapping a 3x3 deformation grid (row-major u in -1..1, v in -1..1) to a label."""
    if any(v is None for v in measured_dz_mm) or len(measured_dz_mm) != 9:
        return WarpageDefectLabel.FLAT_PASS
    vals = [float(v) for v in measured_dz_mm]  # type: ignore[arg-type]
    span = max(vals) - min(vals)
    if span < 0.8:
        return WarpageDefectLabel.FLAT_PASS

    # Basis templates on 3x3 (u in [-1, 0, 1], v in [-1, 0, 1])
    coords = [(u, v) for u in (-1.0, 0.0, 1.0) for v in (-1.0, 0.0, 1.0)]
    bow_t = [1.0 - u * u for u, _ in coords]
    twist_t = [u * v for u, v in coords]
    saddle_t = [u * u - v * v for u, v in coords]

    def _corr(a: list[float], b: list[float]) -> float:
        ma = sum(a) / len(a)
        mb = sum(b) / len(b)
        da = [x - ma for x in a]
        db = [y - mb for y in b]
        num = sum(x * y for x, y in zip(da, db))
        den = math.sqrt(sum(x * x for x in da) * sum(y * y for y in db))
        return abs(num / den) if den > 1e-9 else 0.0

    scores = {
        WarpageDefectLabel.BOW_DEFECT: _corr(vals, bow_t),
        WarpageDefectLabel.TWIST_DEFECT: _corr(vals, twist_t),
        WarpageDefectLabel.SADDLE_DEFECT: _corr(vals, saddle_t),
    }
    return max(scores, key=lambda k: scores[k])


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
    """Deterministically sample a GPU PCB warpage inspection episode."""
    srng = SeededRNG(seed)
    rng = srng.generator("pose")

    px = cfg.workcell.pcb_xy[0] + float(rng.uniform(-cfg.randomization.pcb_xy_jitter_m, cfg.randomization.pcb_xy_jitter_m))
    py = cfg.workcell.pcb_xy[1] + float(rng.uniform(-cfg.randomization.pcb_xy_jitter_m, cfg.randomization.pcb_xy_jitter_m))
    pyaw = float(rng.uniform(-cfg.randomization.pcb_yaw_jitter_rad, cfg.randomization.pcb_yaw_jitter_rad))

    true_label = srng.choice(tuple(WarpageDefectLabel), "defect_label")
    amp_mm = 0.08 if true_label == WarpageDefectLabel.FLAT_PASS else float(srng.generator("amp").uniform(2.0, 3.2))

    tiles: list[MetrologyTileSpec] = []
    idx = 0
    for u in (-1.0, 0.0, 1.0):
        for v in (-1.0, 0.0, 1.0):
            lx = u * 0.036
            ly = v * 0.026
            wxy = _local_to_world((px, py), pyaw, (lx, ly))
            if true_label == WarpageDefectLabel.FLAT_PASS:
                dz_mm = amp_mm * 0.25 * (u + v)
            elif true_label == WarpageDefectLabel.BOW_DEFECT:
                dz_mm = amp_mm * (1.0 - u * u)
            elif true_label == WarpageDefectLabel.TWIST_DEFECT:
                dz_mm = amp_mm * (u * v)
            else:
                dz_mm = amp_mm * (u * u - v * v)
            dz_m = dz_mm * 1.0e-3
            tiles.append(
                MetrologyTileSpec(
                    tile_idx=idx,
                    u=u,
                    v=v,
                    world_xy=wxy,
                    true_dz_m=dz_m,
                    surface_z_m=cfg.workcell.nominal_pcb_top_z + dz_m,
                )
            )
            idx += 1

    cx, cy = cfg.workcell.class_station_xy
    labels = tuple(WarpageDefectLabel)
    label_pads = tuple(
        (lbl, (cx + (i - 1.5) * 0.044, cy))
        for i, lbl in enumerate(labels)
    )
    return EpisodeSpec(
        seed=seed,
        pcb_xy=(px, py),
        pcb_yaw_rad=pyaw,
        scanner_dock_xy=cfg.workcell.scanner_dock_xy,
        marker_start_xy=cfg.workcell.marker_start_xy,
        true_label=true_label,
        warpage_amplitude_mm=amp_mm,
        tiles=tuple(tiles),
        label_pad_xys=label_pads,
    )
