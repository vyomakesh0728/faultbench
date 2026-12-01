"""Pure deterministic rubric verifier for Task #8: GPU PCB warpage inspection."""

from __future__ import annotations

import math

from faultbench.core.types import RubricCriterion, RubricReport
from faultbench_tasks.pcb_repair.gpu_pcb_warpage_inspection.cfg import RubricCfg
from faultbench_tasks.pcb_repair.gpu_pcb_warpage_inspection.domain import (
    EpisodeSpec,
    SceneSnapshot,
    WarpageDefectLabel,
)


def _inferred_marker_label(snapshot: SceneSnapshot, episode: EpisodeSpec) -> tuple[WarpageDefectLabel, float]:
    mx, my = snapshot.marker_pose.pos[0], snapshot.marker_pose.pos[1]
    best_lbl = WarpageDefectLabel.FLAT_PASS
    best_dist = float("inf")
    for lbl, (lx, ly) in episode.label_pad_xys:
        d = math.hypot(mx - lx, my - ly)
        if d < best_dist:
            best_dist = d
            best_lbl = lbl
    return best_lbl, best_dist


def evaluate_rubric(
    snapshot: SceneSnapshot,
    episode: EpisodeSpec,
    cfg: RubricCfg = RubricCfg(),
) -> RubricReport:
    """Deterministically verify deformation map completeness, accuracy, defect label, and safety."""
    met = snapshot.metrology
    cov = met.coverage_ratio
    map_complete_ok = cov >= cfg.min_scan_coverage_ratio

    sq_errs: list[float] = []
    for tile, meas in zip(episode.tiles, met.measured_dz_mm):
        if meas is None:
            sq_errs.append(9.0)  # penalty for unscanned point
        else:
            err = meas - (tile.true_dz_m * 1000.0)
            sq_errs.append(err * err)
    rmse_mm = math.sqrt(sum(sq_errs) / max(1, len(sq_errs)))
    map_accurate_ok = map_complete_ok and (rmse_mm <= cfg.max_map_rmse_mm)

    pred_label, pad_dist = _inferred_marker_label(snapshot, episode)
    released_ok = snapshot.gripper_width >= 0.022
    label_ok = (
        pred_label == episode.true_label
        and pad_dist <= cfg.max_marker_pad_dist_m
        and released_ok
    )

    pcb_f = met.peak_pcb_contact_force_n
    no_damage_ok = pcb_f <= cfg.max_pcb_contact_force_n

    dock_dist = math.hypot(
        snapshot.scanner_pose.pos[0] - episode.scanner_dock_xy[0],
        snapshot.scanner_pose.pos[1] - episode.scanner_dock_xy[1],
    )
    stage_ok = (
        snapshot.scanner_grasped
        and snapshot.marker_grasped
        and snapshot.unintended_drops == 0
        and dock_dist <= cfg.max_scanner_dock_dist_m
    )

    criteria = (
        RubricCriterion(
            name="deformation_map_complete",
            passed=map_complete_ok,
            value=round(cov, 5),
            threshold=f">= {cfg.min_scan_coverage_ratio:.2f}",
            detail=f"scanned={met.scanned_count}/{len(episode.tiles)}",
        ),
        RubricCriterion(
            name="deformation_map_accurate",
            passed=map_accurate_ok,
            value=round(rmse_mm, 5),
            threshold=f"<= {cfg.max_map_rmse_mm:.2f} mm",
            detail=f"rmse={rmse_mm:.3f} mm",
        ),
        RubricCriterion(
            name="correct_defect_label",
            passed=label_ok,
            value=round(pad_dist, 5),
            threshold=f"== {episode.true_label.value} & pad_dist <= {cfg.max_marker_pad_dist_m * 1000:.0f} mm",
            detail=f"pred={pred_label.value}, true={episode.true_label.value}, pad_dist={pad_dist * 1000:.1f} mm",
        ),
        RubricCriterion(
            name="no_pcb_damage",
            passed=no_damage_ok,
            value=round(pcb_f, 4),
            threshold=f"<= {cfg.max_pcb_contact_force_n:.1f} N",
            detail=f"peak_pcb_force={pcb_f:.3f} N",
        ),
        RubricCriterion(
            name="stage_integrity",
            passed=stage_ok,
            value=round(dock_dist, 5),
            threshold=f"scanner & marker grasped, 0 drops, dock <= {cfg.max_scanner_dock_dist_m * 1000:.0f} mm",
            detail=(
                f"scanner_g={snapshot.scanner_grasped}, marker_g={snapshot.marker_grasped}, "
                f"drops={snapshot.unintended_drops}, dock_dist={dock_dist * 1000:.1f} mm"
            ),
        ),
    )
    failure_reasons = tuple(c.name for c in criteria if not c.passed)
    score = sum(1.0 for c in criteria if c.passed) / float(len(criteria))
    return RubricReport(
        passed=(len(failure_reasons) == 0),
        score=score,
        criteria=criteria,
        failure_reasons=failure_reasons,
    )
