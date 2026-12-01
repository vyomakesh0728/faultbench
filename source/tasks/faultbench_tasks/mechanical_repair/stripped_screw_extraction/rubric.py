"""Pure deterministic verification rubric for Task #9: Stripped Screw Extraction."""

from __future__ import annotations

import math

from faultbench.core.types import RubricCriterion, RubricReport
from faultbench_tasks.mechanical_repair.stripped_screw_extraction.cfg import RubricCfg
from faultbench_tasks.mechanical_repair.stripped_screw_extraction.domain import (
    EpisodeSpec,
    SceneSnapshot,
)


def evaluate_rubric(
    snapshot: SceneSnapshot,
    episode: EpisodeSpec,
    cfg: RubricCfg,
) -> RubricReport:
    """Deterministically verify fastener removal, tool selection, and thread/PCB integrity."""
    tel = snapshot.telemetry
    sx, sy = episode.target_site.world_xy
    tx, ty = episode.scrap_tray_xy
    screw_x, screw_y, _screw_z = snapshot.screw_pose.pos

    standoff_clearance = math.hypot(screw_x - sx, screw_y - sy)
    scrap_dist = math.hypot(screw_x - tx, screw_y - ty)

    criteria = (
        RubricCriterion(
            name="correct_tool_selected",
            passed=bool(tel.correct_tool_used and tel.extractor_engaged_steps >= cfg.min_engagement_steps),
            value=float(tel.extractor_engaged_steps),
            threshold=f"extractor_used & steps>={cfg.min_engagement_steps}",
            detail=(
                f"correct_tool_used={tel.correct_tool_used}, "
                f"engaged_steps={tel.extractor_engaged_steps}, wrong_attempts={tel.wrong_tool_attempts}"
            ),
        ),
        RubricCriterion(
            name="fastener_unthreaded",
            passed=tel.extraction_progress >= cfg.min_extraction_progress,
            value=float(tel.extraction_progress),
            threshold=f">={cfg.min_extraction_progress:.2f}",
            detail=f"extraction_progress={tel.extraction_progress:.3f}",
        ),
        RubricCriterion(
            name="fastener_removed",
            passed=(
                standoff_clearance >= cfg.min_standoff_clearance_m
                and scrap_dist <= cfg.max_scrap_tray_dist_m
                and not snapshot.holding_screw
            ),
            value=float(scrap_dist),
            threshold=f"clearance>={cfg.min_standoff_clearance_m:.3f}m & scrap_dist<={cfg.max_scrap_tray_dist_m:.3f}m",
            detail=(
                f"standoff_clearance={standoff_clearance:.4f}m, "
                f"scrap_dist={scrap_dist:.4f}m, holding={snapshot.holding_screw}"
            ),
        ),
        RubricCriterion(
            name="threads_intact",
            passed=(not tel.thread_damaged) and (tel.peak_standoff_force_n <= cfg.max_thread_damage_force_n),
            value=float(tel.peak_standoff_force_n),
            threshold=f"<={cfg.max_thread_damage_force_n:.1f}N & intact",
            detail=f"peak_standoff_force={tel.peak_standoff_force_n:.2f}N, thread_damaged={tel.thread_damaged}",
        ),
        RubricCriterion(
            name="pcb_intact",
            passed=tel.peak_pcb_contact_force_n <= cfg.max_pcb_contact_force_n,
            value=float(tel.peak_pcb_contact_force_n),
            threshold=f"<={cfg.max_pcb_contact_force_n:.1f}N",
            detail=f"peak_pcb_contact_force={tel.peak_pcb_contact_force_n:.2f}N",
        ),
    )

    passed_count = sum(1 for c in criteria if c.passed)
    failure_reasons = tuple(c.name for c in criteria if not c.passed)
    return RubricReport(
        passed=(len(failure_reasons) == 0),
        score=passed_count / len(criteria),
        criteria=criteria,
        failure_reasons=failure_reasons,
    )
