"""Pure deterministic rubric verifier for Task #7: motherboard trace damage repair."""

from __future__ import annotations

import math

from faultbench.core.types import RubricCriterion, RubricReport
from faultbench_tasks.pcb_repair.motherboard_trace_damage_repair.cfg import RubricCfg
from faultbench_tasks.pcb_repair.motherboard_trace_damage_repair.domain import (
    EpisodeSpec,
    SceneSnapshot,
)


def evaluate_rubric(
    snapshot: SceneSnapshot,
    episode: EpisodeSpec,
    cfg: RubricCfg = RubricCfg(),
) -> RubricReport:
    """Deterministically verify trace continuity, zero shorts, controlled contact, and stage integrity."""
    tr = snapshot.trace
    continuity = tr.continuity_ratio
    continuity_ok = continuity >= cfg.min_continuity_ratio

    no_shorts_ok = (
        tr.short_circuit_count == 0
        and tr.peak_rail_contact_force_n <= cfg.max_rail_contact_force_n
    )

    contact_ok = cfg.min_trace_force_n <= tr.peak_trace_force_n <= cfg.max_safe_trace_force_n

    dock_dist = math.hypot(
        snapshot.pen_pose.pos[0] - episode.tool_dock_xy[0],
        snapshot.pen_pose.pos[1] - episode.tool_dock_xy[1],
    )
    released_ok = snapshot.gripper_width >= 0.022
    stage_ok = (
        snapshot.tool_grasped_ever
        and snapshot.unintended_drops == 0
        and dock_dist <= cfg.max_tool_dock_dist_m
        and released_ok
    )

    criteria = (
        RubricCriterion(
            name="continuity_restored",
            passed=continuity_ok,
            value=round(continuity, 5),
            threshold=f">= {cfg.min_continuity_ratio:.2f}",
            detail=f"bridged={sum(tr.nodes_bridged)}/{len(tr.nodes_bridged)} ({continuity * 100:.0f}%)",
        ),
        RubricCriterion(
            name="no_shorts",
            passed=no_shorts_ok,
            value=float(tr.short_circuit_count),
            threshold=f"shorts == 0 & rail_f <= {cfg.max_rail_contact_force_n:.1f} N",
            detail=f"shorts={tr.short_circuit_count}, rail_f={tr.peak_rail_contact_force_n:.3f} N",
        ),
        RubricCriterion(
            name="controlled_tool_contact",
            passed=contact_ok,
            value=round(tr.peak_trace_force_n, 4),
            threshold=f"[{cfg.min_trace_force_n:.2f}, {cfg.max_safe_trace_force_n:.1f}] N",
            detail=f"peak_trace_force={tr.peak_trace_force_n:.3f} N",
        ),
        RubricCriterion(
            name="stage_integrity",
            passed=stage_ok,
            value=round(dock_dist, 5),
            threshold=f"grasped, 0 drops, dock <= {cfg.max_tool_dock_dist_m * 1000:.0f} mm",
            detail=(
                f"grasped={snapshot.tool_grasped_ever}, drops={snapshot.unintended_drops}, "
                f"dock_dist={dock_dist * 1000:.1f} mm, released={released_ok}"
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
