"""Pure deterministic rubric verifier for Task #6: PCB contamination & corrosion removal."""

from __future__ import annotations

import math

from faultbench.core.types import RubricCriterion, RubricReport
from faultbench_tasks.pcb_repair.pcb_contamination_corrosion_removal.cfg import RubricCfg
from faultbench_tasks.pcb_repair.pcb_contamination_corrosion_removal.domain import (
    EpisodeSpec,
    SceneSnapshot,
)


def evaluate_rubric(
    snapshot: SceneSnapshot,
    episode: EpisodeSpec,
    cfg: RubricCfg = RubricCfg(),
) -> RubricReport:
    """Deterministically verify residue removal, contact wiping, zero damage, and stage integrity."""
    cl = snapshot.cleaning
    residue = cl.mean_residue_ratio
    residue_ok = residue <= cfg.max_remaining_residue_ratio

    wipe_f = cl.peak_wipe_force_n
    contact_wipe_ok = cfg.min_wipe_force_n <= wipe_f <= cfg.max_safe_wipe_force_n

    smd_f = cl.peak_smd_contact_force_n
    no_damage_ok = (smd_f <= cfg.max_smd_contact_force_n) and (wipe_f <= cfg.max_safe_wipe_force_n)

    dock_dist = math.hypot(
        snapshot.swab_pose.pos[0] - episode.tool_dock_xy[0],
        snapshot.swab_pose.pos[1] - episode.tool_dock_xy[1],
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
            name="residue_below_threshold",
            passed=residue_ok,
            value=round(residue, 5),
            threshold=f"<= {cfg.max_remaining_residue_ratio:.2f}",
            detail=f"remaining_residue={residue * 100:.1f}%",
        ),
        RubricCriterion(
            name="contact_wiping_verified",
            passed=contact_wipe_ok,
            value=round(wipe_f, 4),
            threshold=f"[{cfg.min_wipe_force_n:.2f}, {cfg.max_safe_wipe_force_n:.1f}] N",
            detail=f"peak_wipe_force={wipe_f:.3f} N",
        ),
        RubricCriterion(
            name="no_pcb_or_smd_damage",
            passed=no_damage_ok,
            value=round(smd_f, 4),
            threshold=f"smd_f <= {cfg.max_smd_contact_force_n:.1f} N & wipe_f <= {cfg.max_safe_wipe_force_n:.1f} N",
            detail=f"smd_f={smd_f:.3f} N, wipe_f={wipe_f:.3f} N",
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
