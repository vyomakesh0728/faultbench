"""Pure deterministic rubric verifier for Task #4: bent CPU socket pin restoration."""

from __future__ import annotations

import math

from faultbench.core.types import RubricCriterion, RubricReport
from faultbench_tasks.pcb_repair.bent_cpu_socket_pin_restoration.cfg import RubricCfg
from faultbench_tasks.pcb_repair.bent_cpu_socket_pin_restoration.domain import (
    EpisodeSpec,
    SceneSnapshot,
)


def evaluate_rubric(
    snapshot: SceneSnapshot,
    episode: EpisodeSpec,
    cfg: RubricCfg = RubricCfg(),
) -> RubricReport:
    """Deterministically verify pin geometry, continuity, force safety, and stage integrity."""
    angle_err = abs(snapshot.bent_pin_angle_rad)
    geometry_ok = (angle_err <= cfg.max_pin_angle_err_rad) and (not snapshot.safety.pin_fractured)

    bx, by = episode.bent_pin_base_xy
    expected_tip_z = episode.pin_base_z + episode.pin_length_m
    tx, ty, tz = snapshot.bent_pin_tip_pos
    tip_xy_err = math.hypot(tx - bx, ty - by)
    tip_z_err = abs(tz - expected_tip_z)
    continuity_ok = (
        tip_xy_err <= cfg.max_tip_xy_err_m
        and tip_z_err <= cfg.max_tip_z_err_m
        and not snapshot.safety.pin_fractured
    )

    peak_pin_f = snapshot.safety.peak_pin_contact_force_n
    force_ok = (
        cfg.min_straighten_force_n <= peak_pin_f <= cfg.max_safe_pin_force_n
        and not snapshot.safety.pin_fractured
    )

    peak_nb_f = snapshot.safety.peak_neighbor_contact_force_n
    peak_smd_f = snapshot.safety.peak_smd_contact_force_n
    no_damage_ok = (
        peak_nb_f <= cfg.max_neighbor_contact_force_n
        and peak_smd_f <= cfg.max_smd_contact_force_n
    )

    dock_dist = math.hypot(
        snapshot.tool_pose.pos[0] - episode.tool_dock_xy[0],
        snapshot.tool_pose.pos[1] - episode.tool_dock_xy[1],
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
            name="pin_geometry_restored",
            passed=geometry_ok,
            value=round(angle_err, 5),
            threshold=f"<= {cfg.max_pin_angle_err_rad:.3f} rad & intact",
            detail=f"pin_angle={math.degrees(angle_err):.2f} deg, fractured={snapshot.safety.pin_fractured}",
        ),
        RubricCriterion(
            name="continuity_restored",
            passed=continuity_ok,
            value=round(tip_xy_err, 5),
            threshold=f"tip_xy <= {cfg.max_tip_xy_err_m * 1000:.1f} mm, tip_z <= {cfg.max_tip_z_err_m * 1000:.1f} mm",
            detail=f"tip_xy_err={tip_xy_err * 1000:.2f} mm, tip_z_err={tip_z_err * 1000:.2f} mm",
        ),
        RubricCriterion(
            name="force_control_safe",
            passed=force_ok,
            value=round(peak_pin_f, 4),
            threshold=f"[{cfg.min_straighten_force_n:.2f}, {cfg.max_safe_pin_force_n:.1f}] N",
            detail=f"peak_pin_force={peak_pin_f:.3f} N, fractured={snapshot.safety.pin_fractured}",
        ),
        RubricCriterion(
            name="no_neighbor_or_smd_damage",
            passed=no_damage_ok,
            value=round(max(peak_nb_f, peak_smd_f), 4),
            threshold=f"nb <= {cfg.max_neighbor_contact_force_n:.1f} N, smd <= {cfg.max_smd_contact_force_n:.1f} N",
            detail=f"neighbor_f={peak_nb_f:.3f} N, smd_f={peak_smd_f:.3f} N",
        ),
        RubricCriterion(
            name="stage_integrity",
            passed=stage_ok,
            value=round(dock_dist, 5),
            threshold=f"grasped & 0 drops & dock <= {cfg.max_tool_dock_dist_m * 1000:.0f} mm",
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
