"""Pure deterministic rubric verifier for Task #5: capacitor replacement & microsoldering."""

from __future__ import annotations

import math

from shapely.geometry import Point

from faultbench.core.types import RubricCriterion, RubricReport
from faultbench_tasks.pcb_repair._common import angle_diff_pi_symmetric, oriented_rect_polygon
from faultbench_tasks.pcb_repair.capacitor_replacement_microsoldering.cfg import RubricCfg, WorkcellPoseCfg
from faultbench_tasks.pcb_repair.capacitor_replacement_microsoldering.domain import (
    CapObservation,
    EpisodeSpec,
    SceneSnapshot,
)


def _select_placed_cap(snapshot: SceneSnapshot, episode: EpisodeSpec) -> CapObservation:
    tx, ty = episode.target_site_xy
    return min(
        snapshot.fresh_caps,
        key=lambda c: math.hypot(c.pose.pos[0] - tx, c.pose.pos[1] - ty),
    )


def evaluate_rubric(
    snapshot: SceneSnapshot,
    episode: EpisodeSpec,
    cfg: RubricCfg = RubricCfg(),
    workcell: WorkcellPoseCfg = WorkcellPoseCfg(),
) -> RubricReport:
    """Deterministically verify capacitor replacement, placement accuracy, solder reflow, and no bridges."""
    tx, ty = episode.target_site_xy
    dmg_x, dmg_y, _ = snapshot.damaged_cap_pose.pos
    dmg_dist = math.hypot(dmg_x - tx, dmg_y - ty)
    pcb_poly = oriented_rect_polygon(episode.pcb_xy, (0.160, 0.130), episode.pcb_yaw_rad)
    dmg_on_pcb = pcb_poly.contains(Point(dmg_x, dmg_y))
    damaged_removed_ok = (dmg_dist >= cfg.min_damaged_clearance_m) and (not dmg_on_pcb)

    placed = _select_placed_cap(snapshot, episode)
    px, py, pz = placed.pose.pos
    rating_ok = placed.rating == episode.required_rating

    xy_err = math.hypot(px - tx, py - ty)
    yaw_err = angle_diff_pi_symmetric(placed.pose.yaw_rad, episode.pcb_yaw_rad)
    expected_z = workcell.pcb_top_z + 0.001 + workcell.cap_half_extents[2]
    z_err = abs(pz - expected_z)
    tilt_err = abs(placed.pose.tilt_rad)
    released_ok = snapshot.gripper_width >= 0.022
    placement_ok = (
        xy_err <= cfg.max_xy_error_m
        and yaw_err <= cfg.max_yaw_error_rad
        and z_err <= cfg.max_z_error_m
        and tilt_err <= cfg.max_tilt_rad
        and released_ok
    )

    solder = snapshot.solder
    reflow_ok = (
        solder.anode_soldered
        and solder.cathode_soldered
        and cfg.min_solder_force_n <= solder.peak_solder_contact_force_n <= cfg.max_safe_solder_force_n
    )
    no_bridges_ok = (
        not solder.solder_bridge_detected
        and solder.peak_ic_contact_force_n <= cfg.max_ic_contact_force_n
    )

    iron_dock_dist = math.hypot(
        snapshot.iron_pose.pos[0] - episode.iron_dock_xy[0],
        snapshot.iron_pose.pos[1] - episode.iron_dock_xy[1],
    )
    stage_ok = (
        snapshot.damaged_cap_grasped
        and snapshot.fresh_cap_grasped
        and snapshot.iron_grasped
        and snapshot.unintended_drops == 0
        and iron_dock_dist <= cfg.max_iron_dock_dist_m
    )

    criteria = (
        RubricCriterion(
            name="damaged_cap_removed",
            passed=damaged_removed_ok,
            value=round(dmg_dist, 5),
            threshold=f">= {cfg.min_damaged_clearance_m:.3f} m & off PCB",
            detail=f"clearance={dmg_dist * 1000:.1f} mm, on_pcb={dmg_on_pcb}",
        ),
        RubricCriterion(
            name="correct_rating_selected",
            passed=rating_ok,
            value=1.0 if rating_ok else 0.0,
            threshold=f"== {episode.required_rating.value}",
            detail=f"placed={placed.rating.value}, required={episode.required_rating.value}",
        ),
        RubricCriterion(
            name="correct_placement",
            passed=placement_ok,
            value=round(xy_err, 5),
            threshold=(
                f"xy <= {cfg.max_xy_error_m * 1000:.1f} mm, yaw <= {math.degrees(cfg.max_yaw_error_rad):.1f} deg, "
                f"z <= {cfg.max_z_error_m * 1000:.1f} mm"
            ),
            detail=(
                f"xy={xy_err * 1000:.2f} mm, yaw={math.degrees(yaw_err):.1f} deg, "
                f"z={z_err * 1000:.2f} mm, tilt={math.degrees(tilt_err):.1f} deg"
            ),
        ),
        RubricCriterion(
            name="solder_joints_reflowed",
            passed=reflow_ok,
            value=round(solder.peak_solder_contact_force_n, 4),
            threshold=f"anode & cathode & [{cfg.min_solder_force_n:.2f}, {cfg.max_safe_solder_force_n:.1f}] N",
            detail=(
                f"anode={solder.anode_soldered}, cathode={solder.cathode_soldered}, "
                f"peak_f={solder.peak_solder_contact_force_n:.3f} N"
            ),
        ),
        RubricCriterion(
            name="no_solder_bridges",
            passed=no_bridges_ok,
            value=1.0 if solder.solder_bridge_detected else 0.0,
            threshold=f"bridge=False & ic_f <= {cfg.max_ic_contact_force_n:.1f} N",
            detail=f"bridge={solder.solder_bridge_detected}, ic_f={solder.peak_ic_contact_force_n:.3f} N",
        ),
        RubricCriterion(
            name="stage_integrity",
            passed=stage_ok,
            value=round(iron_dock_dist, 5),
            threshold=f"all grasped, 0 drops, iron_dock <= {cfg.max_iron_dock_dist_m * 1000:.0f} mm",
            detail=(
                f"dmg_g={snapshot.damaged_cap_grasped}, fresh_g={snapshot.fresh_cap_grasped}, "
                f"iron_g={snapshot.iron_grasped}, drops={snapshot.unintended_drops}, "
                f"iron_dock={iron_dock_dist * 1000:.1f} mm"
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
