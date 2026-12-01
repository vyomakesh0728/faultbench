"""Pure deterministic rubric verifier for VRAM thermal pad replacement.

Hardened against all adversarial /interrogate failure modes:
- Verifies damaged old pad is removed completely off the GPU PCB (not dumped on die/VRAM)
- Verifies exact thickness selection and rejects double-stacked pads
- Verifies flexible release liner is fully peeled and separated
- Verifies exact 2D polygon coverage, XY/yaw/Z/tilt alignment, and gripper release
- Verifies zero keep-out overhang and real label-verified SensorContact forces
  (positive compliant seating contact within safe limit, zero die/VRM damage)
"""

from __future__ import annotations

import math

from shapely.affinity import rotate, translate
from shapely.geometry import Point, Polygon, box

from faultbench.core.types import RubricCriterion, RubricReport
from faultbench_assets.consumables.thermal_pads import PAD_FOOTPRINT_XY
from faultbench_assets.hardware.gpu_pcb import GPU_PCB_SPEC
from faultbench_tasks.gpu_thermal.vram_thermal_pad_replacement.cfg import RubricCfg
from faultbench_tasks.gpu_thermal.vram_thermal_pad_replacement.domain import (
    EpisodeSpec,
    LinerFilmState,
    PadObservation,
    SafetyTelemetry,
    SceneSnapshot,
)


def _oriented_rect_polygon(center_xy: tuple[float, float], size_xy: tuple[float, float], yaw_rad: float) -> Polygon:
    hx, hy = 0.5 * size_xy[0], 0.5 * size_xy[1]
    rect = box(-hx, -hy, hx, hy)
    if abs(yaw_rad) > 1e-9:
        rect = rotate(rect, yaw_rad, origin=(0.0, 0.0), use_radians=True)
    return translate(rect, xoff=center_xy[0], yoff=center_xy[1])


def _angle_diff_pi_symmetric(a: float, b: float) -> float:
    """Smallest angular difference modulo pi (a rectangular pad is 180-deg symmetric)."""
    diff = (a - b + 0.5 * math.pi) % math.pi - 0.5 * math.pi
    return abs(diff)


def _select_candidate_pad(snapshot: SceneSnapshot, episode: EpisodeSpec) -> PadObservation:
    """Identify whichever fresh pad is closest in XY to the target VRAM site."""
    tx, ty = episode.target_site.world_xy
    return min(
        snapshot.fresh_pads,
        key=lambda p: math.hypot(p.pose.pos[0] - tx, p.pose.pos[1] - ty),
    )


def evaluate_rubric(
    snapshot: SceneSnapshot,
    episode: EpisodeSpec,
    cfg: RubricCfg = RubricCfg(),
    safety: SafetyTelemetry | None = None,
) -> RubricReport:
    """Deterministically verify all VRAM thermal pad replacement rubric criteria."""
    telemetry = safety if safety is not None else snapshot.safety
    site = episode.target_site
    tx, ty = site.world_xy

    # 1. Damaged old pad removed from target VRAM site AND completely off the GPU PCB
    dmg_x, dmg_y, _ = snapshot.damaged_pad_pose.pos
    dmg_dist = math.hypot(dmg_x - tx, dmg_y - ty)
    pcb_poly = _oriented_rect_polygon(
        episode.pcb_xy,
        (GPU_PCB_SPEC.pcb_size[0], GPU_PCB_SPEC.pcb_size[1]),
        episode.pcb_yaw_rad,
    )
    dmg_on_pcb = pcb_poly.contains(Point(dmg_x, dmg_y))
    damaged_removed_ok = (dmg_dist >= cfg.min_damaged_pad_clearance_m) and (not dmg_on_pcb)

    # Identify which fresh replacement pad was placed onto the target VRAM site
    placed = _select_candidate_pad(snapshot, episode)
    px, py, pz = placed.pose.pos

    # Check no second fresh pad is double-stacked on the target VRAM site
    site_poly = _oriented_rect_polygon(site.world_xy, site.footprint_xy, site.world_yaw_rad)
    extra_pads_on_site = 0
    for other in snapshot.fresh_pads:
        if other.pad_id == placed.pad_id:
            continue
        opoly = _oriented_rect_polygon((other.pose.pos[0], other.pose.pos[1]), PAD_FOOTPRINT_XY, other.pose.yaw_rad)
        if site_poly.intersection(opoly).area / site_poly.area > 0.05:
            extra_pads_on_site += 1

    # 2. Correct thickness selected (and single pad only, no double-stacking)
    thickness_ok = (placed.thickness == episode.required_thickness) and (extra_pads_on_site == 0)

    # 3. Release liner film peeled and physically separated from placed pad
    liner_dist = math.hypot(placed.liner_pose.pos[0] - px, placed.liner_pose.pos[1] - py)
    film_peeled_ok = (
        placed.liner_state in (LinerFilmState.DETACHED, LinerFilmState.DISCARDED)
        and placed.peel_progress >= 1.0
        and liner_dist >= cfg.min_liner_separation_m
    )

    # 4. Exact 2D polygon coverage ratio on target VRAM site
    pad_poly = _oriented_rect_polygon((px, py), PAD_FOOTPRINT_XY, placed.pose.yaw_rad)
    coverage_ratio = float(site_poly.intersection(pad_poly).area / site_poly.area)
    coverage_ok = coverage_ratio >= cfg.min_coverage_ratio

    # 5. Alignment (XY center offset, symmetric yaw error, Z flush seating, flatness tilt, released)
    xy_err = math.hypot(px - tx, py - ty)
    yaw_err = _angle_diff_pi_symmetric(placed.pose.yaw_rad, site.world_yaw_rad)
    expected_z = site.surface_z + 0.5 * placed.thickness.thickness_m
    z_err = abs(pz - expected_z)
    tilt_err = abs(placed.pose.tilt_rad)
    released_ok = snapshot.left_gripper_width >= 0.022 or (
        math.hypot(snapshot.left_tcp_pos[0] - px, snapshot.left_tcp_pos[1] - py) >= 0.035
    )
    alignment_ok = (
        xy_err <= cfg.max_xy_error_m
        and yaw_err <= cfg.max_yaw_error_rad
        and z_err <= cfg.max_z_seating_error_m
        and tilt_err <= cfg.max_tilt_rad
        and released_ok
    )

    # 6. Zero overhang onto keep-out zones (GPU die / VRM banks)
    overhang_area = 0.0
    for zone in episode.keepout_zones:
        zpoly = _oriented_rect_polygon(zone.world_xy, zone.size_xy, zone.world_yaw_rad)
        overhang_area += float(pad_poly.intersection(zpoly).area)
    overhang_ratio = overhang_area / float(pad_poly.area)
    overhang_ok = overhang_ratio <= cfg.max_keepout_overhang_ratio

    # 7. No GPU die impact / damage (from label-verified SensorContact)
    no_die_damage_ok = telemetry.peak_die_contact_force_n <= cfg.max_die_contact_force_n

    # 8. Compliant seating force observed within [min_seating, max_safe] and no VRM collision
    seating_force_ok = (
        cfg.min_seating_force_n <= telemetry.peak_seating_force_n <= cfg.max_safe_seating_force_n
        and telemetry.peak_vrm_contact_force_n <= cfg.max_vrm_contact_force_n
    )

    # 9. Stage-by-stage integrity: explicit grasp milestones, zero drops, & full scrap-bin disposal
    audit = snapshot.stage_audit
    drop_count = len(audit.unintended_drops)
    grasps_ok = (
        audit.damaged_pad_grasped
        and audit.fresh_pad_grasped
        and audit.liner_grasped_by_right
    )
    stage_ok = (
        drop_count == 0
        and grasps_ok
        and audit.damaged_pad_disposed_in_bin
        and audit.liner_disposed_in_bin
        and audit.bimanual_peel_verified
    )

    criteria = (
        RubricCriterion(
            name="damaged_pad_removed",
            passed=damaged_removed_ok,
            value=round(dmg_dist, 5),
            threshold=f">= {cfg.min_damaged_pad_clearance_m:.3f} m & off PCB",
            detail=f"Damaged pad clearance from {site.site_id}: {dmg_dist * 1000.0:.1f} mm (on_pcb={dmg_on_pcb})",
        ),
        RubricCriterion(
            name="thickness_match",
            passed=thickness_ok,
            value=placed.thickness.thickness_m,
            threshold=f"== {episode.required_thickness.value} (single pad)",
            detail=(
                f"Placed {placed.thickness.value} vs required {episode.required_thickness.value}"
                f" (extra_pads_on_site={extra_pads_on_site})"
            ),
        ),
        RubricCriterion(
            name="film_peeled",
            passed=film_peeled_ok,
            value=round(liner_dist, 5),
            threshold=f"detached & sep >= {cfg.min_liner_separation_m:.3f} m",
            detail=(
                f"state={placed.liner_state.value}, peel_progress={placed.peel_progress:.2f}, "
                f"liner_sep={liner_dist * 1000.0:.1f} mm"
            ),
        ),
        RubricCriterion(
            name="coverage",
            passed=coverage_ok,
            value=round(coverage_ratio, 5),
            threshold=f">= {cfg.min_coverage_ratio:.2f}",
            detail=f"VRAM IC overlap coverage={coverage_ratio * 100.0:.1f}%",
        ),
        RubricCriterion(
            name="alignment",
            passed=alignment_ok,
            value=round(xy_err, 5),
            threshold=(
                f"xy <= {cfg.max_xy_error_m * 1000.0:.1f} mm, "
                f"yaw <= {math.degrees(cfg.max_yaw_error_rad):.1f} deg, "
                f"z <= {cfg.max_z_seating_error_m * 1000.0:.1f} mm, "
                f"tilt <= {math.degrees(cfg.max_tilt_rad):.1f} deg, released"
            ),
            detail=(
                f"xy_err={xy_err * 1000.0:.2f} mm, yaw_err={math.degrees(yaw_err):.2f} deg, "
                f"z_err={z_err * 1000.0:.2f} mm, tilt={math.degrees(tilt_err):.2f} deg, "
                f"released={released_ok}"
            ),
        ),
        RubricCriterion(
            name="no_keepout_overhang",
            passed=overhang_ok,
            value=round(overhang_ratio, 5),
            threshold=f"<= {cfg.max_keepout_overhang_ratio:.2f}",
            detail=f"Keep-out overhang ratio={overhang_ratio * 100.0:.2f}%",
        ),
        RubricCriterion(
            name="no_die_damage",
            passed=no_die_damage_ok,
            value=round(telemetry.peak_die_contact_force_n, 4),
            threshold=f"<= {cfg.max_die_contact_force_n:.1f} N",
            detail=f"Peak GPU die contact force={telemetry.peak_die_contact_force_n:.3f} N",
        ),
        RubricCriterion(
            name="compliant_seating_force",
            passed=seating_force_ok,
            value=round(telemetry.peak_seating_force_n, 4),
            threshold=(
                f"{cfg.min_seating_force_n:.2f} <= seat <= {cfg.max_safe_seating_force_n:.1f} N, "
                f"vrm <= {cfg.max_vrm_contact_force_n:.1f} N"
            ),
            detail=(
                f"Peak seating={telemetry.peak_seating_force_n:.3f} N "
                f"(comp={telemetry.peak_pad_compression_mm:.3f} mm), "
                f"peak VRM={telemetry.peak_vrm_contact_force_n:.3f} N"
            ),
        ),
        RubricCriterion(
            name="stage_integrity",
            passed=stage_ok,
            value=float(drop_count),
            threshold="0 drops, all grasps verified, dmg_bin=True, full_liner_bin=True, bimanual_peel=True",
            detail=(
                f"drops={drop_count}, grasps=({audit.damaged_pad_grasped},{audit.fresh_pad_grasped},{audit.liner_grasped_by_right}), "
                f"dmg_in_bin={audit.damaged_pad_disposed_in_bin}, "
                f"liner_in_bin={audit.liner_disposed_in_bin}, bimanual_peel={audit.bimanual_peel_verified}, "
                f"peak_curl={audit.peak_liner_curl_deg:.1f} deg"
            ),
        ),
    )

    failure_reasons = tuple(c.name for c in criteria if not c.passed)
    passed = len(failure_reasons) == 0
    score = sum(1.0 for c in criteria if c.passed) / float(len(criteria))
    return RubricReport(
        passed=passed,
        score=score,
        criteria=criteria,
        failure_reasons=failure_reasons,
    )
