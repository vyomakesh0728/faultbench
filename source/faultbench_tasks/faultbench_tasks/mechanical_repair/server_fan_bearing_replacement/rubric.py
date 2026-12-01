"""Pure deterministic verification rubric for Task #12: Server Fan Bearing Replacement."""

from __future__ import annotations

import math

from faultbench.core.types import RubricCriterion, RubricReport
from faultbench_tasks.mechanical_repair.server_fan_bearing_replacement.cfg import RubricCfg
from faultbench_tasks.mechanical_repair.server_fan_bearing_replacement.domain import (
    EpisodeSpec,
    SceneSnapshot,
)


def evaluate_rubric(
    snapshot: SceneSnapshot,
    episode: EpisodeSpec,
    cfg: RubricCfg,
) -> RubricReport:
    """Deterministically verify worn bearing extraction, flush seating, and free rotor spin."""
    tel = snapshot.telemetry
    cx, cy = episode.fan_cradle_xy
    sx, sy = episode.scrap_bin_xy
    expected_z = episode.bore_top_z + 0.009

    wx, wy, _wz = snapshot.worn_bearing_pose.pos
    fx, fy, fz = snapshot.fresh_bearing_pose.pos

    worn_clearance = math.hypot(wx - cx, wy - cy)
    worn_scrap_dist = math.hypot(wx - sx, wy - sy)
    fresh_xy_err = math.hypot(fx - cx, fy - cy)
    fresh_z_err = abs(fz - expected_z)
    fresh_tilt = snapshot.fresh_bearing_pose.tilt_rad

    worn_removed = (
        tel.worn_bearing_extracted
        and worn_clearance >= cfg.min_worn_clearance_m
        and worn_scrap_dist <= cfg.max_scrap_dist_m
        and not snapshot.holding_worn_bearing
    )
    alignment_ok = (not tel.cocked_insertion_fault) and (fresh_tilt <= cfg.max_fresh_tilt_rad)
    seated_flush = (
        worn_removed
        and tel.fresh_bearing_seated
        and alignment_ok
        and fresh_xy_err <= cfg.max_fresh_xy_err_m
        and fresh_z_err <= cfg.max_fresh_z_err_m
        and not snapshot.holding_fresh_bearing
    )
    free_rotation = seated_flush and (tel.rotor_total_rotation_rad >= cfg.min_rotor_rotation_rad)

    criteria = (
        RubricCriterion(
            name="bimanual_stabilized",
            passed=bool(tel.bimanual_stabilized),
            value=1.0 if tel.bimanual_stabilized else 0.0,
            threshold="==1",
            detail=f"bimanual_stabilized={tel.bimanual_stabilized}",
        ),
        RubricCriterion(
            name="worn_bearing_removed",
            passed=worn_removed,
            value=float(worn_scrap_dist),
            threshold=f"clearance>={cfg.min_worn_clearance_m:.2f}m & scrap<={cfg.max_scrap_dist_m:.3f}m",
            detail=(
                f"extracted={tel.worn_bearing_extracted}, clearance={worn_clearance:.4f}m, "
                f"scrap_dist={worn_scrap_dist:.4f}m"
            ),
        ),
        RubricCriterion(
            name="bearing_alignment_ok",
            passed=alignment_ok,
            value=float(fresh_tilt),
            threshold=f"tilt<={cfg.max_fresh_tilt_rad:.3f}rad & not_cocked",
            detail=f"cocked={tel.cocked_insertion_fault}, fresh_tilt={fresh_tilt:.4f}rad",
        ),
        RubricCriterion(
            name="bearing_seated_flush",
            passed=seated_flush,
            value=float(fresh_xy_err),
            threshold=f"xy<={cfg.max_fresh_xy_err_m:.3f}m & z_err<={cfg.max_fresh_z_err_m:.3f}m",
            detail=(
                f"seated={tel.fresh_bearing_seated}, xy_err={fresh_xy_err:.4f}m, "
                f"z_err={fresh_z_err:.4f}m"
            ),
        ),
        RubricCriterion(
            name="free_rotation_verified",
            passed=free_rotation,
            value=float(tel.rotor_total_rotation_rad),
            threshold=f">={cfg.min_rotor_rotation_rad:.2f}rad",
            detail=(
                f"rotor_rot={tel.rotor_total_rotation_rad:.3f}rad, "
                f"peak_speed={tel.peak_rotor_speed_rad_s:.2f}rad/s"
            ),
        ),
        RubricCriterion(
            name="housing_intact",
            passed=tel.peak_housing_force_n <= cfg.max_housing_force_n,
            value=float(tel.peak_housing_force_n),
            threshold=f"<={cfg.max_housing_force_n:.1f}N",
            detail=f"peak_housing_force={tel.peak_housing_force_n:.2f}N",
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
