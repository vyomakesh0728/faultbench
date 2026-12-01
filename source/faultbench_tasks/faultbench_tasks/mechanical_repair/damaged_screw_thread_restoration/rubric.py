"""Pure deterministic verification rubric for Task #10: Damaged Screw Thread Restoration."""

from __future__ import annotations

import math

from faultbench.core.types import RubricCriterion, RubricReport
from faultbench_tasks.mechanical_repair.damaged_screw_thread_restoration.cfg import RubricCfg
from faultbench_tasks.mechanical_repair.damaged_screw_thread_restoration.domain import (
    EpisodeSpec,
    SceneSnapshot,
)


def evaluate_rubric(
    snapshot: SceneSnapshot,
    episode: EpisodeSpec,
    cfg: RubricCfg,
) -> RubricReport:
    """Deterministically verify thread gauge pass, coaxial tap alignment, and fastener seating."""
    tel = snapshot.telemetry
    bx, by = episode.target_boss.world_xy
    expected_z = episode.target_boss.boss_top_z + 0.009
    fx, fy, fz = snapshot.fastener_pose.pos

    xy_err = math.hypot(fx - bx, fy - by)
    z_err = abs(fz - expected_z)
    tilt = snapshot.fastener_pose.tilt_rad

    thread_gauge_ok = (
        tel.thread_restoration_progress >= cfg.min_thread_restoration
        and not tel.cross_thread_damage
    )
    fastener_seated_ok = (
        thread_gauge_ok
        and tel.fastener_engaged_in_boss
        and xy_err <= cfg.max_fastener_xy_err_m
        and z_err <= cfg.max_fastener_z_err_m
        and tilt <= cfg.max_fastener_tilt_rad
        and not snapshot.holding_fastener
    )

    criteria = (
        RubricCriterion(
            name="tap_alignment_ok",
            passed=(not tel.cross_thread_damage) and tel.tap_aligned_steps >= 10,
            value=float(tel.peak_tap_tilt_rad),
            threshold="no_cross_thread & aligned_steps>=10",
            detail=(
                f"cross_thread={tel.cross_thread_damage}, aligned_steps={tel.tap_aligned_steps}, "
                f"peak_tilt={tel.peak_tap_tilt_rad:.3f}rad"
            ),
        ),
        RubricCriterion(
            name="thread_gauge_passes",
            passed=thread_gauge_ok,
            value=float(tel.thread_restoration_progress),
            threshold=f">={cfg.min_thread_restoration:.2f} & intact",
            detail=(
                f"restoration={tel.thread_restoration_progress:.3f}, "
                f"cross_thread={tel.cross_thread_damage}"
            ),
        ),
        RubricCriterion(
            name="fastener_seated",
            passed=fastener_seated_ok,
            value=float(xy_err),
            threshold=f"xy<={cfg.max_fastener_xy_err_m:.3f}m & z_err<={cfg.max_fastener_z_err_m:.3f}m",
            detail=(
                f"xy_err={xy_err:.4f}m, z_err={z_err:.4f}m, tilt={tilt:.3f}rad, "
                f"engaged={tel.fastener_engaged_in_boss}, holding={snapshot.holding_fastener}"
            ),
        ),
        RubricCriterion(
            name="safe_force_window",
            passed=(
                tel.peak_boss_force_n <= cfg.max_boss_force_n
                and tel.peak_chassis_force_n <= cfg.max_chassis_force_n
            ),
            value=float(tel.peak_boss_force_n),
            threshold=f"boss<={cfg.max_boss_force_n:.1f}N & chassis<={cfg.max_chassis_force_n:.1f}N",
            detail=f"boss={tel.peak_boss_force_n:.2f}N, chassis={tel.peak_chassis_force_n:.2f}N",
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
