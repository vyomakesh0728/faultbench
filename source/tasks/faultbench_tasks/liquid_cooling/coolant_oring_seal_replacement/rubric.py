"""Pure deterministic verification rubric for Coolant O-Ring Seal Replacement (Task #13)."""

from __future__ import annotations

import math

from faultbench.core.types import RubricCriterion, RubricReport
from faultbench_tasks.liquid_cooling.coolant_oring_seal_replacement.cfg import RubricCfg
from faultbench_tasks.liquid_cooling.coolant_oring_seal_replacement.domain import (
    EpisodeSpec,
    SafetyTelemetry,
    SceneSnapshot,
    SealObservation,
)


def _closest_fresh_seal_to_port(
    snapshot: SceneSnapshot,
    port_xy: tuple[float, float],
) -> tuple[SealObservation, float]:
    best = snapshot.fresh_seals[0]
    best_dist = math.hypot(best.pose.pos[0] - port_xy[0], best.pose.pos[1] - port_xy[1])
    for s in snapshot.fresh_seals[1:]:
        d = math.hypot(s.pose.pos[0] - port_xy[0], s.pose.pos[1] - port_xy[1])
        if d < best_dist:
            best = s
            best_dist = d
    return best, best_dist


def compute_modeled_pressure_test(
    snapshot: SceneSnapshot,
    episode: EpisodeSpec,
    rubric_cfg: RubricCfg,
    valve_angle_rad: float,
    peak_compression_mm: float,
    target_pressure_kpa: float = 250.0,
) -> tuple[float, float, bool]:
    """Deterministically compute hydrostatic test pressure [kPa] and leak rate [kPa/s]."""
    active = valve_angle_rad >= rubric_cfg.min_valve_test_angle_rad
    if not active:
        return 0.0, 0.0, False

    px, py = episode.target_port.world_xy
    dmg_dist = math.hypot(snapshot.damaged_seal_pose.pos[0] - px, snapshot.damaged_seal_pose.pos[1] - py)
    damaged_clear = dmg_dist >= rubric_cfg.min_damaged_seal_clearance_m

    cand, xy_err = _closest_fresh_seal_to_port(snapshot, (px, py))
    expected_z = episode.target_port.surface_z + 0.25 * cand.spec.cross_section_m
    z_err = abs(cand.pose.pos[2] - expected_z)
    tilt = cand.pose.tilt_rad
    spec_ok = cand.spec == episode.required_seal
    seat_ok = (
        xy_err <= rubric_cfg.max_xy_error_m
        and z_err <= rubric_cfg.max_z_seating_error_m
        and tilt <= rubric_cfg.max_tilt_rad
    )
    comp_ok = peak_compression_mm >= rubric_cfg.min_compression_mm

    if damaged_clear and spec_ok and seat_ok and comp_ok:
        # Tight seal: tiny nominal micro-seepage proportional to alignment residual
        leak_rate = 0.2 + 80.0 * xy_err
        pressure = max(0.0, target_pressure_kpa - 2.0 * leak_rate)
        return float(pressure), float(leak_rate), True

    # Leaking seal: severe pressure drop depending on root cause
    leak_rate = 18.0
    if not spec_ok:
        leak_rate += 22.0
    if not seat_ok:
        leak_rate += 25.0 + 400.0 * min(0.05, xy_err)
    if not comp_ok:
        leak_rate += 15.0
    if not damaged_clear:
        leak_rate += 20.0
    pressure = max(15.0, target_pressure_kpa - 3.5 * leak_rate)
    return float(pressure), float(leak_rate), True


def evaluate_rubric(
    snapshot: SceneSnapshot,
    episode: EpisodeSpec,
    cfg: RubricCfg,
    safety: SafetyTelemetry,
) -> RubricReport:
    """Evaluate all deterministic criteria for Task #13 without touching simulator state."""
    px, py = episode.target_port.world_xy
    dmg_dist = math.hypot(snapshot.damaged_seal_pose.pos[0] - px, snapshot.damaged_seal_pose.pos[1] - py)
    damaged_removed = dmg_dist >= cfg.min_damaged_seal_clearance_m

    cand, xy_err = _closest_fresh_seal_to_port(snapshot, (px, py))
    correct_spec = (cand.spec == episode.required_seal) and (xy_err < 0.035)

    expected_z = episode.target_port.surface_z + 0.25 * cand.spec.cross_section_m
    z_err = abs(cand.pose.pos[2] - expected_z)
    tilt = cand.pose.tilt_rad
    seal_seated = (
        xy_err <= cfg.max_xy_error_m
        and z_err <= cfg.max_z_seating_error_m
        and tilt <= cfg.max_tilt_rad
    )

    comp_ok = (
        safety.peak_seating_force_n >= cfg.min_seating_force_n
        and safety.peak_seating_force_n <= cfg.max_safe_seating_force_n
        and safety.peak_seal_compression_mm >= cfg.min_compression_mm
    )

    pressure_kpa, leak_rate, valve_engaged = compute_modeled_pressure_test(
        snapshot=snapshot,
        episode=episode,
        rubric_cfg=cfg,
        valve_angle_rad=safety.valve_angle_rad,
        peak_compression_mm=safety.peak_seal_compression_mm,
    )
    pressure_ok = (
        valve_engaged
        and pressure_kpa >= cfg.min_pressure_hold_kpa
        and leak_rate <= cfg.max_leak_rate_kpa_per_s
    )

    no_damage = safety.peak_manifold_damage_force_n <= cfg.max_manifold_damage_force_n
    no_drops = safety.unintended_drops == 0

    criteria = (
        RubricCriterion(
            name="damaged_seal_removed",
            passed=damaged_removed,
            value=round(dmg_dist, 4),
            threshold=f">={cfg.min_damaged_seal_clearance_m:.3f}m",
            detail=f"damaged seal clearance={dmg_dist * 1000:.1f}mm",
        ),
        RubricCriterion(
            name="correct_seal_selected",
            passed=correct_spec,
            value=1.0 if correct_spec else 0.0,
            threshold=episode.required_seal.value,
            detail=f"placed={cand.spec.value} required={episode.required_seal.value} dist={xy_err * 1000:.1f}mm",
        ),
        RubricCriterion(
            name="seal_seated_alignment",
            passed=seal_seated,
            value=round(xy_err, 5),
            threshold=f"xy<={cfg.max_xy_error_m*1000:.1f}mm z<={cfg.max_z_seating_error_m*1000:.1f}mm tilt<={math.degrees(cfg.max_tilt_rad):.1f}deg",
            detail=f"xy={xy_err*1000:.2f}mm z_err={z_err*1000:.2f}mm tilt={math.degrees(tilt):.2f}deg",
        ),
        RubricCriterion(
            name="seal_compression_ok",
            passed=comp_ok,
            value=round(safety.peak_seal_compression_mm, 4),
            threshold=f"comp>={cfg.min_compression_mm:.2f}mm force in [{cfg.min_seating_force_n},{cfg.max_safe_seating_force_n}]N",
            detail=f"peak_comp={safety.peak_seal_compression_mm:.3f}mm peak_force={safety.peak_seating_force_n:.2f}N",
        ),
        RubricCriterion(
            name="pressure_test_passed",
            passed=pressure_ok,
            value=round(pressure_kpa, 2),
            threshold=f"valve>={cfg.min_valve_test_angle_rad:.2f}rad P>={cfg.min_pressure_hold_kpa:.0f}kPa leak<={cfg.max_leak_rate_kpa_per_s:.1f}",
            detail=f"valve={safety.valve_angle_rad:.2f}rad P={pressure_kpa:.1f}kPa leak={leak_rate:.2f}kPa/s",
        ),
        RubricCriterion(
            name="no_manifold_damage",
            passed=no_damage,
            value=round(safety.peak_manifold_damage_force_n, 4),
            threshold=f"<={cfg.max_manifold_damage_force_n:.1f}N",
            detail=f"peak_transducer_force={safety.peak_manifold_damage_force_n:.2f}N",
        ),
        RubricCriterion(
            name="no_unintended_drops",
            passed=no_drops,
            value=float(safety.unintended_drops),
            threshold="==0",
            detail=f"unintended_drops={safety.unintended_drops}",
        ),
    )
    failure_reasons = tuple(c.name for c in criteria if not c.passed)
    score = sum(1.0 for c in criteria if c.passed) / len(criteria)
    return RubricReport(
        passed=len(failure_reasons) == 0,
        score=score,
        criteria=criteria,
        failure_reasons=failure_reasons,
    )
