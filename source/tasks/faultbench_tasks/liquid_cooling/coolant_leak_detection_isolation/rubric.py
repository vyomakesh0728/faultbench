"""Pure deterministic verification rubric for Coolant Leak Detection & Isolation (Task #15)."""

from __future__ import annotations

import math

from faultbench.core.types import RubricCriterion, RubricReport
from faultbench_tasks.liquid_cooling.coolant_leak_detection_isolation.cfg import (
    HydraulicCfg,
    RubricCfg,
)
from faultbench_tasks.liquid_cooling.coolant_leak_detection_isolation.domain import (
    CoolingBranch,
    EpisodeSpec,
    LeakTelemetry,
    SceneSnapshot,
)


def compute_loop_hydraulics(
    episode: EpisodeSpec,
    valve_angles_rad: tuple[float, float, float],
    rubric_cfg: RubricCfg,
    hyd_cfg: HydraulicCfg,
) -> tuple[float, float]:
    """Deterministically compute manifold loop pressure [kPa] and active leak rate [mL/s]."""
    branches = (CoolingBranch.BRANCH_A, CoolingBranch.BRANCH_B, CoolingBranch.BRANCH_C)
    leak_idx = branches.index(episode.leaking_branch)
    leak_valve_q = float(valve_angles_rad[leak_idx])

    # Fraction of valve still open in [0, 1]
    leak_open_frac = max(0.0, min(1.0, 1.0 - leak_valve_q / rubric_cfg.min_valve_closed_rad))
    active_leak = episode.leak_severity.leak_rate_ml_per_s * leak_open_frac

    healthy_closed_count = sum(
        1
        for i, q in enumerate(valve_angles_rad)
        if i != leak_idx and q > rubric_cfg.max_valve_open_rad
    )

    pressure = (
        hyd_cfg.nominal_pressure_kpa
        - leak_open_frac * hyd_cfg.active_leak_drop_kpa
        + healthy_closed_count * hyd_cfg.healthy_closed_overpressure_kpa
    )
    return float(max(0.0, pressure)), float(max(0.0, active_leak))


def evaluate_rubric(
    snapshot: SceneSnapshot,
    episode: EpisodeSpec,
    cfg: RubricCfg,
    hyd_cfg: HydraulicCfg,
    tel: LeakTelemetry,
) -> RubricReport:
    """Evaluate all deterministic criteria for Task #15."""
    leak_localized = tel.detected_branch == episode.leaking_branch.value
    leak_q = tel.angle_for(episode.leaking_branch)
    leaking_isolated = leak_q >= cfg.min_valve_closed_rad

    healthy_angles = [
        tel.angle_for(b) for b in CoolingBranch if b != episode.leaking_branch
    ]
    max_healthy_q = max(healthy_angles)
    healthy_open = max_healthy_q <= cfg.max_valve_open_rad

    pressure_kpa, leak_rate = compute_loop_hydraulics(episode, tel.valve_angles_rad, cfg, hyd_cfg)
    pressure_stable = (
        cfg.min_stable_pressure_kpa <= pressure_kpa <= cfg.max_stable_pressure_kpa
        and leak_rate <= cfg.max_leak_rate_ml_per_s
    )

    dock_xy = episode.probe_dock_xy
    probe_dock_err = math.hypot(snapshot.probe_pose.pos[0] - dock_xy[0], snapshot.probe_pose.pos[1] - dock_xy[1])
    probe_docked = probe_dock_err <= cfg.max_probe_dock_xy_err_m

    no_damage = tel.peak_electronics_force_n <= cfg.max_electronics_force_n

    criteria = (
        RubricCriterion(
            name="leak_localized",
            passed=leak_localized,
            value=1.0 if leak_localized else 0.0,
            threshold=episode.leaking_branch.value,
            detail=f"detected={tel.detected_branch} true={episode.leaking_branch.value}",
        ),
        RubricCriterion(
            name="leaking_branch_isolated",
            passed=leaking_isolated,
            value=round(leak_q, 4),
            threshold=f">={cfg.min_valve_closed_rad:.2f}rad",
            detail=f"{episode.leaking_branch.value}_valve={leak_q:.2f}rad",
        ),
        RubricCriterion(
            name="healthy_branches_open",
            passed=healthy_open,
            value=round(max_healthy_q, 4),
            threshold=f"<={cfg.max_valve_open_rad:.2f}rad",
            detail=f"max_healthy_valve={max_healthy_q:.2f}rad",
        ),
        RubricCriterion(
            name="pressure_stable",
            passed=pressure_stable,
            value=round(pressure_kpa, 2),
            threshold=f"[{cfg.min_stable_pressure_kpa:.0f},{cfg.max_stable_pressure_kpa:.0f}]kPa leak<={cfg.max_leak_rate_ml_per_s:.1f}",
            detail=f"P={pressure_kpa:.1f}kPa leak={leak_rate:.2f}mL/s",
        ),
        RubricCriterion(
            name="probe_docked",
            passed=probe_docked,
            value=round(probe_dock_err, 4),
            threshold=f"<={cfg.max_probe_dock_xy_err_m*1000:.0f}mm",
            detail=f"probe_dock_err={probe_dock_err*1000:.1f}mm",
        ),
        RubricCriterion(
            name="no_hardware_damage",
            passed=no_damage,
            value=round(tel.peak_electronics_force_n, 4),
            threshold=f"<={cfg.max_electronics_force_n:.1f}N",
            detail=f"peak_electronics_force={tel.peak_electronics_force_n:.2f}N",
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
