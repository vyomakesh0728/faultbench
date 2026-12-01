"""Pure deterministic verification rubric for Cold Plate Unclogging (Task #14)."""

from __future__ import annotations

import math

from faultbench.core.types import RubricCriterion, RubricReport
from faultbench_tasks.liquid_cooling.cold_plate_unclogging.cfg import FlowPhysicsCfg, RubricCfg
from faultbench_tasks.liquid_cooling.cold_plate_unclogging.domain import (
    EpisodeSpec,
    FlowTelemetry,
    SceneSnapshot,
)


def compute_modeled_flow(
    snapshot: SceneSnapshot,
    episode: EpisodeSpec,
    rubric_cfg: RubricCfg,
    flow_cfg: FlowPhysicsCfg,
    valve_angle_rad: float,
) -> tuple[float, float]:
    """Deterministically compute modeled coolant flow [L/min] and pressure drop [kPa]."""
    if valve_angle_rad < rubric_cfg.min_valve_on_angle_rad:
        return 0.0, 0.0

    dx = snapshot.debris_pose.pos[0] - episode.debris_init_world_xy[0]
    dy = snapshot.debris_pose.pos[1] - episode.debris_init_world_xy[1]
    debris_disp = math.hypot(dx, dy)
    # Smooth occlusion factor in [0, 1]: 1 when still inside channel, 0 when cleared
    occlusion = max(0.0, min(1.0, 1.0 - debris_disp / rubric_cfg.min_clog_clearance_m))

    cx, cy = episode.cold_plate_xy
    cov_xy_err = math.hypot(snapshot.cover_pose.pos[0] - cx, snapshot.cover_pose.pos[1] - cy)
    cover_sealed = (
        cov_xy_err <= rubric_cfg.max_cover_xy_error_m
        and snapshot.cover_pose.tilt_rad <= rubric_cfg.max_cover_tilt_rad
    )

    flow = flow_cfg.nominal_flow_lpm - occlusion * flow_cfg.clogged_lane_penalty_lpm
    dp = flow_cfg.nominal_dp_kpa + occlusion * (flow_cfg.clogged_dp_kpa - flow_cfg.nominal_dp_kpa)
    if not cover_sealed:
        flow = max(0.2, flow - flow_cfg.open_cover_bypass_penalty_lpm)
        dp = max(5.0, dp * 0.35)
    return float(max(0.0, flow)), float(max(0.0, dp))


def evaluate_rubric(
    snapshot: SceneSnapshot,
    episode: EpisodeSpec,
    cfg: RubricCfg,
    flow_cfg: FlowPhysicsCfg,
    tel: FlowTelemetry,
) -> RubricReport:
    """Evaluate all deterministic criteria for Task #14."""
    deb_disp = math.hypot(
        snapshot.debris_pose.pos[0] - episode.debris_init_world_xy[0],
        snapshot.debris_pose.pos[1] - episode.debris_init_world_xy[1],
    )
    clog_cleared = deb_disp >= cfg.min_clog_clearance_m

    cx, cy = episode.cold_plate_xy
    cov_xy_err = math.hypot(snapshot.cover_pose.pos[0] - cx, snapshot.cover_pose.pos[1] - cy)
    expected_cov_z = 0.024 + 0.011 + 0.0025
    cov_z_err = abs(snapshot.cover_pose.pos[2] - expected_cov_z)
    cov_tilt = snapshot.cover_pose.tilt_rad
    cover_reseated = (
        cov_xy_err <= cfg.max_cover_xy_error_m
        and cov_z_err <= cfg.max_cover_z_error_m
        and cov_tilt <= cfg.max_cover_tilt_rad
    )

    flow_lpm, dp_kpa = compute_modeled_flow(snapshot, episode, cfg, flow_cfg, tel.valve_angle_rad)
    flow_restored = (
        tel.valve_angle_rad >= cfg.min_valve_on_angle_rad
        and flow_lpm >= cfg.min_restored_flow_lpm
        and dp_kpa <= cfg.max_restored_dp_kpa
    )

    no_damage = tel.peak_fin_damage_force_n <= cfg.max_fin_damage_force_n

    criteria = (
        RubricCriterion(
            name="flow_diagnosed",
            passed=tel.initial_diagnosis_done,
            value=round(tel.initial_diagnosed_flow_lpm, 3),
            threshold="initial_diag==True",
            detail=f"diagnosed={tel.initial_diagnosis_done} init_flow={tel.initial_diagnosed_flow_lpm:.2f}L/min",
        ),
        RubricCriterion(
            name="tool_used_properly",
            passed=tel.tool_contacted_debris,
            value=1.0 if tel.tool_contacted_debris else 0.0,
            threshold="tool_contact==True",
            detail=f"tool_contacted_debris={tel.tool_contacted_debris}",
        ),
        RubricCriterion(
            name="clog_cleared",
            passed=clog_cleared,
            value=round(deb_disp, 4),
            threshold=f">={cfg.min_clog_clearance_m:.3f}m",
            detail=f"debris_displacement={deb_disp * 1000:.1f}mm",
        ),
        RubricCriterion(
            name="cover_reseated",
            passed=cover_reseated,
            value=round(cov_xy_err, 5),
            threshold=f"xy<={cfg.max_cover_xy_error_m*1000:.1f}mm z<={cfg.max_cover_z_error_m*1000:.1f}mm tilt<={math.degrees(cfg.max_cover_tilt_rad):.1f}deg",
            detail=f"xy={cov_xy_err*1000:.1f}mm z_err={cov_z_err*1000:.1f}mm tilt={math.degrees(cov_tilt):.1f}deg",
        ),
        RubricCriterion(
            name="flow_restored",
            passed=flow_restored,
            value=round(flow_lpm, 3),
            threshold=f"flow>={cfg.min_restored_flow_lpm:.2f}L/min dP<={cfg.max_restored_dp_kpa:.0f}kPa",
            detail=f"flow={flow_lpm:.2f}L/min dP={dp_kpa:.1f}kPa valve={tel.valve_angle_rad:.2f}rad",
        ),
        RubricCriterion(
            name="no_fin_damage",
            passed=no_damage,
            value=round(tel.peak_fin_damage_force_n, 4),
            threshold=f"<={cfg.max_fin_damage_force_n:.1f}N",
            detail=f"peak_fin_force={tel.peak_fin_damage_force_n:.2f}N",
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
