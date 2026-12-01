"""Pure deterministic rubric verifier for Task #20: Multi-fault server diagnosis and restoration.

Matches ``docs/task_inventory.md`` ("All injected faults resolved; diagnostics pass"):
- Verifies DIMM subsystem health (faulty removed + spare seated, or healthy undisturbed)
- Verifies Fan subsystem health (faulty removed + spare seated, or healthy undisturbed)
- Verifies Power Breaker is physically engaged (prismatic joint q >= threshold)
- Verifies all injected faults are resolved simultaneously
- Verifies physical server POST diagnostic button pressed via SensorContact AFTER resolution
- Verifies zero CPU keep-out impact damage and zero unintended component drops
"""

from __future__ import annotations

import math

from faultbench.core.types import RubricCriterion, RubricReport
from faultbench_tasks.fault_diagnosis.multi_fault_server_diagnosis_restoration.cfg import RubricCfg
from faultbench_tasks.fault_diagnosis.multi_fault_server_diagnosis_restoration.domain import (
    BAY_SURFACE_Z,
    DIMM_SIZE_XYZ,
    FAN_SIZE_XYZ,
    BodyPose,
    EpisodeSpec,
    SceneSnapshot,
)


def _angle_diff_pi(a: float, b: float) -> float:
    diff = (a - b + 0.5 * math.pi) % math.pi - 0.5 * math.pi
    return abs(diff)


def _module_seated_ok(
    pose: BodyPose,
    bay_xy: tuple[float, float],
    bay_yaw: float,
    module_h: float,
    cfg: RubricCfg,
) -> tuple[bool, float]:
    xy_err = math.hypot(pose.pos[0] - bay_xy[0], pose.pos[1] - bay_xy[1])
    yaw_err = _angle_diff_pi(pose.yaw_rad, bay_yaw)
    z_err = abs(pose.pos[2] - (BAY_SURFACE_Z + 0.5 * module_h))
    tilt_err = abs(pose.tilt_rad)
    ok = (
        xy_err <= cfg.max_module_xy_error_m
        and yaw_err <= cfg.max_module_yaw_error_rad
        and z_err <= cfg.max_module_z_error_m
        and tilt_err <= cfg.max_module_tilt_rad
    )
    return ok, xy_err


def evaluate_subsystem_health(
    snapshot: SceneSnapshot,
    episode: EpisodeSpec,
    cfg: RubricCfg = RubricCfg(),
) -> tuple[bool, bool, bool, dict[str, float]]:
    """Return ``(dimm_ok, fan_ok, breaker_ok, details)`` purely from live physics state."""
    tel = snapshot.telemetry

    # 1. DIMM subsystem
    if episode.dimm_fault:
        faulty_clear = math.hypot(
            snapshot.dimm_in_bay_pose.pos[0] - episode.dimm_bay_xy[0],
            snapshot.dimm_in_bay_pose.pos[1] - episode.dimm_bay_xy[1],
        )
        spare_ok, spare_err = _module_seated_ok(
            snapshot.spare_dimm_pose, episode.dimm_bay_xy, episode.chassis_yaw_rad, DIMM_SIZE_XYZ[2], cfg
        )
        dimm_force_ok = cfg.min_seating_force_n <= tel.dimm_bay_seating_force_n <= cfg.max_safe_seating_force_n
        dimm_ok = (faulty_clear >= cfg.min_faulty_removal_clearance_m) and spare_ok and dimm_force_ok
    else:
        healthy_ok, spare_err = _module_seated_ok(
            snapshot.dimm_in_bay_pose, episode.dimm_bay_xy, episode.chassis_yaw_rad, DIMM_SIZE_XYZ[2], cfg
        )
        faulty_clear = 0.0
        dimm_ok = healthy_ok

    # 2. Fan subsystem
    if episode.fan_fault:
        fan_clear = math.hypot(
            snapshot.fan_in_bay_pose.pos[0] - episode.fan_bay_xy[0],
            snapshot.fan_in_bay_pose.pos[1] - episode.fan_bay_xy[1],
        )
        spare_fan_ok, fan_err = _module_seated_ok(
            snapshot.spare_fan_pose, episode.fan_bay_xy, episode.chassis_yaw_rad, FAN_SIZE_XYZ[2], cfg
        )
        fan_force_ok = cfg.min_seating_force_n <= tel.fan_bay_seating_force_n <= cfg.max_safe_seating_force_n
        fan_ok = (fan_clear >= cfg.min_faulty_removal_clearance_m) and spare_fan_ok and fan_force_ok
    else:
        healthy_fan_ok, fan_err = _module_seated_ok(
            snapshot.fan_in_bay_pose, episode.fan_bay_xy, episode.chassis_yaw_rad, FAN_SIZE_XYZ[2], cfg
        )
        fan_clear = 0.0
        fan_ok = healthy_fan_ok

    # 3. Breaker subsystem
    breaker_ok = tel.breaker_q_m >= cfg.min_breaker_engaged_q_m

    return dimm_ok, fan_ok, breaker_ok, {
        "dimm_xy_err": spare_err,
        "dimm_faulty_clear": faulty_clear,
        "fan_xy_err": fan_err,
        "fan_faulty_clear": fan_clear,
        "breaker_q": tel.breaker_q_m,
    }


def evaluate_rubric(
    snapshot: SceneSnapshot,
    episode: EpisodeSpec,
    cfg: RubricCfg = RubricCfg(),
) -> RubricReport:
    """Deterministically verify all Task #20 multi-fault restoration rubric criteria."""
    tel = snapshot.telemetry
    dimm_ok, fan_ok, breaker_ok, details = evaluate_subsystem_health(snapshot, episode, cfg)
    all_resolved_ok = dimm_ok and fan_ok and breaker_ok

    diag_ok = (
        tel.diagnostics_passed
        and tel.diagnostics_run_count >= 1
        and tel.peak_diag_press_force_n >= cfg.min_diag_press_force_n
    )
    no_damage_ok = tel.peak_cpu_keepout_force_n <= cfg.max_cpu_keepout_force_n
    integrity_ok = tel.unintended_drops == 0

    criteria = (
        RubricCriterion(
            name="dimm_subsystem_healthy",
            passed=dimm_ok,
            value=round(details["dimm_xy_err"], 5),
            threshold=f"fault={episode.dimm_fault}, xy <= {cfg.max_module_xy_error_m * 1000:.1f} mm",
            detail=(
                f"dimm_fault={episode.dimm_fault}, xy_err={details['dimm_xy_err'] * 1000:.2f} mm, "
                f"clear={details['dimm_faulty_clear'] * 1000:.1f} mm, seat_f={tel.dimm_bay_seating_force_n:.2f} N"
            ),
        ),
        RubricCriterion(
            name="fan_subsystem_healthy",
            passed=fan_ok,
            value=round(details["fan_xy_err"], 5),
            threshold=f"fault={episode.fan_fault}, xy <= {cfg.max_module_xy_error_m * 1000:.1f} mm",
            detail=(
                f"fan_fault={episode.fan_fault}, xy_err={details['fan_xy_err'] * 1000:.2f} mm, "
                f"clear={details['fan_faulty_clear'] * 1000:.1f} mm, seat_f={tel.fan_bay_seating_force_n:.2f} N"
            ),
        ),
        RubricCriterion(
            name="breaker_subsystem_healthy",
            passed=breaker_ok,
            value=round(details["breaker_q"], 5),
            threshold=f"q >= {cfg.min_breaker_engaged_q_m * 1000:.1f} mm",
            detail=f"breaker_fault={episode.breaker_fault}, q={details['breaker_q'] * 1000:.2f} mm",
        ),
        RubricCriterion(
            name="all_faults_resolved",
            passed=all_resolved_ok,
            value=1.0 if all_resolved_ok else 0.0,
            threshold=f"pair={episode.fault_pair.value} all resolved",
            detail=f"dimm={dimm_ok}, fan={fan_ok}, breaker={breaker_ok}",
        ),
        RubricCriterion(
            name="diagnostics_passed",
            passed=diag_ok,
            value=1.0 if diag_ok else 0.0,
            threshold=f"POST button >= {cfg.min_diag_press_force_n:.2f} N after resolution",
            detail=(
                f"passed={tel.diagnostics_passed}, runs={tel.diagnostics_run_count}, "
                f"btn_force={tel.peak_diag_press_force_n:.3f} N"
            ),
        ),
        RubricCriterion(
            name="no_chassis_damage",
            passed=no_damage_ok,
            value=round(float(tel.peak_cpu_keepout_force_n), 4),
            threshold=f"cpu_keepout <= {cfg.max_cpu_keepout_force_n:.1f} N",
            detail=f"peak_cpu_keepout_force={tel.peak_cpu_keepout_force_n:.3f} N",
        ),
        RubricCriterion(
            name="manipulation_integrity",
            passed=integrity_ok,
            value=float(tel.unintended_drops),
            threshold="drops == 0",
            detail=f"unintended_drops={tel.unintended_drops}",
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
