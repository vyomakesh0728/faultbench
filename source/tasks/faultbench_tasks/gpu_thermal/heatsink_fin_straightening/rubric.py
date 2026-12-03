"""Pure deterministic rubric verifier for GPU heatsink fin straightening (Task #3, P3)."""

from __future__ import annotations

import math

from faultbench.core.types import RubricCriterion, RubricReport
from faultbench_tasks.gpu_thermal.heatsink_fin_straightening.cfg import FinPhysicsCfg, RubricCfg
from faultbench_tasks.gpu_thermal.heatsink_fin_straightening.domain import (
    EpisodeSpec,
    SafetyTelemetry,
    SceneSnapshot,
)


def evaluate_rubric(
    snapshot: SceneSnapshot,
    episode: EpisodeSpec,
    cfg: RubricCfg = RubricCfg(),
    fin_cfg: FinPhysicsCfg = FinPhysicsCfg(),
    safety: SafetyTelemetry | None = None,
) -> RubricReport:
    """Deterministically verify all heatsink fin straightening rubric criteria."""
    telemetry = safety if safety is not None else snapshot.safety
    audit = snapshot.stage_audit

    # 1. Target & all fin angles restored near vertical (0 rad)
    target_fin = snapshot.fins[episode.target_fin_index]
    max_angle = max(abs(f.angle_rad) for f in snapshot.fins)
    max_rest = max(abs(f.rest_angle_rad) for f in snapshot.fins)
    angle_ok = (
        abs(target_fin.angle_rad) <= cfg.max_residual_angle_rad
        and abs(target_fin.rest_angle_rad) <= cfg.max_residual_angle_rad
        and max_angle <= cfg.max_residual_angle_rad
    )

    # 2. Adjacent fin tip spacing restored to nominal pitch
    spacings = [
        snapshot.fins[i + 1].tip_local_x_m - snapshot.fins[i].tip_local_x_m
        for i in range(len(snapshot.fins) - 1)
    ]
    max_spacing_err = max(abs(s - fin_cfg.fin_pitch_m) for s in spacings)
    spacing_ok = max_spacing_err <= cfg.max_spacing_error_m

    # 3. No fin fracture and peak fin contact force within safe aluminum yield envelope
    fractured_count = sum(1 for f in snapshot.fins if f.fractured)
    no_fracture_ok = (
        fractured_count == 0
        and telemetry.peak_fin_contact_force_n <= cfg.max_safe_fin_force_n
    )

    # 4. Controlled physical reshaping contact observed on the target fin
    reshaping_contact_ok = (
        telemetry.peak_target_fin_force_n >= cfg.min_reshaping_force_n
        and audit.reshaping_contact_verified
    )

    # 5. Neighboring non-target fins remained undamaged / unbent
    neighbor_ok = telemetry.max_neighbor_angle_rad <= cfg.max_neighbor_angle_rad

    # 6. Stage integrity: tool grasped via finger SensorContact, zero drops, stored upright in cradle
    drop_count = len(audit.unintended_drops)
    cx, cy = episode.tool_cradle_xy
    tool_dist_to_cradle = math.hypot(snapshot.tool_pose.pos[0] - cx, snapshot.tool_pose.pos[1] - cy)
    tool_in_cradle = (
        tool_dist_to_cradle <= 0.030
        and snapshot.tool_pose.pos[2] >= episode.cradle_top_z + 0.025
    )
    released_ok = snapshot.grasp.holding is None and snapshot.gripper_width >= 0.022
    stage_ok = (
        drop_count == 0
        and audit.tool_grasped
        and tool_in_cradle
        and released_ok
    )

    criteria = (
        RubricCriterion(
            name="fin_angle_restored",
            passed=angle_ok,
            value=round(abs(target_fin.angle_rad), 5),
            threshold=f"<= {cfg.max_residual_angle_rad:.3f} rad ({math.degrees(cfg.max_residual_angle_rad):.1f} deg)",
            detail=(
                f"Target fin_{target_fin.fin_index} angle={math.degrees(target_fin.angle_rad):.2f} deg "
                f"(rest={math.degrees(target_fin.rest_angle_rad):.2f} deg, max_all={math.degrees(max_angle):.2f} deg)"
            ),
        ),
        RubricCriterion(
            name="fin_spacing_restored",
            passed=spacing_ok,
            value=round(max_spacing_err, 5),
            threshold=f"<= {cfg.max_spacing_error_m * 1000.0:.1f} mm from {fin_cfg.fin_pitch_m * 1000.0:.1f} mm pitch",
            detail=f"Max adjacent fin tip spacing error={max_spacing_err * 1000.0:.2f} mm",
        ),
        RubricCriterion(
            name="no_fracture",
            passed=no_fracture_ok,
            value=round(telemetry.peak_fin_contact_force_n, 4),
            threshold=f"0 fractured & peak force <= {cfg.max_safe_fin_force_n:.1f} N",
            detail=f"fractured={fractured_count}, peak_fin_force={telemetry.peak_fin_contact_force_n:.3f} N",
        ),
        RubricCriterion(
            name="controlled_reshaping_contact",
            passed=reshaping_contact_ok,
            value=round(telemetry.peak_target_fin_force_n, 4),
            threshold=f">= {cfg.min_reshaping_force_n:.2f} N",
            detail=f"Peak target fin contact force={telemetry.peak_target_fin_force_n:.3f} N",
        ),
        RubricCriterion(
            name="neighbor_fins_intact",
            passed=neighbor_ok,
            value=round(telemetry.max_neighbor_angle_rad, 5),
            threshold=f"<= {cfg.max_neighbor_angle_rad:.3f} rad ({math.degrees(cfg.max_neighbor_angle_rad):.1f} deg)",
            detail=f"Max neighbor fin deflection={math.degrees(telemetry.max_neighbor_angle_rad):.2f} deg",
        ),
        RubricCriterion(
            name="stage_integrity",
            passed=stage_ok,
            value=float(drop_count),
            threshold="0 drops, tool grasped, stored upright in cradle & released",
            detail=(
                f"drops={drop_count}, tool_grasped={audit.tool_grasped}, "
                f"tool_in_cradle={tool_in_cradle} (dist={tool_dist_to_cradle * 1000.0:.1f} mm, "
                f"z={snapshot.tool_pose.pos[2] * 1000.0:.1f} mm), released={released_ok}"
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
