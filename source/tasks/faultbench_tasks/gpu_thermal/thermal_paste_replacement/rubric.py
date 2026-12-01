"""Pure deterministic rubric verifier for GPU thermal paste replacement (Task #1, P2)."""

from __future__ import annotations

import math

from shapely.affinity import rotate, translate
from shapely.geometry import Point, box

from faultbench.core.types import RubricCriterion, RubricReport
from faultbench_assets.hardware.gpu_pcb import GPU_PCB_SPEC
from faultbench_tasks.gpu_thermal.thermal_paste_replacement.cfg import RubricCfg
from faultbench_tasks.gpu_thermal.thermal_paste_replacement.domain import (
    EpisodeSpec,
    SafetyTelemetry,
    SceneSnapshot,
)


def _pcb_polygon(episode: EpisodeSpec):
    hx = 0.5 * GPU_PCB_SPEC.pcb_size[0]
    hy = 0.5 * GPU_PCB_SPEC.pcb_size[1]
    rect = box(-hx, -hy, hx, hy)
    if abs(episode.pcb_yaw_rad) > 1e-9:
        rect = rotate(rect, episode.pcb_yaw_rad, origin=(0.0, 0.0), use_radians=True)
    return translate(rect, xoff=episode.pcb_xy[0], yoff=episode.pcb_xy[1])


def evaluate_rubric(
    snapshot: SceneSnapshot,
    episode: EpisodeSpec,
    cfg: RubricCfg = RubricCfg(),
    safety: SafetyTelemetry | None = None,
) -> RubricReport:
    """Deterministically verify all thermal paste replacement rubric criteria."""
    telemetry = safety if safety is not None else snapshot.safety
    grid = snapshot.paste_grid
    audit = snapshot.stage_audit

    # 1. Old dried thermal paste removed below residue thresholds
    mean_res = grid.mean_residue
    max_res = grid.max_residue
    residue_ok = (mean_res <= cfg.max_mean_residue_ratio) and (max_res <= cfg.max_cell_residue_ratio)

    # 2. Fresh thermal paste coverage across the GPU silicon die
    cov_ratio = grid.coverage_ratio(cfg.min_cell_thickness_mm)
    coverage_ok = cov_ratio >= cfg.min_coverage_ratio

    # 3. Fresh thermal paste thickness within spec, uniform, and minimal off-die spillover
    mean_thick, std_thick = grid.covered_thickness_stats(cfg.min_cell_thickness_mm)
    total_dispensed = grid.total_fresh_mm + grid.off_die_spill_mm
    spill_ratio = (grid.off_die_spill_mm / total_dispensed) if total_dispensed > 1e-6 else 0.0
    thickness_ok = (
        cfg.min_mean_thickness_mm <= mean_thick <= cfg.max_mean_thickness_mm
        and std_thick <= cfg.max_thickness_std_mm
        and spill_ratio <= cfg.max_spillover_ratio
    )

    # 4. No GPU die or VRM impact damage (from label-verified SensorContact)
    no_die_damage_ok = (
        telemetry.peak_die_contact_force_n <= cfg.max_die_contact_force_n
        and telemetry.peak_vrm_contact_force_n <= cfg.max_vrm_contact_force_n
    )

    # 5. Controlled physical wiping contact observed on the die
    wipe_contact_ok = (
        telemetry.peak_wipe_contact_force_n >= cfg.min_wipe_contact_force_n
        and audit.wipe_contact_verified
    )

    # 6. No fresh paste dispensed onto uncleaned old residue
    no_contam_ok = grid.contaminated_cells == 0

    # 7. Stage integrity: both tools grasped via finger SensorContact, zero drops, parked off PCB
    pcb_poly = _pcb_polygon(episode)
    wipe_off_pcb = not pcb_poly.contains(Point(snapshot.wipe_tool_pose.pos[0], snapshot.wipe_tool_pose.pos[1]))
    syringe_off_pcb = not pcb_poly.contains(Point(snapshot.syringe_tool_pose.pos[0], snapshot.syringe_tool_pose.pos[1]))
    drop_count = len(audit.unintended_drops)
    tools_released = snapshot.grasp.holding is None and snapshot.gripper_width >= 0.022
    stage_ok = (
        drop_count == 0
        and audit.wipe_tool_grasped
        and audit.syringe_tool_grasped
        and audit.dispense_active_verified
        and wipe_off_pcb
        and syringe_off_pcb
        and tools_released
    )

    criteria = (
        RubricCriterion(
            name="old_paste_removed",
            passed=residue_ok,
            value=round(mean_res, 5),
            threshold=f"mean <= {cfg.max_mean_residue_ratio:.2f}, max <= {cfg.max_cell_residue_ratio:.2f}",
            detail=f"Old paste residue mean={mean_res * 100.0:.1f}%, max={max_res * 100.0:.1f}%",
        ),
        RubricCriterion(
            name="paste_coverage",
            passed=coverage_ok,
            value=round(cov_ratio, 5),
            threshold=f">= {cfg.min_coverage_ratio:.2f} (cell >= {cfg.min_cell_thickness_mm:.2f} mm)",
            detail=f"Fresh thermal paste die coverage={cov_ratio * 100.0:.1f}%",
        ),
        RubricCriterion(
            name="paste_thickness",
            passed=thickness_ok,
            value=round(mean_thick, 5),
            threshold=(
                f"{cfg.min_mean_thickness_mm:.2f} <= mean <= {cfg.max_mean_thickness_mm:.2f} mm, "
                f"std <= {cfg.max_thickness_std_mm:.3f} mm, spill <= {cfg.max_spillover_ratio:.2f}"
            ),
            detail=(
                f"mean={mean_thick:.3f} mm, std={std_thick:.3f} mm, "
                f"spillover={spill_ratio * 100.0:.1f}%"
            ),
        ),
        RubricCriterion(
            name="no_die_damage",
            passed=no_die_damage_ok,
            value=round(telemetry.peak_die_contact_force_n, 4),
            threshold=f"die <= {cfg.max_die_contact_force_n:.1f} N, vrm <= {cfg.max_vrm_contact_force_n:.1f} N",
            detail=(
                f"Peak die force={telemetry.peak_die_contact_force_n:.3f} N, "
                f"peak VRM force={telemetry.peak_vrm_contact_force_n:.3f} N"
            ),
        ),
        RubricCriterion(
            name="controlled_wipe_contact",
            passed=wipe_contact_ok,
            value=round(telemetry.peak_wipe_contact_force_n, 4),
            threshold=f">= {cfg.min_wipe_contact_force_n:.2f} N",
            detail=f"Peak wipe contact force={telemetry.peak_wipe_contact_force_n:.3f} N",
        ),
        RubricCriterion(
            name="no_contamination",
            passed=no_contam_ok,
            value=float(grid.contaminated_cells),
            threshold="== 0 contaminated cells",
            detail=f"Cells dispensed over uncleaned residue={grid.contaminated_cells}",
        ),
        RubricCriterion(
            name="stage_integrity",
            passed=stage_ok,
            value=float(drop_count),
            threshold="0 drops, wipe & syringe grasped, dispense verified, tools parked off PCB",
            detail=(
                f"drops={drop_count}, wipe_grasp={audit.wipe_tool_grasped}, "
                f"syringe_grasp={audit.syringe_tool_grasped}, dispense={audit.dispense_active_verified}, "
                f"off_pcb=({wipe_off_pcb},{syringe_off_pcb}), released={tools_released}"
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
