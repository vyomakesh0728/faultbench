"""Pure deterministic rubric for Task #18: Optical Fiber Inspection & Scratch Detection.

Matches ``docs/task_inventory.md``: "Correct defect localization and classification".
"""

from __future__ import annotations

from faultbench.core.types import RubricCriterion, RubricReport
from faultbench_tasks.networking.optical_fiber_inspection_scratch_detection.cfg import (
    OpticsCfg,
    RubricCfg,
)
from faultbench_tasks.networking.optical_fiber_inspection_scratch_detection.domain import (
    EpisodeSpec,
    SceneSnapshot,
)


def evaluate_rubric(
    snapshot: SceneSnapshot,
    episode: EpisodeSpec,
    rubric_cfg: RubricCfg,
    optics_cfg: OpticsCfg,
) -> RubricReport:
    """Deterministically evaluate all 5 criteria for optical fiber inspection & scratch detection."""
    tel = snapshot.telemetry
    criteria: list[RubricCriterion] = []

    # 1. Optical scope picked from dock cleanly
    criteria.append(
        RubricCriterion(
            name="scope_picked",
            passed=tel.scope_picked,
            value=1.0 if tel.scope_picked else 0.0,
            threshold="==1",
            detail=f"scope_picked={tel.scope_picked}",
        )
    )

    # 2. All 3 ferrule ports scanned in focus
    expected_ports = {p.port_id for p in episode.ports}
    scanned_set = set(tel.ports_scanned)
    all_scanned = expected_ports.issubset(scanned_set)
    criteria.append(
        RubricCriterion(
            name="all_ports_scanned",
            passed=all_scanned,
            value=float(len(scanned_set)),
            threshold=f"=={len(expected_ports)} in-focus",
            detail=f"scanned={sorted(scanned_set)} / expected={sorted(expected_ports)}",
        )
    )

    # 3. Defect localized accurately (capture trigger fired over true defective port in focus)
    loc_ok = (
        tel.localization_triggered
        and tel.localized_port_id == episode.defect_port_id
        and tel.localization_xy_error_m <= rubric_cfg.max_localization_error_m
        and tel.localization_focus_quality >= optics_cfg.min_focus_quality
    )
    criteria.append(
        RubricCriterion(
            name="defect_localized",
            passed=loc_ok,
            value=round(tel.localization_xy_error_m, 5),
            threshold=(
                f"port=={episode.defect_port_id}, xy<={rubric_cfg.max_localization_error_m:.3f}m, "
                f"focus>={optics_cfg.min_focus_quality:.2f}"
            ),
            detail=(
                f"triggered={tel.localization_triggered}, port={tel.localized_port_id} "
                f"(true={episode.defect_port_id}), xy_err={tel.localization_xy_error_m * 1000:.2f}mm, "
                f"focus={tel.localization_focus_quality:.2f}"
            ),
        )
    )

    # 4. Defect classified accurately on physical diagnostic console (only the true class button pressed)
    pressed_set = set(tel.pressed_classes)
    class_ok = (
        pressed_set == {episode.defect_class}
        and tel.peak_button_force_n >= rubric_cfg.min_button_press_force_n
    )
    criteria.append(
        RubricCriterion(
            name="defect_classified",
            passed=class_ok,
            value=1.0 if class_ok else 0.0,
            threshold=f"pressed==[{episode.defect_class.value}] & F>={rubric_cfg.min_button_press_force_n}N",
            detail=(
                f"pressed={[c.value for c in tel.pressed_classes]}, "
                f"true={episode.defect_class.value}, btn_F={tel.peak_button_force_n:.2f}N"
            ),
        )
    )

    # 5. Non-contact optical safety: no ceramic ferrule collision damage
    safe_ok = tel.peak_ferrule_contact_force_n <= rubric_cfg.max_ferrule_contact_force_n
    criteria.append(
        RubricCriterion(
            name="no_ferrule_damage",
            passed=safe_ok,
            value=round(tel.peak_ferrule_contact_force_n, 4),
            threshold=f"<={rubric_cfg.max_ferrule_contact_force_n:.2f}N",
            detail=f"Peak ceramic ferrule contact force={tel.peak_ferrule_contact_force_n:.3f}N",
        )
    )

    failed = tuple(c.name for c in criteria if not c.passed)
    passed_count = sum(1 for c in criteria if c.passed)
    return RubricReport(
        passed=(len(failed) == 0),
        score=passed_count / len(criteria),
        criteria=tuple(criteria),
        failure_reasons=failed,
    )
