"""Pure deterministic verification rubric for Task #11: Jammed Server Rail Recovery."""

from __future__ import annotations

from faultbench.core.types import RubricCriterion, RubricReport
from faultbench_tasks.mechanical_repair.jammed_server_rail_recovery.cfg import RubricCfg
from faultbench_tasks.mechanical_repair.jammed_server_rail_recovery.domain import (
    EpisodeSpec,
    SceneSnapshot,
)


def evaluate_rubric(
    snapshot: SceneSnapshot,
    episode: EpisodeSpec,
    cfg: RubricCfg,
) -> RubricReport:
    """Deterministically verify contact diagnosis, jam clearance, full rail travel, and friction."""
    tel = snapshot.telemetry
    travel_ok = (
        tel.travel_span_m >= cfg.min_travel_span_m
        and tel.max_rail_q_m >= cfg.min_max_extension_m
        and tel.min_rail_q_m <= cfg.max_min_retraction_m
    )

    criteria = (
        RubricCriterion(
            name="jam_diagnosed",
            passed=bool(tel.jam_diagnosed),
            value=1.0 if tel.jam_diagnosed else 0.0,
            threshold="==1",
            detail=f"jam_diagnosed={tel.jam_diagnosed}",
        ),
        RubricCriterion(
            name="jam_cleared",
            passed=bool(tel.jam_cleared),
            value=1.0 if tel.jam_cleared else 0.0,
            threshold="==1",
            detail=f"jam_cleared={tel.jam_cleared} ({episode.jam_variant.value} on {episode.rail_side.value})",
        ),
        RubricCriterion(
            name="full_rail_travel",
            passed=travel_ok,
            value=float(tel.travel_span_m),
            threshold=f"span>={cfg.min_travel_span_m:.2f}m (min<={cfg.max_min_retraction_m:.2f}, max>={cfg.min_max_extension_m:.2f})",
            detail=(
                f"span={tel.travel_span_m:.4f}m, min_q={tel.min_rail_q_m:.4f}m, "
                f"max_q={tel.max_rail_q_m:.4f}m"
            ),
        ),
        RubricCriterion(
            name="friction_within_limits",
            passed=tel.effective_friction_n <= cfg.max_rail_friction_n,
            value=float(tel.effective_friction_n),
            threshold=f"<={cfg.max_rail_friction_n:.1f}N",
            detail=f"effective_friction={tel.effective_friction_n:.2f}N",
        ),
        RubricCriterion(
            name="no_structural_damage",
            passed=(not tel.structural_damage) and (tel.peak_sled_contact_force_n <= cfg.max_structural_force_n),
            value=float(tel.peak_sled_contact_force_n),
            threshold=f"<={cfg.max_structural_force_n:.1f}N & intact",
            detail=f"peak_sled_force={tel.peak_sled_contact_force_n:.2f}N, damage={tel.structural_damage}",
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
