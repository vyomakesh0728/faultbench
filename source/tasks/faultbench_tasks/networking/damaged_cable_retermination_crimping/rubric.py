"""Pure deterministic rubric for Task #17: Damaged Cable Retermination & Crimping.

Matches ``docs/task_inventory.md``: "Correct pinout and modeled pull strength".
"""

from __future__ import annotations

import math

from faultbench.core.types import RubricCriterion, RubricReport
from faultbench_tasks.networking.damaged_cable_retermination_crimping.cfg import RubricCfg
from faultbench_tasks.networking.damaged_cable_retermination_crimping.domain import (
    EpisodeSpec,
    SceneSnapshot,
    compute_modeled_pull_strength_n,
)


def evaluate_rubric(
    snapshot: SceneSnapshot,
    episode: EpisodeSpec,
    cfg: RubricCfg,
) -> RubricReport:
    """Deterministically evaluate all 6 criteria for cable retermination & crimping."""
    tel = snapshot.telemetry
    criteria: list[RubricCriterion] = []

    # 1. Damaged end cut and cleared from work fixture
    dmg_p = snapshot.damaged_end_pose.pos
    dmg_clear = math.hypot(dmg_p[0] - episode.cutter_xy[0], dmg_p[1] - episode.cutter_xy[1])
    cut_ok = (
        tel.damaged_end_severed
        and tel.peak_cut_force_n >= cfg.min_cut_force_n
        and dmg_clear >= cfg.min_scrap_clearance_m
    )
    criteria.append(
        RubricCriterion(
            name="damaged_end_cut",
            passed=cut_ok,
            value=round(dmg_clear, 5),
            threshold=f"severed & F>={cfg.min_cut_force_n}N & clear>={cfg.min_scrap_clearance_m}m",
            detail=(
                f"severed={tel.damaged_end_severed}, cut_F={tel.peak_cut_force_n:.2f}N, "
                f"clearance={dmg_clear * 1000:.1f}mm"
            ),
        )
    )

    # 2. Jacket stripped cleanly via bimanual pull
    strip_ok = tel.jacket_stripped and tel.bimanual_strip_verified
    criteria.append(
        RubricCriterion(
            name="jacket_stripped",
            passed=strip_ok,
            value=round(tel.peak_strip_sep_m, 5),
            threshold="stripped & bimanual_verified",
            detail=(
                f"stripped={tel.jacket_stripped}, bimanual={tel.bimanual_strip_verified}, "
                f"peak_sep={tel.peak_strip_sep_m * 1000:.1f}mm"
            ),
        )
    )

    # 3. Correct pinout modular plug seated on cable tip
    pinout_ok = (
        tel.plug_seated
        and tel.installed_pinout == episode.required_pinout
        and tel.installed_plug_id is not None
    )
    criteria.append(
        RubricCriterion(
            name="correct_pinout",
            passed=pinout_ok,
            value=1.0 if pinout_ok else 0.0,
            threshold=f"seated & pinout=={episode.required_pinout.value}",
            detail=(
                f"seated={tel.plug_seated}, installed="
                f"{None if tel.installed_pinout is None else tel.installed_pinout.value}, "
                f"required={episode.required_pinout.value}"
            ),
        )
    )

    # 4. Crimp completed with sufficient die force & travel
    crimp_ok = (
        tel.plug_at_crimper_during_press
        and tel.peak_crimp_force_n >= cfg.min_crimp_force_n
        and tel.peak_crimp_travel_mm >= cfg.min_crimp_travel_mm
    )
    criteria.append(
        RubricCriterion(
            name="crimp_completed",
            passed=crimp_ok,
            value=round(tel.peak_crimp_force_n, 4),
            threshold=f"at_crimper & F>={cfg.min_crimp_force_n}N & travel>={cfg.min_crimp_travel_mm}mm",
            detail=(
                f"at_crimper={tel.plug_at_crimper_during_press}, "
                f"crimp_F={tel.peak_crimp_force_n:.2f}N, travel={tel.peak_crimp_travel_mm:.2f}mm"
            ),
        )
    )

    # 5. Modeled pull strength meets TIA-568 retention specification
    pull_strength_n = compute_modeled_pull_strength_n(
        telemetry=tel,
        required_pinout=episode.required_pinout,
        min_crimp_force_n=cfg.min_crimp_force_n,
        max_safe_crimp_force_n=cfg.max_safe_crimp_force_n,
        min_crimp_travel_mm=cfg.min_crimp_travel_mm,
    )
    pull_ok = pull_strength_n >= cfg.min_pull_strength_n
    criteria.append(
        RubricCriterion(
            name="pull_strength_pass",
            passed=pull_ok,
            value=round(pull_strength_n, 3),
            threshold=f">={cfg.min_pull_strength_n:.1f}N",
            detail=f"Modeled pull retention strength={pull_strength_n:.1f}N",
        )
    )

    # 6. No housing crush (crimp force within safe upper limit)
    no_crush_ok = tel.peak_crimp_force_n <= cfg.max_safe_crimp_force_n
    criteria.append(
        RubricCriterion(
            name="no_housing_crush",
            passed=no_crush_ok,
            value=round(tel.peak_crimp_force_n, 4),
            threshold=f"<={cfg.max_safe_crimp_force_n:.1f}N",
            detail=f"Peak crimp force={tel.peak_crimp_force_n:.2f}N",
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
