"""Pure deterministic rubric verifier for Task #19: Electrical fault diagnosis using multimeter probes.

Matches ``docs/task_inventory.md`` ("Correct fault localization; no shorts"):
- Verifies bimanual GND reference establishment on TP_GND via SensorContact
- Verifies real physical probing of the injected faulty rail simultaneously with GND
- Verifies exact fault localization confirmed physically on the matching DIAG_* pad
- Verifies zero electrical shorts (zero short-hazard busbar contact, zero bridging)
- Verifies safe probe contact force within [min, max_safe] and zero probe drops
"""

from __future__ import annotations

from faultbench.core.types import RubricCriterion, RubricReport
from faultbench_tasks.fault_diagnosis.electrical_fault_diagnosis_multimeter.cfg import RubricCfg
from faultbench_tasks.fault_diagnosis.electrical_fault_diagnosis_multimeter.domain import (
    EpisodeSpec,
    SceneSnapshot,
)


def evaluate_rubric(
    snapshot: SceneSnapshot,
    episode: EpisodeSpec,
    cfg: RubricCfg = RubricCfg(),
) -> RubricReport:
    """Deterministically verify all electrical fault diagnosis rubric criteria."""
    el = snapshot.electrical
    audit = snapshot.probe_audit

    # 1. Black COM probe established GND reference via real SensorContact
    gnd_ok = el.gnd_contact_established and el.gnd_contact_force_n >= cfg.min_probe_contact_force_n

    # 2. Red V/Ohm probe physically probed the actual faulty rail while GND was referenced
    probed_ok = el.faulty_rail_detected

    # 3. Correct fault localization physically confirmed on the matching diagnostic pad
    localized_ok = (
        el.localized_fault_rail == episode.faulty_rail.value
        and el.peak_diag_press_force_n >= cfg.min_diag_press_force_n
    )

    # 4. Zero electrical shorts (no short-hazard busbar contact or dual-rail bridging)
    no_shorts_ok = (
        el.short_circuit_count == 0
        and el.peak_short_bus_force_n <= cfg.max_short_bus_force_n
    )

    # 5. Safe probe contact force (genuine contact without smashing PCB)
    safe_force_ok = (
        cfg.min_probe_contact_force_n <= el.peak_probe_force_n <= cfg.max_safe_probe_force_n
    )

    # 6. Bimanual probe handling integrity (both probes grasped, zero drops)
    integrity_ok = (
        audit.black_probe_grasped
        and audit.red_probe_grasped
        and audit.unintended_drops == 0
    )

    criteria = (
        RubricCriterion(
            name="gnd_reference_established",
            passed=gnd_ok,
            value=round(float(el.gnd_contact_force_n), 4),
            threshold=f"contact >= {cfg.min_probe_contact_force_n:.2f} N on TP_GND",
            detail=f"gnd_established={el.gnd_contact_established}, peak_gnd_force={el.gnd_contact_force_n:.3f} N",
        ),
        RubricCriterion(
            name="faulty_rail_probed",
            passed=probed_ok,
            value=1.0 if probed_ok else 0.0,
            threshold=f"bimanual reading on {episode.faulty_rail.value}",
            detail=(
                f"faulty_rail={episode.faulty_rail.value} ({episode.fault_type.value}), "
                f"detected={el.faulty_rail_detected}, readings={el.probed_readings_v or {}}"
            ),
        ),
        RubricCriterion(
            name="correct_fault_localization",
            passed=localized_ok,
            value=1.0 if localized_ok else 0.0,
            threshold=f"localized == {episode.faulty_rail.value}",
            detail=(
                f"localized={el.localized_fault_rail} vs expected={episode.faulty_rail.value}, "
                f"diag_press_force={el.peak_diag_press_force_n:.3f} N"
            ),
        ),
        RubricCriterion(
            name="no_shorts",
            passed=no_shorts_ok,
            value=float(el.short_circuit_count),
            threshold=f"shorts == 0, bus_force <= {cfg.max_short_bus_force_n:.2f} N",
            detail=(
                f"short_events={el.short_circuit_count}, "
                f"peak_short_bus_force={el.peak_short_bus_force_n:.3f} N"
            ),
        ),
        RubricCriterion(
            name="safe_probe_force",
            passed=safe_force_ok,
            value=round(float(el.peak_probe_force_n), 4),
            threshold=f"{cfg.min_probe_contact_force_n:.2f} <= F <= {cfg.max_safe_probe_force_n:.1f} N",
            detail=f"peak_probe_force={el.peak_probe_force_n:.3f} N",
        ),
        RubricCriterion(
            name="bimanual_probe_integrity",
            passed=integrity_ok,
            value=float(audit.unintended_drops),
            threshold="both probes grasped, drops == 0",
            detail=(
                f"black_grasped={audit.black_probe_grasped}, red_grasped={audit.red_probe_grasped}, "
                f"drops={audit.unintended_drops}"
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
