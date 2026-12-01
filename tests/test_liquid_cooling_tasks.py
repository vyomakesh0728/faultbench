"""End-to-end physics, rubric, verification, and replay tests for Liquid Cooling tasks (#13, #14, #15)."""

from __future__ import annotations

import pytest

from faultbench.core.verify import VerificationConfig, verify_task
from faultbench.sim.dual_fr3 import FR3Kinematics
from faultbench_tasks.liquid_cooling.cold_plate_unclogging import (
    ColdPlateUncloggingEnv,
    TaskCfg as ColdPlateTaskCfg,
    make_policy as make_cold_plate_policy,
    sample_episode_spec as sample_cold_plate_episode,
)
from faultbench_tasks.liquid_cooling.coolant_leak_detection_isolation import (
    CoolantLeakDetectionIsolationEnv,
    TaskCfg as LeakTaskCfg,
    make_policy as make_leak_policy,
    sample_episode_spec as sample_leak_episode,
)
from faultbench_tasks.liquid_cooling.coolant_oring_seal_replacement import (
    CoolantOringSealReplacementEnv,
    TaskCfg as OringTaskCfg,
    make_policy as make_oring_policy,
    sample_episode_spec as sample_oring_episode,
)


@pytest.fixture(scope="module")
def shared_kinematics() -> FR3Kinematics:
    return FR3Kinematics()


def test_seeded_episode_sampling_is_deterministic_across_all_three_tasks() -> None:
    assert sample_oring_episode(42, OringTaskCfg()) == sample_oring_episode(42, OringTaskCfg())
    assert sample_oring_episode(0, OringTaskCfg()) != sample_oring_episode(7, OringTaskCfg())

    assert sample_cold_plate_episode(42, ColdPlateTaskCfg()) == sample_cold_plate_episode(42, ColdPlateTaskCfg())
    assert sample_cold_plate_episode(0, ColdPlateTaskCfg()) != sample_cold_plate_episode(7, ColdPlateTaskCfg())

    assert sample_leak_episode(42, LeakTaskCfg()) == sample_leak_episode(42, LeakTaskCfg())
    assert sample_leak_episode(0, LeakTaskCfg()) != sample_leak_episode(7, LeakTaskCfg())


def test_task13_coolant_oring_seal_replacement_verify_task(shared_kinematics: FR3Kinematics) -> None:
    cfg = VerificationConfig(
        seeds=(0, 7, 19, 42),
        max_steps=750,
        expected_coverage={"port": 3, "seal": 3},
        expected_failures={
            "fail_wrong_seal_size": "correct_seal_selected",
            "fail_unseated_seal": "seal_seated_alignment",
            "fail_skip_pressure_test": "pressure_test_passed",
        },
        metric_bounds={
            "comp_mm": (0.08, 5.0),
            "valve_rad": (1.05, 1.70),
            "pressure_kpa": (235.0, 260.0),
        },
    )
    report = verify_task(
        env_factory=CoolantOringSealReplacementEnv,
        policy_factory=lambda name: make_oring_policy(name, kinematics=shared_kinematics),
        cfg=cfg,
    )
    assert report.task_id == "liquid_cooling/coolant_oring_seal_replacement"
    assert report.passed is True
    assert report.coverage_ok is True
    assert report.seed_reports[0].replay_exact is True
    for r in report.seed_reports:
        assert r.telemetry_ok is True
        assert r.finite_ok is True
        assert r.tunnel_ok is True
        assert r.warnings_count == 0
        assert r.rubric_passed is True
        assert r.score == pytest.approx(1.0)
    assert all(f.caught for f in report.failure_reports)


def test_task14_cold_plate_unclogging_verify_task(shared_kinematics: FR3Kinematics) -> None:
    cfg = VerificationConfig(
        seeds=(0, 7, 19, 42),
        max_steps=900,
        expected_coverage={"lane": 3, "debris": 2},
        expected_failures={
            "fail_wrong_channel": "clog_cleared",
            "fail_excessive_fin_force": "no_fin_damage",
            "fail_cover_not_reseated": "cover_reseated",
        },
        metric_bounds={
            "flow_lpm": (3.1, 4.0),
            "dp_kpa": (10.0, 35.0),
            "fin_n": (0.0, 5.0),
            "diag": (1.0, 1.0),
        },
    )
    report = verify_task(
        env_factory=ColdPlateUncloggingEnv,
        policy_factory=lambda name: make_cold_plate_policy(name, kinematics=shared_kinematics),
        cfg=cfg,
    )
    assert report.task_id == "liquid_cooling/cold_plate_unclogging"
    assert report.passed is True
    assert report.coverage_ok is True
    assert report.seed_reports[0].replay_exact is True
    for r in report.seed_reports:
        assert r.telemetry_ok is True
        assert r.finite_ok is True
        assert r.tunnel_ok is True
        assert r.warnings_count == 0
        assert r.rubric_passed is True
        assert r.score == pytest.approx(1.0)
    assert all(f.caught for f in report.failure_reports)


def test_task15_coolant_leak_detection_isolation_verify_task(shared_kinematics: FR3Kinematics) -> None:
    cfg = VerificationConfig(
        seeds=(0, 7, 19, 42),
        max_steps=800,
        expected_coverage={"branch": 2, "severity": 2},
        expected_failures={
            "fail_isolate_wrong_branch": "leaking_branch_isolated",
            "fail_skip_localization": "leak_localized",
            "fail_partial_valve_close": "leaking_branch_isolated",
        },
        metric_bounds={
            "pressure_kpa": (185.0, 215.0),
            "leak_ml_s": (0.0, 1.0),
            "elec_n": (0.0, 3.0),
            "localized": (1.0, 1.0),
        },
    )
    report = verify_task(
        env_factory=CoolantLeakDetectionIsolationEnv,
        policy_factory=lambda name: make_leak_policy(name, kinematics=shared_kinematics),
        cfg=cfg,
    )
    assert report.task_id == "liquid_cooling/coolant_leak_detection_isolation"
    assert report.passed is True
    assert report.coverage_ok is True
    assert report.seed_reports[0].replay_exact is True
    for r in report.seed_reports:
        assert r.telemetry_ok is True
        assert r.finite_ok is True
        assert r.tunnel_ok is True
        assert r.warnings_count == 0
        assert r.rubric_passed is True
        assert r.score == pytest.approx(1.0)
    assert all(f.caught for f in report.failure_reports)
