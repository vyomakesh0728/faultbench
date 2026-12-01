"""End-to-end physics, rubric, verification, and replay tests for Liquid Cooling tasks (#13, #14, #15)."""

from __future__ import annotations

import pytest

from faultbench.core.replay import run_rollout
from faultbench.core.types import DualArmCommand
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


def test_task13_midair_drop_is_caught_by_grasp_sensor(shared_kinematics: FR3Kinematics) -> None:
    """Adversarial regression: dropping the fresh O-ring in mid-air after LIFT_FRESH must fail no_unintended_drops."""
    env = CoolantOringSealReplacementEnv()
    snap = env.reset(0)
    pol = make_oring_policy("oracle", kinematics=shared_kinematics)
    pol.reset(env)
    dropped = False
    for _ in range(320):
        cmd = pol.act(snap)
        if pol.phase_name == "CARRY_PORT":
            cmd = DualArmCommand(
                left_arm_q=cmd.left_arm_q,
                left_gripper_width=0.035,
                right_arm_q=cmd.right_arm_q,
                right_gripper_width=cmd.right_gripper_width,
            )
            dropped = True
        snap = env.step(cmd)
        if dropped and snap.safety.unintended_drops > 0:
            break
    rep = env.evaluate_rubric()
    assert snap.safety.unintended_drops >= 1
    assert rep.passed is False
    assert "no_unintended_drops" in rep.failure_reasons


def test_task14_skipping_initial_flow_diagnosis_fails_rubric(shared_kinematics: FR3Kinematics) -> None:
    """Adversarial regression: skipping DIAG_* waypoints must fail flow_diagnosed even if final flow is restored."""

    class _SkipDiagPolicy:
        name = "skip_diag"

        def __init__(self) -> None:
            self._inner = make_cold_plate_policy("oracle", kinematics=shared_kinematics)
            self._loaded = False

        @property
        def is_done(self) -> bool:
            return self._inner.is_done

        @property
        def phase_name(self) -> str:
            return self._inner.phase_name

        def reset(self, env: ColdPlateUncloggingEnv) -> None:
            self._inner.reset(env)
            self._loaded = False

        def act(self, snapshot):
            if not self._loaded:
                wps = [w for w in self._inner._build_plan(snapshot) if not w.name.startswith("DIAG_")]
                self._inner._runner.load(
                    wps,
                    snapshot.left_arm_q,
                    snapshot.left_gripper_width,
                    snapshot.right_arm_q,
                    snapshot.right_gripper_width,
                )
                self._inner._planned = True
                self._loaded = True
            return self._inner._runner.next_command()

    env = ColdPlateUncloggingEnv()
    res, _ = run_rollout(env, _SkipDiagPolicy(), seed=0, max_steps=900)
    assert res.rubric.passed is False
    assert "flow_diagnosed" in res.rubric.failure_reasons
    assert res.rubric.criterion("flow_restored").passed is True
