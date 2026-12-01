"""End-to-end Newton physics & verification tests for Networking & Connectivity tasks (#16, #17, #18).

Covers:
- Task #16: ``networking/damaged_connector_latch_repair`` (Single-arm FR3)
- Task #17: ``networking/damaged_cable_retermination_crimping`` (Dual-arm FR3)
- Task #18: ``networking/optical_fiber_inspection_scratch_detection`` (Single-arm FR3)

Validates fail-closed ``verify_task`` across 4 seeds per task (telemetry_ok, finite_ok,
tunnel_ok, warns=0, replay_exact=True, multi-axis domain coverage, and >=3 scripted
physics failure modes per task), plus deterministic episode seeding and adversarial
rubric anti-gaming checks.
"""

from __future__ import annotations

import pytest

from faultbench.core.verify import VerificationConfig, format_verification_report, verify_task
from faultbench.sim.dual_fr3 import FR3Kinematics
from faultbench_tasks.networking.common import SingleArmTrajectoryBuilder
from faultbench_tasks.networking.damaged_cable_retermination_crimping import (
    DamagedCableReterminationCrimpingEnv,
    TaskCfg as CableTaskCfg,
    make_policy as make_cable_policy,
    sample_episode_spec as sample_cable_episode,
)
from faultbench_tasks.networking.damaged_connector_latch_repair import (
    DamagedConnectorLatchRepairEnv,
    TaskCfg as LatchTaskCfg,
    make_policy as make_latch_policy,
    sample_episode_spec as sample_latch_episode,
)
from faultbench_tasks.networking.damaged_connector_latch_repair.scene import CONNECTOR_HALF_EXTENTS
from faultbench_tasks.networking.optical_fiber_inspection_scratch_detection import (
    OpticalFiberInspectionEnv,
    TaskCfg as FiberTaskCfg,
    make_policy as make_fiber_policy,
    sample_episode_spec as sample_fiber_episode,
)


@pytest.fixture(scope="module")
def shared_kinematics() -> FR3Kinematics:
    return FR3Kinematics()


def test_deterministic_episode_sampling_all_three_tasks() -> None:
    assert sample_latch_episode(42, LatchTaskCfg()) == sample_latch_episode(42, LatchTaskCfg())
    assert sample_latch_episode(0, LatchTaskCfg()) != sample_latch_episode(42, LatchTaskCfg())

    assert sample_cable_episode(42, CableTaskCfg()) == sample_cable_episode(42, CableTaskCfg())
    assert sample_cable_episode(0, CableTaskCfg()) != sample_cable_episode(42, CableTaskCfg())

    assert sample_fiber_episode(42, FiberTaskCfg()) == sample_fiber_episode(42, FiberTaskCfg())
    assert sample_fiber_episode(0, FiberTaskCfg()) != sample_fiber_episode(42, FiberTaskCfg())


def test_task16_damaged_connector_latch_repair_verify(shared_kinematics: FR3Kinematics) -> None:
    cfg = VerificationConfig(
        seeds=(0, 7, 19, 42),
        max_steps=750,
        expected_coverage={"connector_type": 2, "damage": 2, "port_slot": 2},
        expected_failures={
            "skip_latch_repair": "latch_holds_under_pull",
            "wrong_latch": "correct_latch_installed",
            "unmated_connector": "connector_mated",
            "port_collision": "no_port_damage",
        },
    )
    report = verify_task(
        DamagedConnectorLatchRepairEnv,
        lambda name: make_latch_policy(name, kinematics=shared_kinematics),
        cfg,
    )
    assert report.passed is True, format_verification_report(report)
    assert report.coverage_ok is True
    for sr in report.seed_reports:
        assert sr.telemetry_ok is True
        assert sr.finite_ok is True
        assert sr.tunnel_ok is True
        assert sr.warnings_count == 0
        assert sr.score == 1.0
    assert report.seed_reports[0].replay_exact is True
    assert all(fr.caught for fr in report.failure_reports)


def test_task16_blocks_midair_pull_test_bypass_and_detects_midair_drops(
    shared_kinematics: FR3Kinematics,
) -> None:
    """Adversarial regression tests for Task #16 pull-test contact gating and mid-air drop tracking."""
    # 1. Mid-air tool_action=1.0 after mating WITHOUT grasping/pulling must FAIL latch_holds_under_pull
    env = DamagedConnectorLatchRepairEnv()
    snap = env.reset(0)
    oracle = make_latch_policy("oracle", kinematics=shared_kinematics)
    oracle.reset(env)
    while not oracle.is_done:
        if oracle.phase_name == "PULL_RETENTION_TEST":
            break
        snap = env.step(oracle.act(snap))
    tb = SingleArmTrajectoryBuilder(shared_kinematics, env.cfg.arm_mount)
    tb.move_q("BYPASS", env.cfg.arm_mount.ready_arm_q, steps=16, grip=0.036, tool_action=1.0)
    tb.hold("BYPASS", steps=10, tool_action=1.0)
    for _, cmd in tb.build_commands(arm_id=env.cfg.arm_mount.name):
        snap = env.step(cmd)
    rep = env.evaluate_rubric()
    assert rep.passed is False
    assert "latch_holds_under_pull" in rep.failure_reasons
    assert snap.telemetry.pull_test_attempted is False

    # 2. Dropping the connector from 90 mm mid-air must increment unintended_drops and FAIL no_unintended_drops
    env2 = DamagedConnectorLatchRepairEnv()
    snap2 = env2.reset(0)
    ep = env2.episode
    cx, cy = ep.cradle_xy
    conn_z = ep.cradle_surface_z + CONNECTOR_HALF_EXTENTS[2]
    tb2 = SingleArmTrajectoryBuilder(shared_kinematics, env2.cfg.arm_mount)
    tb2.move_pose("PICK", (cx, cy, conn_z + 0.085), yaw_rad=ep.cradle_yaw_rad, steps=18, grip=0.036)
    tb2.move_pose("PICK", (cx, cy, conn_z + 0.006), yaw_rad=ep.cradle_yaw_rad, steps=14, grip=0.036)
    tb2.set_gripper("PICK", 0.0082, steps=12)
    tb2.move_pose("LIFT", (cx, cy, 0.110), yaw_rad=ep.cradle_yaw_rad, steps=18)
    tb2.set_gripper("DROP_MIDAIR", 0.036, steps=10)
    tb2.hold("DROP_MIDAIR", steps=10)
    for _, cmd in tb2.build_commands(arm_id=env2.cfg.arm_mount.name):
        snap2 = env2.step(cmd)
    rep2 = env2.evaluate_rubric()
    assert rep2.passed is False
    assert "no_unintended_drops" in rep2.failure_reasons
    assert snap2.telemetry.unintended_drops >= 1


def test_task17_damaged_cable_retermination_crimping_verify(shared_kinematics: FR3Kinematics) -> None:
    cfg = VerificationConfig(
        seeds=(0, 7, 19, 42),
        max_steps=850,
        expected_coverage={"pinout": 2, "damage": 2, "cable_gauge": 2},
        expected_failures={
            "wrong_pinout": "correct_pinout",
            "under_crimped": "pull_strength_pass",
            "unstripped_jacket": "jacket_stripped",
        },
    )
    report = verify_task(
        DamagedCableReterminationCrimpingEnv,
        lambda name: make_cable_policy(name, kinematics=shared_kinematics),
        cfg,
    )
    assert report.passed is True, format_verification_report(report)
    assert report.coverage_ok is True
    for sr in report.seed_reports:
        assert sr.telemetry_ok is True
        assert sr.finite_ok is True
        assert sr.tunnel_ok is True
        assert sr.warnings_count == 0
        assert sr.score == 1.0
    assert report.seed_reports[0].replay_exact is True
    assert all(fr.caught for fr in report.failure_reports)


def test_task18_optical_fiber_inspection_scratch_detection_verify(shared_kinematics: FR3Kinematics) -> None:
    cfg = VerificationConfig(
        seeds=(0, 7, 19, 42),
        max_steps=750,
        expected_coverage={"defect_class": 2, "defect_port": 2, "fiber_type": 2},
        expected_failures={
            "wrong_classification": "defect_classified",
            "wrong_port_localization": "defect_localized",
            "ferrule_collision": "no_ferrule_damage",
            "out_of_focus_scan": "all_ports_scanned",
        },
    )
    report = verify_task(
        OpticalFiberInspectionEnv,
        lambda name: make_fiber_policy(name, kinematics=shared_kinematics),
        cfg,
    )
    assert report.passed is True, format_verification_report(report)
    assert report.coverage_ok is True
    for sr in report.seed_reports:
        assert sr.telemetry_ok is True
        assert sr.finite_ok is True
        assert sr.tunnel_ok is True
        assert sr.warnings_count == 0
        assert sr.score == 1.0
    assert report.seed_reports[0].replay_exact is True
    assert all(fr.caught for fr in report.failure_reports)
