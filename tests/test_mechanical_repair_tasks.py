"""Comprehensive pytest suite for Mechanical Repair tasks (#9-#12) and 6-DOF UR10e sim."""

from __future__ import annotations

import newton
import numpy as np

from faultbench.core.types import RobotCommand
from faultbench.core.verify import VerificationConfig, verify_task
from faultbench.sim.ur10e import (
    UR10E_DEFAULT_CFG,
    UR10eKinematics,
    add_ur10e_to_builder,
    make_ur10e_command,
    ur10e_quat_from_tool_down_yaw,
)
from faultbench_tasks.mechanical_repair.damaged_screw_thread_restoration import (
    DamagedScrewThreadRestorationEnv,
    TaskCfg as ThreadTaskCfg,
    make_policy as make_thread_policy,
    sample_episode_spec as sample_thread_episode,
)
from faultbench_tasks.mechanical_repair.jammed_server_rail_recovery import (
    JammedServerRailRecoveryEnv,
    TaskCfg as RailTaskCfg,
    make_policy as make_rail_policy,
    sample_episode_spec as sample_rail_episode,
)
from faultbench_tasks.mechanical_repair.server_fan_bearing_replacement import (
    ServerFanBearingReplacementEnv,
    TaskCfg as FanTaskCfg,
    make_policy as make_fan_policy,
    sample_episode_spec as sample_fan_episode,
)
from faultbench_tasks.mechanical_repair.stripped_screw_extraction import (
    StrippedScrewExtractionEnv,
    TaskCfg as ScrewTaskCfg,
    make_policy as make_screw_policy,
    sample_episode_spec as sample_screw_episode,
)


def test_ur10e_builder_ik_and_robot_command() -> None:
    """Verify 6-DOF UR10e Newton builder, analytic IK accuracy, and RobotCommand contract."""
    builder = newton.ModelBuilder()
    handles = add_ur10e_to_builder(builder, UR10E_DEFAULT_CFG)
    builder.add_ground_plane()
    model = builder.finalize()

    assert handles.q_end - handles.q_start == 6
    assert handles.dof_end - handles.dof_start == 6
    assert handles.tool_shape_label is not None
    assert model.joint_dof_count == 6

    kin = UR10eKinematics(UR10E_DEFAULT_CFG)
    target_pos = (0.14, 0.04, 0.22)
    target_quat = ur10e_quat_from_tool_down_yaw(0.0)
    ik_res = kin.solve_world_ik(target_pos, target_quat)
    assert ik_res.converged is True
    assert ik_res.pos_error_m < 2.0e-3
    assert ik_res.rot_error_rad < 0.05

    fk_pos, _ = kin.forward_kinematics_world(ik_res.arm_q)
    assert float(np.linalg.norm(fk_pos - np.array(target_pos))) < 2.0e-3

    cmd = make_ur10e_command(ik_res.arm_q, tool_action=0.5)
    assert isinstance(cmd, RobotCommand)
    assert cmd.robot_type == "ur10e"
    assert len(cmd.arm("ur10e").joint_q) == 6
    assert cmd.arm("ur10e").gripper_width is None
    assert cmd.arm("ur10e").tool_action == 0.5


def test_deterministic_episode_sampling_all_mechanical_repair_tasks() -> None:
    """Verify deterministic seeded episode specs across Tasks #9-#12."""
    assert sample_screw_episode(42, ScrewTaskCfg()) == sample_screw_episode(42, ScrewTaskCfg())
    assert sample_thread_episode(42, ThreadTaskCfg()) == sample_thread_episode(42, ThreadTaskCfg())
    assert sample_rail_episode(42, RailTaskCfg()) == sample_rail_episode(42, RailTaskCfg())
    assert sample_fan_episode(42, FanTaskCfg()) == sample_fan_episode(42, FanTaskCfg())


def _assert_full_verification(report) -> None:
    assert report.passed is True, f"Verification failed for {report.task_id}: {report.to_dict()}"
    assert report.coverage_ok is True
    assert len(report.seed_reports) >= 3
    for sr in report.seed_reports:
        assert sr.passed is True
        assert sr.rubric_passed is True
        assert sr.telemetry_ok is True
        assert sr.finite_ok is True
        assert sr.tunnel_ok is True
        assert sr.warnings_count == 0
    assert report.seed_reports[0].replay_exact is True
    assert len(report.failure_reports) >= 2
    for fr in report.failure_reports:
        assert fr.caught is True
        assert fr.rubric_passed is False


def test_task09_stripped_screw_extraction_verify() -> None:
    """Task #9 (Single-arm FR3): stripped screw extraction full verify_task gate."""
    cfg = VerificationConfig(
        seeds=(0, 2, 4, 6),
        max_steps=600,
        expected_coverage={"site": 3, "strip_variant": 2},
        expected_failures={
            "wrong_tool": "correct_tool_selected",
            "excessive_force_pcb_damage": "pcb_intact",
        },
    )
    report = verify_task(StrippedScrewExtractionEnv, make_screw_policy, cfg)
    _assert_full_verification(report)


def test_task10_damaged_screw_thread_restoration_verify() -> None:
    """Task #10 (Single-arm FR3): damaged screw thread restoration full verify_task gate."""
    cfg = VerificationConfig(
        seeds=(0, 1, 2, 7),
        max_steps=600,
        expected_coverage={"boss": 2, "damage_variant": 2},
        expected_failures={
            "skip_thread_chasing": "thread_gauge_passes",
            "misaligned_tap_cross_thread": "tap_alignment_ok",
        },
    )
    report = verify_task(DamagedScrewThreadRestorationEnv, make_thread_policy, cfg)
    _assert_full_verification(report)


def test_task11_jammed_server_rail_recovery_verify() -> None:
    """Task #11 (Single-arm UR10e 6-DOF): jammed server rail recovery full verify_task gate."""
    cfg = VerificationConfig(
        seeds=(0, 1, 2, 7),
        max_steps=540,
        expected_coverage={"jam_variant": 2, "rail_side": 2},
        expected_failures={
            "brute_force_jammed_rail": "jam_cleared",
            "incomplete_travel": "full_rail_travel",
        },
    )
    report = verify_task(JammedServerRailRecoveryEnv, make_rail_policy, cfg)
    _assert_full_verification(report)


def test_task12_server_fan_bearing_replacement_verify() -> None:
    """Task #12 (Dual-arm FR3): server fan bearing replacement full verify_task gate."""
    cfg = VerificationConfig(
        seeds=(0, 1, 2, 7),
        max_steps=660,
        expected_coverage={"fan_bay": 2, "fault_variant": 2},
        expected_failures={
            "skip_worn_bearing_extraction": "worn_bearing_removed",
            "cocked_press_insertion": "bearing_alignment_ok",
        },
    )
    report = verify_task(ServerFanBearingReplacementEnv, make_fan_policy, cfg)
    _assert_full_verification(report)
