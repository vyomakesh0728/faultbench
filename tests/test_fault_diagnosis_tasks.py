"""Comprehensive domain, rubric, and Newton physics verification tests for Fault Diagnosis tasks (#19 & #20).

Covers:
1. Task #19 (fault_diagnosis/electrical_fault_diagnosis_multimeter):
   - Deterministic seeded episode sampling and pure rubric verification
   - Full faultbench.core.verify.verify_task gate across 4 seeds (fail-closed telemetry,
     zero NaN/Inf, zero floor tunneling, zero Newton warnings, bit-exact SHA-256 replay,
     domain coverage, and 3 physics failure modes)
2. Task #20 (fault_diagnosis/multi_fault_server_diagnosis_restoration):
   - Deterministic seeded multi-fault sampling and pure rubric verification
   - Full faultbench.core.verify.verify_task gate across 4 seeds (fail-closed telemetry,
     zero NaN/Inf, zero floor tunneling, zero Newton warnings, bit-exact SHA-256 replay,
     domain coverage across all 3 fault pairs, and 3 physics failure modes)
"""

from __future__ import annotations

import pytest

from faultbench.core.verify import VerificationConfig, verify_task
from faultbench.sim.dual_fr3 import FR3Kinematics
from faultbench_tasks.fault_diagnosis.electrical_fault_diagnosis_multimeter import (
    BodyPose as MmBodyPose,
    ElectricalFaultDiagnosisEnv,
    ElectricalTelemetry,
    ProbeAudit,
    SceneSnapshot as MmSnapshot,
    TaskCfg as MmTaskCfg,
    VoltageRail,
    evaluate_rubric as evaluate_mm_rubric,
    make_policy as make_mm_policy,
    sample_episode_spec as sample_mm_episode,
)
from faultbench_tasks.fault_diagnosis.multi_fault_server_diagnosis_restoration import (
    BodyPose as SrvBodyPose,
    MultiFaultServerRestorationEnv,
    SceneSnapshot as SrvSnapshot,
    ServerDiagnosticsTelemetry,
    TaskCfg as SrvTaskCfg,
    evaluate_rubric as evaluate_srv_rubric,
    make_policy as make_srv_policy,
    sample_episode_spec as sample_srv_episode,
)
from faultbench_tasks.fault_diagnosis.multi_fault_server_diagnosis_restoration.domain import (
    BAY_SURFACE_Z,
    DIMM_SIZE_XYZ,
    FAN_SIZE_XYZ,
)


@pytest.fixture(scope="module")
def shared_kinematics() -> FR3Kinematics:
    return FR3Kinematics()


# ---------------------------------------------------------------------------
# Task #19: Deterministic Domain & Pure Rubric Unit Tests
# ---------------------------------------------------------------------------


def test_task19_seeded_episode_determinism_and_diversity() -> None:
    ep_a = sample_mm_episode(42)
    ep_b = sample_mm_episode(42)
    assert ep_a == ep_b

    rails = {sample_mm_episode(s).faulty_rail for s in range(25)}
    fault_types = {sample_mm_episode(s).fault_type for s in range(25)}
    assert len(rails) == len(VoltageRail)
    assert len(fault_types) == 3


def test_task19_pure_rubric_nominal_and_failure_cases() -> None:
    cfg = MmTaskCfg()
    ep = sample_mm_episode(7, cfg)
    nominal_snap = MmSnapshot(
        step_index=120,
        sim_time_s=4.0,
        episode=ep,
        left_arm_q=(0.0,) * 7,
        left_gripper_width=0.007,
        right_arm_q=(0.0,) * 7,
        right_gripper_width=0.007,
        left_tcp_pos=(0.0, 0.0, 0.1),
        right_tcp_pos=(0.0, 0.0, 0.1),
        black_probe_pose=MmBodyPose((ep.gnd_pad_xy[0], ep.gnd_pad_xy[1], 0.088), 0.0),
        red_probe_pose=MmBodyPose((ep.diag_pads[ep.faulty_rail][0], ep.diag_pads[ep.faulty_rail][1], 0.098), 0.0),
        electrical=ElectricalTelemetry(
            gnd_contact_established=True,
            gnd_contact_force_n=2.4,
            active_rail=ep.faulty_rail.value,
            measured_voltage_v=ep.rail_spec(ep.faulty_rail).actual_volts,
            probed_readings_v={ep.faulty_rail.value: ep.rail_spec(ep.faulty_rail).actual_volts},
            faulty_rail_detected=True,
            localized_fault_rail=ep.faulty_rail.value,
            short_circuit_count=0,
            peak_short_bus_force_n=0.0,
            peak_probe_force_n=3.2,
            peak_diag_press_force_n=2.8,
        ),
        probe_audit=ProbeAudit(black_probe_grasped=True, red_probe_grasped=True, unintended_drops=0),
    )
    rep = evaluate_mm_rubric(nominal_snap, ep, cfg.rubric)
    assert rep.passed is True
    assert rep.score == 1.0

    # Short circuit must fail no_shorts
    short_snap = MmSnapshot(
        **{
            **nominal_snap.__dict__,
            "electrical": ElectricalTelemetry(
                **{**nominal_snap.electrical.__dict__, "short_circuit_count": 1, "peak_short_bus_force_n": 1.2}
            ),
        }
    )
    rep_short = evaluate_mm_rubric(short_snap, ep, cfg.rubric)
    assert rep_short.passed is False
    assert "no_shorts" in rep_short.failure_reasons

    # Wrong localization must fail correct_fault_localization
    wrong_rail = next(r for r in VoltageRail if r != ep.faulty_rail)
    wrong_snap = MmSnapshot(
        **{
            **nominal_snap.__dict__,
            "electrical": ElectricalTelemetry(
                **{**nominal_snap.electrical.__dict__, "localized_fault_rail": wrong_rail.value}
            ),
        }
    )
    rep_wrong = evaluate_mm_rubric(wrong_snap, ep, cfg.rubric)
    assert rep_wrong.passed is False
    assert "correct_fault_localization" in rep_wrong.failure_reasons


# ---------------------------------------------------------------------------
# Task #20: Deterministic Domain & Pure Rubric Unit Tests
# ---------------------------------------------------------------------------


def test_task20_seeded_episode_determinism_and_diversity() -> None:
    ep_a = sample_srv_episode(11)
    ep_b = sample_srv_episode(11)
    assert ep_a == ep_b

    pairs = {sample_srv_episode(s).fault_pair for s in range(25)}
    assert len(pairs) == 3


def test_task20_pure_rubric_nominal_and_failure_cases() -> None:
    cfg = SrvTaskCfg()
    ep = sample_srv_episode(0, cfg)
    dimm_z = BAY_SURFACE_Z + 0.5 * DIMM_SIZE_XYZ[2]
    fan_z = BAY_SURFACE_Z + 0.5 * FAN_SIZE_XYZ[2]

    nominal_snap = SrvSnapshot(
        step_index=240,
        sim_time_s=8.0,
        episode=ep,
        left_arm_q=(0.0,) * 7,
        left_gripper_width=0.032,
        right_arm_q=(0.0,) * 7,
        right_gripper_width=0.032,
        left_tcp_pos=(0.0, 0.0, 0.2),
        right_tcp_pos=(0.0, 0.0, 0.2),
        dimm_in_bay_pose=(
            SrvBodyPose((ep.quarantine_bin_xy[0], ep.quarantine_bin_xy[1], 0.02), 0.0)
            if ep.dimm_fault
            else SrvBodyPose((ep.dimm_bay_xy[0], ep.dimm_bay_xy[1], dimm_z), ep.chassis_yaw_rad)
        ),
        spare_dimm_pose=SrvBodyPose((ep.dimm_bay_xy[0], ep.dimm_bay_xy[1], dimm_z), ep.chassis_yaw_rad),
        fan_in_bay_pose=(
            SrvBodyPose((ep.quarantine_bin_xy[0], ep.quarantine_bin_xy[1], 0.02), 0.0)
            if ep.fan_fault
            else SrvBodyPose((ep.fan_bay_xy[0], ep.fan_bay_xy[1], fan_z), ep.chassis_yaw_rad)
        ),
        spare_fan_pose=SrvBodyPose((ep.fan_bay_xy[0], ep.fan_bay_xy[1], fan_z), ep.chassis_yaw_rad),
        telemetry=ServerDiagnosticsTelemetry(
            breaker_q_m=0.032,
            dimm_bay_seating_force_n=2.0,
            fan_bay_seating_force_n=2.0,
            peak_cpu_keepout_force_n=0.0,
            peak_diag_press_force_n=3.0,
            diagnostics_run_count=1,
            diagnostics_passed=True,
            unintended_drops=0,
        ),
    )
    rep = evaluate_srv_rubric(nominal_snap, ep, cfg.rubric)
    assert rep.passed is True
    assert rep.score == 1.0

    # Unresolved breaker must fail breaker_subsystem_healthy & all_faults_resolved
    tripped_snap = SrvSnapshot(
        **{
            **nominal_snap.__dict__,
            "telemetry": ServerDiagnosticsTelemetry(
                **{**nominal_snap.telemetry.__dict__, "breaker_q_m": 0.002, "diagnostics_passed": False}
            ),
        }
    )
    rep_tripped = evaluate_srv_rubric(tripped_snap, ep, cfg.rubric)
    assert rep_tripped.passed is False
    assert "breaker_subsystem_healthy" in rep_tripped.failure_reasons
    assert "all_faults_resolved" in rep_tripped.failure_reasons
    assert "diagnostics_passed" in rep_tripped.failure_reasons


# ---------------------------------------------------------------------------
# End-to-End Newton verify_task Gate Tests (Tasks #19 & #20)
# ---------------------------------------------------------------------------


def test_task19_verify_task_passes_all_gates(shared_kinematics: FR3Kinematics) -> None:
    cfg = VerificationConfig(
        seeds=(0, 3, 7, 19),
        max_steps=900,
        expected_coverage={"faulty_rail": 2, "fault_type": 2},
        expected_failures={
            "fail_wrong_localization": "correct_fault_localization",
            "fail_short_circuit": "no_shorts",
            "fail_no_gnd_reference": "gnd_reference_established",
        },
        metric_bounds={"shorts": (0.0, 0.0), "drops": (0.0, 0.0)},
    )
    report = verify_task(
        env_factory=ElectricalFaultDiagnosisEnv,
        policy_factory=lambda name: make_mm_policy(name, kinematics=shared_kinematics),
        cfg=cfg,
    )
    assert report.passed is True
    assert report.coverage_ok is True
    assert len(report.seed_reports) == 4
    for sr in report.seed_reports:
        assert sr.telemetry_ok is True
        assert sr.finite_ok is True
        assert sr.tunnel_ok is True
        assert sr.warnings_count == 0
        assert sr.rubric_passed is True
    assert report.seed_reports[0].replay_exact is True
    assert all(fr.caught for fr in report.failure_reports)


def test_task20_verify_task_passes_all_gates(shared_kinematics: FR3Kinematics) -> None:
    cfg = VerificationConfig(
        seeds=(0, 1, 2, 7),
        max_steps=900,
        expected_coverage={"fault_pair": 3, "breaker_fault": 2},
        expected_failures={
            "fail_partial_recovery": "all_faults_resolved",
            "fail_skip_diagnostics": "diagnostics_passed",
            "fail_chassis_collision": "no_chassis_damage",
        },
        metric_bounds={"drops": (0.0, 0.0)},
    )
    report = verify_task(
        env_factory=MultiFaultServerRestorationEnv,
        policy_factory=lambda name: make_srv_policy(name, kinematics=shared_kinematics),
        cfg=cfg,
    )
    assert report.passed is True
    assert report.coverage_ok is True
    assert len(report.seed_reports) == 4
    for sr in report.seed_reports:
        assert sr.telemetry_ok is True
        assert sr.finite_ok is True
        assert sr.tunnel_ok is True
        assert sr.warnings_count == 0
        assert sr.rubric_passed is True
    assert report.seed_reports[0].replay_exact is True
    assert all(fr.caught for fr in report.failure_reports)
