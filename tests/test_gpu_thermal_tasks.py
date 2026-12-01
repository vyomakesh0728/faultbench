"""Comprehensive domain, rubric, Newton verify_task, replay, and video tests for GPU thermal tasks #1 and #3."""

from __future__ import annotations

from pathlib import Path

import pytest

from faultbench.core.replay import ReplayTrace, replay_trace, run_rollout
from faultbench.core.types import DualArmCommand, RobotCommand
from faultbench.core.verify import VerificationConfig, verify_task
from faultbench.core.video import NewtonVideoRecorder, VideoConfig
from faultbench.sim.dual_fr3 import FR3Kinematics
from faultbench_tasks.gpu_thermal.heatsink_fin_straightening import (
    BodyPose as FinBodyPose,
    FinObservation,
    GraspState as FinGraspState,
    HeatsinkFinStraighteningEnv,
    SafetyTelemetry as FinSafetyTelemetry,
    SceneSnapshot as FinSceneSnapshot,
    StageAudit as FinStageAudit,
    evaluate_rubric as evaluate_heatsink_rubric,
    make_policy as make_heatsink_policy,
    sample_episode_spec as sample_heatsink_episode,
)
from faultbench_tasks.gpu_thermal.thermal_paste_replacement import (
    BodyPose as PasteBodyPose,
    GraspState as PasteGraspState,
    PasteGridState,
    SafetyTelemetry as PasteSafetyTelemetry,
    SceneSnapshot as PasteSceneSnapshot,
    StageAudit as PasteStageAudit,
    ThermalPasteReplacementEnv,
    evaluate_rubric as evaluate_paste_rubric,
    make_policy as make_paste_policy,
    sample_episode_spec as sample_paste_episode,
)


@pytest.fixture(scope="module")
def shared_kinematics() -> FR3Kinematics:
    return FR3Kinematics()


# ---------------------------------------------------------------------------
# Deterministic seeding & pure rubric unit tests (fast, no physics required)
# ---------------------------------------------------------------------------


def test_seeded_episode_specs_are_deterministic_and_diverse() -> None:
    assert sample_paste_episode(42) == sample_paste_episode(42)
    assert sample_heatsink_episode(42) == sample_heatsink_episode(42)

    paste_specs = [sample_paste_episode(s) for s in (0, 1, 3, 7, 8, 19)]
    assert len({e.paste_condition for e in paste_specs}) == 3
    assert len({e.dispense_pattern for e in paste_specs}) == 3

    fin_specs = [sample_heatsink_episode(s) for s in (0, 1, 2, 3, 5, 7)]
    assert len({e.bend_direction for e in fin_specs}) == 2
    assert len({e.bend_severity for e in fin_specs}) == 2
    assert len({e.target_fin_index for e in fin_specs}) >= 3


def test_thermal_paste_rubric_nominal_and_adversarial_unit_cases() -> None:
    ep = sample_paste_episode(0)
    clean_grid = tuple(tuple(0.02 for _ in range(6)) for _ in range(6))
    good_paste = tuple(tuple(0.20 for _ in range(6)) for _ in range(6))

    base = PasteSceneSnapshot(
        step_index=100,
        sim_time_s=3.33,
        episode=ep,
        arm_q=(0.0,) * 7,
        gripper_width=0.035,
        tcp_pos=(-0.2, 0.0, 0.3),
        wipe_tool_pose=PasteBodyPose((ep.wipe_cradle_xy[0], ep.wipe_cradle_xy[1], 0.056), 0.0),
        syringe_tool_pose=PasteBodyPose((ep.syringe_cradle_xy[0], ep.syringe_cradle_xy[1], 0.056), 0.0),
        paste_grid=PasteGridState(old_residue=clean_grid, fresh_thickness_mm=good_paste),
        safety=PasteSafetyTelemetry(peak_die_contact_force_n=4.5, peak_vrm_contact_force_n=0.0, peak_wipe_contact_force_n=4.5),
        grasp=PasteGraspState(holding=None, finger_force_n=0.0),
        stage_audit=PasteStageAudit(
            wipe_tool_grasped=True,
            wipe_contact_verified=True,
            syringe_tool_grasped=True,
            dispense_active_verified=True,
        ),
    )
    rep = evaluate_paste_rubric(base, ep)
    assert rep.passed is True and rep.score == 1.0

    # High die force must fail no_die_damage
    bad_force = PasteSceneSnapshot(
        **{
            **base.__dict__,
            "safety": PasteSafetyTelemetry(peak_die_contact_force_n=22.0, peak_vrm_contact_force_n=0.0, peak_wipe_contact_force_n=4.5),
        }
    )
    assert "no_die_damage" in evaluate_paste_rubric(bad_force, ep).failure_reasons

    # Contaminated cells must fail no_contamination
    bad_contam = PasteSceneSnapshot(
        **{
            **base.__dict__,
            "paste_grid": PasteGridState(old_residue=clean_grid, fresh_thickness_mm=good_paste, contaminated_cells=3),
        }
    )
    assert "no_contamination" in evaluate_paste_rubric(bad_contam, ep).failure_reasons


def test_heatsink_rubric_nominal_and_adversarial_unit_cases() -> None:
    ep = sample_heatsink_episode(0)
    straight_fins = tuple(
        FinObservation(
            fin_index=i,
            angle_rad=0.01,
            rest_angle_rad=0.01,
            tip_local_x_m=ep.fin_base_local_x[i] + 0.0004,
            peak_force_n=1.2 if i == ep.target_fin_index else 0.0,
            fractured=False,
        )
        for i in range(len(ep.fin_base_local_x))
    )
    base = FinSceneSnapshot(
        step_index=100,
        sim_time_s=3.33,
        episode=ep,
        arm_q=(0.0,) * 7,
        gripper_width=0.035,
        tcp_pos=(-0.2, 0.0, 0.3),
        tool_pose=FinBodyPose((ep.tool_cradle_xy[0], ep.tool_cradle_xy[1], 0.072), 0.0),
        fins=straight_fins,
        safety=FinSafetyTelemetry(peak_fin_contact_force_n=1.2, peak_target_fin_force_n=1.2, max_neighbor_angle_rad=0.01),
        grasp=FinGraspState(holding=None, finger_force_n=0.0),
        stage_audit=FinStageAudit(tool_grasped=True, reshaping_contact_verified=True),
    )
    rep = evaluate_heatsink_rubric(base, ep)
    assert rep.passed is True and rep.score == 1.0

    # Fractured fin must fail no_fracture
    broken_fins = tuple(
        FinObservation(**{**f.__dict__, "fractured": (f.fin_index == ep.target_fin_index)}) for f in straight_fins
    )
    bad_frac = FinSceneSnapshot(**{**base.__dict__, "fins": broken_fins})
    assert "no_fracture" in evaluate_heatsink_rubric(bad_frac, ep).failure_reasons


def test_single_arm_envs_enforce_robot_command_contract() -> None:
    dual_cmd = DualArmCommand((0.0,) * 7, 0.02, (0.0,) * 7, 0.02)
    for env_cls in (ThermalPasteReplacementEnv, HeatsinkFinStraighteningEnv):
        env = env_cls()
        env.reset(0)
        with pytest.raises(TypeError):
            env.step(dual_cmd)
        with pytest.raises(ValueError):
            env.step(RobotCommand.single_arm((0.0,) * 6, 0.02, robot_type="single_fr3", arm_id="fr3"))


# ---------------------------------------------------------------------------
# Full Newton SolverMuJoCo verify_task gates (>= 4 seeds + replay + failures)
# ---------------------------------------------------------------------------


def test_thermal_paste_replacement_passes_verify_task_gate(shared_kinematics: FR3Kinematics) -> None:
    cfg = VerificationConfig(
        seeds=(0, 1, 3, 7, 8, 19),
        max_steps=850,
        expected_coverage={"condition": 3, "pattern": 3},
        expected_failures={
            "skip_wipe": "old_paste_removed",
            "under_dispense": "paste_coverage",
            "over_dispense": "paste_thickness",
            "die_impact": "no_die_damage",
        },
        metric_bounds={"drops": (0, 0), "residue": (0.0, 0.08), "coverage": (0.85, 1.0)},
    )
    rep = verify_task(
        ThermalPasteReplacementEnv,
        lambda name: make_paste_policy(name, kinematics=shared_kinematics),
        cfg,
    )
    assert rep.passed is True, f"thermal_paste_replacement failed: {rep.to_dict()}"
    assert rep.coverage_ok is True
    assert all(r.telemetry_ok and r.finite_ok and r.tunnel_ok and r.warnings_count == 0 for r in rep.seed_reports)
    assert rep.seed_reports[0].replay_exact is True
    assert all(f.caught for f in rep.failure_reports)


def test_heatsink_fin_straightening_passes_verify_task_gate(shared_kinematics: FR3Kinematics) -> None:
    cfg = VerificationConfig(
        seeds=(0, 1, 2, 3, 5, 7),
        max_steps=650,
        expected_coverage={"direction": 2, "severity": 2, "target_fin": 3},
        expected_failures={
            "undershoot": "fin_angle_restored",
            "overbend_fracture": "no_fracture",
            "collateral_damage": "neighbor_fins_intact",
        },
        metric_bounds={"drops": (0, 0), "fractured": (0, 0)},
    )
    rep = verify_task(
        HeatsinkFinStraighteningEnv,
        lambda name: make_heatsink_policy(name, kinematics=shared_kinematics),
        cfg,
    )
    assert rep.passed is True, f"heatsink_fin_straightening failed: {rep.to_dict()}"
    assert rep.coverage_ok is True
    assert all(r.telemetry_ok and r.finite_ok and r.tunnel_ok and r.warnings_count == 0 for r in rep.seed_reports)
    assert rep.seed_reports[0].replay_exact is True
    assert all(f.caught for f in rep.failure_reports)


# ---------------------------------------------------------------------------
# Trace serialization replay & decoupled H.264 video recording
# ---------------------------------------------------------------------------


def test_trace_save_load_and_video_recording_invariance(
    tmp_path: Path, shared_kinematics: FR3Kinematics
) -> None:
    env = HeatsinkFinStraighteningEnv()
    pol = make_heatsink_policy("oracle", kinematics=shared_kinematics)
    base_res, trace = run_rollout(env, pol, seed=2, max_steps=650, record_trace=True)
    assert base_res.rubric.passed is True
    assert trace is not None

    trace_path = tmp_path / "heatsink_seed2.trace.json"
    trace.save(trace_path)
    loaded = ReplayTrace.load(trace_path)
    rep_res, exact = replay_trace(HeatsinkFinStraighteningEnv(), loaded)
    assert exact is True
    assert rep_res.state_digest == base_res.state_digest

    mp4_path = tmp_path / "heatsink_smoke.mp4"
    rec_env = HeatsinkFinStraighteningEnv()
    with NewtonVideoRecorder(
        VideoConfig(output_path=mp4_path, views=("wide", "phase_closeup"), width=320, height=240, annotate=True)
    ) as rec:
        rec_res, _ = run_rollout(
            rec_env,
            make_heatsink_policy("oracle", kinematics=shared_kinematics),
            seed=2,
            max_steps=650,
            on_step=rec.capture,
        )
        meta = rec.close()
    assert rec_res.state_digest == base_res.state_digest
    assert mp4_path.is_file() and mp4_path.stat().st_size > 10_000
    assert meta.frames_written == rec_res.steps_executed + 1
