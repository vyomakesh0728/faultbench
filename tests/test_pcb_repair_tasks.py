"""Comprehensive verification suite for PCB & Electronics Repair tasks (#4-#8, Single-arm FR3)."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

from faultbench.core.replay import run_rollout
from faultbench.core.types import RobotCommand
from faultbench.core.verify import VerificationConfig, verify_task
from faultbench.core.video import NewtonVideoRecorder, VideoConfig, resolve_ffmpeg_exe
from faultbench.sim.dual_fr3 import FR3Kinematics
from faultbench_tasks.pcb_repair.bent_cpu_socket_pin_restoration import (
    BentCpuSocketPinRestorationEnv,
    TaskCfg as BentPinCfg,
    make_policy as make_bent_pin_policy,
    sample_episode_spec as sample_bent_pin,
)
from faultbench_tasks.pcb_repair.capacitor_replacement_microsoldering import (
    CapacitorReplacementMicrosolderingEnv,
    TaskCfg as CapRepairCfg,
    make_policy as make_cap_policy,
    sample_episode_spec as sample_cap_repair,
)
from faultbench_tasks.pcb_repair.gpu_pcb_warpage_inspection import (
    GpuPcbWarpageInspectionEnv,
    TaskCfg as WarpageCfg,
    WarpageDefectLabel,
    classify_deformation_map,
    make_policy as make_warpage_policy,
    sample_episode_spec as sample_warpage,
)
from faultbench_tasks.pcb_repair.motherboard_trace_damage_repair import (
    MotherboardTraceDamageRepairEnv,
    TaskCfg as TraceRepairCfg,
    make_policy as make_trace_policy,
    sample_episode_spec as sample_trace_repair,
)
from faultbench_tasks.pcb_repair.pcb_contamination_corrosion_removal import (
    PcbContaminationCorrosionRemovalEnv,
    TaskCfg as CorrosionCfg,
    make_policy as make_corrosion_policy,
    sample_episode_spec as sample_corrosion,
)


@pytest.fixture(scope="module")
def fr3_kinematics() -> FR3Kinematics:
    return FR3Kinematics()


def test_deterministic_seeded_episode_sampling() -> None:
    """Confirm all 5 PCB repair tasks produce identical EpisodeSpecs for identical seeds."""
    assert sample_bent_pin(7, BentPinCfg()) == sample_bent_pin(7, BentPinCfg())
    assert sample_bent_pin(7, BentPinCfg()) != sample_bent_pin(19, BentPinCfg())

    assert sample_cap_repair(7, CapRepairCfg()) == sample_cap_repair(7, CapRepairCfg())
    assert sample_cap_repair(7, CapRepairCfg()) != sample_cap_repair(42, CapRepairCfg())

    assert sample_corrosion(7, CorrosionCfg()) == sample_corrosion(7, CorrosionCfg())
    assert sample_corrosion(7, CorrosionCfg()) != sample_corrosion(19, CorrosionCfg())

    assert sample_trace_repair(7, TraceRepairCfg()) == sample_trace_repair(7, TraceRepairCfg())
    assert sample_trace_repair(7, TraceRepairCfg()) != sample_trace_repair(19, TraceRepairCfg())

    assert sample_warpage(7, WarpageCfg()) == sample_warpage(7, WarpageCfg())
    assert sample_warpage(7, WarpageCfg()) != sample_warpage(42, WarpageCfg())


def test_warpage_deformation_map_classifier_accuracy() -> None:
    """Confirm deterministic 3x3 deformation classifier distinguishes all 4 defect classes."""
    for seed in range(25):
        ep = sample_warpage(seed, WarpageCfg())
        true_map = tuple(t.true_dz_m * 1000.0 for t in ep.tiles)
        assert classify_deformation_map(true_map) == ep.true_label
    assert classify_deformation_map((None,) * 9) == WarpageDefectLabel.FLAT_PASS


def test_oracles_emit_single_arm_fr3_robot_command(fr3_kinematics: FR3Kinematics) -> None:
    """Confirm all 5 PCB repair oracles emit 7-DOF Single-arm FR3 RobotCommand instances."""
    for env_cls, policy_fn in (
        (BentCpuSocketPinRestorationEnv, make_bent_pin_policy),
        (CapacitorReplacementMicrosolderingEnv, make_cap_policy),
        (PcbContaminationCorrosionRemovalEnv, make_corrosion_policy),
        (MotherboardTraceDamageRepairEnv, make_trace_policy),
        (GpuPcbWarpageInspectionEnv, make_warpage_policy),
    ):
        env = env_cls()
        snap = env.reset(0)
        pol = policy_fn("oracle", fr3_kinematics)
        pol.reset(env)
        cmd = pol.act(snap)
        assert isinstance(cmd, RobotCommand)
        assert cmd.robot_type == "single_fr3"
        assert len(cmd.arms) == 1
        assert len(cmd.arms[0].joint_q) == 7
        assert cmd.arms[0].gripper_width is not None


def test_task4_bent_cpu_socket_pin_restoration_verify(fr3_kinematics: FR3Kinematics) -> None:
    cfg = VerificationConfig(
        seeds=(0, 1, 7, 13, 19, 42),
        max_steps=500,
        expected_coverage={"quadrant": 3, "bend_dir": 2},
        expected_failures={
            "fail_unrestored_pin": "pin_geometry_restored",
            "fail_excessive_force": "force_control_safe",
            "fail_neighbor_collision": "no_neighbor_or_smd_damage",
        },
        metric_bounds={"drops": (0.0, 0.0)},
    )
    rep = verify_task(
        BentCpuSocketPinRestorationEnv,
        lambda name: make_bent_pin_policy(name, fr3_kinematics),
        cfg,
    )
    assert rep.passed is True
    assert rep.coverage_ok is True
    assert rep.seed_reports[0].replay_exact is True
    assert all(r.telemetry_ok and r.finite_ok and r.tunnel_ok and r.warnings_count == 0 for r in rep.seed_reports)
    assert all(f.caught for f in rep.failure_reports)


def test_task5_capacitor_replacement_microsoldering_verify(fr3_kinematics: FR3Kinematics) -> None:
    cfg = VerificationConfig(
        seeds=(0, 7, 19, 42),
        max_steps=750,
        expected_coverage={"site": 2, "rating": 2},
        expected_failures={
            "fail_wrong_rating": "correct_rating_selected",
            "fail_solder_bridge": "no_solder_bridges",
            "fail_misaligned_placement": "correct_placement",
        },
        metric_bounds={"drops": (0.0, 0.0), "bridge": (0.0, 0.0)},
    )
    rep = verify_task(
        CapacitorReplacementMicrosolderingEnv,
        lambda name: make_cap_policy(name, fr3_kinematics),
        cfg,
    )
    assert rep.passed is True
    assert rep.coverage_ok is True
    assert rep.seed_reports[0].replay_exact is True
    assert all(r.telemetry_ok and r.finite_ok and r.tunnel_ok and r.warnings_count == 0 for r in rep.seed_reports)
    assert all(f.caught for f in rep.failure_reports)


def test_task6_pcb_contamination_corrosion_removal_verify(fr3_kinematics: FR3Kinematics) -> None:
    cfg = VerificationConfig(
        seeds=(0, 7, 19, 42),
        max_steps=550,
        expected_coverage={"zone": 2, "ctype": 2},
        expected_failures={
            "fail_incomplete_wipe": "residue_below_threshold",
            "fail_air_wipe": "contact_wiping_verified",
            "fail_smd_damage": "no_pcb_or_smd_damage",
        },
        metric_bounds={"drops": (0.0, 0.0)},
    )
    rep = verify_task(
        PcbContaminationCorrosionRemovalEnv,
        lambda name: make_corrosion_policy(name, fr3_kinematics),
        cfg,
    )
    assert rep.passed is True
    assert rep.coverage_ok is True
    assert rep.seed_reports[0].replay_exact is True
    assert all(r.telemetry_ok and r.finite_ok and r.tunnel_ok and r.warnings_count == 0 for r in rep.seed_reports)
    assert all(f.caught for f in rep.failure_reports)


def test_task7_motherboard_trace_damage_repair_verify(fr3_kinematics: FR3Kinematics) -> None:
    cfg = VerificationConfig(
        seeds=(0, 7, 19, 42),
        max_steps=550,
        expected_coverage={"lane": 2, "profile": 2},
        expected_failures={
            "fail_broken_continuity": "continuity_restored",
            "fail_short_circuit": "no_shorts",
            "fail_air_trace": "controlled_tool_contact",
        },
        metric_bounds={"drops": (0.0, 0.0), "shorts": (0.0, 0.0)},
    )
    rep = verify_task(
        MotherboardTraceDamageRepairEnv,
        lambda name: make_trace_policy(name, fr3_kinematics),
        cfg,
    )
    assert rep.passed is True
    assert rep.coverage_ok is True
    assert rep.seed_reports[0].replay_exact is True
    assert all(r.telemetry_ok and r.finite_ok and r.tunnel_ok and r.warnings_count == 0 for r in rep.seed_reports)
    assert all(f.caught for f in rep.failure_reports)


def test_task8_gpu_pcb_warpage_inspection_verify(fr3_kinematics: FR3Kinematics) -> None:
    cfg = VerificationConfig(
        seeds=(0, 7, 19, 42),
        max_steps=750,
        expected_coverage={"defect_label": 3},
        expected_failures={
            "fail_wrong_defect_label": "correct_defect_label",
            "fail_incomplete_scan": "deformation_map_complete",
            "fail_pcb_collision": "no_pcb_damage",
        },
        metric_bounds={"drops": (0.0, 0.0)},
    )
    rep = verify_task(
        GpuPcbWarpageInspectionEnv,
        lambda name: make_warpage_policy(name, fr3_kinematics),
        cfg,
    )
    assert rep.passed is True
    assert rep.coverage_ok is True
    assert rep.seed_reports[0].replay_exact is True
    assert all(r.telemetry_ok and r.finite_ok and r.tunnel_ok and r.warnings_count == 0 for r in rep.seed_reports)
    assert all(f.caught for f in rep.failure_reports)


def test_pcb_repair_video_recording_preserves_digest(
    tmp_path: Path,
    fr3_kinematics: FR3Kinematics,
) -> None:
    """Confirm NewtonVideoRecorder records valid H.264 MP4 without perturbing physics digest."""
    env = BentCpuSocketPinRestorationEnv()
    base_res, _ = run_rollout(env, make_bent_pin_policy("oracle", fr3_kinematics), seed=0, max_steps=500)

    mp4_path = tmp_path / "bent_pin_test.mp4"
    with NewtonVideoRecorder(
        VideoConfig(output_path=mp4_path, views=("wide", "closeup"), width=320, height=240, annotate=False)
    ) as rec:
        rec_res, _ = run_rollout(
            env,
            make_bent_pin_policy("oracle", fr3_kinematics),
            seed=0,
            max_steps=500,
            on_step=rec.capture,
        )
        meta = rec.close()

    assert rec_res.rubric.passed is True
    assert rec_res.state_digest == base_res.state_digest
    assert mp4_path.is_file() and mp4_path.stat().st_size > 10_000
    assert meta.frames_written == rec_res.steps_executed + 1

    proc = subprocess.run(
        [resolve_ffmpeg_exe(), "-i", str(mp4_path), "-f", "null", "-"],
        capture_output=True,
        text=True,
        check=True,
    )
    m = re.search(r"Stream #0:0.*Video:\s*(\w+)[^,]*,\s*(\w+)", proc.stderr)
    assert m is not None and m.group(1) == "h264" and m.group(2) == "yuv420p"
