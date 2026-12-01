"""Command-line entrypoints for listing tasks, building USD assets, replaying rollouts, and validation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from faultbench.core.replay import ReplayTrace, replay_trace, run_rollout
from faultbench.core.types import TaskStatus
from faultbench.core.video import (
    NewtonVideoRecorder,
    VideoConfig,
    VideoMetadata,
    parse_video_size,
    parse_view_list,
)
from faultbench.sim.dual_fr3 import FR3Kinematics
from faultbench_assets.catalog import build_all_assets
from faultbench_tasks.gpu_thermal.vram_thermal_pad_replacement import (
    FailureMode,
    VramThermalPadReplacementEnv,
    make_policy,
)
from faultbench_tasks.registry import list_tasks


def main_list(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="List FaultBench 20-task specification inventory.")
    parser.add_argument("--status", choices=["all", "implemented", "planned"], default="all")
    args = parser.parse_args(argv)

    status_filter = None if args.status == "all" else TaskStatus(args.status)
    tasks = list_tasks(status=status_filter)
    for t in tasks:
        print(
            f"[{t.index:02d}] {t.priority.value} | {t.status.value:11s} | {t.task_id:50s} | {t.robot_config}"
        )
    return 0


def main_build_assets(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate all reusable OpenUSD (.usda) assets.")
    parser.parse_args(argv)
    built = build_all_assets()
    print(f"Built {len(built)} OpenUSD assets:")
    for asset_id, path in built.items():
        print(f"  - {asset_id}: {path}")
    return 0


def main_replay(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run or deterministically replay a FaultBench Newton rollout."
    )
    parser.add_argument(
        "--task",
        default="gpu_thermal/vram_thermal_pad_replacement",
        help="Registered FaultBench task ID.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic reset seed.")
    parser.add_argument(
        "--policy",
        choices=[m.value for m in FailureMode],
        default=FailureMode.NONE.value,
        help="Scripted oracle or physics failure-mode controller.",
    )
    parser.add_argument("--max-steps", type=int, default=900, help="Maximum control steps.")
    parser.add_argument(
        "--save-trace",
        type=Path,
        default=None,
        help="Optional path to save a self-contained replay trace JSON.",
    )
    parser.add_argument(
        "--from-trace",
        type=Path,
        default=None,
        help="Replay a saved trace JSON directly in Newton and verify bit-exact SHA-256 digest match.",
    )
    parser.add_argument(
        "--record-video",
        type=Path,
        default=None,
        help="Optional MP4 path to record a continuous real-time video without altering physics.",
    )
    parser.add_argument(
        "--video-views",
        default="split",
        help=(
            "Camera views: 'split' (wide+closeup), 'phase_split' (wide+phase_closeup), "
            "'wide', 'closeup', 'phase_closeup', or comma-separated preset names."
        ),
    )
    parser.add_argument(
        "--no-annotate",
        action="store_true",
        help="Disable minimal state-driven HUD overlays on recorded MP4 frames.",
    )
    parser.add_argument(
        "--video-fps",
        type=float,
        default=None,
        help="Output FPS (default: exact real-time environment control rate).",
    )
    parser.add_argument(
        "--video-size",
        default="640x480",
        help="Per-view resolution WIDTHxHEIGHT (even integers, default: 640x480).",
    )
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON output.")
    args = parser.parse_args(argv)

    if args.task != "gpu_thermal/vram_thermal_pad_replacement":
        print(f"Error: task {args.task!r} is not implemented yet.", file=sys.stderr)
        return 2

    recorder: NewtonVideoRecorder | None = None
    if args.record_video is not None:
        w, h = parse_video_size(args.video_size)
        views = parse_view_list(args.video_views)
        recorder = NewtonVideoRecorder(
            VideoConfig(
                output_path=args.record_video,
                views=views,
                width=w,
                height=h,
                fps=args.video_fps,
                annotate=not args.no_annotate,
            )
        )

    env = VramThermalPadReplacementEnv()
    on_step = recorder.capture if recorder is not None else None
    video_meta: VideoMetadata | None = None

    if args.from_trace is not None:
        trace = ReplayTrace.load(args.from_trace)
        try:
            result, exact_match = replay_trace(env, trace, on_step=on_step)
        finally:
            if recorder is not None:
                video_meta = recorder.close()
        payload = {**result.to_dict(), "exact_replay_match": exact_match}
        if video_meta is not None:
            payload["video"] = video_meta.to_dict()
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(
                f"REPLAY seed={result.seed} steps={result.steps_executed} "
                f"passed={result.rubric.passed} score={result.rubric.score:.3f} "
                f"exact_match={exact_match} digest={result.state_digest[:16]}"
            )
            for c in result.rubric.criteria:
                tag = "PASS" if c.passed else "FAIL"
                print(f"  [{tag}] {c.name:24s} {c.detail}")
            if video_meta is not None:
                print(
                    f"VIDEO path={video_meta.output_path} size={video_meta.width}x{video_meta.height} "
                    f"fps={video_meta.fps:.2f} frames={video_meta.frames_written} views={','.join(video_meta.views)}"
                )
        return 0 if exact_match else 1

    kin = FR3Kinematics(env.cfg.robot)
    policy = make_policy(args.policy, kinematics=kin)
    try:
        result, trace = run_rollout(
            env,
            policy,
            seed=args.seed,
            max_steps=args.max_steps,
            record_trace=args.save_trace is not None,
            on_step=on_step,
        )
    finally:
        if recorder is not None:
            video_meta = recorder.close()
    if args.save_trace is not None and trace is not None:
        trace.save(args.save_trace)

    payload = result.to_dict()
    if video_meta is not None:
        payload["video"] = video_meta.to_dict()
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(
            f"ROLLOUT task={result.task_id} policy={result.policy_name} seed={result.seed} "
            f"steps={result.steps_executed} sim_time={result.sim_time_s:.2f}s "
            f"passed={result.rubric.passed} score={result.rubric.score:.3f} "
            f"digest={result.state_digest[:16]}"
        )
        for c in result.rubric.criteria:
            tag = "PASS" if c.passed else "FAIL"
            print(f"  [{tag}] {c.name:24s} {c.detail}")
        if video_meta is not None:
            print(
                f"VIDEO path={video_meta.output_path} size={video_meta.width}x{video_meta.height} "
                f"fps={video_meta.fps:.2f} frames={video_meta.frames_written} views={','.join(video_meta.views)}"
            )
    return 0


def main_validate(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate VRAM thermal pad replacement across seeds, failure modes, and replay determinism."
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[0, 7, 19, 42],
        help="Seeds to validate with the nominal oracle controller.",
    )
    parser.add_argument("--json", action="store_true", help="Emit full validation report as JSON.")
    args = parser.parse_args(argv)

    env = VramThermalPadReplacementEnv()
    kin = FR3Kinematics(env.cfg.robot)

    oracle_reports = []
    all_ok = True
    for seed in args.seeds:
        policy = make_policy(FailureMode.NONE.value, kinematics=kin)
        res, trace = run_rollout(env, policy, seed=seed, max_steps=env.cfg.max_episode_steps, record_trace=(seed == args.seeds[0]))
        entry = res.to_dict()
        if trace is not None:
            replay_res, exact = replay_trace(env, trace)
            entry["exact_replay_match"] = exact
            entry["replay_digest"] = replay_res.state_digest
            if not exact:
                all_ok = False
        if not res.rubric.passed:
            all_ok = False
        oracle_reports.append(entry)

    expected_failures: dict[FailureMode, str] = {
        FailureMode.WRONG_THICKNESS: "thickness_match",
        FailureMode.UNPEELED_FILM: "film_peeled",
        FailureMode.MISALIGNED: "coverage",
        FailureMode.UNREMOVED_PAD: "damaged_pad_removed",
        FailureMode.DIE_COLLISION: "no_die_damage",
    }
    failure_reports = []
    for mode, expected_reason in expected_failures.items():
        pol = make_policy(mode.value, kinematics=kin)
        res, _ = run_rollout(env, pol, seed=args.seeds[0], max_steps=env.cfg.max_episode_steps)
        caught = (not res.rubric.passed) and (expected_reason in res.rubric.failure_reasons)
        if not caught:
            all_ok = False
        failure_reports.append(
            {
                **res.to_dict(),
                "expected_failure_reason": expected_reason,
                "caught_expected_failure": caught,
            }
        )

    summary = {
        "task_id": env.task_id,
        "all_checks_passed": all_ok,
        "oracle_rollouts": oracle_reports,
        "failure_case_rollouts": failure_reports,
    }
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(f"=== FaultBench Validation: {env.task_id} ===")
        print("\n[Oracle Rollouts]")
        for r in oracle_reports:
            replay_note = (
                f" replay_exact={r['exact_replay_match']}" if "exact_replay_match" in r else ""
            )
            print(
                f"  seed={r['seed']:3d} passed={str(r['rubric']['passed']):5s} "
                f"score={r['rubric']['score']:.3f} steps={r['steps_executed']} "
                f"digest={r['state_digest'][:12]}{replay_note}"
            )
        print("\n[Physics Failure Cases]")
        for r in failure_reports:
            print(
                f"  policy={r['policy_name']:22s} passed={str(r['rubric']['passed']):5s} "
                f"caught={str(r['caught_expected_failure']):5s} reasons={r['rubric']['failure_reasons']}"
            )
        print(f"\nALL VALIDATION CHECKS PASSED: {all_ok}")
    return 0 if all_ok else 1
