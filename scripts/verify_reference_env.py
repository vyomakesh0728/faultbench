#!/usr/bin/env python3
"""CLI runner for the generic FaultBench task verification framework (faultbench.core.verify).

Runs the universal physics, zero-warning, tunneling, determinism, domain-coverage,
and failure-mode gate for any of the 20 implemented FaultBench tasks. Defaults to
the reference environment ``gpu_thermal/vram_thermal_pad_replacement`` across 12 seeds.
"""

from __future__ import annotations

import argparse
import json
import sys

from faultbench.core.verify import (
    VerificationConfig,
    format_verification_report,
    verify_task,
)
from faultbench_tasks.registry import (
    TASK_REGISTRY,
    make_task,
    make_task_policy,
)

DEFAULT_TASK_ID = "gpu_thermal/vram_thermal_pad_replacement"
DEFAULT_VRAM_SEEDS: tuple[int, ...] = (0, 1, 2, 3, 5, 7, 13, 17, 19, 21, 23, 42)

_VRAM_EXPECTED_FAILURES: dict[str, str] = {
    "fail_wrong_thickness": "thickness_match",
    "fail_unpeeled_film": "film_peeled",
    "fail_misaligned": "coverage",
    "fail_unremoved_pad": "damaged_pad_removed",
    "fail_die_collision": "no_die_damage",
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the generic FaultBench task verification gate.")
    parser.add_argument(
        "--task",
        default=DEFAULT_TASK_ID,
        help="Implemented FaultBench task ID (all 20 tasks supported).",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_VRAM_SEEDS))
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Override max control steps per episode (default: task cfg.max_episode_steps or 900).",
    )
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON report.")
    args = parser.parse_args(argv)

    if args.task not in TASK_REGISTRY:
        available = ", ".join(sorted(TASK_REGISTRY))
        print(f"Error: unknown task {args.task!r}. Available tasks: {available}", file=sys.stderr)
        return 2

    if args.task == DEFAULT_TASK_ID:
        cfg = VerificationConfig(
            seeds=tuple(args.seeds),
            max_steps=args.max_steps if args.max_steps is not None else 900,
            min_prop_z_m=-0.002,
            forbid_newton_warnings=True,
            replay_seed_count=1,
            expected_coverage={"site": 4, "thickness": 3, "damage": 4} if len(args.seeds) >= 12 else {},
            expected_failures=_VRAM_EXPECTED_FAILURES,
            metric_bounds={
                "drops": (0.0, 0.0),
                "curl_deg": (10.0, None),
                "comp_mm": (1e-6, None),
            },
        )
    else:
        probe_env = make_task(args.task)
        default_max_steps = int(getattr(getattr(probe_env, "cfg", None), "max_episode_steps", 900))
        cfg = VerificationConfig(
            seeds=tuple(args.seeds),
            max_steps=args.max_steps if args.max_steps is not None else default_max_steps,
            min_prop_z_m=-0.002,
            forbid_newton_warnings=True,
            replay_seed_count=1,
        )

    report = verify_task(
        env_factory=lambda: make_task(args.task),
        policy_factory=lambda name: make_task_policy(args.task, name),
        cfg=cfg,
    )
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(format_verification_report(report))
    return 0 if report.passed else 1


if __name__ == "__main__":
    sys.exit(main())
