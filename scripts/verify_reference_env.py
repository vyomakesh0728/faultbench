#!/usr/bin/env python3
"""CLI runner for the generic FaultBench task verification framework (faultbench.core.verify).

Runs the universal physics, zero-warning, tunneling, determinism, domain-coverage,
and failure-mode gate for any implemented FaultBench task. Defaults to the
reference environment ``gpu_thermal/vram_thermal_pad_replacement`` across 12 seeds.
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
from faultbench.sim.dual_fr3 import FR3Kinematics
from faultbench_tasks.gpu_thermal.vram_thermal_pad_replacement import (
    FailureMode,
    VramThermalPadReplacementEnv,
    make_policy,
)

DEFAULT_VRAM_SEEDS: tuple[int, ...] = (0, 1, 2, 3, 5, 7, 13, 17, 19, 21, 23, 42)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the generic FaultBench task verification gate.")
    parser.add_argument(
        "--task",
        default="gpu_thermal/vram_thermal_pad_replacement",
        help="Implemented FaultBench task ID.",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_VRAM_SEEDS))
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON report.")
    args = parser.parse_args(argv)

    if args.task != "gpu_thermal/vram_thermal_pad_replacement":
        print(f"Error: task {args.task!r} is not implemented yet.", file=sys.stderr)
        return 2

    kin = FR3Kinematics()
    cfg = VerificationConfig(
        seeds=tuple(args.seeds),
        max_steps=900,
        min_prop_z_m=-0.002,
        forbid_newton_warnings=True,
        replay_seed_count=1,
        expected_coverage={"site": 4, "thickness": 3, "damage": 4} if len(args.seeds) >= 12 else {},
        expected_failures={
            FailureMode.WRONG_THICKNESS.value: "thickness_match",
            FailureMode.UNPEELED_FILM.value: "film_peeled",
            FailureMode.MISALIGNED.value: "coverage",
            FailureMode.UNREMOVED_PAD.value: "damaged_pad_removed",
            FailureMode.DIE_COLLISION.value: "no_die_damage",
        },
        metric_bounds={
            "drops": (0.0, 0.0),
            "curl_deg": (10.0, None),
            "comp_mm": (1e-6, None),
        },
    )

    report = verify_task(
        env_factory=VramThermalPadReplacementEnv,
        policy_factory=lambda name: make_policy(name, kinematics=kin),
        cfg=cfg,
    )
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(format_verification_report(report))
    return 0 if report.passed else 1


if __name__ == "__main__":
    sys.exit(main())
