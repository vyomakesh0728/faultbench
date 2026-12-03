"""Standalone Apple Silicon Metal GPU smoke/benchmark runner for FaultBench USD assets.

Kept strictly isolated from core ``faultbench`` packages so Newton remains the
authoritative runtime while allowing batched ``steel-metal`` experiments on Mac.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run batched Steel-Metal physics benchmark on Apple Silicon.")
    parser.add_argument(
        "--asset",
        type=Path,
        default=Path("source/assets/faultbench_assets/usd/thermal_pads/thermal_pad_1p5mm.usda"),
        help="Path to a canonical FaultBench OpenUSD (.usda) asset.",
    )
    parser.add_argument("--worlds", type=int, default=16, help="Number of parallel Metal worlds.")
    parser.add_argument("--steps", type=int, default=240, help="Number of physics substeps to benchmark.")
    args = parser.parse_args()

    try:
        import steel_metal as sm
    except ImportError as exc:
        raise SystemExit(
            "steel_metal is not built/installed in this venv. "
            "See experimental/steel_metal/README.md (requires Xcode 16+ to build SteelC)."
        ) from exc

    model = sm.load(str(args.asset))
    t0 = time.perf_counter()
    with sm.Sim(model, worlds=args.worlds, dt=1.0 / 240.0) as sim:
        sim.step(args.steps)
        q = sim.joint_q.numpy()
    dt = time.perf_counter() - t0
    total_steps = args.worlds * args.steps
    print(
        f"steel-metal OK | asset={args.asset} | worlds={args.worlds} | "
        f"{total_steps / max(dt, 1e-6):.1f} env-steps/s | q_shape={q.shape}"
    )


if __name__ == "__main__":
    main()
