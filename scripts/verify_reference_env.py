#!/usr/bin/env python3
"""Reusable physics-correctness & stage-integrity gate for the FaultBench reference environment.

Verifies Task 2 (gpu_thermal/vram_thermal_pad_replacement) across a multi-seed
matrix covering all 4 VRAM sites, all 3 pad thicknesses, and all 4 damaged pad
variants:
  - 9/9 rubric pass on every seed (including contact-verified stage_integrity)
  - 0 unintended drops on both arms (including low-height fumbles >= 8 mm)
  - Damaged pad & peeled liner both resting inside the scrap bin inner cavity
  - Real flexible liner curl (>= 10 deg) and compliant pad compression (> 0 mm)
  - Zero NaN/Inf in Newton state buffers and zero floor tunneling (min_z >= -2 mm)
  - Bit-exact SHA-256 replay determinism and all 5 physics failure modes caught
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from faultbench.core.replay import replay_trace, run_rollout
from faultbench.sim.dual_fr3 import FR3Kinematics
from faultbench_tasks.gpu_thermal.vram_thermal_pad_replacement import (
    FailureMode,
    VramThermalPadReplacementEnv,
    make_policy,
)

# 12 seeds covering all 4 VRAM sites, all 3 thicknesses, and all 4 damaged pad variants (incl. cracked: 17, 21)
DEFAULT_SEEDS: tuple[int, ...] = (0, 1, 2, 3, 5, 7, 13, 17, 19, 21, 23, 42)


def _check_physics_health(env: VramThermalPadReplacementEnv) -> tuple[bool, float]:
    """Check finite Newton state buffers and minimum Z height of all dynamic props."""
    model, state = env.render_source()
    bq = state.body_q.numpy()
    bqd = state.body_qd.numpy()
    jq = state.joint_q.numpy()
    jqd = state.joint_qd.numpy()
    finite_ok = bool(
        np.all(np.isfinite(bq))
        and np.all(np.isfinite(bqd))
        and np.all(np.isfinite(jq))
        and np.all(np.isfinite(jqd))
    )
    handles = env._handles
    assert handles is not None
    prop_bodies = [handles.damaged_pad_body_idx]
    for h in handles.fresh_pads:
        prop_bodies.extend([h.pad_body_idx, h.pad_top_body_idx, *h.liner_seg_body_indices])
    min_z = float(np.min(bq[prop_bodies, 2]))
    return finite_ok, min_z


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify FaultBench Task 2 physics correctness across seeds.")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    args = parser.parse_args(argv)

    env = VramThermalPadReplacementEnv()
    kin = FR3Kinematics(env.cfg.robot)

    sites_seen: set[str] = set()
    thicknesses_seen: set[str] = set()
    damages_seen: set[str] = set()
    all_ok = True

    print(f"=== FaultBench Reference Environment Physics Verification ({len(args.seeds)} seeds) ===")
    for idx, seed in enumerate(args.seeds):
        pol = make_policy(FailureMode.NONE.value, kinematics=kin)
        min_z_ep = float("inf")
        finite_ep = True

        def _monitor(e: VramThermalPadReplacementEnv, _snap: object) -> None:
            nonlocal min_z_ep, finite_ep
            ok_fin, mz = _check_physics_health(e)
            finite_ep = finite_ep and ok_fin
            if mz < min_z_ep:
                min_z_ep = mz

        res, trace = run_rollout(
            env,
            pol,
            seed=seed,
            max_steps=env.cfg.max_episode_steps,
            record_trace=(idx == 0),
            on_step=_monitor,
        )
        snap = env.snapshot()
        ep = snap.episode
        sites_seen.add(ep.target_site.site_id)
        thicknesses_seen.add(ep.required_thickness.value)
        damages_seen.add(ep.damage_variant.value)

        audit = snap.stage_audit
        safety = snap.safety
        tunnel_ok = min_z_ep >= -0.002
        curl_ok = audit.peak_liner_curl_deg >= 10.0
        comp_ok = safety.peak_pad_compression_mm > 0.0
        seed_ok = res.rubric.passed and finite_ep and tunnel_ok and curl_ok and comp_ok

        replay_note = ""
        if trace is not None:
            _, exact = replay_trace(env, trace)
            seed_ok = seed_ok and exact
            replay_note = f" replay_exact={exact}"

        if not seed_ok:
            all_ok = False

        status = "PASS" if seed_ok else "FAIL"
        print(
            f"  [{status}] seed={seed:2d} site={ep.target_site.site_id:10s} req={ep.required_thickness.value:5s} "
            f"dmg={ep.damage_variant.value:20s} score={res.rubric.score:.3f} drops={len(audit.unintended_drops)} "
            f"dmg_bin={str(audit.damaged_pad_disposed_in_bin):5s} lin_bin={str(audit.liner_disposed_in_bin):5s} "
            f"curl={audit.peak_liner_curl_deg:5.1f}deg seat={safety.peak_seating_force_n:4.2f}N "
            f"comp={safety.peak_pad_compression_mm:.3f}mm min_z={min_z_ep*1000:5.1f}mm{replay_note}"
        )
        if not seed_ok:
            print(f"         fails={res.rubric.failure_reasons} finite={finite_ep} tunnel_ok={tunnel_ok}")
            for d in audit.unintended_drops:
                print(f"         DROP: {d}")

    coverage_ok = len(sites_seen) == 4 and len(thicknesses_seen) == 3 and len(damages_seen) == 4
    print(
        f"\n[Domain Coverage] sites={sorted(sites_seen)} ({len(sites_seen)}/4) | "
        f"thicknesses={sorted(thicknesses_seen)} ({len(thicknesses_seen)}/3) | "
        f"damages={sorted(damages_seen)} ({len(damages_seen)}/4)"
    )
    if not coverage_ok:
        all_ok = False

    # Verify all 5 physics failure modes
    expected_failures = {
        FailureMode.WRONG_THICKNESS: "thickness_match",
        FailureMode.UNPEELED_FILM: "film_peeled",
        FailureMode.MISALIGNED: "coverage",
        FailureMode.UNREMOVED_PAD: "damaged_pad_removed",
        FailureMode.DIE_COLLISION: "no_die_damage",
    }
    print("\n[Physics Failure Modes]")
    for mode, expected_reason in expected_failures.items():
        pol = make_policy(mode.value, kinematics=kin)
        res, _ = run_rollout(env, pol, seed=args.seeds[0], max_steps=env.cfg.max_episode_steps)
        caught = (not res.rubric.passed) and (expected_reason in res.rubric.failure_reasons)
        if not caught:
            all_ok = False
        print(f"  [{'PASS' if caught else 'FAIL'}] {mode.value:22s} reasons={list(res.rubric.failure_reasons)}")

    print(f"\nREFERENCE ENVIRONMENT VERIFIED: {all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
