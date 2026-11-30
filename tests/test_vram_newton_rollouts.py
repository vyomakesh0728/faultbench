"""End-to-end Newton physics validation tests for VRAM thermal pad replacement.

Covers:
1. Multi-seed successful dual-arm FR3 oracle rollouts across distinct VRAM sites,
   pad thicknesses, and damaged pad variants.
2. Bit-exact deterministic trace replay (SHA-256 digest equality across every frame).
3. Physics-executed failure cases proving the rubric catches wrong thickness,
   unpeeled film, misaligned/low-coverage placement, unremoved damaged pad, and
   GPU die impact via live SensorContact telemetry.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from faultbench.core.replay import ReplayTrace, replay_trace, run_rollout
from faultbench.sim.dual_fr3 import FR3Kinematics
from faultbench_tasks.gpu_thermal.vram_thermal_pad_replacement import (
    DualFR3OraclePolicy,
    FailureMode,
    VramThermalPadReplacementEnv,
)


@pytest.fixture(scope="module")
def shared_kinematics() -> FR3Kinematics:
    return FR3Kinematics()


@pytest.mark.parametrize("seed", [0, 7, 19, 42])
def test_oracle_succeeds_end_to_end_in_newton(seed: int, shared_kinematics: FR3Kinematics) -> None:
    env = VramThermalPadReplacementEnv()
    policy = DualFR3OraclePolicy(failure_mode=FailureMode.NONE, kinematics=shared_kinematics)
    result, _ = run_rollout(env, policy, seed=seed, max_steps=env.cfg.max_episode_steps)

    assert result.rubric.passed is True, (
        f"Oracle failed on seed={seed}: reasons={result.rubric.failure_reasons}, "
        f"criteria={[c.to_dict() for c in result.rubric.criteria]}"
    )
    assert result.rubric.score == 1.0
    assert result.rubric.criterion("film_peeled").passed is True
    assert result.rubric.criterion("damaged_pad_removed").passed is True
    assert result.rubric.criterion("thickness_match").passed is True
    assert result.rubric.criterion("coverage").value >= env.cfg.rubric.min_coverage_ratio
    assert result.rubric.criterion("no_die_damage").passed is True


def test_deterministic_seed_and_trace_replay_exact_match(
    tmp_path: Path, shared_kinematics: FR3Kinematics
) -> None:
    env = VramThermalPadReplacementEnv()
    policy = DualFR3OraclePolicy(failure_mode=FailureMode.NONE, kinematics=shared_kinematics)
    result, trace = run_rollout(env, policy, seed=42, max_steps=env.cfg.max_episode_steps, record_trace=True)
    assert result.rubric.passed is True
    assert trace is not None

    trace_path = tmp_path / "vram_seed42.trace.json"
    trace.save(trace_path)
    loaded = ReplayTrace.load(trace_path)

    replay_env = VramThermalPadReplacementEnv()
    replay_result, exact_match = replay_trace(replay_env, loaded)

    assert exact_match is True
    assert replay_result.state_digest == result.state_digest
    assert replay_result.rubric == result.rubric


@pytest.mark.parametrize(
    ("failure_mode", "expected_reason"),
    [
        (FailureMode.WRONG_THICKNESS, "thickness_match"),
        (FailureMode.UNPEELED_FILM, "film_peeled"),
        (FailureMode.MISALIGNED, "coverage"),
        (FailureMode.UNREMOVED_PAD, "damaged_pad_removed"),
        (FailureMode.DIE_COLLISION, "no_die_damage"),
    ],
)
def test_physics_failure_cases_trigger_expected_rubric_failures(
    failure_mode: FailureMode,
    expected_reason: str,
    shared_kinematics: FR3Kinematics,
) -> None:
    env = VramThermalPadReplacementEnv()
    policy = DualFR3OraclePolicy(failure_mode=failure_mode, kinematics=shared_kinematics)
    result, _ = run_rollout(env, policy, seed=42, max_steps=env.cfg.max_episode_steps)

    assert result.rubric.passed is False
    assert expected_reason in result.rubric.failure_reasons, (
        f"Expected {expected_reason!r} in failure_reasons={result.rubric.failure_reasons} "
        f"for mode={failure_mode.value}"
    )
