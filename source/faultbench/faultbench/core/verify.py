"""Generic, task-agnostic physics and rubric verification framework for all FaultBench tasks.

Any ``NewtonTaskEnv`` (across all 20 benchmark tasks) plugs into ``verify_task``
without task-specific verification code:
  - Per-step finite Newton state verification (zero NaN/Inf in body & joint buffers)
  - Per-step dynamic prop tunneling check (``min_z >= min_prop_z_m``)
  - Programmatic Newton solver warning capture (catches contact-capacity overflow)
  - Full deterministic rubric verification + optional task metric bounds
  - Bit-exact SHA-256 replay determinism verification
  - Generic multi-axis domain coverage verification via ``domain_coverage_tags``
  - Scripted failure-mode regression verification
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from faultbench.core.env import NewtonTaskEnv, PolicyProtocol
from faultbench.core.replay import replay_trace, run_rollout


@dataclass(frozen=True)
class VerificationConfig:
    """Task-agnostic verification gate configuration (fail-closed physics telemetry by default)."""

    seeds: tuple[int, ...] = (0, 7, 19, 42)
    max_steps: int = 900
    min_prop_z_m: float = -0.002
    forbid_newton_warnings: bool = True
    require_physics_telemetry: bool = True
    replay_seed_count: int = 1
    expected_coverage: dict[str, int] = field(default_factory=dict)
    expected_failures: dict[str, str] = field(default_factory=dict)
    metric_bounds: dict[str, tuple[float | None, float | None]] = field(default_factory=dict)


@dataclass(frozen=True)
class SeedVerificationReport:
    """Verification outcome for a single seeded nominal rollout."""

    seed: int
    passed: bool
    rubric_passed: bool
    score: float
    steps_executed: int
    state_digest: str
    telemetry_ok: bool
    telemetry_error: str | None
    finite_ok: bool
    tunnel_ok: bool
    min_prop_z_m: float | None
    warnings_count: int
    replay_exact: bool | None
    coverage_tags: dict[str, str]
    metrics: dict[str, Any]
    failure_reasons: tuple[str, ...]
    metric_violations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "passed": self.passed,
            "rubric_passed": self.rubric_passed,
            "score": round(float(self.score), 4),
            "steps_executed": self.steps_executed,
            "state_digest": self.state_digest,
            "telemetry_ok": self.telemetry_ok,
            "telemetry_error": self.telemetry_error,
            "finite_ok": self.finite_ok,
            "tunnel_ok": self.tunnel_ok,
            "min_prop_z_m": None if self.min_prop_z_m is None else round(float(self.min_prop_z_m), 5),
            "warnings_count": self.warnings_count,
            "replay_exact": self.replay_exact,
            "coverage_tags": dict(self.coverage_tags),
            "metrics": dict(self.metrics),
            "failure_reasons": list(self.failure_reasons),
            "metric_violations": list(self.metric_violations),
        }


@dataclass(frozen=True)
class FailureVerificationReport:
    """Verification outcome for a single scripted failure-mode rollout."""

    policy_name: str
    expected_criterion: str
    caught: bool
    rubric_passed: bool
    failure_reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_name": self.policy_name,
            "expected_criterion": self.expected_criterion,
            "caught": self.caught,
            "rubric_passed": self.rubric_passed,
            "failure_reasons": list(self.failure_reasons),
        }


@dataclass(frozen=True)
class TaskVerificationReport:
    """Aggregate verification report for any FaultBench task."""

    task_id: str
    passed: bool
    seed_reports: tuple[SeedVerificationReport, ...]
    coverage_observed: dict[str, tuple[str, ...]]
    coverage_ok: bool
    failure_reports: tuple[FailureVerificationReport, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "passed": self.passed,
            "coverage_ok": self.coverage_ok,
            "coverage_observed": {k: list(v) for k, v in self.coverage_observed.items()},
            "seed_reports": [r.to_dict() for r in self.seed_reports],
            "failure_reports": [r.to_dict() for r in self.failure_reports],
        }


def _inspect_newton_health(env: NewtonTaskEnv) -> tuple[bool, float | None, bool, str | None]:
    """Check finite state buffers, prop Z, and mandatory physics telemetry (fail-closed)."""
    try:
        _model, state = env.render_source()
    except NotImplementedError:
        return False, None, False, "render_source() not implemented"

    if state is None:
        return False, None, False, "render_source() returned None state"

    bq_buf = getattr(state, "body_q", None)
    if bq_buf is None:
        return False, None, False, "state.body_q missing"
    bq = bq_buf.numpy() if hasattr(bq_buf, "numpy") else np.asarray(bq_buf)
    if bq.size == 0:
        return False, None, False, "state.body_q empty"

    finite_ok = bool(np.all(np.isfinite(bq)))
    for attr in ("body_qd", "joint_q", "joint_qd"):
        buf = getattr(state, attr, None)
        if buf is not None:
            arr = buf.numpy() if hasattr(buf, "numpy") else np.asarray(buf)
            if arr.size > 0 and not bool(np.all(np.isfinite(arr))):
                finite_ok = False

    prop_indices = env.dynamic_prop_body_indices()
    if not prop_indices:
        return finite_ok, None, False, "dynamic_prop_body_indices() returned empty tuple"

    min_z = float(np.min(bq[list(prop_indices), 2]))
    return finite_ok, min_z, True, None


def _check_metric_bounds(
    metrics: dict[str, Any],
    bounds: dict[str, tuple[float | None, float | None]],
) -> tuple[str, ...]:
    violations: list[str] = []
    for key, (lo, hi) in bounds.items():
        if key not in metrics:
            violations.append(f"missing_metric:{key}")
            continue
        val = float(metrics[key])
        if lo is not None and val < lo:
            violations.append(f"{key}={val:.4g}<{lo}")
        if hi is not None and val > hi:
            violations.append(f"{key}={val:.4g}>{hi}")
    return tuple(violations)


def verify_task(
    env_factory: Callable[[], NewtonTaskEnv],
    policy_factory: Callable[[str], PolicyProtocol],
    cfg: VerificationConfig,
    nominal_policy_name: str = "oracle",
) -> TaskVerificationReport:
    """Run the universal FaultBench physics, determinism, coverage, and failure-mode gate."""
    env = env_factory()
    coverage_sets: dict[str, set[str]] = {}
    seed_reports: list[SeedVerificationReport] = []

    for idx, seed in enumerate(cfg.seeds):
        policy = policy_factory(nominal_policy_name)
        finite_ep = True
        telemetry_ep = True
        telemetry_err: str | None = None
        min_z_ep: float | None = None

        def _monitor(e: NewtonTaskEnv, _snap: Any) -> None:
            nonlocal finite_ep, telemetry_ep, telemetry_err, min_z_ep
            ok_fin, mz, ok_tel, err_tel = _inspect_newton_health(e)
            finite_ep = finite_ep and ok_fin
            if not ok_tel:
                telemetry_ep = False
                if telemetry_err is None:
                    telemetry_err = err_tel
            if mz is not None and (min_z_ep is None or mz < min_z_ep):
                min_z_ep = mz

        with warnings.catch_warnings(record=True) as caught_warnings:
            warnings.simplefilter("always")
            res, trace = run_rollout(
                env,
                policy,
                seed=seed,
                max_steps=cfg.max_steps,
                record_trace=(idx < cfg.replay_seed_count),
                on_step=_monitor,
            )

        newton_warns = [
            w for w in caught_warnings if "newton" in str(w.category.__name__).lower() or "mujoco" in str(w.message).lower()
        ]
        warn_count = len(newton_warns)

        snap = env.snapshot()
        tags = env.domain_coverage_tags(snap)
        for k, v in tags.items():
            coverage_sets.setdefault(k, set()).add(v)
        metrics = env.verification_metrics(snap)
        metric_violations = _check_metric_bounds(metrics, cfg.metric_bounds)
        telemetry_gate_ok = telemetry_ep if cfg.require_physics_telemetry else True
        tunnel_ok = (min_z_ep is not None and min_z_ep >= cfg.min_prop_z_m) if cfg.require_physics_telemetry else (
            min_z_ep is None or min_z_ep >= cfg.min_prop_z_m
        )

        replay_exact: bool | None = None
        if trace is not None:
            _, replay_exact = replay_trace(env, trace)

        warn_ok = (not cfg.forbid_newton_warnings) or (warn_count == 0)
        seed_passed = (
            res.rubric.passed
            and telemetry_gate_ok
            and finite_ep
            and tunnel_ok
            and warn_ok
            and (replay_exact is not False)
            and len(metric_violations) == 0
        )
        seed_reports.append(
            SeedVerificationReport(
                seed=seed,
                passed=seed_passed,
                rubric_passed=res.rubric.passed,
                score=res.rubric.score,
                steps_executed=res.steps_executed,
                state_digest=res.state_digest,
                telemetry_ok=telemetry_ep,
                telemetry_error=telemetry_err,
                finite_ok=finite_ep,
                tunnel_ok=tunnel_ok,
                min_prop_z_m=min_z_ep,
                warnings_count=warn_count,
                replay_exact=replay_exact,
                coverage_tags=tags,
                metrics=metrics,
                failure_reasons=res.rubric.failure_reasons,
                metric_violations=metric_violations,
            )
        )

    coverage_observed = {k: tuple(sorted(v)) for k, v in sorted(coverage_sets.items())}
    coverage_ok = all(
        len(coverage_observed.get(axis, ())) >= min_count
        for axis, min_count in cfg.expected_coverage.items()
    )

    failure_reports: list[FailureVerificationReport] = []
    failure_seed = cfg.seeds[0]
    for policy_name, expected_criterion in cfg.expected_failures.items():
        pol = policy_factory(policy_name)
        res, _ = run_rollout(env, pol, seed=failure_seed, max_steps=cfg.max_steps)
        caught = (not res.rubric.passed) and (expected_criterion in res.rubric.failure_reasons)
        failure_reports.append(
            FailureVerificationReport(
                policy_name=policy_name,
                expected_criterion=expected_criterion,
                caught=caught,
                rubric_passed=res.rubric.passed,
                failure_reasons=res.rubric.failure_reasons,
            )
        )

    all_passed = (
        all(r.passed for r in seed_reports)
        and coverage_ok
        and all(f.caught for f in failure_reports)
    )
    return TaskVerificationReport(
        task_id=env.task_id,
        passed=all_passed,
        seed_reports=tuple(seed_reports),
        coverage_observed=coverage_observed,
        coverage_ok=coverage_ok,
        failure_reports=tuple(failure_reports),
    )


def format_verification_report(report: TaskVerificationReport) -> str:
    """Render a concise human-readable verification report for any FaultBench task."""
    lines = [f"=== FaultBench Task Verification: {report.task_id} ({len(report.seed_reports)} seeds) ==="]
    for r in report.seed_reports:
        tag_str = " ".join(f"{k}={v}" for k, v in r.coverage_tags.items())
        met_str = " ".join(
            f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in r.metrics.items()
        )
        mz_str = "" if r.min_prop_z_m is None else f" min_z={r.min_prop_z_m * 1000.0:.1f}mm"
        rep_str = "" if r.replay_exact is None else f" replay_exact={r.replay_exact}"
        lines.append(
            f"  [{'PASS' if r.passed else 'FAIL'}] seed={r.seed:2d} score={r.score:.3f} "
            f"warns={r.warnings_count}{mz_str}{rep_str} | {tag_str} | {met_str}"
        )
        if not r.passed:
            lines.append(
                f"         fails={list(r.failure_reasons)} metric_violations={list(r.metric_violations)} "
                f"telemetry_ok={r.telemetry_ok}({r.telemetry_error}) finite={r.finite_ok} tunnel_ok={r.tunnel_ok}"
            )

    if report.coverage_observed:
        cov_parts = [f"{k}={list(v)} ({len(v)})" for k, v in report.coverage_observed.items()]
        lines.append(f"\n[Domain Coverage ok={report.coverage_ok}] " + " | ".join(cov_parts))

    if report.failure_reports:
        lines.append("\n[Physics Failure Modes]")
        for f in report.failure_reports:
            lines.append(
                f"  [{'PASS' if f.caught else 'FAIL'}] {f.policy_name:24s} "
                f"expected={f.expected_criterion} reasons={list(f.failure_reasons)}"
            )

    lines.append(f"\nTASK VERIFIED: {report.passed}")
    return "\n".join(lines)
