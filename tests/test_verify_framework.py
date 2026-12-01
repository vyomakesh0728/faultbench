"""Unit tests for the generic, task-agnostic FaultBench verification framework."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np

from faultbench.core.env import NewtonTaskEnv
from faultbench.core.replay import ReplayFrame
from faultbench.core.types import ArmCommand, DualArmCommand, RobotCommand, RubricCriterion, RubricReport, command_from_dict
from faultbench.core.verify import (
    VerificationConfig,
    format_verification_report,
    verify_task,
)


class _DummyState:
    def __init__(self, prop_z: float = 0.05, finite: bool = True) -> None:
        val = prop_z if finite else float("nan")
        self.body_q = np.array([[0.0, 0.0, val, 0.0, 0.0, 0.0, 1.0]], dtype=np.float32)
        self.body_qd = np.zeros((1, 6), dtype=np.float32)
        self.joint_q = np.zeros(1, dtype=np.float32)
        self.joint_qd = np.zeros(1, dtype=np.float32)


class _DummySnapshot:
    def __init__(self, step_index: int, variant: str, ok: bool) -> None:
        self.step_index = step_index
        self.sim_time_s = step_index / 30.0
        self.variant = variant
        self.ok = ok

    def to_canonical_dict(self) -> dict[str, Any]:
        return {"step": self.step_index, "variant": self.variant, "ok": self.ok}


class _DummyPolicy:
    def __init__(self, name: str, trigger_fail: bool = False) -> None:
        self.name = name
        self._trigger_fail = trigger_fail
        self._step = 0

    def reset(self, env: NewtonTaskEnv) -> None:
        self._step = 0

    def act(self, snapshot: Any) -> DualArmCommand:
        self._step += 1
        grip = 0.001 if self._trigger_fail else 0.030
        return DualArmCommand((0.0,) * 7, grip, (0.0,) * 7, grip)

    @property
    def is_done(self) -> bool:
        return self._step >= 3

    @property
    def phase_name(self) -> str:
        return "DONE" if self.is_done else "RUN"


class _GenericMockEnv(NewtonTaskEnv):
    """Non-VRAM mock environment proving verify_task is 100% task-agnostic."""

    task_id = "mock/generic_hardware_repair"

    def __init__(self, *, inject_tunnel: bool = False, inject_nan: bool = False, inject_warning: bool = False) -> None:
        self._inject_tunnel = inject_tunnel
        self._inject_nan = inject_nan
        self._inject_warning = inject_warning
        self._step = 0
        self._variant = "v0"
        self._failed = False
        self._state = _DummyState()

    def reset(self, seed: int) -> _DummySnapshot:
        self._step = 0
        self._variant = f"v{seed % 2}"
        self._failed = False
        self._state = _DummyState(prop_z=0.05, finite=True)
        return self.snapshot()

    def step(self, command: DualArmCommand) -> _DummySnapshot:
        self._step += 1
        if command.left_gripper_width < 0.01:
            self._failed = True
        if self._inject_warning and self._step == 2:
            warnings.warn("MuJoCo contact count exceeds capacity", UserWarning, stacklevel=1)
        z = -0.010 if (self._inject_tunnel and self._step == 2) else 0.05
        self._state = _DummyState(prop_z=z, finite=not (self._inject_nan and self._step == 2))
        return self.snapshot()

    def snapshot(self) -> _DummySnapshot:
        return _DummySnapshot(self._step, self._variant, not self._failed)

    def evaluate_rubric(self) -> RubricReport:
        passed = not self._failed
        return RubricReport(
            passed=passed,
            score=1.0 if passed else 0.0,
            criteria=(RubricCriterion("task_ok", passed, 1.0 if passed else 0.0, "==1", "mock"),),
            failure_reasons=() if passed else ("task_ok",),
        )

    def render_source(self) -> tuple[Any, Any]:
        return None, self._state

    def dynamic_prop_body_indices(self) -> tuple[int, ...]:
        return (0,)

    def domain_coverage_tags(self, snapshot: _DummySnapshot) -> dict[str, str]:
        return {"variant": snapshot.variant}

    def verification_metrics(self, snapshot: _DummySnapshot) -> dict[str, Any]:
        return {"drops": 0}


def test_generic_verify_task_passes_nominal_and_catches_failures() -> None:
    cfg = VerificationConfig(
        seeds=(0, 1),
        max_steps=10,
        expected_coverage={"variant": 2},
        expected_failures={"fail_mode": "task_ok"},
        metric_bounds={"drops": (0.0, 0.0)},
    )
    report = verify_task(
        env_factory=_GenericMockEnv,
        policy_factory=lambda name: _DummyPolicy(name, trigger_fail=(name == "fail_mode")),
        cfg=cfg,
    )
    assert report.passed is True
    assert report.coverage_ok is True
    assert report.seed_reports[0].replay_exact is True
    assert report.failure_reports[0].caught is True
    assert "TASK VERIFIED: True" in format_verification_report(report)


def test_generic_verify_task_catches_tunneling_nan_and_warnings() -> None:
    base_cfg = VerificationConfig(seeds=(0,), max_steps=10)
    pol = lambda name: _DummyPolicy(name)

    r_tunnel = verify_task(lambda: _GenericMockEnv(inject_tunnel=True), pol, base_cfg)
    assert r_tunnel.passed is False and r_tunnel.seed_reports[0].tunnel_ok is False

    r_nan = verify_task(lambda: _GenericMockEnv(inject_nan=True), pol, base_cfg)
    assert r_nan.passed is False and r_nan.seed_reports[0].finite_ok is False

    r_warn = verify_task(lambda: _GenericMockEnv(inject_warning=True), pol, base_cfg)
    assert r_warn.passed is False and r_warn.seed_reports[0].warnings_count == 1


def test_generic_verify_task_fails_closed_on_missing_physics_telemetry() -> None:
    base_cfg = VerificationConfig(seeds=(0,), max_steps=10)
    pol = lambda name: _DummyPolicy(name)

    class _NoRenderEnv(_GenericMockEnv):
        def render_source(self) -> tuple[Any, Any]:
            raise NotImplementedError

    class _NoPropsEnv(_GenericMockEnv):
        def dynamic_prop_body_indices(self) -> tuple[int, ...]:
            return ()

    r1 = verify_task(_NoRenderEnv, pol, base_cfg)
    assert r1.passed is False and r1.seed_reports[0].telemetry_ok is False
    assert r1.seed_reports[0].telemetry_error == "render_source() not implemented"

    r2 = verify_task(_NoPropsEnv, pol, base_cfg)
    assert r2.passed is False and r2.seed_reports[0].telemetry_ok is False
    assert r2.seed_reports[0].telemetry_error == "dynamic_prop_body_indices() returned empty tuple"


def test_robot_command_supports_ur10e_single_fr3_and_dual_fr3_replay() -> None:
    # 6-DOF UR10e single-arm command (no parallel-jaw gripper, scalar tool action)
    ur10e_cmd = RobotCommand.single_arm(
        joint_q=(0.1, -1.2, 1.4, -0.5, 0.2, 0.0),
        gripper_width=None,
        robot_type="ur10e",
        arm_id="ur10e",
        tool_action=0.75,
    )
    f_ur = ReplayFrame(step_index=1, command=ur10e_cmd, state_digest="abc")
    f_ur_rt = ReplayFrame.from_dict(f_ur.to_dict())
    assert f_ur_rt.command == ur10e_cmd
    assert isinstance(f_ur_rt.command, RobotCommand)
    assert len(f_ur_rt.command.arm("ur10e").joint_q) == 6

    # 7-DOF single-arm FR3 command
    fr3_cmd = RobotCommand.single_arm(joint_q=(0.0,) * 7, gripper_width=0.025, robot_type="single_fr3")
    assert command_from_dict(fr3_cmd.to_dict()) == fr3_cmd

    # Legacy DualArmCommand round-trip + conversion to RobotCommand
    dual = DualArmCommand((0.0,) * 7, 0.02, (0.1,) * 7, 0.03)
    assert command_from_dict(dual.to_dict()) == dual
    assert dual.to_robot_command().arm("left").joint_q == (0.0,) * 7
    assert isinstance(ArmCommand("left", (0.0,) * 6), ArmCommand)
