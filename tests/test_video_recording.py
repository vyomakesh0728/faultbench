"""Tests for the decoupled, macOS-compatible FaultBench Newton video recording pipeline."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import newton
import pytest
import warp as wp

from faultbench.core.env import NewtonTaskEnv
from faultbench.core.replay import run_rollout
from faultbench.core.types import DualArmCommand, RubricCriterion, RubricReport
from faultbench.core.video import (
    NewtonVideoRecorder,
    VideoConfig,
    parse_video_size,
    parse_view_list,
    resolve_ffmpeg_exe,
)
from faultbench.sim.dual_fr3 import FR3Kinematics
from faultbench_tasks.gpu_thermal.vram_thermal_pad_replacement import (
    DualFR3OraclePolicy,
    FailureMode,
    VramThermalPadReplacementEnv,
)


def _inspect_mp4_stream(path: Path) -> dict[str, str]:
    ffmpeg = resolve_ffmpeg_exe()
    proc = subprocess.run(
        [ffmpeg, "-i", str(path), "-f", "null", "-"],
        capture_output=True,
        text=True,
        check=True,
    )
    stderr = proc.stderr
    info: dict[str, str] = {}
    m_stream = re.search(
        r"Stream #0:0.*Video:\s*(\w+)[^,]*,\s*(\w+)[^,]*,\s*(\d+x\d+).*?(\d+(?:\.\d+)?)\s*fps",
        stderr,
    )
    if m_stream:
        info["codec_name"] = m_stream.group(1)
        info["pix_fmt"] = m_stream.group(2)
        info["size"] = m_stream.group(3)
        info["fps"] = m_stream.group(4)
    m_frames = re.findall(r"frame=\s*(\d+)", stderr)
    if m_frames:
        info["nb_frames"] = m_frames[-1]
    return info


def test_video_cli_parsers_validate_views_and_even_dimensions() -> None:
    assert parse_view_list("split") == ("wide", "closeup")
    assert parse_view_list("phase_split") == ("wide", "phase_closeup")
    assert parse_view_list("wide") == ("wide",)
    assert parse_view_list("closeup,wide") == ("closeup", "wide")
    assert parse_video_size("640x480") == (640, 480)
    with pytest.raises(ValueError):
        parse_video_size("641x480")
    with pytest.raises(ValueError):
        parse_video_size("bad")


def test_video_recorder_reusable_on_generic_newton_env(tmp_path: Path) -> None:
    """Verify NewtonVideoRecorder works on any NewtonTaskEnv without SolverMuJoCo."""

    class _DummySnapshot:
        def __init__(self, step_index: int, sim_time_s: float) -> None:
            self.step_index = step_index
            self.sim_time_s = sim_time_s

        def to_canonical_dict(self) -> dict[str, float | int]:
            return {"step": self.step_index, "t": round(self.sim_time_s, 6)}

    class _DummyNewtonEnv(NewtonTaskEnv):
        task_id = "test/dummy_generic_newton_env"

        def __init__(self) -> None:
            builder = newton.ModelBuilder()
            builder.add_ground_plane()
            b = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.05), wp.quat_identity()))
            builder.add_shape_box(b, hx=0.04, hy=0.03, hz=0.02)
            self._model = builder.finalize()
            self._state = self._model.state()
            self._step = 0

        def reset(self, seed: int) -> _DummySnapshot:
            self._step = 0
            newton.eval_fk(self._model, self._model.joint_q, self._model.joint_qd, self._state)
            return _DummySnapshot(0, 0.0)

        def step(self, command: DualArmCommand) -> _DummySnapshot:
            self._step += 1
            bq = self._state.body_q.numpy()
            bq[0, 0] = 0.02 * self._step
            self._state.body_q.assign(bq)
            return _DummySnapshot(self._step, self._step / self.control_fps)

        def snapshot(self) -> _DummySnapshot:
            return _DummySnapshot(self._step, self._step / self.control_fps)

        def evaluate_rubric(self) -> RubricReport:
            return RubricReport(
                passed=True,
                score=1.0,
                criteria=(RubricCriterion("ok", True, 1.0, "==1", "ok"),),
                failure_reasons=(),
            )

        def render_source(self) -> tuple[newton.Model, newton.State]:
            return self._model, self._state

    env = _DummyNewtonEnv()
    mp4_path = tmp_path / "dummy_split.mp4"
    with NewtonVideoRecorder(VideoConfig(output_path=mp4_path, views=("wide", "closeup"), width=320, height=240)) as rec:
        snap = env.reset(0)
        rec.capture(env, snap)
        cmd = DualArmCommand((0.0,) * 7, 0.02, (0.0,) * 7, 0.02)
        for _ in range(5):
            snap = env.step(cmd)
            rec.capture(env, snap)
        meta = rec.close()

    assert mp4_path.is_file() and mp4_path.stat().st_size > 1024
    assert meta.fps == 30.0
    assert meta.frames_written == 6
    assert meta.width == 642 and meta.height == 240
    probe = _inspect_mp4_stream(mp4_path)
    assert probe["codec_name"] == "h264"
    assert probe["pix_fmt"] == "yuv420p"
    assert probe["size"] == "642x240"
    assert float(probe["fps"]) == pytest.approx(30.0)
    assert int(probe["nb_frames"]) == 6


def test_video_recording_preserves_all_eight_rubrics_and_exact_digest(tmp_path: Path) -> None:
    """Confirm recording does not alter physics, oracle behavior, SHA-256 digest, or any of the 8 rubrics."""
    kin = FR3Kinematics()

    base_env = VramThermalPadReplacementEnv()
    base_policy = DualFR3OraclePolicy(failure_mode=FailureMode.NONE, kinematics=kin)
    base_res, _ = run_rollout(base_env, base_policy, seed=42, max_steps=base_env.cfg.max_episode_steps)

    rec_env = VramThermalPadReplacementEnv()
    rec_policy = DualFR3OraclePolicy(failure_mode=FailureMode.NONE, kinematics=kin)
    mp4_path = tmp_path / "vram_seed42_phase_split.mp4"
    with NewtonVideoRecorder(
        VideoConfig(output_path=mp4_path, views=("wide", "phase_closeup"), width=320, height=240, annotate=True)
    ) as rec:
        rec_res, _ = run_rollout(
            rec_env,
            rec_policy,
            seed=42,
            max_steps=rec_env.cfg.max_episode_steps,
            on_step=rec.capture,
        )
        meta = rec.close()

    assert len(rec_res.rubric.criteria) == 9
    assert rec_res.rubric.passed is True
    assert rec_res.rubric.score == 1.0
    assert all(c.passed for c in rec_res.rubric.criteria)
    assert rec_res.state_digest == base_res.state_digest
    assert rec_res.rubric == base_res.rubric
    assert meta.fps == 30.0
    assert meta.frames_written == rec_res.steps_executed + 1
    assert mp4_path.is_file() and mp4_path.stat().st_size > 10_000
    probe = _inspect_mp4_stream(mp4_path)
    assert probe["codec_name"] == "h264"
    assert probe["pix_fmt"] == "yuv420p"
    assert probe["size"] == "642x240"
    assert float(probe["fps"]) == pytest.approx(30.0)
    assert int(probe["nb_frames"]) == rec_res.steps_executed + 1
