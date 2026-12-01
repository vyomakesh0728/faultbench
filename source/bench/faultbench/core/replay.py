"""Deterministic rollout execution, trace serialization, and replay verification."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from faultbench.core.env import NewtonTaskEnv, PolicyProtocol
from faultbench.core.types import ActionCommand, RolloutResult, command_from_dict


@dataclass(frozen=True)
class ReplayFrame:
    """Recorded command and canonical state digest for one control step."""

    step_index: int
    command: ActionCommand
    state_digest: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_index": self.step_index,
            "command": self.command.to_dict(),
            "state_digest": self.state_digest,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ReplayFrame:
        return cls(
            step_index=int(data["step_index"]),
            command=command_from_dict(data["command"]),
            state_digest=str(data["state_digest"]),
        )


@dataclass(frozen=True)
class ReplayTrace:
    """Self-contained deterministic rollout trace replayable without the original policy."""

    task_id: str
    policy_name: str
    seed: int
    frames: tuple[ReplayFrame, ...]
    final_snapshot: dict[str, Any]
    result: dict[str, Any]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "task_id": self.task_id,
            "policy_name": self.policy_name,
            "seed": self.seed,
            "frames": [f.to_dict() for f in self.frames],
            "final_snapshot": self.final_snapshot,
            "result": self.result,
        }
        path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> ReplayTrace:
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            task_id=str(data["task_id"]),
            policy_name=str(data["policy_name"]),
            seed=int(data["seed"]),
            frames=tuple(ReplayFrame.from_dict(f) for f in data["frames"]),
            final_snapshot=dict(data["final_snapshot"]),
            result=dict(data["result"]),
        )


def compute_snapshot_digest(snapshot_dict: dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 hex digest of a canonical snapshot dictionary."""
    encoded = json.dumps(snapshot_dict, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def compute_trace_digest(frame_digests: list[str]) -> str:
    """Roll frame digests into a single episode-level deterministic SHA-256 digest."""
    hasher = hashlib.sha256()
    for digest in frame_digests:
        hasher.update(digest.encode("ascii"))
    return hasher.hexdigest()


def run_rollout(
    env: NewtonTaskEnv,
    policy: PolicyProtocol,
    seed: int,
    max_steps: int,
    record_trace: bool = False,
    on_step: Callable[[NewtonTaskEnv, Any], None] | None = None,
) -> tuple[RolloutResult, ReplayTrace | None]:
    """Execute a complete policy rollout in Newton and return the verified result."""
    snapshot = env.reset(seed)
    policy.reset(env)
    if on_step is not None:
        on_step(env, snapshot)

    frames: list[ReplayFrame] = []
    frame_digests: list[str] = [compute_snapshot_digest(snapshot.to_canonical_dict())]
    steps = 0

    for _ in range(max_steps):
        if policy.is_done:
            break
        cmd = policy.act(snapshot)
        snapshot = env.step(cmd)
        steps += 1
        if on_step is not None:
            on_step(env, snapshot)
        snap_digest = compute_snapshot_digest(snapshot.to_canonical_dict())
        frame_digests.append(snap_digest)
        if record_trace:
            frames.append(ReplayFrame(step_index=steps, command=cmd, state_digest=snap_digest))

    rubric = env.evaluate_rubric()
    state_digest = compute_trace_digest(frame_digests)
    result = RolloutResult(
        task_id=env.task_id,
        policy_name=policy.name,
        seed=seed,
        steps_executed=steps,
        sim_time_s=snapshot.sim_time_s,
        rubric=rubric,
        state_digest=state_digest,
        final_phase=policy.phase_name,
    )
    trace = (
        ReplayTrace(
            task_id=env.task_id,
            policy_name=policy.name,
            seed=seed,
            frames=tuple(frames),
            final_snapshot=snapshot.to_canonical_dict(),
            result=result.to_dict(),
        )
        if record_trace
        else None
    )
    return result, trace


def replay_trace(
    env: NewtonTaskEnv,
    trace: ReplayTrace,
    on_step: Callable[[NewtonTaskEnv, Any], None] | None = None,
) -> tuple[RolloutResult, bool]:
    """Replay recorded commands directly in Newton and verify bit-exact digest equality."""
    snapshot = env.reset(trace.seed)
    if on_step is not None:
        on_step(env, snapshot)
    frame_digests: list[str] = [compute_snapshot_digest(snapshot.to_canonical_dict())]
    all_frames_match = True

    for frame in trace.frames:
        snapshot = env.step(frame.command)
        if on_step is not None:
            on_step(env, snapshot)
        snap_digest = compute_snapshot_digest(snapshot.to_canonical_dict())
        frame_digests.append(snap_digest)
        if snap_digest != frame.state_digest:
            all_frames_match = False

    rubric = env.evaluate_rubric()
    state_digest = compute_trace_digest(frame_digests)
    exact_match = all_frames_match and (state_digest == trace.result["state_digest"])
    result = RolloutResult(
        task_id=env.task_id,
        policy_name=f"replay:{trace.policy_name}",
        seed=trace.seed,
        steps_executed=len(trace.frames),
        sim_time_s=snapshot.sim_time_s,
        rubric=rubric,
        state_digest=state_digest,
        final_phase="REPLAY_COMPLETE",
    )
    return result, exact_match
