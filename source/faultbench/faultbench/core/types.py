"""Core immutable data structures for FaultBench tasks, commands, rubrics, and rollouts."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any


class TaskStatus(str, Enum):
    """Lifecycle status of a benchmark task in the FaultBench registry."""

    IMPLEMENTED = "implemented"
    PLANNED = "planned"


class TaskPriority(str, Enum):
    """Prototype priority tier from the 20-task FaultBench specification."""

    P1 = "P1"
    P2 = "P2"
    P3 = "P3"


@dataclass(frozen=True)
class TaskMeta:
    """Metadata describing a task from the 20-task FaultBench specification."""

    index: int
    task_id: str
    domain: str
    subtask: str
    novelty: str
    difficulty: str
    core_skill: str
    rubric_summary: str
    benchmark_overlap: str
    priority: TaskPriority
    robot_config: str
    status: TaskStatus


@dataclass(frozen=True)
class DualArmCommand:
    """Joint-space command for a dual-arm Franka Research 3 (FR3) workcell.

    Each arm uses 7 revolute arm joint targets [rad] and a symmetric parallel-jaw
    gripper finger opening [m] in [0.0, 0.04] per finger (0.08 m full jaw span).
    """

    left_arm_q: tuple[float, float, float, float, float, float, float]
    left_gripper_width: float
    right_arm_q: tuple[float, float, float, float, float, float, float]
    right_gripper_width: float

    def __post_init__(self) -> None:
        if len(self.left_arm_q) != 7:
            raise ValueError(f"left_arm_q must have 7 joints, got {len(self.left_arm_q)}")
        if len(self.right_arm_q) != 7:
            raise ValueError(f"right_arm_q must have 7 joints, got {len(self.right_arm_q)}")
        if not (0.0 <= self.left_gripper_width <= 0.04):
            raise ValueError(f"left_gripper_width out of [0.0, 0.04]: {self.left_gripper_width}")
        if not (0.0 <= self.right_gripper_width <= 0.04):
            raise ValueError(f"right_gripper_width out of [0.0, 0.04]: {self.right_gripper_width}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "left_arm_q": [float(v) for v in self.left_arm_q],
            "left_gripper_width": float(self.left_gripper_width),
            "right_arm_q": [float(v) for v in self.right_arm_q],
            "right_gripper_width": float(self.right_gripper_width),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DualArmCommand:
        return cls(
            left_arm_q=tuple(float(v) for v in data["left_arm_q"]),  # type: ignore[arg-type]
            left_gripper_width=float(data["left_gripper_width"]),
            right_arm_q=tuple(float(v) for v in data["right_arm_q"]),  # type: ignore[arg-type]
            right_gripper_width=float(data["right_gripper_width"]),
        )


@dataclass(frozen=True)
class RubricCriterion:
    """Single deterministic check within a task verification rubric."""

    name: str
    passed: bool
    value: float
    threshold: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RubricReport:
    """Deterministic verification outcome for an episode."""

    passed: bool
    score: float
    criteria: tuple[RubricCriterion, ...]
    failure_reasons: tuple[str, ...]

    def criterion(self, name: str) -> RubricCriterion:
        for item in self.criteria:
            if item.name == name:
                return item
        raise KeyError(f"Unknown rubric criterion: {name!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "score": round(self.score, 6),
            "criteria": [c.to_dict() for c in self.criteria],
            "failure_reasons": list(self.failure_reasons),
        }


@dataclass(frozen=True)
class RolloutResult:
    """Summary of an executed simulation rollout and its deterministic digest."""

    task_id: str
    policy_name: str
    seed: int
    steps_executed: int
    sim_time_s: float
    rubric: RubricReport
    state_digest: str
    final_phase: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "policy_name": self.policy_name,
            "seed": self.seed,
            "steps_executed": self.steps_executed,
            "sim_time_s": round(self.sim_time_s, 6),
            "rubric": self.rubric.to_dict(),
            "state_digest": self.state_digest,
            "final_phase": self.final_phase,
        }
