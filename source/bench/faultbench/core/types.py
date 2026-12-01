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
class ArmCommand:
    """Robot-agnostic joint-space command for a single articulated arm (FR3 7-DOF, UR10e 6-DOF, etc.)."""

    arm_id: str
    joint_q: tuple[float, ...]
    gripper_width: float | None = None
    tool_action: float = 0.0

    def __post_init__(self) -> None:
        if not self.arm_id:
            raise ValueError("ArmCommand.arm_id must be non-empty")
        if len(self.joint_q) == 0:
            raise ValueError(f"ArmCommand({self.arm_id!r}).joint_q must have at least 1 DOF")
        if self.gripper_width is not None and self.gripper_width < 0.0:
            raise ValueError(f"ArmCommand({self.arm_id!r}).gripper_width must be >= 0, got {self.gripper_width}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "arm_id": self.arm_id,
            "joint_q": [float(v) for v in self.joint_q],
            "gripper_width": None if self.gripper_width is None else float(self.gripper_width),
            "tool_action": float(self.tool_action),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ArmCommand:
        gw = data.get("gripper_width")
        return cls(
            arm_id=str(data["arm_id"]),
            joint_q=tuple(float(v) for v in data["joint_q"]),
            gripper_width=None if gw is None else float(gw),
            tool_action=float(data.get("tool_action", 0.0)),
        )


@dataclass(frozen=True)
class RobotCommand:
    """Robot-agnostic multi-arm or single-arm command (supports FR3, dual FR3, UR10e, etc.)."""

    arms: tuple[ArmCommand, ...]
    robot_type: str = "generic"

    def __post_init__(self) -> None:
        if not self.arms:
            raise ValueError("RobotCommand.arms must contain at least one ArmCommand")
        ids = [a.arm_id for a in self.arms]
        if len(ids) != len(set(ids)):
            raise ValueError(f"Duplicate arm_id values in RobotCommand: {ids}")

    def arm(self, arm_id: str) -> ArmCommand:
        for item in self.arms:
            if item.arm_id == arm_id:
                return item
        raise KeyError(f"Unknown arm_id {arm_id!r} in RobotCommand")

    @classmethod
    def single_arm(
        cls,
        joint_q: tuple[float, ...],
        gripper_width: float | None = None,
        *,
        robot_type: str = "single_arm",
        arm_id: str = "arm",
        tool_action: float = 0.0,
    ) -> RobotCommand:
        return cls(
            arms=(ArmCommand(arm_id=arm_id, joint_q=joint_q, gripper_width=gripper_width, tool_action=tool_action),),
            robot_type=robot_type,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "command_kind": "robot",
            "robot_type": self.robot_type,
            "arms": [a.to_dict() for a in self.arms],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RobotCommand:
        if "arms" in data:
            return cls(
                arms=tuple(ArmCommand.from_dict(a) for a in data["arms"]),
                robot_type=str(data.get("robot_type", "generic")),
            )
        # Backward-compatible load from legacy DualArmCommand dict
        return DualArmCommand.from_dict(data).to_robot_command()


@dataclass(frozen=True)
class DualArmCommand:
    """Typed convenience command for a dual-arm Franka Research 3 (FR3) workcell.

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

    def to_robot_command(self) -> RobotCommand:
        return RobotCommand(
            arms=(
                ArmCommand("left", self.left_arm_q, self.left_gripper_width),
                ArmCommand("right", self.right_arm_q, self.right_gripper_width),
            ),
            robot_type="dual_fr3",
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "command_kind": "dual_fr3",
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


ActionCommand = RobotCommand | DualArmCommand


def command_from_dict(data: dict[str, Any]) -> ActionCommand:
    """Deserialize either a generic ``RobotCommand`` or a legacy ``DualArmCommand``."""
    if data.get("command_kind") == "robot" or "arms" in data:
        return RobotCommand.from_dict(data)
    return DualArmCommand.from_dict(data)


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
