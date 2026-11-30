"""Abstract base contract for FaultBench Newton simulation environments."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Protocol

from faultbench.core.types import DualArmCommand, RubricReport


class SnapshotProtocol(Protocol):
    """Minimum serialization contract for read-only environment snapshots."""

    step_index: int
    sim_time_s: float

    def to_canonical_dict(self) -> dict[str, Any]: ...


class PolicyProtocol(Protocol):
    """Protocol for scripted oracle or fault-injection controllers."""

    name: str

    def reset(self, env: NewtonTaskEnv) -> None: ...

    def act(self, snapshot: Any) -> DualArmCommand: ...

    @property
    def is_done(self) -> bool: ...

    @property
    def phase_name(self) -> str: ...


class NewtonTaskEnv(ABC):
    """Single-owner interface for Newton-backed FaultBench task environments."""

    task_id: str

    @abstractmethod
    def reset(self, seed: int) -> Any:
        """Deterministically reset simulation state for the given seed and return a snapshot."""

    @abstractmethod
    def step(self, command: DualArmCommand) -> Any:
        """Advance Newton physics by one control step under the given command."""

    @abstractmethod
    def snapshot(self) -> Any:
        """Return a read-only snapshot of live simulation state."""

    @abstractmethod
    def evaluate_rubric(self) -> RubricReport:
        """Deterministically evaluate the task verifier against current physics state."""
