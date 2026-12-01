"""Abstract base contract for FaultBench Newton simulation environments."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Protocol

from faultbench.core.types import DualArmCommand, RubricReport
from faultbench.core.video import CameraSpec, DEFAULT_CAMERAS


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

    @property
    def control_fps(self) -> float:
        """Control loop rate [Hz] used for exact 1x real-time video recording."""
        return 30.0

    def render_source(self) -> tuple[Any, Any]:
        """Return read-only ``(newton.Model, newton.State)`` for decoupled video capture."""
        raise NotImplementedError(f"{type(self).__name__} does not implement render_source()")

    def camera_presets(self) -> dict[str, CameraSpec]:
        """Named camera viewpoints for video recording (override per task as needed)."""
        return dict(DEFAULT_CAMERAS)

    def dynamic_prop_body_indices(self) -> tuple[int, ...]:
        """Dynamic prop body indices monitored for floor tunneling during verification."""
        return ()

    def domain_coverage_tags(self, snapshot: Any) -> dict[str, str]:
        """Categorical domain axes exercised by ``snapshot`` (e.g. site, variant, size)."""
        return {}

    def verification_metrics(self, snapshot: Any) -> dict[str, Any]:
        """Task-specific physics telemetry checked and reported by ``verify_task``."""
        return {}
