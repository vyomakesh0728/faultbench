"""Deterministic seeding helpers for reproducible FaultBench resets."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Sequence, TypeVar

import numpy as np

T = TypeVar("T")


@dataclass(frozen=True)
class SeededRNG:
    """Thin wrapper over NumPy PCG64 providing reproducible substreams per component."""

    seed: int

    def generator(self, namespace: str = "default") -> np.random.Generator:
        digest = hashlib.sha256(f"{self.seed}:{namespace}".encode("utf-8")).digest()
        derived_seed = int.from_bytes(digest[:8], byteorder="little", signed=False)
        return np.random.default_rng(derived_seed)

    def choice(self, items: Sequence[T], namespace: str) -> T:
        if not items:
            raise ValueError("Cannot choose from an empty sequence")
        rng = self.generator(namespace)
        idx = int(rng.integers(0, len(items)))
        return items[idx]
