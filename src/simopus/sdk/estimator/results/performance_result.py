"""PerformanceResult: latency with optional energy and data-source tag."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


class PerformanceResult(float):
    """
    Latency measurement that behaves like ``float`` (milliseconds) with metadata.

    Attributes:
        latency_ms: Same as ``float(self)``.
        energy_mj: Energy in millijoules (optional).
        source: ``"silicon"`` | ``"empirical"`` | ``"sol"`` | ``"mixed"`` (after ``+``).
        evidence: What an estimate was priced from; ``None`` for any other result.

    Example:
        Input::

            r = PerformanceResult(1.25, energy_mj=437.5, source="silicon")

        Output / usage::

            float(r)        # 1.25  (ms)
            r.latency_ms    # 1.25
            r.source        # "silicon"
            r + PerformanceResult(0.5, source="sol")  # 1.75 ms, source="mixed"
    """

    def __new__(
        cls,
        latency_ms: float,
        energy_mj: float = 0.0,
        source: str = "silicon",
        evidence: Mapping[str, Any] | None = None,
    ):
        return float.__new__(cls, latency_ms)

    def __init__(
        self,
        latency_ms: float,
        energy_mj: float = 0.0,
        source: str = "silicon",
        evidence: Mapping[str, Any] | None = None,
    ):
        self.energy_mj = energy_mj
        self.source = source
        self.evidence = evidence

    @property
    def latency_ms(self) -> float:
        return float(self)

    @staticmethod
    def _merge_source(a: str, b: str) -> str:
        return a if a == b else "mixed"

    def __add__(self, other):
        if isinstance(other, PerformanceResult):
            if float(self) == 0.0 and self.energy_mj == 0.0:
                source = other.source
            elif float(other) == 0.0 and other.energy_mj == 0.0:
                source = self.source
            else:
                source = self._merge_source(self.source, other.source)
            return PerformanceResult(
                float(self) + float(other),
                energy_mj=self.energy_mj + other.energy_mj,
                source=source,
            )
        return PerformanceResult(
            float(self) + other, energy_mj=self.energy_mj, source=self.source
        )

    def __radd__(self, other):
        if other == 0:
            return self
        return self.__add__(other)

    def __mul__(self, other: int | float):
        return PerformanceResult(
            float(self) * other, energy_mj=self.energy_mj * other, source=self.source
        )

    def __rmul__(self, other: int | float):
        return self.__mul__(other)
