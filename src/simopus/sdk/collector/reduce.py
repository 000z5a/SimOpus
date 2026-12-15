"""Reduce the records of a Collection to the rows it stores.

A Collection decides what it stores: its reduction (``Collection.reduce``) receives
everything one execution collected (:class:`Collected`) and returns row objects of the
PerfDB row classes (:mod:`simopus.sdk.perfdb.schema`) and, when it derives parameters for
prediction, calibration entries (:class:`Reduction`). Whether a row holds a statistic over
many samples or one sample as it was observed is the decision of the CollectionAdapter that declares
the Collection; the PerfDB stores both alike. This module holds the parts every reduction
shares and names no model and no operation.

Example::

    def reduce_kernel(collected: Collected) -> Reduction:
        return Reduction(
            rows=[
                collected.row(
                    point.op, point.inputs, latency_ms=collected.latency_ms(point, "kernel")
                )
                for point in collected.points
            ]
        )
"""

from __future__ import annotations

import statistics
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from simopus.sdk.collector.records import Fact, Records, RunPoint, Sample

if TYPE_CHECKING:
    from simopus.sdk.perfdb.schema import CollectionRow

Statistic = Literal["median", "mean", "min", "max"]

_STATISTICS: dict[str, Callable[[Sequence[float]], float]] = {
    "median": statistics.median,
    "mean": statistics.fmean,
    "min": min,
    "max": max,
}


@dataclass(frozen=True, slots=True)
class Reduction:
    """What the reduction of a Collection returns.

    ``rows`` are objects of the row classes the Collection stores. ``calibration`` holds
    the calibration entries it derives, by name
    (:func:`simopus.sdk.perfdb.calibration.calibration_name`).
    """

    rows: Sequence[CollectionRow] = ()
    calibration: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Collected:
    """Everything one execution of a Collection collected, as its reduction receives it.

    ``points`` are the run points this process executed and ``records`` their records
    from every pass and rank. ``run_id`` is the run the rows go to. ``model`` is the model
    of the CollectionAdapter, which a row of a model-specific row class names unless its
    run point does. ``earlier`` returns the rows of one row class that the run holds
    already; a reduction that derives a value from the rows of a Collection the same
    ``collect`` call executed before this one reads them there.
    """

    collection: Any
    points: tuple[RunPoint, ...]
    records: Records
    gpu: str
    backend: str
    options: Mapping[str, Any] = field(default_factory=dict)
    run_id: int | None = None
    # The place of this start of the target among the starts of its run.
    position: int = 0
    model: str | None = None
    earlier: Callable[[type[CollectionRow]], Sequence[Any]] = lambda row_class: ()
    _by_point: dict[int, list[Sample]] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    def _samples_of(self, index: int) -> list[Sample]:
        if not self._by_point and self.records.samples:
            for sample in self.records.samples:
                self._by_point.setdefault(sample.point, []).append(sample)
        return self._by_point.get(index, [])

    def samples(
        self,
        point: RunPoint | int,
        region: str | None = None,
        *,
        pass_label: str | None = None,
        rank: int | None = None,
    ) -> list[Sample]:
        """Return the samples of one run point in the order they were recorded.

        Example:
            ``collected.samples(point, "kernel", pass_label="main")`` -> the ``kernel``
            samples of ``point`` from the pass ``main``, repetition 0 first.
        """
        index = point.index if isinstance(point, RunPoint) else int(point)
        return [
            sample
            for sample in self._samples_of(index)
            if (region is None or sample.region == region)
            and (pass_label is None or sample.pass_label == pass_label)
            and (rank is None or sample.rank == rank)
        ]

    def facts(
        self, point: RunPoint | int | None = None, key: str | None = None
    ) -> list[Fact]:
        """Return the facts of one run point (of the whole run for ``None``), in order."""
        index = point.index if isinstance(point, RunPoint) else point
        return [
            fact
            for fact in self.records.facts
            if fact.point == index and (key is None or fact.key == key)
        ]

    def latency_ms(
        self,
        point: RunPoint,
        region: str,
        *,
        pass_label: str | None = None,
        rank: int | None = None,
        inner: Statistic = "median",
        outer: Statistic = "median",
    ) -> float:
        """Reduce one region of one run point to a latency in milliseconds.

        The rounds are those the Collection's pass declares for the point.

        Raises:
            ReductionError: naming the run point and the region that cannot be reduced.
        """
        samples = self.samples(point, region, pass_label=pass_label, rank=rank)
        rounds = 1
        passes = [
            pass_
            for pass_ in self.collection.passes_for(point)
            if pass_label is None or pass_.label == pass_label
        ]
        if len(passes) == 1:
            rounds = passes[0].rounds
        try:
            return latency_ms(samples, rounds=rounds, inner=inner, outer=outer)
        except ReductionError as error:
            raise ReductionError(
                f"run point {point.index}, region {region!r}: {error}"
            ) from None

    def fact(self, point: RunPoint | int | None, key: str, default: Any = None) -> Any:
        """Return the value of the last fact ``key`` of one run point, or ``default``."""
        found = self.facts(point, key)
        return found[-1].value if found else default

    def row(self, op: str | None, identity: Mapping[str, Any], **values: Any) -> Any:
        """Return the row object that stores one measured point of the operation ``op``.

        ``identity`` holds the plan fields of the point and, for an operation measured per
        kernel library, ``kernel_source``; ``values`` are the measured values.

        Example:
            ``collected.row("gemm", point.inputs, latency_ms=0.021)`` -> a ``Gemm`` row
            of this run.

        Raises:
            ReductionError: the point misses a column of its row class, or names a kernel
                source its operation does not accept.
        """
        from simopus.sdk.perfdb.op_registry import validate_kernel_source
        from simopus.sdk.perfdb.op_rows import op_row, op_spec

        if op is None or self.run_id is None:
            raise ReductionError("a row needs an operation and the run it belongs to")
        if self.model is not None:
            identity = {"model_path": self.model, **identity}
        try:
            spec = op_spec(op)
        except KeyError:
            raise ReductionError(f"{op}: not a registered operation") from None
        try:
            source = identity.get("kernel_source")
            if source is not None:
                validate_kernel_source(source, spec=spec, backend=self.backend)
        except ValueError as error:
            raise ReductionError(f"{op}: {error}") from error
        try:
            # The message of ``op_row`` names the operation.
            return op_row(
                op, identity, run_id=self.run_id, position=self.position, **values
            )
        except ValueError as error:
            raise ReductionError(str(error)) from error


Reducer = Callable[[Collected], Reduction]


class ReductionError(ValueError):
    """The records of a Collection cannot be reduced to the rows it supplies."""


def per_call_ms(sample: Sample) -> float:
    """Return the time of one target call in a sample, in milliseconds.

    Example: a sample of 3 000 000 ns that spans a window of 3 calls -> ``1.0``.
    """
    return sample.duration_ns / 1e6 / max(1, sample.calls)


def latency_ms(
    samples: Sequence[Sample],
    *,
    rounds: int = 1,
    inner: Statistic = "median",
    outer: Statistic = "median",
) -> float:
    """Reduce the samples of one region of one run point to one latency in milliseconds.

    The samples are split, in order, into ``rounds`` equal groups; ``inner`` reduces the
    per-call times of a round and ``outer`` reduces the rounds. With ``rounds=1`` the
    result is the ``inner`` statistic of all samples.

    Example:
        Samples of 1, 2, 9, 4, 5, 6 ms, ``rounds=2`` -> median of (median(1, 2, 9),
        median(4, 5, 6)) = ``3.5``.

    Raises:
        ReductionError: there is no sample, or the samples do not fill the rounds.
    """
    values = [per_call_ms(sample) for sample in samples]
    if not values:
        raise ReductionError("no sample to reduce")
    if rounds < 1 or len(values) % rounds:
        raise ReductionError(
            f"{len(values)} sample(s) cannot be split into {rounds} equal round(s)"
        )
    size = len(values) // rounds
    reduced = [
        float(_STATISTICS[inner](values[start : start + size]))
        for start in range(0, len(values), size)
    ]
    return float(_STATISTICS[outer](reduced))


def by_repetition(samples: Sequence[Sample]) -> dict[int, list[Sample]]:
    """Group samples by repetition, keeping the order within each."""
    grouped: dict[int, list[Sample]] = {}
    for sample in samples:
        grouped.setdefault(sample.repetition, []).append(sample)
    return grouped


__all__ = [
    "Collected",
    "Reducer",
    "Reduction",
    "ReductionError",
    "Statistic",
    "by_repetition",
    "latency_ms",
    "per_call_ms",
]
