"""Collection records: what a Collection observes before its reduction turns it into rows.

A Collection produces four kinds of records:

* :class:`RunPoint` — one input the run executes;
* :class:`Sample` — one occurrence of one region (the interval between its two edges);
* :class:`KernelEvent` — one GPU kernel event of a trace;
* :class:`Fact` — one CPU-side value read at an observation location.

The records of one execution are kept in memory until its run points are executed and are
then reduced to the rows the PerfDB stores (:mod:`simopus.sdk.collector.reduce`).

Records are plain data. A record made in another process (a rank, a server worker) travels to
the collection session as one JSON line (:func:`dump_records`, :func:`load_records`).

Example::

    recorder = Recorder()
    recorder.sample(Sample(point=0, pass_label="main", repetition=0, rank=0,
                           region="kernel", clock="perf_counter", duration_ns=1250))
    recorder.fact(Fact(point=0, key="kernel_source", value="hipblaslt"))
    batch = recorder.drain()        # -> Records(samples=[...], kernel_events=[], facts=[...])
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class RunPoint:
    """One input a run executes.

    ``op`` is the operation a plan work item asked for (an ``OP_SPECS`` registry name), or
    ``None`` for a point its author wrote directly. ``inputs`` is the requested input.
    """

    index: int
    op: str | None
    inputs: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class Sample:
    """One occurrence of one region. Times are integer nanoseconds.

    ``calls`` is the number of consecutive calls the interval spans (1 unless the Collection
    asks for a window). ``start_ns``, ``gpu_busy_ns`` and ``kernel_count`` are filled by trace
    timers only. ``key`` is a number local to one batch of records: kernel events of the same
    batch name the sample that contains them by it.
    """

    point: int
    pass_label: str
    repetition: int
    rank: int
    region: str
    clock: str
    duration_ns: int
    calls: int = 1
    start_ns: int | None = None
    gpu_busy_ns: int | None = None
    kernel_count: int | None = None
    key: int | None = None


@dataclass(frozen=True, slots=True)
class KernelEvent:
    """One GPU kernel event. ``sample`` is the :attr:`Sample.key` of the occurrence that
    contains it, or ``None`` for an event outside every region."""

    rank: int
    name: str
    start_ns: int
    duration_ns: int
    stream: int | None = None
    sample: int | None = None


@dataclass(frozen=True, slots=True)
class Fact:
    """One observed CPU-side value. ``point`` is ``None`` for a fact of the whole run."""

    key: str
    value: Any
    point: int | None = None
    rank: int | None = None
    call_id: int | None = None


@dataclass(slots=True)
class Records:
    """One batch of records."""

    samples: list[Sample] = field(default_factory=list)
    kernel_events: list[KernelEvent] = field(default_factory=list)
    facts: list[Fact] = field(default_factory=list)

    def extend(self, other: Records) -> None:
        """Append ``other``; sample keys of ``other`` stay unique within the result."""
        offset = 0
        if any(sample.key is not None for sample in other.samples):
            # Only records of trace timers carry keys; the others are appended as is.
            offset = 1 + max(
                (sample.key for sample in self.samples if sample.key is not None),
                default=-1,
            )
        for sample in other.samples:
            self.samples.append(
                sample
                if sample.key is None
                else _replace(sample, key=sample.key + offset)
            )
        for event in other.kernel_events:
            self.kernel_events.append(
                event
                if event.sample is None
                else _replace(event, sample=event.sample + offset)
            )
        self.facts.extend(other.facts)

    def __bool__(self) -> bool:
        return bool(self.samples or self.kernel_events or self.facts)


def _replace(record: Any, **changes: Any) -> Any:
    return type(record)(**{**asdict(record), **changes})


class Recorder:
    """Collects records in memory, in the order they are observed."""

    def __init__(self) -> None:
        self._records = Records()

    def sample(self, sample: Sample) -> None:
        self._records.samples.append(sample)

    def kernel_event(self, event: KernelEvent) -> None:
        self._records.kernel_events.append(event)

    def fact(self, fact: Fact) -> None:
        self._records.facts.append(fact)

    def add(self, records: Records) -> None:
        self._records.extend(records)

    def drain(self) -> Records:
        """Return the records collected so far and start empty again."""
        records, self._records = self._records, Records()
        return records


_KINDS = {"s": Sample, "k": KernelEvent, "f": Fact}
_TAGS = {kind: tag for tag, kind in _KINDS.items()}


def record_lines(records: Records) -> Iterable[str]:
    """Yield one JSON line per record.

    Example:
        ``Fact(key="batch", value=4, point=0)`` ->
        ``'{"t":"f","key":"batch","value":4,"point":0,"rank":null,"call_id":null}'``
    """
    for group in (records.samples, records.kernel_events, records.facts):
        for record in group:
            yield json.dumps(
                {"t": _TAGS[type(record)], **asdict(record)},
                separators=(",", ":"),
                sort_keys=False,
            )


def dump_records(path: str | os.PathLike[str], records: Records) -> None:
    """Append ``records`` to the JSON-lines file ``path``."""
    with open(path, "a", encoding="utf-8", newline="\n") as handle:
        for line in record_lines(records):
            handle.write(line + "\n")


def parse_record_lines(lines: Iterable[str]) -> Records:
    """Rebuild records from JSON lines written by :func:`record_lines`."""
    records = Records()
    for number, line in enumerate(lines, start=1):
        line = line.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
            kind = _KINDS[payload.pop("t")]
            record = kind(**payload)
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"record line {number} is not a record: {error}")
        if kind is Sample:
            records.samples.append(record)
        elif kind is KernelEvent:
            records.kernel_events.append(record)
        else:
            records.facts.append(record)
    return records


def load_records(path: str | os.PathLike[str]) -> Records:
    """Read every record of the JSON-lines file ``path``."""
    with open(path, encoding="utf-8") as handle:
        return parse_record_lines(handle)


__all__ = [
    "Fact",
    "KernelEvent",
    "Recorder",
    "Records",
    "RunPoint",
    "Sample",
    "dump_records",
    "load_records",
    "parse_record_lines",
    "record_lines",
]
