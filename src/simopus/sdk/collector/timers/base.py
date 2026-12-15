"""Timers: how time is recorded, and how a recording becomes records.

A timer has two faces:

* **recording** — the *marker* it leaves at a region edge (an event pair, a named span, a
  marker kernel, or nothing when the framework reports the value itself);
* **extraction** — what turns the recording into records before they are reduced. Simple
  timers record raw samples directly; trace timers extract samples and GPU kernel events
  from the trace files, which stay where they were written. Every timer accepts a
  ``hook`` applied to the records before they are reduced.

A timer does not know how the measured target is started or where its edges are: the task
delivers the marker and the Collection's region table says where. Each timer states which
locator kinds its marker can mark and which delivery mechanisms it needs, so a Collection can
be checked for consistency before anything runs (:func:`simopus.sdk.collector.adapters.base.check_collection`).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, ClassVar, Protocol

from simopus.sdk.collector.records import Fact, Recorder, Records, Sample

# Delivery mechanisms that put a marker into a process this collector runs code in.
IN_PROCESS_DELIVERIES = frozenset({"same_process", "rank_entry", "worker_entry"})
# Value of a stub sample: the ``stub`` clock records it instead of a measurement.
STUB_DURATION_NS = 1_000_000

ExtractionHook = Callable[[Records], Records]


@dataclass(slots=True)
class Cursor:
    """Where in a run the process is: what every sample it records is stamped with."""

    point: int = 0
    pass_label: str = "main"
    repetition: int = 0
    rank: int = 0


class Marker(Protocol):
    """What a timer leaves at region edges inside one process."""

    def begin(self, region: str, *, calls: int = 1) -> None:
        """Mark the start edge of one occurrence of ``region``."""

    def end(self, region: str) -> None:
        """Mark the end edge of the occurrence of ``region`` that is open."""

    def flush(self) -> None:
        """Resolve pending marks into records; called outside timed intervals."""


@dataclass(frozen=True, slots=True)
class Timer:
    """Base of the timer declarations a Collection can name.

    Every timer has a ``clock``: the name stored with each sample it produces.
    """

    kind: ClassVar[str] = ""
    clock: ClassVar[str] = ""
    hook: ExtractionHook | None = field(default=None, kw_only=True)

    @property
    def marker(self) -> str:
        """Kind of marker left at region edges."""
        raise NotImplementedError

    @property
    def locators(self) -> frozenset[str]:
        """Locator kinds the marker can mark."""
        raise NotImplementedError

    @property
    def needs(self) -> tuple[frozenset[str], ...]:
        """Delivery mechanisms the timer needs: the task must offer one of every group."""
        raise NotImplementedError

    def open(
        self,
        recorder: Recorder,
        cursor: Cursor,
        *,
        sync: Callable[[], None] | None = None,
        collection: Any = None,
    ) -> Marker:
        """Return the marker for the current process.

        ``collection`` is the Collection being executed, for markers that need its region table.
        """
        raise NotImplementedError(
            f"the {self.kind} timer has no in-process marker for clock {self.clock!r}"
        )

    def finish(self, records: Records) -> Records:
        """Apply the extraction hook to records about to be stored."""
        return records if self.hook is None else self.hook(records)


class OpenRegions:
    """Bookkeeping shared by in-process markers: which occurrences are open.

    An edge that finds no partner is not an error of the target; it is counted and
    reported as the fact ``unpaired_end`` or ``unpaired_start`` so the raw data shows it.
    """

    def __init__(self, recorder: Recorder, cursor: Cursor, clock: str) -> None:
        self.recorder = recorder
        self.cursor = cursor
        self.clock = clock
        self._open: dict[str, tuple[object, Cursor, int]] = {}
        self._unpaired: dict[str, int] = {}
        self._unpaired_start: dict[str, int] = {}

    def open(self, region: str, mark: object, calls: int) -> None:
        cursor = self.cursor
        snapshot = Cursor(
            cursor.point, cursor.pass_label, cursor.repetition, cursor.rank
        )
        self._open[region] = (mark, snapshot, calls)

    def close(self, region: str) -> tuple[object, Cursor, int] | None:
        opened = self._open.pop(region, None)
        if opened is None:
            self._unpaired[region] = self._unpaired.get(region, 0) + 1
        return opened

    def record(self, region: str, at: Cursor, calls: int, duration_ns: int) -> None:
        self.recorder.sample(
            Sample(
                point=at.point,
                pass_label=at.pass_label,
                repetition=at.repetition,
                rank=at.rank,
                region=region,
                clock=self.clock,
                duration_ns=max(0, int(duration_ns)),
                calls=calls,
            )
        )

    def report_unpaired(self) -> None:
        """Report the edges that found no partner, and forget them.

        Called between timed intervals. A start edge whose end edge never came is dropped
        here, so it cannot pair with the end edge of a later interval.
        """
        for region in sorted(self._open):
            self._unpaired_start[region] = self._unpaired_start.get(region, 0) + 1
        self._open.clear()
        for key, counts in (
            ("unpaired_end", self._unpaired),
            ("unpaired_start", self._unpaired_start),
        ):
            for region, count in sorted(counts.items()):
                self.recorder.fact(
                    Fact(
                        key=key,
                        value={"region": region, "count": count},
                        point=self.cursor.point,
                        rank=self.cursor.rank,
                    )
                )
            counts.clear()


__all__ = [
    "Cursor",
    "ExtractionHook",
    "IN_PROCESS_DELIVERIES",
    "Marker",
    "OpenRegions",
    "STUB_DURATION_NS",
    "Timer",
]
