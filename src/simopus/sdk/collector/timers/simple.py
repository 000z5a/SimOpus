"""The simple timer: one raw sample per region occurrence, recorded as it happens.

``clock`` selects where the time comes from:

================  ===========================================================================
``perf_counter``  host wall time; the GPU is synchronized at both edges when the task gives
                  a ``sync`` function
``cuda_event``    ``torch.cuda.Event`` pairs: GPU time between two points of the stream,
                  resolved after the timed interval
``graph_event``   events recorded by nodes inside a captured graph
                  (:mod:`simopus.sdk.collector.timers.graph_events`)
``stub``          no measurement: every occurrence gets a fixed value
================  ===========================================================================

Nothing is extracted before storage: the samples are the raw data.

Example::

    marker = SimpleTimer("perf_counter").open(recorder, cursor, sync=torch.cuda.synchronize)
    marker.begin("kernel")
    kernel()
    marker.end("kernel")
    marker.flush()
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, ClassVar

from simopus.sdk.collector.records import Recorder
from simopus.sdk.collector.timers.base import (
    IN_PROCESS_DELIVERIES,
    STUB_DURATION_NS,
    Cursor,
    Marker,
    OpenRegions,
    Timer,
)

CLOCKS = ("perf_counter", "cuda_event", "graph_event", "stub")
_MARKERS = {
    "perf_counter": "event_pair",
    "cuda_event": "event_pair",
    "graph_event": "graph_event",
    "stub": "stub",
}
_LOCATORS = {
    "event_pair": frozenset({"call", "method", "marked"}),
    "graph_event": frozenset({"graph_node", "marked"}),
    "stub": frozenset({"call", "method", "module", "graph_node", "marked"}),
}
_NEEDS: dict[str, tuple[frozenset[str], ...]] = {
    "event_pair": (IN_PROCESS_DELIVERIES,),
    "graph_event": (IN_PROCESS_DELIVERIES,),
    "stub": (),
}


@dataclass(frozen=True, slots=True)
class SimpleTimer(Timer):
    """Record one sample per region occurrence with the selected clock."""

    kind: ClassVar[str] = "simple"
    clock: str = "perf_counter"  # type: ignore[misc]

    def __post_init__(self) -> None:
        if self.clock not in CLOCKS:
            raise ValueError(f"unknown clock {self.clock!r}; choose one of {CLOCKS}")

    @property
    def marker(self) -> str:
        return _MARKERS[self.clock]

    @property
    def locators(self) -> frozenset[str]:
        return _LOCATORS[self.marker]

    @property
    def needs(self) -> tuple[frozenset[str], ...]:
        return _NEEDS[self.marker]

    def open(
        self,
        recorder: Recorder,
        cursor: Cursor,
        *,
        sync: Callable[[], None] | None = None,
        collection: Any = None,
    ) -> Marker:
        if self.clock == "perf_counter":
            return WallClockMarker(recorder, cursor, sync)
        if self.clock == "cuda_event":
            return CudaEventMarker(recorder, cursor)
        if self.clock == "stub":
            return StubMarker(recorder, cursor)
        from simopus.sdk.collector.timers.graph_events import GraphEventMarker

        return GraphEventMarker(recorder, cursor)


class WallClockMarker:
    """Event pair on the host clock, with the GPU synchronized at both edges."""

    def __init__(
        self,
        recorder: Recorder,
        cursor: Cursor,
        sync: Callable[[], None] | None = None,
    ) -> None:
        self._regions = OpenRegions(recorder, cursor, "perf_counter")
        # The task sets this for every run point it prepares.
        self.sync = sync

    def begin(self, region: str, *, calls: int = 1) -> None:
        if self.sync is not None:
            self.sync()
        self._regions.open(region, time.perf_counter_ns(), calls)

    def end(self, region: str) -> None:
        if self.sync is not None:
            self.sync()
        now = time.perf_counter_ns()
        opened = self._regions.close(region)
        if opened is not None:
            start, at, calls = opened
            assert isinstance(start, int)
            self._regions.record(region, at, calls, now - start)

    def flush(self) -> None:
        self._regions.report_unpaired()


class CudaEventMarker:
    """Event pair on the GPU stream: ``torch.cuda.Event`` at both edges.

    The elapsed time is read in :meth:`flush`, so no synchronization happens inside a timed
    interval.
    """

    def __init__(self, recorder: Recorder, cursor: Cursor) -> None:
        self._regions = OpenRegions(recorder, cursor, "cuda_event")
        self._pending: list[tuple[str, Cursor, int, Any, Any]] = []

    @staticmethod
    def _event() -> Any:
        import torch

        event = torch.cuda.Event(enable_timing=True)
        event.record()
        return event

    def begin(self, region: str, *, calls: int = 1) -> None:
        self._regions.open(region, self._event(), calls)

    def end(self, region: str) -> None:
        finish = self._event()
        opened = self._regions.close(region)
        if opened is not None:
            start, at, calls = opened
            self._pending.append((region, at, calls, start, finish))

    def flush(self) -> None:
        pending, self._pending = self._pending, []
        for region, at, calls, start, finish in pending:
            finish.synchronize()
            # elapsed_time is in milliseconds.
            self._regions.record(
                region, at, calls, round(start.elapsed_time(finish) * 1e6)
            )
        self._regions.report_unpaired()


class StubMarker:
    """No measurement: every occurrence gets the fixed stub value."""

    def __init__(self, recorder: Recorder, cursor: Cursor) -> None:
        self._regions = OpenRegions(recorder, cursor, "stub")

    def begin(self, region: str, *, calls: int = 1) -> None:
        self._regions.open(region, None, calls)

    def end(self, region: str) -> None:
        opened = self._regions.close(region)
        if opened is not None:
            _mark, at, calls = opened
            self._regions.record(region, at, calls, STUB_DURATION_NS * calls)

    def flush(self) -> None:
        self._regions.report_unpaired()


__all__ = [
    "CLOCKS",
    "CudaEventMarker",
    "SimpleTimer",
    "StubMarker",
    "WallClockMarker",
]
