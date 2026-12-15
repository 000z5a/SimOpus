"""Timing events inside a captured graph: the ``graph_event`` clock of the simple timer.

A CUDA/HIP graph replays GPU work without running Python, so an event recorded in the
ordinary way during capture carries no fresh timestamp at replay. A HIP timing event
recorded with the external-record flag *is* a node of the graph: every replay stamps it
again. The marker issues one such event at each region edge while a graph is being
captured, and reads the pairs after the graphs that replayed have completed.

The marker has to know when a graph is captured and which graph replayed. The Collection
declares that with a :class:`~simopus.sdk.collector.attach.locators.GraphScope`; the
delivery calls :meth:`GraphEventMarker.capturing` and :meth:`GraphEventMarker.replayed`
from it. Only the last replay of a graph between two flushes can be read: the events hold
the timestamps of their latest replay.
"""

from __future__ import annotations

import ctypes
from collections.abc import Hashable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from simopus.sdk.collector.records import Fact, Recorder, Sample
from simopus.sdk.collector.timers.base import Cursor

CLOCK = "graph_event"
# hipEventCreateWithFlags: the event only takes timestamps.
TIMING_ONLY = 0x20000000
# hipEventRecordWithFlags: record as an explicit node when a graph is being captured.
EXTERNAL_RECORD = 1


def loaded_hip_library() -> str:
    """Return the path of the HIP runtime library this process has loaded.

    Raises:
        RuntimeError: no ``libamdhip64`` is mapped; the process has not initialized HIP.
    """
    maps = Path("/proc/self/maps")
    if maps.is_file():
        for line in maps.read_text(encoding="utf-8").splitlines():
            fields = line.split(None, 5)
            if len(fields) == 6 and Path(fields[5]).name.startswith("libamdhip64.so"):
                return fields[5]
    raise RuntimeError(
        "graph timing events need the HIP runtime loaded in this process"
    )


class HipEvents:
    """HIP timing events through the HIP library already loaded by this process."""

    def __init__(self, library: str | None = None) -> None:
        self._lib = ctypes.CDLL(library or loaded_hip_library())
        pointer = ctypes.c_void_p
        signatures = {
            "hipEventCreateWithFlags": [ctypes.POINTER(pointer), ctypes.c_uint],
            "hipEventRecordWithFlags": [pointer, pointer, ctypes.c_uint],
            "hipEventElapsedTime": [ctypes.POINTER(ctypes.c_float), pointer, pointer],
            "hipEventDestroy": [pointer],
        }
        for name, arguments in signatures.items():
            method = getattr(self._lib, name)
            method.argtypes, method.restype = arguments, ctypes.c_int

    def _call(self, name: str, *args: Any) -> None:
        code = getattr(self._lib, name)(*args)
        if code != 0:
            raise RuntimeError(f"{name} failed with HIP error {code}")

    def record(self, stream: int) -> ctypes.c_void_p:
        """Create a timing event and record it on ``stream`` as an explicit graph node."""
        handle = ctypes.c_void_p()
        self._call("hipEventCreateWithFlags", ctypes.byref(handle), TIMING_ONLY)
        self._call(
            "hipEventRecordWithFlags", handle, ctypes.c_void_p(stream), EXTERNAL_RECORD
        )
        return handle

    def elapsed_ms(self, start: ctypes.c_void_p, end: ctypes.c_void_p) -> float:
        """Return the time between two events whose graph has completed, in ms."""
        value = ctypes.c_float()
        self._call("hipEventElapsedTime", ctypes.byref(value), start, end)
        return float(value.value)


class GraphEventMarker:
    """Marks region edges with timing events that are nodes of the graph being captured."""

    def __init__(
        self, recorder: Recorder, cursor: Cursor, *, events: Any = None
    ) -> None:
        self._recorder, self._cursor = recorder, cursor
        self._events = events
        self._capture: Hashable | None = None
        self._open: dict[str, Any] = {}
        # graph key -> [(region, start event, end event)], in the order they were captured
        self._pairs: dict[Hashable, list[tuple[str, Any, Any]]] = {}
        self._replays: dict[Hashable, int] = {}

    def _api(self) -> Any:
        if self._events is None:
            self._events = HipEvents()
        return self._events

    @staticmethod
    def _stream() -> int:
        import torch

        return int(torch.cuda.current_stream().cuda_stream)

    @contextmanager
    def capturing(self, key: Hashable) -> Iterator[None]:
        """Delimit the capture of the graph ``key``: marks inside become its nodes."""
        if self._capture is not None:
            raise RuntimeError("graph captures cannot be nested")
        self._capture, self._open = key, {}
        self._pairs[key] = []
        try:
            yield
        finally:
            self._capture, self._open = None, {}

    def replayed(self, key: Hashable) -> None:
        """Note that the graph ``key`` replayed since the last flush."""
        if key in self._pairs:
            self._replays[key] = self._replays.get(key, 0) + 1

    def _in_graph(self) -> bool:
        """Whether a mark issued now becomes a node of the graph being captured.

        A framework runs the captured function a few times before the capture itself;
        only the capturing run produces graph nodes.
        """
        if self._capture is None:
            return False
        import torch

        return bool(torch.cuda.is_current_stream_capturing())

    def begin(self, region: str, *, calls: int = 1) -> None:
        if self._in_graph():
            self._open[region] = self._api().record(self._stream())

    def end(self, region: str) -> None:
        if not self._in_graph():
            return
        start = self._open.pop(region, None)
        if start is not None:
            finish = self._api().record(self._stream())
            self._pairs[self._capture].append((region, start, finish))

    def flush(self) -> None:
        """Read the event pairs of every graph that replayed; the GPU is synchronized."""
        replays, self._replays = self._replays, {}
        if not replays:
            return
        import torch

        torch.cuda.synchronize()
        cursor = self._cursor
        for key, count in replays.items():
            for region, start, finish in self._pairs[key]:
                self._recorder.sample(
                    Sample(
                        point=cursor.point,
                        pass_label=cursor.pass_label,
                        repetition=cursor.repetition,
                        rank=cursor.rank,
                        region=region,
                        clock=CLOCK,
                        duration_ns=max(
                            0, round(self._api().elapsed_ms(start, finish) * 1e6)
                        ),
                    )
                )
            self._recorder.fact(
                Fact(
                    key="graph_replays",
                    value={"graph": repr(key), "replays": count},
                    point=cursor.point,
                    rank=cursor.rank,
                )
            )


__all__ = [
    "CLOCK",
    "EXTERNAL_RECORD",
    "GraphEventMarker",
    "HipEvents",
    "TIMING_ONLY",
    "loaded_hip_library",
]
