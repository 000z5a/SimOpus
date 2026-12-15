"""The rocprof timer: GPU kernel trace of the whole target, delimited by marker kernels.

Recording
    The launch command of the task is wrapped with ``rocprofv3 --kernel-trace``. At every
    region edge the marker launches a tiny GPU kernel with a recognizable name
    (``simopus_marker_<n>``: ``2 * i`` opens and ``2 * i + 1`` closes the region number
    ``i`` of the Collection). A marker issued during graph capture becomes a node of the graph
    and is replayed with it, which is how regions inside a captured graph are delimited.

Extraction
    Per rank, the kernel trace is cut at the marker kernels into region occurrences and
    every other kernel event is assigned to the innermost occurrence on its stream
    (:func:`simopus.sdk.collector.timers.trace.attribute`). Occurrences of regions the task
    marks itself carry the run point, pass and repetition the rank logged for them;
    occurrences inside a graph inherit those of the enclosing occurrence. The trace
    files stay in the directory of the launch.

A Collection that uses this timer therefore needs at least one region the task marks outside
a graph (a ``Call`` or ``Method`` location) around the graph replays it wants to see.
"""

from __future__ import annotations

import csv
import json
import linecache
import re
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, ClassVar

from simopus.sdk.collector.records import Recorder, Records, Sample
from simopus.sdk.collector.timers.base import Cursor, Marker, Timer
from simopus.sdk.collector.timers.trace import Span, TraceKernel, attribute

CLOCK = "rocprof"
MARKER_NAME = re.compile(r"^simopus_marker_([0-9]+)(?:\W|$)")
MAX_TRACE_BYTES = 512 * 1024**2
_MARKER_SOURCE = "<simopus-rocprof-markers>"


@dataclass(frozen=True, slots=True)
class RocprofTimer(Timer):
    """Trace GPU kernels with ``rocprofv3`` and delimit regions with marker kernels."""

    kind: ClassVar[str] = "rocprof"
    clock: ClassVar[str] = CLOCK

    @property
    def marker(self) -> str:
        return "marker_kernel"

    @property
    def locators(self) -> frozenset[str]:
        return frozenset({"call", "method", "graph_node", "marked"})

    @property
    def needs(self) -> tuple[frozenset[str], ...]:
        # The trace needs the wrapped command; the marker kernels need a rank process.
        return (frozenset({"command_wrap"}), frozenset({"rank_entry"}))

    def open(
        self,
        recorder: Recorder,
        cursor: Cursor,
        *,
        sync: Callable[[], None] | None = None,
        collection: Any = None,
    ) -> Marker:
        if collection is None:
            raise ValueError("the rocprof marker needs the Collection's region table")
        return MarkerKernels(collection, recorder, cursor)

    def wrap_command(self, command: list[str], out: Path) -> list[str]:
        """Return ``command`` run under ``rocprofv3``, tracing into ``<out>/dispatch``."""
        profiler = shutil.which("rocprofv3")
        if profiler is None:
            raise RuntimeError("the rocprof timer requires rocprofv3 in the runtime")
        traces = Path(out) / "dispatch"
        traces.mkdir()
        root = hip_runtime_root()
        return [
            profiler,
            *(["--rocm-root", str(root)] if root is not None else []),
            "--kernel-trace",
            "--marker-trace",
            "--output-format",
            "csv",
            "--output-directory",
            str(traces),
            "--output-file",
            "rank-%pid%",
            "--log-level",
            "error",
            "--",
            *command,
        ]

    def extract(self, out: Path, collection: Any, records: Records) -> Records:
        """Replace the logged region begins in ``records`` by what the traces show."""
        logged: dict[int, dict[str, list[Sample]]] = {}
        result = Records(facts=list(records.facts))
        for sample in records.samples:
            if sample.clock == CLOCK:
                logged.setdefault(sample.rank, {}).setdefault(sample.region, []).append(
                    sample
                )
            else:
                result.samples.append(sample)
        result.kernel_events.extend(records.kernel_events)
        names = [region.name for region in collection.regions]
        for done in sorted(Path(out).glob("rank-*.done")):
            identity = json.loads(done.read_text(encoding="utf-8"))
            rank = int(identity["rank"])
            trace = Path(out) / "dispatch" / f"rank-{identity['pid']}_kernel_trace.csv"
            spans, kernels = trace_spans(read_kernel_trace(trace), names)
            assign_cursors(spans, logged.get(rank, {}), rank=rank)
            result.extend(attribute(spans, kernels, rank=rank, clock=CLOCK))
        return result


def hip_runtime_root() -> Path | None:
    """Return the ROCm root that holds the HIP runtime in use and a profiler tool library.

    An environment can hold two copies of the ROCm SDK. The profiler has to take its tool
    library from the copy the HIP runtime is loaded from: with LLVM loaded from both copies
    the profiled process aborts. ``None`` leaves the choice to ``rocprofv3``.

    Example: this process maps ``/opt/venv/.../_rocm_sdk_core/lib/libamdhip64.so.7`` ->
    ``Path("/opt/venv/.../_rocm_sdk_core")``.
    """
    import importlib.util

    candidates = []
    maps = Path("/proc/self/maps")
    if maps.is_file():
        for line in maps.read_text(encoding="utf-8").splitlines():
            fields = line.split(None, 5)
            if len(fields) == 6 and Path(fields[5]).name.startswith("libamdhip64.so"):
                candidates.append(Path(fields[5]).parent.parent)
                break
    spec = importlib.util.find_spec("_rocm_sdk_core")
    if spec is not None:
        candidates.extend(Path(path) for path in spec.submodule_search_locations or ())
    for root in candidates:
        if any(
            (root / "lib/rocprofiler-sdk").glob("librocprofiler-sdk-tool.so*")
        ) and any((root / "lib").glob("libamdhip64.so*")):
            return root
    return None


# ---------------------------------------------------------------------------- recording


@lru_cache(maxsize=None)
def marker_kernel(tag: int) -> Any:
    """Return the Triton kernel ``simopus_marker_<tag>``; it stores one float.

    Triton compiles a kernel from its source text, so the generated function is registered
    in ``linecache`` under a synthetic file name.
    """
    import triton
    import triton.language as tl

    name = f"simopus_marker_{tag}"
    source = f"def {name}(ptr):\n    tl.store(ptr, {float(tag)!r})\n"
    filename = f"{_MARKER_SOURCE}-{tag}"
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    namespace: dict[str, Any] = {"tl": tl}
    exec(compile(source, filename, "exec"), namespace)  # noqa: S102 - fixed template
    return triton.jit(namespace[name])


class MarkerKernels:
    """Marks region edges with marker kernels and logs the edges the task marks itself."""

    def __init__(self, collection: Any, recorder: Recorder, cursor: Cursor) -> None:
        self._index = {region.name: i for i, region in enumerate(collection.regions)}
        self._in_graph = {
            region.name
            for region in collection.regions
            if region.start.locator.kind == "graph_node"
            or getattr(region.start.locator, "in_graph", False)
        }
        self._recorder = recorder
        self._cursor = cursor
        self._scratch: dict[int, Any] = {}

    def _launch(self, tag: int) -> None:
        import torch

        stream = torch.cuda.current_stream().cuda_stream
        if stream not in self._scratch:
            self._scratch[stream] = torch.empty(1, device="cuda", dtype=torch.float32)
        marker_kernel(tag)[(1,)](self._scratch[stream], num_warps=1)

    def begin(self, region: str, *, calls: int = 1) -> None:
        if region not in self._in_graph:
            cursor = self._cursor
            # The n-th logged begin of a region is its n-th open marker in the trace.
            self._recorder.sample(
                Sample(
                    point=cursor.point,
                    pass_label=cursor.pass_label,
                    repetition=cursor.repetition,
                    rank=cursor.rank,
                    region=region,
                    clock=CLOCK,
                    duration_ns=0,
                    calls=calls,
                )
            )
        self._launch(2 * self._index[region])

    def end(self, region: str) -> None:
        self._launch(2 * self._index[region] + 1)

    def flush(self) -> None:
        """Wait for the GPU: the trace itself is extracted when the target has exited."""
        import torch

        torch.cuda.synchronize()

    def warmup(self) -> None:
        """Compile every marker kernel before the first region is marked.

        Triton compiles a kernel on its first launch, which must not happen inside a
        region. The markers of regions inside a graph are launched once (outside every
        region the task marks, so extraction drops them); the others are only compiled,
        because launching them would open an occurrence.
        """
        import torch

        stream = torch.cuda.current_stream().cuda_stream
        if stream not in self._scratch:
            self._scratch[stream] = torch.empty(1, device="cuda", dtype=torch.float32)
        for region, index in self._index.items():
            for tag in (2 * index, 2 * index + 1):
                if region in self._in_graph:
                    self._launch(tag)
                else:
                    marker_kernel(tag).warmup(
                        self._scratch[stream], grid=(1,), num_warps=1
                    )


# ---------------------------------------------------------------------------- extraction


def read_kernel_trace(path: Path) -> list[TraceKernel]:
    """Read a ``rocprofv3`` kernel-trace CSV as kernel events, in start order.

    Raises:
        ValueError: the trace is missing, empty, too large, or holds an invalid row.
    """
    if not path.is_file():
        raise ValueError(f"rocprof wrote no kernel trace at {path}")
    if path.stat().st_size > MAX_TRACE_BYTES:
        raise ValueError(f"{path} exceeds {MAX_TRACE_BYTES} bytes")
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"{path} holds no kernel event")
    kernels = []
    for row in rows:
        start, end = int(row["Start_Timestamp"]), int(row["End_Timestamp"])
        if row["Kind"] != "KERNEL_DISPATCH" or end < start:
            raise ValueError(f"{path} holds an invalid kernel event: {row}")
        kernels.append(
            TraceKernel(
                name=row["Kernel_Name"],
                start_ns=start,
                duration_ns=end - start,
                stream=row["Queue_Id"],
            )
        )
    kernels.sort(key=lambda kernel: (kernel.start_ns, kernel.duration_ns))
    return kernels


def trace_spans(
    kernels: list[TraceKernel], regions: list[str]
) -> tuple[list[Span], list[TraceKernel]]:
    """Cut a kernel trace at its marker kernels.

    Returns the region occurrences (each from its open marker to its close marker on the
    same stream) and the kernel events that are not markers. An open marker without a close
    marker is not an occurrence.
    """
    spans: list[Span] = []
    others: list[TraceKernel] = []
    open_spans: dict[tuple[int | str | None, str], list[Span]] = {}
    for kernel in kernels:
        found = MARKER_NAME.match(kernel.name)
        if not found:
            others.append(kernel)
            continue
        tag = int(found.group(1))
        if tag // 2 >= len(regions):
            continue
        region = regions[tag // 2]
        key = (kernel.stream, region)
        if tag % 2 == 0:
            open_spans.setdefault(key, []).append(
                Span(region, kernel.start_ns, kernel.start_ns, kernel.stream)
            )
        elif open_spans.get(key):
            span = open_spans[key].pop()
            span.end_ns = kernel.start_ns
            spans.append(span)
    spans.sort(key=lambda span: (span.start_ns, -span.end_ns))
    return spans, others


def assign_cursors(
    spans: list[Span], logged: dict[str, list[Sample]], *, rank: int
) -> None:
    """Give the occurrences the task marked itself the cursors the rank logged for them.

    Such an occurrence covers every stream: it is a window of the whole rank.

    Raises:
        ValueError: the trace and the rank's log disagree on how often a region was marked.
    """
    for region, samples in logged.items():
        marked = [span for span in spans if span.region == region]
        if len(marked) != len(samples):
            raise ValueError(
                f"rank {rank}: region {region!r} was marked {len(samples)} time(s) but "
                f"its trace holds {len(marked)} complete occurrence(s)"
            )
        for span, sample in zip(marked, samples):
            span.cursor = (sample.point, sample.pass_label, sample.repetition)
            span.calls = sample.calls
            span.stream = None


__all__ = [
    "CLOCK",
    "MARKER_NAME",
    "MarkerKernels",
    "RocprofTimer",
    "assign_cursors",
    "hip_runtime_root",
    "marker_kernel",
    "read_kernel_trace",
    "trace_spans",
]
