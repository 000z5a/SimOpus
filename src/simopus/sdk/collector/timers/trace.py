"""Turn a GPU trace into records: region occurrences and the kernel events inside them.

Trace timers (torch.profiler, rocprof) record a whole trace and extract it before storage.
The extraction is the same for both once the trace is reduced to two lists:

* :class:`Span` — one occurrence of a region on the trace clock, with the cursor (run point,
  pass, repetition) it belongs to when that is known;
* :class:`TraceKernel` — one GPU kernel event.

:func:`attribute` gives every span the cursor of the span that encloses it when it has none
of its own, assigns every kernel event to the innermost span that contains its start, and
returns samples (with GPU busy time and kernel count) and kernel events. A span holds the
kernel events that start in ``[start, end)``. A kernel event
outside every span is dropped: only what happens inside a region occurrence is stored.

Nothing here aggregates across occurrences, ranks or repetitions.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from simopus.sdk.collector.records import KernelEvent, Records, Sample


@dataclass(slots=True)
class Span:
    """One occurrence of a region on the trace clock.

    ``stream`` is the GPU stream the span is confined to, or ``None`` when it covers every
    stream. ``cursor`` is ``(point, pass label, repetition)``, or ``None`` to inherit the
    cursor of the enclosing span. ``calls`` is the number of target calls it spans.
    """

    region: str
    start_ns: int
    end_ns: int
    stream: int | str | None = None
    cursor: tuple[int, str, int] | None = None
    calls: int = 1


@dataclass(frozen=True, slots=True)
class TraceKernel:
    """One GPU kernel event of a trace."""

    name: str
    start_ns: int
    duration_ns: int
    stream: int | str | None = None


def union_duration(intervals: Iterable[tuple[int, int]]) -> int:
    """Return the time covered by ``intervals``; overlapping time counts once.

    Example:
        ``union_duration([(0, 10), (5, 20), (30, 40)])`` -> ``30``
    """
    total, end = 0, None
    for start, stop in sorted(intervals):
        if end is None or start > end:
            total += stop - start
            end = stop
        elif stop > end:
            total += stop - end
            end = stop
    return total


def attribute(
    spans: Iterable[Span],
    kernels: Iterable[TraceKernel],
    *,
    rank: int,
    clock: str,
) -> Records:
    """Return the samples and kernel events of one rank's trace.

    A kernel event belongs to the innermost span that contains its start: among the spans
    confined to its stream when there is one, otherwise among the spans that cover every
    stream. Spans without a cursor that no span with a cursor encloses are dropped with the
    kernel events they hold.
    """
    ordered = sorted(spans, key=lambda span: (span.start_ns, -span.end_ns))
    # (time, kind, order, payload). A span holds the kernels that start in
    # [start, end). At equal times: spans that began earlier close, then spans open, then
    # spans of zero length close, then kernels start.
    timeline: list[tuple[int, int, int, object]] = []
    for index, span in enumerate(ordered):
        timeline.append((span.start_ns, 1, index, span))
        timeline.append(
            (span.end_ns, 0 if span.end_ns > span.start_ns else 2, -index, span)
        )
    kernel_list = list(kernels)
    for index, kernel in enumerate(kernel_list):
        timeline.append((kernel.start_ns, 3, index, kernel))
    timeline.sort(key=lambda item: (item[0], item[1], item[2]))

    whole: list[Span] = []
    by_stream: dict[int | str, list[Span]] = {}
    held: dict[int, list[TraceKernel]] = {}
    kept: list[Span] = []

    def innermost(stack: list[Span]) -> Span | None:
        """Return the innermost open span of ``stack`` that is stored (has a cursor).

        A dropped span may straddle a stored one (it began before it), so the top of
        the stack is not always the answer.
        """
        return next((span for span in reversed(stack) if id(span) in held), None)

    for _time, kind, _order, payload in timeline:
        if kind == 1:
            assert isinstance(payload, Span)
            span = payload
            stack = (
                whole if span.stream is None else by_stream.setdefault(span.stream, [])
            )
            if span.cursor is None:
                parent = innermost(stack) or innermost(whole)
                if parent is None:
                    stack.append(span)  # tracked for nesting, never stored
                    continue
                span.cursor = parent.cursor
            stack.append(span)
            kept.append(span)
            held[id(span)] = []
        elif kind in (0, 2):
            assert isinstance(payload, Span)
            span = payload
            stack = whole if span.stream is None else by_stream.get(span.stream, [])
            if span in stack:
                stack.remove(span)
        else:
            assert isinstance(payload, TraceKernel)
            kernel = payload
            stack = (
                by_stream.get(kernel.stream, []) if kernel.stream is not None else []
            )
            owner = innermost(stack) or innermost(whole)
            if owner is not None:
                held[id(owner)].append(kernel)

    records = Records()
    for key, span in enumerate(kept):
        assert span.cursor is not None
        events = held[id(span)]
        point, pass_label, repetition = span.cursor
        records.samples.append(
            Sample(
                point=point,
                pass_label=pass_label,
                repetition=repetition,
                rank=rank,
                region=span.region,
                clock=clock,
                duration_ns=max(0, span.end_ns - span.start_ns),
                calls=span.calls,
                start_ns=span.start_ns,
                gpu_busy_ns=union_duration(
                    (event.start_ns, event.start_ns + event.duration_ns)
                    for event in events
                ),
                kernel_count=len(events),
                key=key,
            )
        )
        for event in events:
            records.kernel_events.append(
                KernelEvent(
                    rank=rank,
                    name=event.name,
                    start_ns=event.start_ns,
                    duration_ns=event.duration_ns,
                    stream=_stream_number(event.stream),
                    sample=key,
                )
            )
    return records


def _stream_number(stream: int | str | None) -> int | None:
    if stream is None:
        return None
    try:
        return int(stream)
    except (TypeError, ValueError):
        return None


__all__ = ["Span", "TraceKernel", "attribute", "union_duration"]
