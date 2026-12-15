"""The torch.profiler timer: a Kineto trace of the target, delimited by named spans.

Recording
    At every region edge the marker opens or closes a ``torch.profiler.record_function``
    span named ``simopus:<region>``. Inside an SGLang server the spans of a module region
    are opened by the framework's layerwise module hooks (enabled with
    ``--enable-layerwise-nvtx-marker``), which this timer extends in every server process;
    the edges of a method region are the located methods themselves, wrapped when the
    process imports the module that defines their class. The end edge waits for the GPU to
    reach it, so the span closes after the GPU work of the region. The profiler itself is
    started and stopped through the server's ``/start_profile`` and ``/stop_profile``.

Extraction
    Every rank writes one Kineto trace. Spans become region occurrences and every GPU
    kernel event is assigned to the innermost span that contains its start
    (:func:`simopus.sdk.collector.timers.trace.attribute`). The trace files stay where
    the server wrote them.
"""

from __future__ import annotations

import datetime
import gzip
import json
import re
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, NamedTuple

from simopus.sdk.collector.attach.locators import (
    CallInfo,
    Edge,
    Hook,
    Hooks,
    Method,
    ModulePath,
    Side,
)
from simopus.sdk.collector.records import Records
from simopus.sdk.collector.timers.base import Timer
from simopus.sdk.collector.timers.trace import Span, TraceKernel, attribute

CLOCK = "profiler"
SPAN_PREFIX = "simopus:"
GPU_CATEGORIES = frozenset({"kernel", "gpu_memcpy", "gpu_memset"})
SPAN_CATEGORIES = frozenset({"user_annotation", "module"})
MAX_TRACE_BYTES = 2 * 1024**3
# A profiled forward must not die on PyTorch's 600 s default while the GPU stream is
# still draining; this matches the load window.
COLLECTIVE_TIMEOUT_SECONDS = 12 * 60 * 60
_INSTALLED = "_simopus_profiler_timer_installed"
_SPAN = "_simopus_profiler_span"
_START = "_simopus_profiler_gpu_start"

HttpPost = Callable[[str, Mapping[str, Any]], Any]


@dataclass(frozen=True, slots=True)
class ProfilerTimer(Timer):
    """Trace with ``torch.profiler`` and delimit regions with named spans.

    ``trace_timeout`` is how long extraction waits for every rank's trace file after the
    profile was stopped.
    """

    kind: ClassVar[str] = "profiler"
    clock: ClassVar[str] = CLOCK
    trace_timeout: float = 900.0

    @property
    def marker(self) -> str:
        return "named_span"

    @property
    def locators(self) -> frozenset[str]:
        return frozenset({"module", "method"})

    @property
    def needs(self) -> tuple[frozenset[str], ...]:
        # Spans are opened inside the server processes; the profiler is driven over HTTP.
        return (frozenset({"process_start"}), frozenset({"http_control"}))

    # ------------------------------------------------------------------ in the server

    def install_in_process(self, collection: Any) -> None:
        """Extend the framework of this server process so module and method regions emit spans."""
        from simopus.sdk.collector.attach.locators import install_method_hooks
        from simopus.sdk.collector.attach.on_import import patch_on_import

        locate = region_locator(collection)
        patch_on_import(
            {
                "sglang.srt.utils.nvtx_pytorch_hooks": lambda module: (
                    install_module_spans(module.PytHooks, locate)
                ),
                "sglang.srt.managers.scheduler_components.profiler_manager": (
                    lambda module: force_gpu_activities(module.SchedulerProfilerManager)
                ),
                "sglang.srt.distributed.parallel_state": extend_collective_timeout,
            }
        )
        # The class of a located method is looked up once its module has executed.
        for module, table in _method_spans(collection).items():

            def wrap(_module: Any, table: dict[Method, Hooks] = table) -> None:
                install_method_hooks(table)

            patch_on_import({module: wrap})

    # ------------------------------------------------------------------ from the task

    def start_profile(
        self, post: HttpPost, traces: Path, *, profile_id: str, stages: Iterable[str]
    ) -> None:
        """Start the server's profiler for one profile, writing traces to ``traces``."""
        body: dict[str, Any] = {
            "output_dir": str(traces),
            "activities": ["CPU", "GPU"],
            "profile_id": profile_id,
            "profile_prefix": profile_id,
            "merge_profiles": False,
            "record_shapes": False,
            "with_stack": False,
        }
        stages = list(stages)
        if stages:
            body["profile_stages"] = stages
        post("/start_profile", body)

    def stop_profile(self, post: HttpPost) -> None:
        post("/stop_profile", {})

    def extract(
        self,
        traces: Path,
        *,
        profile_id: str,
        ranks: int,
        cursor: tuple[int, str],
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> Records:
        """Wait for the ``ranks`` trace files of one profile and extract their records.

        ``cursor`` is ``(point, pass label)``; the repetition of a sample is the number of
        the occurrence of its region within the profile. The trace files are kept.

        Raises:
            RuntimeError: a rank's trace did not appear within ``trace_timeout``, or it
                holds no region span (the server processes marked nothing).
        """
        files = wait_for_traces(
            traces,
            profile_id,
            ranks,
            timeout=self.trace_timeout,
            sleep=sleep,
            clock=clock,
        )
        records = Records()
        for rank, paths in sorted(files.items()):
            # Every file is one process (one TP rank, possibly one of several DP, PP or EP
            # ranks) with a time base of its own: extract them one by one.
            marked = 0
            for path in paths:
                trace = read_kineto(path)
                spans, kernels = kineto_spans(
                    trace.events, cursor, base_ns=trace.base_ns
                )
                marked += len(spans)
                records.extend(attribute(spans, kernels, rank=rank, clock=CLOCK))
            if not marked:
                raise RuntimeError(
                    f"profile {profile_id!r}: the trace of rank {rank} holds no region "
                    "span; the server processes marked no region (is the process-start "
                    "injection loaded, and are module hooks enabled?)"
                )
        return records


# ---------------------------------------------------------------------------- recording


def region_locator(collection: Any) -> Callable[[str], str | None]:
    """Return the function that maps a module path to the region it is an occurrence of.

    The region name is a ``str.format`` template over the named groups of its
    :class:`ModulePath` pattern.

    Example:
        A region ``"attention_{layer}"`` located at
        ``ModulePath(r"^model\\.layers\\.(?P<layer>\\d+)\\.self_attn$")`` maps
        ``"model.layers.7.self_attn"`` to ``"attention_7"``.
    """
    patterns = [
        (re.compile(region.start.locator.pattern), region.name)
        for region in collection.regions
        if isinstance(region.start.locator, ModulePath)
    ]

    def locate(module_path: str) -> str | None:
        for pattern, name in patterns:
            found = pattern.match(module_path)
            if found:
                return name.format(**found.groupdict())
        return None

    return locate


def install_module_spans(hooks: Any, locate: Callable[[str], str | None]) -> None:
    """Make SGLang's layerwise module hooks emit a profiler span for every located module.

    ``hooks`` is ``sglang.srt.utils.nvtx_pytorch_hooks.PytHooks``.
    """
    import torch
    from torch.cuda import nvtx

    if getattr(hooks, _INSTALLED, False):
        return

    def pre(self: Any, module_obj: Any, in_tensor: Any) -> Any:
        module_path = self.module_to_name_map.get(module_obj, "unknown")
        nvtx.range_push(module_path)
        try:
            region = locate(module_path)
            if region is not None:
                context = torch.profiler.record_function(SPAN_PREFIX + region)
                context.__enter__()
                setattr(module_obj, _SPAN, context)
                start = torch.cuda.Event(enable_timing=True)
                start.record()
                setattr(module_obj, _START, start)
        except BaseException:
            nvtx.range_pop()
            raise

    def post(self: Any, module_obj: Any, in_tensor: Any, out_tensor: Any) -> Any:
        try:
            if getattr(module_obj, _START, None) is not None:
                # Close the span only once the GPU has reached the end of the module.
                end = torch.cuda.Event(enable_timing=True)
                end.record()
                end.synchronize()
                delattr(module_obj, _START)
            context = getattr(module_obj, _SPAN, None)
            if context is not None:
                try:
                    context.__exit__(None, None, None)
                finally:
                    delattr(module_obj, _SPAN)
        finally:
            nvtx.range_pop()

    hooks.module_fwd_pre_hook = pre
    hooks.module_fwd_hook = post
    setattr(hooks, _INSTALLED, True)


def _method_spans(collection: Any) -> dict[str, dict[Method, Hooks]]:
    """Return the hooks that make the method regions of ``collection`` emit spans.

    The hooks are grouped by the module whose import makes them installable: the owner of
    a located method is a class, ``"<module>.<Class>"``. A start edge opens the span
    ``simopus:<region>`` of the occurrence the located call names; an end edge, once the
    GPU has reached it, closes the open span of the occurrence it names, and an end edge
    of an occurrence that is not open does nothing. The two edges of a region may be
    edges of different methods. Where an edge closes one region and opens another, the
    region closes first.

    Example:
        ``Region.around("moe_{layer}", Method("pkg.model.Layer", "ffn"),
        label=lambda call: {"layer": call.args[0].layer_id})`` ->
        ``{"pkg.model": {Method("pkg.model.Layer", "ffn"): Hooks(entry=[open],
        exit=[close])}}``
    """
    spans: dict[str, Any] = {}
    # (location, side) -> (closing hooks, opening hooks), in the order of the regions.
    edges: dict[tuple[Method, Side], tuple[list[Hook], list[Hook]]] = {}
    for region in collection.regions:
        for edge, slot, hook in (
            (region.end, 0, _closing_span(spans, region, region.end)),
            (region.start, 1, _opening_span(spans, region, region.start)),
        ):
            if isinstance(edge.locator, Method):
                edges.setdefault((edge.locator, edge.side), ([], []))[slot].append(hook)
    tables: dict[str, dict[Method, Hooks]] = {}
    for (locator, side), (closing, opening) in edges.items():
        module = locator.owner.rpartition(".")[0]
        hooks = tables.setdefault(module, {}).setdefault(locator, Hooks())
        for hook in (*closing, *opening):
            hooks.add(side, hook)
    return tables


def _opening_span(spans: dict[str, Any], region: Any, edge: Edge) -> Hook:
    """Return the hook that opens the span of the occurrence a located call names."""

    def hook(info: CallInfo) -> None:
        if edge.when is not None and not edge.when(info):
            return
        import torch

        name = region.named(info)
        context = torch.profiler.record_function(SPAN_PREFIX + name)
        context.__enter__()
        spans[name] = context

    return hook


def _closing_span(spans: dict[str, Any], region: Any, edge: Edge) -> Hook:
    """Return the hook that closes an open span once the GPU has reached the edge."""

    def hook(info: CallInfo) -> None:
        if edge.when is not None and not edge.when(info):
            return
        context = spans.pop(region.named(info), None)
        if context is None:
            return
        import torch

        try:
            end = torch.cuda.Event(enable_timing=True)
            end.record()
            end.synchronize()
        finally:
            context.__exit__(None, None, None)

    return hook


def profiler_activities(activities: list[str] | None) -> list[str]:
    """Return ``activities`` with CPU spans and GPU kernels always recorded.

    Example:
        ``profiler_activities(["MEM"])`` -> ``["CPU", "GPU", "MEM"]``
    """
    requested = [item for item in (activities or []) if item not in {"CPU", "GPU"}]
    return ["CPU", "GPU", *requested]


def force_gpu_activities(manager: Any) -> None:
    """Make every profile of ``SchedulerProfilerManager`` record CPU spans and GPU kernels."""
    if getattr(manager, _INSTALLED, False):
        return
    original_init = manager._init_profile
    original_start = manager._start_profile

    def _init_profile(
        self: Any,
        output_dir: Any,
        start_step: Any,
        num_steps: Any,
        activities: list[str] | None,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        return original_init(
            self,
            output_dir,
            start_step,
            num_steps,
            profiler_activities(activities),
            *args,
            **kwargs,
        )

    def _start_profile(self: Any, stage: Any = None) -> Any:
        self.profiler_activities = profiler_activities(
            getattr(self, "profiler_activities", None)
        )
        return original_start(self, stage)

    manager._init_profile = _init_profile
    manager._start_profile = _start_profile
    setattr(manager, _INSTALLED, True)


def extend_collective_timeout(parallel_state: Any) -> None:
    """Give profiled collectives the same window as the load barrier."""
    if getattr(parallel_state, _INSTALLED, False):
        return
    timeout = datetime.timedelta(seconds=COLLECTIVE_TIMEOUT_SECONDS)
    original_init = parallel_state.GroupCoordinator.__init__
    original_dist = parallel_state.init_distributed_environment

    def _group_init(self: Any, *args: Any, **kwargs: Any) -> Any:
        kwargs["gloo_timeout"] = timeout
        parallel_state._MODEL_PARALLEL_GROUP_TIMEOUT = timeout
        return original_init(self, *args, **kwargs)

    def _init_dist(*args: Any, **kwargs: Any) -> Any:
        kwargs["timeout"] = COLLECTIVE_TIMEOUT_SECONDS
        return original_dist(*args, **kwargs)

    parallel_state.GroupCoordinator.__init__ = _group_init
    parallel_state.init_distributed_environment = _init_dist
    setattr(parallel_state, _INSTALLED, True)


# ---------------------------------------------------------------------------- extraction


def trace_pattern(profile_id: str, rank: int) -> str:
    """Return the glob of the traces SGLang writes for one TP rank of one profile.

    SGLang names a trace ``<prefix>-<profile id>-TP-<rank>[-DP-<n>][-<STAGE>].trace.json.gz``;
    the timer uses the profile id as the prefix too.

    Example:
        ``trace_pattern("p3-main-0", 2)`` -> ``"p3-main-0-p3-main-0-TP-2[-.]*trace.json.gz"``
    """
    return f"{profile_id}-{profile_id}-TP-{rank}[-.]*trace.json.gz"


def wait_for_traces(
    traces: Path,
    profile_id: str,
    ranks: int,
    *,
    timeout: float,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> dict[int, list[Path]]:
    """Return ``{rank: trace files}`` once every rank of the profile has written a trace."""
    deadline = clock() + timeout
    while True:
        found = {
            rank: sorted(
                path
                for path in traces.glob(trace_pattern(profile_id, rank))
                if not path.name.endswith("-memory.trace.json.gz")
            )
            for rank in range(ranks)
        }
        missing = [rank for rank, paths in found.items() if not paths]
        if not missing:
            return found
        if clock() >= deadline:
            raise RuntimeError(
                f"profile {profile_id!r}: rank(s) {missing} wrote no trace to {traces} "
                f"within {timeout:.0f} s"
            )
        sleep(0.1)


class KinetoTrace(NamedTuple):
    """The events of one Kineto trace file and the time base their times are relative to."""

    events: list[dict[str, Any]]
    base_ns: int


def read_kineto(path: Path) -> KinetoTrace:
    """Return the trace events of a Kineto trace file (gzip or plain JSON).

    Kineto writes event times in microseconds relative to ``baseTimeNanoseconds``. The base
    is returned as an integer and added in nanoseconds (:func:`kineto_spans`): as a float
    an epoch-sized base would cost the low nanoseconds of every time.
    """
    if path.stat().st_size > MAX_TRACE_BYTES:
        raise ValueError(f"{path} exceeds {MAX_TRACE_BYTES} bytes")
    opener: Any = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        payload = json.load(stream)
    events = payload.get("traceEvents") if isinstance(payload, dict) else payload
    if not isinstance(events, list):
        raise ValueError(f"{path} is not a Kineto trace")
    base = payload.get("baseTimeNanoseconds") if isinstance(payload, dict) else None
    return KinetoTrace(events, int(base or 0))


def kineto_spans(
    events: Iterable[Mapping[str, Any]], cursor: tuple[int, str], *, base_ns: int = 0
) -> tuple[list[Span], list[TraceKernel]]:
    """Return the region occurrences and GPU kernel events of one Kineto trace.

    A span named ``simopus:<region>`` is one occurrence of ``<region>``; its repetition is
    its position among the occurrences of that region, in time order. Kineto times are
    microseconds relative to ``base_ns``; the result is nanoseconds on the clock of the
    base, so the times of different processes are comparable.
    """
    point, pass_label = cursor
    spans: list[Span] = []
    kernels: list[TraceKernel] = []
    for event in events:
        if event.get("ph") != "X":
            continue
        name, category = str(event.get("name", "")), event.get("cat")
        start = round(float(event["ts"]) * 1000) + base_ns
        duration = round(float(event.get("dur", 0)) * 1000)
        if category in SPAN_CATEGORIES and name.startswith(SPAN_PREFIX):
            spans.append(Span(name[len(SPAN_PREFIX) :], start, start + duration))
        elif category in GPU_CATEGORIES:
            arguments = event.get("args") or {}
            kernels.append(TraceKernel(name, start, duration, arguments.get("stream")))
    spans.sort(key=lambda span: (span.start_ns, -span.end_ns))
    seen: dict[str, int] = {}
    for span in spans:
        span.cursor = (point, pass_label, seen.get(span.region, 0))
        seen[span.region] = seen.get(span.region, 0) + 1
    return spans, kernels


__all__ = [
    "CLOCK",
    "KinetoTrace",
    "ProfilerTimer",
    "SPAN_PREFIX",
    "extend_collective_timeout",
    "force_gpu_activities",
    "install_module_spans",
    "kineto_spans",
    "profiler_activities",
    "read_kineto",
    "region_locator",
    "trace_pattern",
    "wait_for_traces",
]
