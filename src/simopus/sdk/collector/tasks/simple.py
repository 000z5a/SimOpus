"""The simple task: prepare the inputs of a run point and call the target directly.

The Collection names a *builder*: a function that turns the inputs of one run point into a
:class:`Prepared` target (callables, an untimed setup, a GPU synchronization function). The
task calls the prepared callables itself, so markers and observations are delivered in the
same process. A *fixture* is an object built once when the task starts and handed to every
builder call, for example a model runner with dummy weights.

Example of a builder::

    def prepare_gemm(inputs, fixture):
        kernel = build_kernel(inputs["m"], inputs["n"], inputs["k"], inputs["quant"])
        return Prepared(calls={"kernel": kernel}, sync=torch.cuda.synchronize)

and of the Collection that uses it::

    Collection(name="gemm", ops=("gemm",),
            task=SimpleTask("simopus.sdk.collector.sglang.gemm.gemm_kernels:prepare_gemm"),
            timer=SimpleTimer("perf_counter"),
            regions=(Region.around("kernel", Call("kernel")),))
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, ClassVar

from simopus.sdk.collector.attach.delivery import InProcessDelivery
from simopus.sdk.collector.attach.locators import Call
from simopus.sdk.collector.execution.errors import UnsupportedSiliconCase
from simopus.sdk.collector.records import Fact, Recorder, Records, RunPoint
from simopus.sdk.collector.tasks.base import (
    CollectionContext,
    RunningTask,
    Task,
    resolve_reference,
)
from simopus.sdk.collector.timers.base import Cursor


@dataclass(slots=True)
class Prepared:
    """A target prepared for one run point.

    Attributes:
        calls: The callables the task calls, by the name ``Call`` locators use.
        sync: Flushes pending GPU work; given to the timer.
        setup: Untimed work done once before warmup (for example filling a KV cache).
        before_each: Untimed work done before every warmup and timed repetition (for
            example a barrier across ranks, or rebuilding inputs a call consumes).
        close: Releases what the builder allocated and restores what it changed (for
            example environment variables that select a kernel library).
        facts: Facts to record with the run point: a mapping, or a function that returns
            one after the point was executed.
        graph: Capture every callable into a CUDA graph after warmup and time the replay.
    """

    calls: Mapping[str, Callable[[], Any]]
    sync: Callable[[], None] | None = None
    setup: Callable[[], None] | None = None
    before_each: Callable[[], None] | None = None
    close: Callable[[], None] | None = None
    facts: Mapping[str, Any] | Callable[[], Mapping[str, Any]] = field(
        default_factory=dict
    )
    graph: bool = False


@dataclass(frozen=True, slots=True)
class SimpleTask(Task):
    """Call the target directly in this process.

    Args:
        builder: ``"package.module:function"`` (or the function) called as
            ``builder(inputs, fixture)`` for every run point; returns a :class:`Prepared`.
        fixture: ``"package.module:function"`` called once when the task starts as
            ``fixture(context)``; its result is passed to every builder call and, when it
            has a ``close()`` method, closed when the task stops.
        requirements: ``"package.module:function"`` returning the memory one run point
            needs; read by the resource assessment, never by the task.
        spread: Independent run points may be spread over several devices.
        isolate_sources: The builder imports a native library that reads the settings of
            a kernel source once, at import. The session then executes every kernel
            source of the run points in a worker process of its own, started with the
            environment of that source.
        isolate_points: Execute each run point, including all its passes, in a fresh
            worker. Use this for targets that change process state while measuring a point.
        checkpoint: Name of the collection option that names the model directory whose
            configuration and tokenizer the fixture reads, when it reads one. The task
            reads no weight file of it.
    """

    kind: ClassVar[str] = "simple"
    deliveries: ClassVar[frozenset[str]] = frozenset({"same_process"})
    reachable: ClassVar[frozenset[str]] = frozenset(
        {"call", "method", "graph_node", "marked"}
    )

    builder: str | Callable[..., Prepared] = ""
    fixture: str | Callable[..., Any] | None = None
    requirements: str | None = None
    spread: bool = False
    isolate_sources: bool = False
    isolate_points: bool = False
    checkpoint: str | None = None

    def checkpoints(
        self, options: Mapping[str, Any]
    ) -> dict[str, tuple[str | None, bool]]:
        if self.checkpoint is None:
            return {}
        return {self.checkpoint: (options.get(self.checkpoint), False)}

    def start(self, context: CollectionContext) -> RunningTask:
        return _RunningSimpleTask(PointRunner(context, self.builder, self.fixture))


class PointRunner:
    """Executes run points in the current process.

    It is the in-process half of every task whose target runs collector code: the simple
    task uses it directly and a torchrun rank uses it with its own rank number.
    """

    def __init__(
        self,
        context: CollectionContext,
        builder: str | Callable[..., Prepared],
        fixture: str | Callable[..., Any] | None = None,
        *,
        rank: int = 0,
    ) -> None:
        self._context = context
        self._collection = context.collection
        self._build = resolve_reference(builder)
        self.recorder = Recorder()
        self.cursor = Cursor(rank=rank)
        self.marker = self._collection.timer.open(
            self.recorder, self.cursor, collection=self._collection
        )
        context.marker = self.marker
        self._delivery = InProcessDelivery(
            self._collection, self.marker, self.cursor, self.recorder
        )
        # Marks that belong inside a captured graph must exist before the fixture
        # captures it.
        self._delivery.install()
        try:
            self.fixture: Any = (
                None if fixture is None else resolve_reference(fixture)(context)
            )
        except BaseException:
            self._delivery.remove()
            raise

    def execute(self, point: RunPoint, pass_: Any) -> Records:
        """Execute ``point`` for ``pass_`` and return what this process observed."""
        collection = self._collection
        pass_ = collection.schedule(point, pass_) if collection.schedule else pass_
        cursor = self.cursor
        cursor.point, cursor.pass_label, cursor.repetition = point.index, pass_.label, 0
        try:
            prepared = self._build(point.inputs, self.fixture)
        except UnsupportedSiliconCase as unsupported:
            # The stack cannot execute this input: the raw data says so and holds no sample.
            self._context.logger.warning(
                "%s/%s: run point %d is unsupported: %s; its inputs are %s",
                self._context.collection_adapter.name,
                collection.name,
                point.index,
                unsupported,
                dict(point.inputs),
            )
            self.recorder.fact(
                Fact(
                    key="unsupported",
                    value={"pass": pass_.label, "reason": str(unsupported)},
                    point=point.index,
                    rank=cursor.rank,
                )
            )
            return self.recorder.drain()
        try:
            self._run(prepared, pass_)
            facts = prepared.facts() if callable(prepared.facts) else prepared.facts
        finally:
            self._delivery.disarm()
            if prepared.close is not None:
                prepared.close()
        for key, value in facts.items():
            self.recorder.fact(
                Fact(key=key, value=value, point=point.index, rank=cursor.rank)
            )
        return self.recorder.drain()

    def _run(self, prepared: Prepared, pass_: Any) -> None:
        collection, marker, cursor = self._collection, self.marker, self.cursor
        own = [
            region
            for region in collection.regions
            if isinstance(region.start.locator, Call) and pass_.marks(region.name)
        ]
        unknown = [
            region.name
            for region in collection.regions
            if isinstance(region.start.locator, Call)
            and region.start.locator.name not in prepared.calls
        ]
        if unknown:
            raise LookupError(
                f"the builder of {self._context.collection_adapter.name}/{collection.name} prepared "
                f"{sorted(prepared.calls)}, but regions {unknown} name other callables"
            )
        if hasattr(marker, "sync"):
            marker.sync = prepared.sync
        sync = prepared.sync or (lambda: None)
        calls = dict(prepared.calls)

        if prepared.setup is not None:
            prepared.setup()
        sync()
        for _ in range(pass_.warmups):
            if prepared.before_each is not None:
                prepared.before_each()
            for call in calls.values():
                call()
        sync()

        with contextlib.ExitStack() as stack:
            if prepared.graph:
                calls = {
                    name: stack.enter_context(_captured(call, prepared.sync))
                    for name, call in calls.items()
                }
            timed = {region.start.locator.name for region in own}  # type: ignore[union-attr]
            # Callables no region names still run: they drive regions located on methods.
            drivers = [name for name in calls if name not in timed]
            self._delivery.arm(pass_)
            for repetition in range(pass_.repetitions):
                cursor.repetition = repetition
                if prepared.before_each is not None:
                    prepared.before_each()
                for region in own:
                    call = calls[region.start.locator.name]  # type: ignore[union-attr]
                    marker.begin(region.name, calls=pass_.window)
                    for _ in range(pass_.window):
                        call()
                    marker.end(region.name)
                for name in drivers:
                    calls[name]()
            self._delivery.disarm()
            marker.flush()

    def close(self) -> None:
        """Remove the delivery and close the fixture."""
        self._delivery.remove()
        close = getattr(self.fixture, "close", None)
        if callable(close):
            close()
        self.fixture = None


class _RunningSimpleTask(RunningTask):
    def __init__(self, runner: PointRunner) -> None:
        self._runner = runner

    def execute(self, point: RunPoint, pass_: Any) -> Records:
        return self._runner.execute(point, pass_)

    def stop(self) -> Records:
        self._runner.close()
        return self._runner.recorder.drain()


@contextlib.contextmanager
def _captured(call: Callable[[], Any], sync: Callable[[], None] | None) -> Any:
    """Capture ``call`` into a CUDA graph and yield its replay.

    The capture fails loudly: a Collection that asks for a graph never times eager execution
    in its place.
    """
    import torch

    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            call()
        if sync is not None:
            sync()
        yield graph.replay
    finally:
        reset = getattr(graph, "reset", None)
        if reset is not None:
            reset()
        del graph
        torch.cuda.empty_cache()


__all__ = ["PointRunner", "Prepared", "SimpleTask"]
