"""The decision layer: a CollectionAdapter says how one model is collected.

A **CollectionAdapter** holds a model and a list of **collections**. A Collection names

* the operations it supplies,
* one task (how the target is started and driven) with its launch parameters,
* one timer (how time is recorded) with its clock,
* the region table: region names and the two edges of each,
* the observation table: which CPU-side facts are read at which locations,
* how plan work items become run points, and
* the pass sequence: how many passes, their labels and repetition counts.

There is exactly one CollectionAdapter class per model in the code, plus the model-free ``generic``
CollectionAdapter. At run time an instance is one CollectionAdapter with one of its Collections, so it holds one model,
one task and one timer. Tasks, timers and locators are mechanisms shared across models
(the implementation layer); a CollectionAdapter only chooses among them and may add a small amount of
code that only its model needs (:meth:`CollectionAdapter.build_config`, :meth:`CollectionAdapter.after_load`).

Example::

    class DeepSeekR1(MlaModules):
        name = "deepseek-r1"
        model = "deepseek-ai/DeepSeek-R1"
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, ClassVar

from simopus.sdk.collector.attach.locators import (
    CallInfo,
    Edge,
    GraphScope,
    Locator,
)
from simopus.sdk.collector.records import RunPoint
from simopus.sdk.collector.reduce import Reducer
from simopus.sdk.collector.tasks.base import Task
from simopus.sdk.collector.timers.base import IN_PROCESS_DELIVERIES, Timer


class CollectionError(ValueError):
    """A Collection is declared inconsistently, or no Collection supplies requested work."""


@dataclass(frozen=True, slots=True)
class Pass:
    """One pass over the run points.

    ``warmups`` untimed executions precede ``repetitions`` timed ones. ``window`` is the
    number of consecutive calls one sample spans. ``only`` names the regions the pass marks
    (all of them when empty) and ``observe`` says whether it records observations: a pass
    that marks less disturbs the target less. ``rounds`` splits the repetitions into equal
    consecutive groups for a reduction that reduces each group first; it does not change
    what is executed. Which pass counts for what is decided by the Collection's reduction;
    the passes only label the samples.

    ``timer`` gives the pass a timer of its own. The task then starts the target once
    more for the pass: timed by that timer, with the regions the pass marks and nothing
    of the Collection's timer in the target or around it. A Collection whose timer
    disturbs the target, as a kernel trace does, measures the undisturbed target this way.
    """

    label: str = "main"
    warmups: int = 0
    repetitions: int = 1
    window: int = 1
    only: tuple[str, ...] = ()
    observe: bool = True
    rounds: int = 1
    timer: Timer | None = None

    def __post_init__(self) -> None:
        if not self.label:
            raise CollectionError("a pass needs a label")
        if self.warmups < 0 or self.repetitions < 1 or self.window < 1:
            raise CollectionError(
                f"pass {self.label!r}: warmups >= 0, repetitions >= 1 and window >= 1 "
                "are required"
            )
        if self.rounds < 1 or self.repetitions % self.rounds:
            raise CollectionError(
                f"pass {self.label!r}: {self.repetitions} repetition(s) cannot be split "
                f"into {self.rounds} equal round(s)"
            )

    def marks(self, region: str) -> bool:
        """Return whether the pass marks ``region``."""
        return not self.only or region in self.only


Label = Callable[[CallInfo], Mapping[str, Any]]


@dataclass(frozen=True, slots=True)
class Region:
    """A named timing interval: from its start edge to its end edge.

    The name may be a ``str.format`` template when one location yields several regions:
    a ``ModulePath`` fills it from the named groups of its pattern, and ``label`` fills it
    from the located call (for example the layer number a function is called with).
    ``op`` is the operation the region supplies when the Collection supplies several.

    Example:
        ``Region.around("layer_{layer}", GraphNode("pkg.model", "forward_layer"),
        label=lambda call: {"layer": call.args[1]})``
    """

    name: str
    start: Edge
    end: Edge
    op: str | None = None
    label: Label | None = None

    @classmethod
    def around(
        cls,
        name: str,
        locator: Locator,
        *,
        op: str | None = None,
        label: Label | None = None,
        when: Callable[[CallInfo], bool] | None = None,
    ) -> Region:
        """Return the region from the entry to the exit of one location."""
        return cls(
            name, Edge(locator, "entry", when), Edge(locator, "exit", when), op, label
        )

    @property
    def locators(self) -> tuple[Locator, ...]:
        return (self.start.locator, self.end.locator)

    def named(self, info: CallInfo) -> str:
        """Return the name of the occurrence the located call ``info`` belongs to."""
        return self.name if self.label is None else self.name.format(**self.label(info))


Capture = Callable[[CallInfo], Mapping[str, Any] | None]


@dataclass(frozen=True, slots=True)
class Observation:
    """CPU-side facts read at one edge.

    ``capture`` receives the located call and returns the facts to record, by key, or
    ``None`` to record nothing for that call.
    """

    name: str
    at: Edge
    capture: Capture


@dataclass(frozen=True, slots=True)
class WorkItem:
    """One plan work item: an operation, one normalized shape and its kernel source."""

    op: str
    shape: Mapping[str, Any]
    kernel_source: str | None = None


Schedule = Callable[[RunPoint, Pass], Pass]
AuthoredPoints = Callable[[Any], Sequence[Mapping[str, Any]]]


@dataclass(frozen=True, slots=True)
class Collection:
    """One way of collecting: a task, a timer and a region table.

    Args:
        name: Name of the Collection within its CollectionAdapter.
        ops: Operations it supplies (``OP_SPECS`` registry names).
        graphs: Where the target captures and replays graphs; needed by a timer whose
            marks live inside a graph (the ``graph_event`` clock).
        schedule: Adjusts a pass for one run point, for example more repetitions for a very
            short kernel.
        points: For an operation the plan lists without shapes (a companion operation): the
            function that returns the inputs of its run points from the plan.
        reduce: Reduces what the Collection collected to the rows it stores
            (:mod:`simopus.sdk.collector.reduce`). A Collection without it cannot be
            collected.
    """

    name: str
    ops: tuple[str, ...]
    task: Task
    timer: Timer
    regions: tuple[Region, ...]
    observations: tuple[Observation, ...] = ()
    passes: tuple[Pass, ...] = (Pass(),)
    schedule: Schedule | None = None
    points: AuthoredPoints | None = None
    graphs: GraphScope | None = None
    summary: str = ""
    reduce: Reducer | None = None

    def passes_for(self, point: RunPoint) -> tuple[Pass, ...]:
        """Return the pass sequence as scheduled for ``point``."""
        if self.schedule is None:
            return self.passes
        return tuple(self.schedule(point, pass_) for pass_ in self.passes)

    def with_timer(self, timer: Timer) -> Collection:
        return replace(self, timer=timer)

    def pass_groups(self) -> tuple[tuple[str, ...], ...]:
        """Return the labels of the passes that share a start of the target, in pass order.

        Consecutive passes with the same timer share a start; a pass that names a timer
        of its own is in another start than a pass timed by the Collection's.

        Example: passes ``a`` and ``b`` without a timer, then ``c`` with one ->
        ``(("a", "b"), ("c",))``.
        """
        groups: list[list[Pass]] = []
        for pass_ in self.passes:
            if groups and groups[-1][-1].timer == pass_.timer:
                groups[-1].append(pass_)
            else:
                groups.append([pass_])
        return tuple(tuple(pass_.label for pass_ in group) for group in groups)

    def for_passes(self, labels: Sequence[str]) -> Collection:
        """Return the Collection as the start that executes the passes ``labels`` holds it.

        For passes timed by the Collection's timer it differs in the passes only. For
        passes with a timer of their own it has that timer and the regions those passes
        mark: the target of that start is given no mark of another region.

        Raises:
            CollectionError: ``labels`` are not the passes of one start
                (:meth:`pass_groups`).
        """
        if tuple(labels) not in self.pass_groups():
            raise CollectionError(
                f"{self.name}: {list(labels)} are not the passes of one start; its "
                f"starts execute {[list(group) for group in self.pass_groups()]}"
            )
        passes = tuple(pass_ for pass_ in self.passes if pass_.label in labels)
        timer = passes[0].timer
        if timer is None:
            return self if passes == self.passes else replace(self, passes=passes)
        regions = tuple(
            region
            for region in self.regions
            if any(pass_.marks(region.name) for pass_ in passes)
        )
        return replace(self, passes=passes, timer=timer, regions=regions)


def check_collection(collection: Collection, *, owner: str = "") -> None:
    """Check that a Collection is consistent before anything runs.

    The timer's marker must be able to mark every region's locators, and the task must offer
    the delivery mechanisms the timer needs and be able to reach every located edge. A
    pass with a timer of its own is checked with that timer and the regions it marks.

    Raises:
        CollectionError: naming the first inconsistency.
    """
    where = f"{owner}/{collection.name}" if owner else collection.name
    if not collection.regions:
        raise CollectionError(f"{where}: a Collection needs at least one region")
    names = [region.name for region in collection.regions]
    if len(names) != len(set(names)):
        raise CollectionError(f"{where}: region names must be unique")
    labels = [pass_.label for pass_ in collection.passes]
    if not labels or len(labels) != len(set(labels)):
        raise CollectionError(f"{where}: pass labels must be present and unique")
    for pass_ in collection.passes:
        unknown = sorted(set(pass_.only) - set(names))
        if unknown:
            raise CollectionError(
                f"{where}: pass {pass_.label!r} names unknown regions {unknown}"
            )
    if len(set(collection.ops)) != len(collection.ops):
        raise CollectionError(f"{where}: operations are listed twice")
    task = collection.task
    for region in collection.regions:
        if region.op is not None and region.op not in collection.ops:
            raise CollectionError(
                f"{where}: region {region.name!r} supplies {region.op!r}, which the "
                "Collection does not list"
            )
    for pass_ in collection.passes:
        if pass_.timer is not None and not task.pass_timers:
            raise CollectionError(
                f"{where}: pass {pass_.label!r} names a timer of its own, but the "
                f"{task.kind} task starts its target once for all passes"
            )
    # Every start of the target has one timer and the regions its passes mark.
    for shared in collection.pass_groups():
        started = collection.for_passes(shared)
        timer = started.timer
        for region in started.regions:
            for locator in region.locators:
                if locator.kind not in timer.locators:
                    raise CollectionError(
                        f"{where}: the {timer.kind} timer (clock {timer.clock}) cannot "
                        f"mark a {locator.kind!r} location (region {region.name!r})"
                    )
                if locator.kind not in task.reachable:
                    raise CollectionError(
                        f"{where}: the {task.kind} task cannot reach a "
                        f"{locator.kind!r} location (region {region.name!r})"
                    )
        if timer.marker == "graph_event" and collection.graphs is None:
            raise CollectionError(
                f"{where}: the graph_event clock needs the Collection to say where "
                "graphs are captured and replayed (graphs=GraphScope(...))"
            )
        for group in timer.needs:
            if not group & task.deliveries:
                raise CollectionError(
                    f"{where}: the {timer.kind} timer (clock {timer.clock}) needs one "
                    f"of {sorted(group)}, but the {task.kind} task delivers "
                    f"{sorted(task.deliveries)}"
                )
    for observation in collection.observations:
        kind = observation.at.locator.kind
        if kind not in task.reachable:
            raise CollectionError(
                f"{where}: the {task.kind} task cannot reach a {kind!r} location "
                f"(observation {observation.name!r})"
            )
        # Observations are placed by the in-process delivery, which patches methods.
        if kind not in ("method", "graph_node"):
            raise CollectionError(
                f"{where}: an observation is recorded at a method or graph-node "
                f"location, not at a {kind!r} location (observation {observation.name!r})"
            )
        if not task.deliveries & IN_PROCESS_DELIVERIES:
            raise CollectionError(
                f"{where}: the {task.kind} task records no observation; observations "
                f"need an in-process delivery (observation {observation.name!r})"
            )


class CollectionAdapter:
    """How one model is collected. Subclass once per model.

    Class attributes:
        name: Stable name of the CollectionAdapter; results and worker names carry it.
        model: The model it collects (a HuggingFace id), or ``None`` for the generic CollectionAdapter.
        collections: Its Collections.
    """

    name: ClassVar[str] = ""
    model: ClassVar[str | None] = None
    collections: ClassVar[tuple[Collection, ...]] = ()

    @classmethod
    def collection(cls, name: str) -> Collection:
        """Return the Collection called ``name``.

        Raises:
            CollectionError: the CollectionAdapter has no such Collection.
        """
        for collection in cls.collections:
            if collection.name == name:
                return collection
        raise CollectionError(
            f"CollectionAdapter {cls.name!r} has no Collection {name!r}; it has "
            f"{[collection.name for collection in cls.collections]}"
        )

    @classmethod
    def collection_for(cls, op: str) -> Collection | None:
        """Return the Collection that supplies ``op`` from plan work items, or ``None``."""
        for collection in cls.collections:
            if op in collection.ops:
                return collection
        return None

    @classmethod
    def check(cls) -> None:
        """Check every Collection of the CollectionAdapter (:func:`check_collection`)."""
        if not cls.name:
            raise CollectionError(f"{cls.__name__} has no name")
        supplied: dict[str, str] = {}
        names: set[str] = set()
        for collection in cls.collections:
            if collection.name in names:
                raise CollectionError(
                    f"{cls.name}: Collection {collection.name!r} is listed twice"
                )
            names.add(collection.name)
            check_collection(collection, owner=cls.name)
            for op in collection.ops:
                if op in supplied:
                    raise CollectionError(
                        f"{cls.name}: {op!r} is supplied by both {supplied[op]!r} and "
                        f"{collection.name!r}"
                    )
                supplied[op] = collection.name

    @classmethod
    def run_environment(cls, collections: Sequence[str]) -> Mapping[str, str]:
        """Return the settings every worker of a run of this model holds.

        ``collections`` are the ``"<collection_adapter>/<collection>"`` names the run
        executes, those of the generic CollectionAdapter included. A model whose serving
        configuration selects a kernel path through the environment declares it here, so
        that every Collection of the run measures that path. In the Collections of the
        adapter itself a declared variable replaces the setting a kernel source has for
        it: the model is served that way. The Collections of the generic
        CollectionAdapter keep the settings of their kernel source.
        """
        return {}

    # ------------------------------------------------------------------ decisions

    def inputs(self, collection: Collection, item: WorkItem) -> Mapping[str, Any]:
        """Return the inputs of the run point that executes one work item.

        By default: the item's shape plus its ``kernel_source``.
        """
        inputs = dict(item.shape)
        if item.kernel_source is not None:
            inputs.setdefault("kernel_source", item.kernel_source)
        return inputs

    def run_points(
        self, collection: Collection, items: Iterable[WorkItem]
    ) -> tuple[RunPoint, ...]:
        """Turn work items into the run points of ``collection``; equal inputs run once."""
        points: list[RunPoint] = []
        seen: set[str] = set()
        for item in items:
            inputs = self.inputs(collection, item)
            key = repr((item.op, sorted(inputs.items(), key=lambda pair: pair[0])))
            if key in seen:
                continue
            seen.add(key)
            points.append(RunPoint(index=len(points), op=item.op, inputs=inputs))
        return tuple(points)

    # ------------------------------------------------------------------ model-specific code

    def build_config(
        self, config: dict[str, Any], collection: Collection
    ) -> dict[str, Any]:
        """Rewrite the model configuration before the measured object is built."""
        return config

    def after_load(self, target: Any, collection: Collection) -> None:
        """Patch the measured object after it is loaded."""


__all__ = [
    "AuthoredPoints",
    "Capture",
    "Label",
    "Collection",
    "CollectionError",
    "Observation",
    "CollectionAdapter",
    "Pass",
    "Region",
    "Schedule",
    "WorkItem",
    "check_collection",
]
