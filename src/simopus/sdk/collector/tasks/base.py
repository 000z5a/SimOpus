"""Tasks: how the measured target is started, driven and stopped.

Every task follows one lifecycle::

    prepare (CPU only)  ->  start the target  ->  execute run points  ->  stop

A task also owns *delivery*: the mechanism that carries the timer's markers and the
Collection's observations into the process where the located code runs. Each task kind states
the delivery mechanisms it offers and the locator kinds those can reach:

==========  ==========================================  ==============================
task        responsibility                              delivery
==========  ==========================================  ==============================
simple      prepare inputs and call directly; may keep  ``same_process``
            a fixture across run points
torchrun    start and stop a rank process group,        ``rank_entry``,
            distribute run points, collect records      ``command_wrap``
server      start and stop an SGLang server, send       ``process_start``,
            requests                                    ``http_control``
engine      resident SGLang Engine: lifecycle, state    ``worker_entry``,
            restore, requests                           ``rpc_control``
==========  ==========================================  ==============================

A task knows nothing about a model or an operation: what to build and which code locations
matter come from the Collection it is declared in.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from simopus.sdk.collector.records import Records, RunPoint
from simopus.utils.streams import inherited_streams

if TYPE_CHECKING:
    from simopus.sdk.collector.adapters.base import Collection, CollectionAdapter, Pass

# The SGLang load format that initializes the weights at random: a target that loads its
# model with it reads the configuration of the checkpoint and no weight file.
DUMMY_LOAD_FORMAT = "dummy"

DELIVERIES = frozenset(
    {
        "same_process",
        "rank_entry",
        "command_wrap",
        "process_start",
        "http_control",
        "worker_entry",
        "rpc_control",
    }
)


@dataclass(slots=True)
class CollectionContext:
    """What a task is given to run one Collection of one CollectionAdapter.

    ``options`` are the launch parameters the collect job supplies (a checkpoint
    directory, a model path); ``environment`` is added to every child process the task
    starts. ``work_dir`` belongs to this execution of the task within its run.
    ``points`` are the run points this execution of the task executes, for a target
    whose start depends on them (the layout of a server). ``stdout`` and
    ``stderr`` are where the processes the task starts write (:meth:`streams`): two
    streams the session reads, when the Collection executes in the process of the session.
    """

    collection_adapter: CollectionAdapter
    collection: Collection
    gpu: str
    backend: str
    work_dir: Path
    options: Mapping[str, Any] = field(default_factory=dict)
    environment: Mapping[str, str] = field(default_factory=dict)
    logger: logging.Logger = field(
        default_factory=lambda: logging.getLogger("simopus.collector")
    )
    # The marker of the current process, for code that marks an edge no locator can name
    # (a class that only exists once the target is built).
    marker: Any = None
    stdout: Any = None
    stderr: Any = None
    points: Sequence[RunPoint] = ()
    # Logical device selected by the worker or torchrun rank before the task starts.
    device: int | None = None

    def streams(self) -> dict[str, Any]:
        """Return ``stdout`` and ``stderr`` for a process the task starts.

        Without streams of the session they are the standard output and standard error
        of this process, after what the process wrote itself
        (:func:`simopus.utils.streams.inherited_streams`).

        Example:
            ``subprocess.run(command, **context.streams())``
        """
        if self.stdout is None:
            return inherited_streams()
        return {"stdout": self.stdout, "stderr": self.stderr}

    def option(self, name: str) -> Any:
        """Return a required launch parameter of the job.

        Raises:
            ValueError: the job does not supply ``name``.
        """
        if name not in self.options or self.options[name] in (None, ""):
            raise ValueError(
                f"collection {self.collection_adapter.name}/{self.collection.name} needs the collection "
                f"option {name!r}; set it under 'options' in the collect job"
            )
        return self.options[name]


class RunningTask:
    """A started target. ``run`` yields records as run points are executed."""

    def run(
        self, points: Sequence[RunPoint], passes: Sequence[Pass]
    ) -> Iterator[Records]:
        """Execute every pass over every run point, pass by pass."""
        for pass_ in passes:
            for point in points:
                yield self.execute(point, pass_)

    def execute(self, point: RunPoint, pass_: Pass) -> Records:
        """Execute one run point for one pass and return what was observed."""
        raise NotImplementedError

    def stop(self) -> Records:
        """Stop the target and return records that only exist once it has stopped."""
        return Records()


@dataclass(frozen=True, slots=True)
class Task:
    """Base of the task declarations a Collection can name."""

    kind: ClassVar[str] = ""
    deliveries: ClassVar[frozenset[str]] = frozenset()
    # Locator kinds the task's delivery mechanisms can reach.
    reachable: ClassVar[frozenset[str]] = frozenset()
    # Whether the task starts its target once more for a pass with a timer of its own.
    pass_timers: ClassVar[bool] = False

    def devices(self, point: RunPoint, options: Mapping[str, Any] | None = None) -> int:
        """Return how many GPUs executing ``point`` occupies under the job's options."""
        return 1

    def starts(self, points: Sequence[RunPoint]) -> tuple[tuple[RunPoint, ...], ...]:
        """Return the run points of each start of the target: one start executes them all."""
        return (tuple(points),)

    def checkpoints(
        self, options: Mapping[str, Any]
    ) -> dict[str, tuple[str | None, bool]]:
        """Map each checkpoint option to its directory and whether it needs weights."""
        return {}

    def reads(self) -> Mapping[str, frozenset[str] | None]:
        """Return the collection options the task reads besides its checkpoint.

        Each option name maps to the keys the task takes of a mapping option, or to
        ``None`` when it takes the whole option.
        """
        return {}

    def prepare(self, context: CollectionContext, points: Sequence[RunPoint]) -> None:
        """Prepare on CPU and check what can be checked without a GPU."""

    def start(self, context: CollectionContext) -> RunningTask:
        """Start the measured target, with markers and observations delivered."""
        raise NotImplementedError


def resolve_reference(reference: str | Callable[..., Any]) -> Callable[..., Any]:
    """Return the callable named by ``"package.module:function"``, or ``reference`` itself.

    Implementation-layer builders are named by path so that a Collection can be declared
    without importing GPU code.

    Example:
        ``resolve_reference("json:dumps")`` -> ``json.dumps``
    """
    if callable(reference):
        return reference
    module_name, _, attribute = reference.partition(":")
    if not module_name or not attribute:
        raise ValueError(f"{reference!r} is not a 'package.module:function' reference")
    import importlib

    target: Any = importlib.import_module(module_name)
    for name in attribute.split("."):
        target = getattr(target, name)
    if not callable(target):
        raise TypeError(f"{reference!r} does not name a callable")
    resolved: Callable[..., Any] = target
    return resolved


__all__ = [
    "DELIVERIES",
    "DUMMY_LOAD_FORMAT",
    "CollectionContext",
    "RunningTask",
    "Task",
    "resolve_reference",
]
