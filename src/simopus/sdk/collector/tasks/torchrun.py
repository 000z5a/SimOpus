"""The torchrun task: run the target in a group of rank processes.

Run points that need the same number of ranks and hold the same values of the inputs the
task names in ``launch`` share one ``torchrun`` launch, one start of the target
(:meth:`TorchrunTask.starts`); the collect session executes every start as a unit with a
place of its own among the starts of the run. Every rank
executes the Collection's builder like the simple task does, with markers and observations
delivered at the rank process entry (:mod:`simopus.sdk.collector.tasks.rank_entry`), and
writes its records to a file the task reads when the group has exited. A trace timer
wraps the launch command (for example with ``rocprofv3``) and extracts its records from
the trace files afterwards. A pass with a timer of its own
(:class:`~simopus.sdk.collector.adapters.base.Pass`) gets a launch of its own for the
same run points: that timer times it, and nothing of the Collection's timer is in the
ranks or around the command.

The launch writes where the context of the task says (``CollectionContext.streams()``):
to the standard output and standard error of the process that runs the task, or to the
streams of the session. Its directory holds what the ranks read and write by path: their
specification, their records, what a fixture needs as files and the trace files of a
trace timer. The directory stays when the launch has ended. A launch that is interrupted
is stopped with its ranks.

Example::

    Collection(name="allreduce", ops=("allreduce",),
            task=TorchrunTask(builder="...sglang.comm_hooks:prepare_allreduce",
                              fixture="...sglang.comm_hooks:rank_group",
                              ranks="tp_size", exit="hard"),
            timer=SimpleTimer("perf_counter"),
            regions=(Region.around("collective", Call("kernel")),))
"""

from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Literal

from simopus.sdk.collector.records import Records, RunPoint, load_records
from simopus.sdk.collector.tasks.base import (
    DUMMY_LOAD_FORMAT,
    CollectionContext,
    RunningTask,
    Task,
    resolve_reference,
)
from simopus.utils.processes import stop

RANK_ENTRY = "simopus.sdk.collector.tasks.rank_entry"
# Seconds a launch that is interrupted may take to end its ranks: more than the 30 s
# torchrun gives them.
_STOP_GRACE_SEC = 60.0


@dataclass(frozen=True, slots=True)
class TorchrunTask(Task):
    """Run the builder of a Collection in every rank of a ``torchrun`` process group.

    Args:
        builder: ``"package.module:function"`` called in every rank as
            ``builder(inputs, fixture)``; returns a
            :class:`~simopus.sdk.collector.tasks.simple.Prepared`.
        fixture: ``"package.module:function"`` called once in every rank as
            ``fixture(context)``, after the rank selected its device. When its result has
            a ``close()`` method, the rank closes it after its last run point.
        ranks: Number of ranks: a constant, or the name of the run-point input that holds
            it (several names are multiplied).
        launch: Names of run-point inputs of which a launch holds one value: run points
            that differ in one of them run in launches of their own, as those of another
            number of ranks do.
        exit: How a rank leaves once its records are written and its fixture is closed:
            ``"clean"`` returns, so a wrapping profiler can flush; ``"hard"`` exits
            without the teardown of the interpreter, for targets whose process groups
            hang in it. The fixture of such a target closes nothing that takes the other
            ranks.
        requirements: ``"package.module:function"`` returning the memory one run point
            needs per rank; read by the resource assessment.
        check: ``"package.module:function"`` called on CPU as ``check(context, points)``
            before anything is launched; it raises when the launch cannot work (for
            example a missing checkpoint).
        checkpoint: Name of the collection option that names the model directory the
            ranks load, when they load one.
        server_args: Name of the collection option that holds the SGLang ``ServerArgs``
            fields of the job, of which the ranks take ``load_format``, when they take
            one.
    """

    kind: ClassVar[str] = "torchrun"
    deliveries: ClassVar[frozenset[str]] = frozenset({"rank_entry", "command_wrap"})
    reachable: ClassVar[frozenset[str]] = frozenset(
        {"call", "method", "graph_node", "marked"}
    )
    pass_timers: ClassVar[bool] = True

    builder: str | Callable[..., Any] = ""
    fixture: str | Callable[..., Any] | None = None
    ranks: int | str | tuple[str, ...] = 1
    launch: tuple[str, ...] = ()
    exit: Literal["clean", "hard"] = "clean"
    requirements: str | None = None
    check: str | Callable[..., None] | None = None
    checkpoint: str | None = None
    server_args: str | None = None

    def world_size(self, point: RunPoint) -> int:
        """Return how many ranks ``point`` runs on."""
        if isinstance(self.ranks, int):
            return self.ranks
        names = (self.ranks,) if isinstance(self.ranks, str) else self.ranks
        size = 1
        for name in names:
            size *= int(point.inputs[name])
        return size

    def devices(self, point: RunPoint, options: Mapping[str, Any] | None = None) -> int:
        return self.world_size(point)

    def starts(self, points: Sequence[RunPoint]) -> tuple[tuple[RunPoint, ...], ...]:
        """Return the run points of each launch: one per number of ranks and per value of
        the ``launch`` inputs, by number of ranks, then by those values.

        Example: ``launch=("moe_ep_size",)``, eight ranks, points at EP 8, 1, 8 -> the
        point at EP 1, then the two at EP 8.
        """
        groups: dict[tuple[int, tuple[Any, ...]], list[RunPoint]] = {}
        for point in points:
            values = tuple(point.inputs[name] for name in self.launch)
            groups.setdefault((self.world_size(point), values), []).append(point)
        return tuple(tuple(groups[key]) for key in sorted(groups))

    def reads(self) -> Mapping[str, frozenset[str] | None]:
        # The ranks take the load format of the job's server arguments, and nothing else.
        return (
            {self.server_args: frozenset({"load_format"})} if self.server_args else {}
        )

    def load_format(self, options: Mapping[str, Any]) -> str | None:
        """Return the ``load_format`` the job gives the ranks (option ``server_args``),
        or ``None``.

        Example:
            ``TorchrunTask(server_args="engine").load_format({"engine": {"load_format":
            "dummy", "tp_size": 2}})`` -> ``"dummy"``
        """
        if self.server_args is None:
            return None
        return dict(options.get(self.server_args) or {}).get("load_format")

    def loads_weights(self, options: Mapping[str, Any]) -> bool:
        """Return whether the ranks read the weights of their checkpoint: not with the
        ``load_format`` ``dummy``, which initializes them at random."""
        return (
            self.checkpoint is not None
            and self.load_format(options) != DUMMY_LOAD_FORMAT
        )

    def checkpoints(
        self, options: Mapping[str, Any]
    ) -> dict[str, tuple[str | None, bool]]:
        if self.checkpoint is None:
            return {}
        return {
            self.checkpoint: (options.get(self.checkpoint), self.loads_weights(options))
        }

    def prepare(self, context: CollectionContext, points: Sequence[RunPoint]) -> None:
        collection = context.collection
        for labels in collection.pass_groups():
            timer = collection.for_passes(labels).timer
            if self.exit == "hard" and hasattr(timer, "wrap_command"):
                raise ValueError(
                    f"the {timer.kind} timer wraps the rank command and "
                    'writes its trace when a rank returns; the task needs exit="clean"'
                )
        if self.check is not None:
            resolve_reference(self.check)(context, points)

    def start(self, context: CollectionContext) -> RunningTask:
        return _RunningTorchrun(self, context)


def torchrun_command(ranks: int, spec: Path) -> list[str]:
    """Return the ``torchrun`` command that starts ``ranks`` rank entries on this node.

    Example:
        ``torchrun_command(8, Path("/run/spec.json"))[:3]`` ->
        ``["torchrun", "--nproc-per-node=8", "--standalone"]``
    """
    return [
        "torchrun",
        f"--nproc-per-node={ranks}",
        "--standalone",
        "--local-addr=127.0.0.1",
        "--rdzv-conf=join_timeout=60,read_timeout=60",
        "--nnodes=1",
        "--max-restarts=0",
        "-m",
        RANK_ENTRY,
        "--spec",
        str(spec),
    ]


class _RunningTorchrun(RunningTask):
    def __init__(self, task: TorchrunTask, context: CollectionContext) -> None:
        self._task = task
        self._context = context
        self._launches = 0

    def run(
        self, points: Sequence[RunPoint], passes: Sequence[Any]
    ) -> Iterator[Records]:
        for start in self._task.starts(points):
            ranks = self._task.world_size(start[0])
            # Passes that share a timer share a launch of these run points.
            for labels in self._context.collection.pass_groups():
                yield self._launch(ranks, list(start), labels)

    def _launch(
        self, ranks: int, points: list[RunPoint], labels: tuple[str, ...]
    ) -> Records:
        from simopus.sdk.collector.execution.device import require_gpu_count
        from simopus.sdk.collector.execution.environment import (
            single_node_subprocess_env,
        )

        context = self._context
        # The Collection as this launch holds it: its passes, their timer and regions.
        collection = context.collection.for_passes(labels)
        require_gpu_count(ranks)
        self._launches += 1
        out = context.work_dir / f"torchrun-{self._launches:03d}-ranks-{ranks}"
        out.mkdir(parents=True)
        spec = out / "spec.json"
        spec.write_text(
            json.dumps(
                {
                    "collection_adapter": context.collection_adapter.name,
                    "collection": collection.name,
                    "gpu": context.gpu,
                    "backend": context.backend,
                    "options": dict(context.options),
                    "work_dir": str(out),
                    "passes": list(labels),
                    "points": [
                        {"index": p.index, "op": p.op, "inputs": dict(p.inputs)}
                        for p in points
                    ],
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        command = torchrun_command(ranks, spec)
        wrap = getattr(collection.timer, "wrap_command", None)
        if wrap is not None:
            command = wrap(command, out)
        environment = single_node_subprocess_env()
        environment.update(context.environment)
        context.logger.info(
            "%s/%s: %d rank(s), %d run point(s), pass(es) %s",
            context.collection_adapter.name,
            collection.name,
            ranks,
            len(points),
            ", ".join(labels),
        )
        # The launch writes where the context says: to the standard output and standard
        # error of this process, or to the streams of the session.
        launch = subprocess.Popen(
            command, env=environment, start_new_session=True, **context.streams()
        )
        try:
            status = launch.wait()
        except BaseException:
            # torchrun starts every rank in a session of its own, where only torchrun
            # reaches it: told to end, it ends its ranks, and kills them after 30 s.
            stop(launch, grace=_STOP_GRACE_SEC)
            raise
        if status:
            raise RuntimeError(f"{command[0]} failed ({status})")
        records = Records()
        missing = []
        for rank in range(ranks):
            path = out / f"rank-{rank}.jsonl"
            if not (out / f"rank-{rank}.done").is_file():
                missing.append(rank)
            elif path.is_file():
                records.extend(load_records(path))
        if missing:
            raise RuntimeError(
                f"rank(s) {missing} of {ranks} did not finish their run points"
            )
        extract = getattr(collection.timer, "extract", None)
        if extract is not None:
            records = extract(out, collection, records)
        return records


def rank_identity() -> tuple[int, int]:
    """Return ``(rank, local rank)`` of the current torchrun process."""
    rank = int(os.environ.get("RANK", "0"))
    return rank, int(os.environ.get("LOCAL_RANK", str(rank)))


__all__ = [
    "RANK_ENTRY",
    "TorchrunTask",
    "rank_identity",
    "torchrun_command",
]
