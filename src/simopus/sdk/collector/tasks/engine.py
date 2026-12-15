"""The Engine task: a resident SGLang Engine driven through its own RPC.

The Engine is built once when the task starts and serves every run point: nothing is
restarted between points. The task owns

* the Engine's lifecycle (construction with the process environment the Collection names,
  shutdown);
* delivery at the *worker entry*: the Engine starts its scheduler processes through
  :mod:`simopus.sdk.collector.tasks.engine_worker`, which wraps the located methods before
  the framework builds anything in that process;
* *RPC control*: one collection request per pass, executed on every rank inside the
  scheduler, where a session restores state between repetitions and issues the requests
  (:mod:`simopus.sdk.collector.sglang.engine.session`).

The Engine and its scheduler processes write to the standard output and standard error
of the process that runs the task. The run points and the records of the ranks are files
of a directory of the task, which stays when the Engine has stopped.

Example::

    Collection(name="dspark_segments", ops=("dsv41_dspark_segment_module",),
            task=EngineTask(arguments=(("tp_size", 2), ("speculative_algorithm", "DSPARK")),
                            environment=(("SGLANG_USE_AITER", "1"),)),
            timer=SimpleTimer("cuda_event"),
            regions=(Region.around("forward", Method("...DSparkWorkerV2",
                                                     "forward_batch_generation")),))
"""

from __future__ import annotations

import json
import logging
import math
import os
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, ClassVar

from simopus.sdk.collector.records import Records, RunPoint, load_records
from simopus.sdk.collector.tasks.base import (
    DUMMY_LOAD_FORMAT,
    CollectionContext,
    RunningTask,
    Task,
)
from simopus.sdk.collector.tasks.engine_worker import METHOD, run_scheduler

RunFacts = Callable[[Any], Mapping[str, Any]]


@dataclass(frozen=True, slots=True)
class EngineTask(Task):
    """Build one SGLang Engine and collect through it.

    Args:
        arguments: ``ServerArgs`` fields of the Engine, as ``(name, value)`` pairs. The
            collection option ``engine`` (a mapping) overrides single fields; the model
            path comes from the option ``checkpoint``.
        environment: Process environment the Engine and its workers run under, as
            ``(name, value)`` pairs; a value of ``None`` unsets the variable.
        option_environment: ``(option, variables)``: ``variables(value)`` returns the
            variables that follow from the value of the collection option ``option``
            (``None`` when the job gives none), by name; they replace those of
            ``environment``.
        facts: ``facts(scheduler)`` returns facts of the run by key. It is called once in
            every scheduler process, before the first pass executes anything there, and
            each fact is recorded for that rank with no run point.
        timeout: Seconds one pass over the run points may take.
    """

    kind: ClassVar[str] = "engine"
    deliveries: ClassVar[frozenset[str]] = frozenset({"worker_entry", "rpc_control"})
    reachable: ClassVar[frozenset[str]] = frozenset({"method", "graph_node", "marked"})

    arguments: tuple[tuple[str, Any], ...] = ()
    environment: tuple[tuple[str, str | None], ...] = ()
    option_environment: tuple[str, Callable[[Any], Mapping[str, str | None]]] | None = (
        None
    )
    facts: RunFacts | None = None
    timeout: float = 600.0
    checkpoint: str = "checkpoint"

    def engine_arguments(self, context: CollectionContext) -> dict[str, Any]:
        """Return the ``ServerArgs`` fields of the Engine for this collection.

        Raises:
            ValueError: the checkpoint option does not name a directory.
        """
        checkpoint = Path(str(context.option(self.checkpoint)))
        if not checkpoint.is_dir():
            raise ValueError(
                f"collection option {self.checkpoint!r} must name the model directory; "
                f"{checkpoint} is not a directory"
            )
        arguments = self.fields(context.options)
        arguments["model_path"] = str(checkpoint)
        return arguments

    def reads(self) -> Mapping[str, frozenset[str] | None]:
        options: dict[str, frozenset[str] | None] = {"engine": None, "timeout": None}
        if self.option_environment is not None:
            options[self.option_environment[0]] = None
        return options

    def fields(self, options: Mapping[str, Any] | None) -> dict[str, Any]:
        """Return the ``ServerArgs`` fields of the Engine, the task's replaced by the job's
        (option ``engine``), without the model path."""
        arguments = dict(self.arguments)
        arguments.update(dict((options or {}).get("engine") or {}))
        return arguments

    def checkpoints(
        self, options: Mapping[str, Any]
    ) -> dict[str, tuple[str | None, bool]]:
        """Assess a bundled draft at the target and a separate draft at its own path."""
        fields = self.fields(options)
        target = options.get(self.checkpoint)
        draft = fields.get("speculative_draft_model_path")
        # The Engine opens relative paths from its working directory.
        if target:
            target = str(Path(str(target)).resolve())
        if draft:
            draft = str(Path(str(draft)).resolve())
        target_weights = fields.get("load_format") != DUMMY_LOAD_FORMAT
        draft_format = fields.get("speculative_draft_load_format")
        draft_weights = (
            target_weights
            if draft_format is None
            else draft_format != DUMMY_LOAD_FORMAT
        )
        if draft is None or draft == target:
            return {self.checkpoint: (target, target_weights or draft_weights)}
        return {
            self.checkpoint: (target, target_weights),
            "engine.speculative_draft_model_path": (draft, draft_weights),
        }

    def engine_environment(self, context: CollectionContext) -> dict[str, str | None]:
        """Return the process environment of the Engine for this collection."""
        environment = dict(self.environment)
        if self.option_environment is not None:
            option, variables = self.option_environment
            environment.update(variables(context.options.get(option)))
        return environment

    def devices(self, point: RunPoint, options: Mapping[str, Any] | None = None) -> int:
        """Return the ranks of the Engine, which every run point runs on.

        Raises:
            ValueError: the run point is work of another tensor-parallel size.
        """
        ranks = int(self.fields(options).get("tp_size", 1))
        if point.inputs.get("tp_size", ranks) != ranks:
            raise ValueError(
                f"run point {point.index} is work of tp_size "
                f"{point.inputs['tp_size']}, and the Engine of this collection has "
                f"tp_size {ranks}: name that size under engine_arguments"
            )
        return ranks

    def start(self, context: CollectionContext) -> RunningTask:
        return _RunningEngine(self, context)


def apply_environment(
    values: Sequence[tuple[str, str | None]],
    environment: Any = None,
    *,
    report: Callable[[str], None] = print,
) -> dict[str, str | None]:
    """Set the process environment the Engine runs under; return what it replaced.

    Called before the accelerator runtime is imported, so the settings reach the Engine
    and every process it spawns. A variable that held another value is replaced and the
    replacement is reported, because the image or the job may have set it.

    Example:
        ``apply_environment([("SGLANG_USE_AITER", "1")], {"SGLANG_USE_AITER": "0"})``
        sets the variable to ``"1"``, reports ``engine environment: SGLANG_USE_AITER=1
        (was '0')`` and returns ``{"SGLANG_USE_AITER": "0"}``.
    """
    environment = os.environ if environment is None else environment
    previous: dict[str, str | None] = {}
    for name, value in sorted(values, key=lambda item: item[0]):
        before = environment.get(name)
        if before == value:
            continue
        # A variable named twice keeps the value it had before the first change.
        previous.setdefault(name, before)
        if value is None:
            del environment[name]
            report(f"engine environment: {name} unset (was {before!r})")
        else:
            environment[name] = value
            if before is not None:
                report(f"engine environment: {name}={value} (was {before!r})")
    return previous


class _RunningEngine(RunningTask):
    def __init__(self, task: EngineTask, context: CollectionContext) -> None:
        self._task, self._context = task, context
        # Checked before anything is started or changed: a bad option stops here.
        arguments = task.engine_arguments(context)
        self._ranks = int(arguments.get("tp_size", 1))
        self._root = context.work_dir / "engine"
        self._root.mkdir(parents=True)
        self._sequence = 0
        self._engine: Any = None
        self._previous = apply_environment(
            [
                *task.engine_environment(context).items(),
                *sorted(context.environment.items()),
            ],
            report=context.logger.info,
        )
        target = partial(
            run_scheduler,
            collection_adapter=context.collection_adapter.name,
            collection=context.collection.name,
            work_dir=self._root,
        )
        try:
            from sglang.srt.entrypoints.engine import Engine

            engine_class = type(
                "_CollectEngine",
                (Engine,),
                {"run_scheduler_process_func": staticmethod(target)},
            )
            # Separate allocation from initialization so a failed constructor can still
            # shut down the processes it started.
            engine = engine_class.__new__(engine_class)
            engine.tokenizer_manager = None
            # The native constructor configures the logging of the process for the level
            # of its server; the worker keeps its own, or what it reports later is lost.
            root = logging.getLogger()
            level, handlers = root.level, list(root.handlers)
            try:
                engine_class.__init__(engine, **arguments)
            except BaseException:
                try:
                    engine.shutdown()
                except Exception:
                    context.logger.exception(
                        "Engine shutdown after a failed start failed"
                    )
                raise
            finally:
                root.setLevel(level)
                root.handlers[:] = handlers
            self._engine = engine
        except BaseException:
            self._restore_environment()
            raise

    def _restore_environment(self) -> None:
        for name, value in self._previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        self._previous = {}

    def run(
        self, points: Sequence[RunPoint], passes: Sequence[Any]
    ) -> Iterator[Records]:
        spec = self._root / "points.json"
        spec.write_text(
            json.dumps(
                {
                    "points": [
                        {"index": p.index, "op": p.op, "inputs": dict(p.inputs)}
                        for p in points
                    ]
                }
            ),
            encoding="utf-8",
        )
        timeout = float(self._context.options.get("timeout") or self._task.timeout)
        for pass_ in passes:
            yield self._collect(spec, pass_.label, timeout)

    def _collect(self, spec: Path, pass_label: str, timeout: float) -> Records:
        """Run one pass on every rank and return the records the ranks wrote."""
        sequence, self._sequence = self._sequence, self._sequence + 1
        parameters = dict(spec=str(spec), pass_label=pass_label, sequence=sequence)
        self._collective_rpc(parameters, timeout)
        records = Records()
        directory = self._root / "records"
        done = sorted(directory.glob(f"pass-{sequence:06d}-rank-*.done"))
        if not done:
            raise RuntimeError(f"no rank finished pass {pass_label!r}")
        # The reply comes from one rank only, so every rank must have left its marker.
        missing = [
            rank
            for rank in range(self._ranks)
            if directory / f"pass-{sequence:06d}-rank-{rank}.done" not in done
        ]
        if missing:
            raise RuntimeError(
                f"rank(s) {missing} of {self._ranks} did not finish pass {pass_label!r}"
            )
        for marker in done:
            path = marker.with_suffix(".jsonl")
            if path.is_file():
                records.extend(load_records(path))
        return records

    def _collective_rpc(self, parameters: Mapping[str, Any], timeout: float) -> None:
        """Call the collection request on all ranks, with a bounded wait for the reply."""
        import zmq

        socket = self._engine.send_to_rpc
        previous = socket.getsockopt(zmq.RCVTIMEO), socket.getsockopt(zmq.SNDTIMEO)
        milliseconds = max(1, math.ceil(timeout * 1000))
        socket.setsockopt(zmq.RCVTIMEO, milliseconds)
        socket.setsockopt(zmq.SNDTIMEO, milliseconds)
        try:
            self._engine.collective_rpc(METHOD, **parameters)
        finally:
            socket.setsockopt(zmq.RCVTIMEO, previous[0])
            socket.setsockopt(zmq.SNDTIMEO, previous[1])

    def stop(self) -> Records:
        engine, self._engine = self._engine, None
        try:
            if engine is not None:
                engine.shutdown()
        finally:
            self._restore_environment()
        return Records()


__all__ = ["EngineTask", "RunFacts", "apply_environment"]
