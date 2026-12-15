"""Scheduler-process side of the Engine task.

The Engine task makes SGLang start its scheduler processes through :func:`run_scheduler`
instead of the native entry.
The entry delivers the Collection into the process — the methods its regions and observations
are located at are wrapped before the framework builds anything — and adds one collection
request to the scheduler, then continues with the native entry.

A collection request executes one pass over the run points on this rank: for every point
the session restores the state the measured forwards start from, runs the warmups and then
the repetitions with the delivery armed, and resolves the marks after each step, outside
the forwards. The rank's records go to
``<work_dir>/records/pass-<sequence>-rank-<rank>.jsonl``. A run point whose requests the
Engine cannot hold in its KV pool is not run: the rank records the fact ``not_run`` for it,
with both numbers, and goes on with the next point.

A task may name a function that returns facts of the run (``EngineTask.facts``). The first
collection request of a process calls it once, before anything is restored or measured,
and records each fact for this rank with no run point.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from simopus.sdk.collector.records import Fact, Recorder, RunPoint, dump_records
from simopus.sdk.collector.timers.base import Cursor

METHOD = "simopus_collect"


@dataclass(slots=True)
class WorkerState:
    """What one scheduler process holds for the Collection it was started for."""

    collection_adapter: Any
    collection: Any
    work_dir: Path
    recorder: Recorder
    cursor: Cursor
    marker: Any
    delivery: Any
    run_facts_recorded: bool = False


_STATE: WorkerState | None = None


def deliver(adapter_name: str, collection_name: str, work_dir: Path) -> WorkerState:
    """Install this scheduler's Collection before the Engine builds the model."""
    global _STATE
    from simopus.sdk.collector.attach.delivery import InProcessDelivery
    from simopus.sdk.collector.adapters.catalog import get_collection_adapter
    from simopus.utils.streams import write_whole_lines

    # The scheduler processes of an Engine write to the same two streams.
    write_whole_lines()
    collection_adapter = get_collection_adapter(adapter_name)
    collection = collection_adapter.collection(collection_name)
    recorder, cursor = Recorder(), Cursor()
    marker = collection.timer.open(recorder, cursor, collection=collection)
    delivery = InProcessDelivery(collection, marker, cursor, recorder)
    delivery.install()
    _STATE = WorkerState(
        collection_adapter,
        collection,
        work_dir,
        recorder,
        cursor,
        marker,
        delivery,
    )
    return _STATE


def run_scheduler(
    *args: Any, collection_adapter: str, collection: str, work_dir: Path, **kwargs: Any
) -> Any:
    """Spawn target of a tensor-parallel Engine: deliver, add the request, run natively."""
    from sglang.srt.managers.scheduler import Scheduler, run_scheduler_process

    deliver(collection_adapter, collection, work_dir)
    if hasattr(Scheduler, METHOD):
        raise ValueError("another collection request is installed on the scheduler")
    setattr(Scheduler, METHOD, lambda self, **parameters: collect(self, **parameters))
    return run_scheduler_process(*args, **kwargs)


def collect(
    scheduler: Any,
    *,
    spec: str,
    pass_label: str,
    sequence: int,
) -> None:
    """Execute one pass over the run points of ``spec`` on this rank."""
    from sglang.srt.runtime_context import get_parallel

    from simopus.sdk.collector.sglang.engine.session import EngineSession

    state = _STATE
    if state is None:
        raise RuntimeError(
            "the Collection was not delivered into this scheduler process"
        )
    if not scheduler.is_fully_idle() or scheduler.chunked_req is not None:
        raise RuntimeError("collection needs the resident Engine to be idle")
    collection, task = state.collection, state.collection.task
    rank = get_parallel().tp_rank
    state.cursor.rank = rank
    points = [
        RunPoint(int(point["index"]), point.get("op"), dict(point["inputs"]))
        for point in json.loads(Path(spec).read_text("utf-8"))["points"]
    ]
    base_pass = next(
        (item for item in collection.passes if item.label == pass_label), None
    )
    if base_pass is None:
        raise ValueError(
            f"collection {collection.name!r} has no pass {pass_label!r}; its passes are "
            f"{[item.label for item in collection.passes]}"
        )
    session = EngineSession(scheduler)
    out = state.work_dir / "records" / f"pass-{sequence:06d}-rank-{rank}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    if task.facts is not None and not state.run_facts_recorded:
        for key, value in task.facts(scheduler).items():
            state.recorder.fact(Fact(key=key, value=value, point=None, rank=rank))
        state.run_facts_recorded = True
        # Written at once: a warmup discards what the recorder holds.
        dump_records(out, state.recorder.drain())
    try:
        for point in points:
            needed, held = session.kv_tokens(point.inputs)
            if needed > held:
                state.recorder.fact(
                    Fact(
                        key="not_run",
                        value={"kv_tokens": needed, "engine_kv_tokens": held},
                        point=point.index,
                        rank=rank,
                    )
                )
                dump_records(out, state.recorder.drain())
                continue
            pass_ = (
                collection.schedule(point, base_pass)
                if collection.schedule
                else base_pass
            )
            session.prepare(point.inputs, tag=f"s{sequence:04d}-p{point.index}")
            try:
                for index in range(pass_.warmups + pass_.repetitions):
                    repetition = index - pass_.warmups
                    state.cursor.point = point.index
                    state.cursor.pass_label = pass_.label
                    state.cursor.repetition = max(repetition, 0)
                    session.restore()
                    if repetition >= 0:
                        state.delivery.arm(pass_)
                    try:
                        session.step()
                    finally:
                        state.delivery.disarm()
                    _after_step(state, session, timed=repetition >= 0)
            finally:
                session.release()
            dump_records(out, state.recorder.drain())
    finally:
        session.close()
        dump_records(out, state.recorder.drain())
    # Only a pass that ended without an error is reported done: the Engine task hears
    # from one rank and learns from these markers what the others did.
    (out.parent / f"pass-{sequence:06d}-rank-{rank}.done").write_text(
        json.dumps({"rank": rank, "pid": os.getpid()}) + "\n", encoding="utf-8"
    )


def _after_step(state: WorkerState, session: Any, *, timed: bool) -> None:
    """Resolve what one step left, outside its forwards."""
    cursor = state.cursor
    state.marker.flush()
    facts, session.facts = session.facts, []
    if not timed:
        # A warmup leaves nothing: its marks were not armed.
        state.recorder.drain()
        return
    for key, value in facts:
        state.recorder.fact(
            Fact(key=key, value=value, point=cursor.point, rank=cursor.rank)
        )


__all__ = [
    "METHOD",
    "WorkerState",
    "collect",
    "deliver",
    "run_scheduler",
]
