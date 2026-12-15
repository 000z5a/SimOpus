"""The collection session: the one flow every collection follows.

The flow names no model and no operation:

1. read the work and route every item to the Collection that supplies it
   (:func:`plan_work`);
2. check every Collection for consistency (timer marker, task delivery, locators);
3. register one run for the collection;
4. for every Collection, hand the region and observation tables to the task, start the
   target, execute the pass sequence over the run points and store what was collected;
5. end the run.

The records of one execution are kept until its run points are executed, reduced by the
Collection's own reduction (:mod:`simopus.sdk.collector.reduce`) to row objects and stored
through the PerfDB (:mod:`simopus.sdk.perfdb.store`).

What a collection produces is stored in the PerfDB and not written to a file. The
specification of a unit that executes in a worker process is a row of ``run_worker``,
and the worker gets it on standard input. What the worker writes to standard output and
standard error is written to the same stream of the session's process while the worker
runs, and stored in the run (``run.stdout``, ``run.stderr``). When a unit executes in
the process of the session, what the rank group or the server of its task writes is
stored in the run too, and written to the streams of the process when the unit has
ended. The session writes no file. A task writes what has to be a file while it executes
in the scratch directory (:func:`run_directory`); those files are not stored, and nothing
removes them.

A native library may read the settings that select a kernel source once, when it is
imported. A task whose builders import such a library (``isolate_sources``) therefore has
every kernel source of a unit executed in workers started with the environment of that
source. A task that initializes process-wide state for each run point (``isolate_points``)
gets a fresh worker for that point's passes; with parallel workers, each device executes
the points of its shard one after the other, and the devices execute at the same time.

Example::

    results = collect(CollectConfig(gpu="mi355x", perfdb_dir="/data/perfdb",
                                       collect_plan=plan))
    results[0].rows         # -> 4
"""

from __future__ import annotations

import codecs
import contextlib
import errno
import fcntl
import itertools
import json
import logging
import os
import re
import select
import signal
import struct
import subprocess
import sys
import termios
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any
from uuid import uuid4

import simopus
from simopus.schema import SimOpusError
from simopus.sdk.collector.contracts import (
    CollectArgumentError,
    CollectConfig,
    CollectResult,
    WorkUnit,
)
from simopus.sdk.collector.adapters.base import check_collection
from simopus.sdk.collector.execution.parallel import (
    Shard,
    unit_shards,
    without_directories,
)
from simopus.sdk.collector.records import Records, RunPoint
from simopus.sdk.collector.reduce import Collected
from simopus.sdk.collector.tasks.base import CollectionContext
from simopus.utils.directories import scratch_dir
from simopus.utils.streams import write_text

logger = logging.getLogger("simopus.collector")

# Seconds between two looks at what the running workers wrote.
_FOLLOW_INTERVAL_SEC = 0.1
# Seconds the workers get to end when the session tells them to, before it kills them.
_STOP_GRACE_SEC = 5.0
# Seconds the session waits for the processes it killed to have ended: its workers and
# what they left. The resource trackers of Python have their grace within them.
_KILL_WAIT_SEC = 30.0
# Seconds a resource tracker of Python gets to remove what its processes left, from the
# look that finds the processes the session killed ended. One that has done its work
# ends by itself before; removing many segments of shared memory takes seconds.
_TRACKER_GRACE_SEC = 5.0
# Bytes taken from one stream of a worker at a time. Not less than a pipe holds (1 MiB at
# most without privilege): the session relies on one read of the thread emptying the
# pipe (_Stream._catch_up).
_READ_BYTES = 1 << 20


def run_directory(run_id: int) -> Path:
    """Return the directory of the working files of one run, in the scratch directory.

    A task writes there what has to be a file while it executes: what a rank process or
    a framework reads by path, the records of the ranks and trace files. Every worker
    process has its private directory there, with its temporary files.
    Nothing of it is stored in the PerfDB and nothing removes it: the files stay when the
    run ends. Runs of one PerfDB have directories of their own, also when they execute
    at the same time. A run of another PerfDB can have the same id, and so can a later
    run of a PerfDB that no longer holds the earlier one: a collection that finds the
    directory of its new run there fails that run (:func:`collect`).

    Example:
        With ``SIMOPUS_SCRATCH_DIR=/work/scratch``: ``run_directory(17)`` ->
        ``Path("/work/scratch/run-17")``
    """
    return scratch_dir() / f"run-{int(run_id)}"


def plan_work(config: CollectConfig) -> list[WorkUnit]:
    """Return the work of ``config``: one unit per Collection, each checked for consistency.

    Raises:
        CollectArgumentError: the configuration names no work or work for more than
            one model, or the options or a run point hold what JSON has no text for
            (an infinite number, NaN).
        CollectionError: a work item is supplied by no Collection, or a Collection is inconsistent.
    """
    from simopus.sdk.collector.adapters import catalog

    if config.collect_plan is None:
        raise CollectArgumentError("collection needs a collect plan")
    units = catalog.route_plan(
        config.collect_plan,
        collection_adapter=config.collection_adapter,
        collections=config.collections,
    )
    if config.limit is not None:
        units = [replace(unit, points=unit.points[: config.limit]) for unit in units]
    for unit in units:
        check_collection(unit.collection, owner=unit.collection_adapter.name)
    units = [unit for unit in units if unit.points]
    unreduced = [unit.label for unit in units if unit.collection.reduce is None]
    if unreduced:
        raise CollectArgumentError(
            f"{', '.join(unreduced)}: the Collection has no reduction, so it stores nothing"
        )
    if not units:
        raise CollectArgumentError(
            "the collection has no work: no run point is left after the CollectionAdapter, Collection "
            "and limit selection"
        )
    try:
        # A run holds the options and the run points of a worker as JSON, which has no
        # text for an infinite number or NaN. A container that holds itself and an
        # integer Python does not write as text are refused with them. A value of a type
        # JSON does not know passes: a unit that executes in this process takes it.
        json.dumps(
            [
                dict(config.options),
                [dict(point.inputs) for unit in units for point in unit.points],
            ],
            allow_nan=False,
            default=lambda value: None,
            skipkeys=True,
        )
    except ValueError as error:
        raise CollectArgumentError(
            "the options and the run points of a collection cannot be written as "
            f"JSON: {error}"
        ) from error
    models = sorted(
        {
            unit.collection_adapter.model
            for unit in units
            if unit.collection_adapter.model is not None
        }
    )
    if len(models) > 1:
        # One collect call is one run, and a run holds the rows of one model.
        raise CollectArgumentError(
            f"the work measures {len(models)} models ({', '.join(models)}); collect "
            "each model in a collect call of its own"
        )
    return units


# ---------------------------------------------------------------------------- one unit


@dataclass(frozen=True, slots=True)
class UnitSpec:
    """Everything one process needs to execute (a shard of) one work unit into the run.

    It is the unit of process isolation: the session stores it as a row of ``run_worker``
    and gives it as JSON to the standard input of a worker process
    (``python -m simopus.sdk.collector.worker``), which executes it.
    """

    gpu: str
    perfdb_dir: str
    backend: str
    run_id: int
    collection_adapter: str
    collection: str
    points: tuple[RunPoint, ...]
    options: Mapping[str, Any]
    environment: Mapping[str, str]
    shard_index: int = 0
    num_shards: int = 1
    device: int | None = None
    # The place of this start of the target among the starts of its run
    # (store.allocate_starts); shards and kernel-source workers of the unit share it.
    position: int = 0
    # The one kernel source whose run points this process executes, and the environment
    # that selects it; the process is started with that environment.
    kernel_source: str | None = None
    source_environment: Mapping[str, str] = field(default_factory=dict)
    framework_build: str | None = None
    operator_libs: Mapping[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return the specification as a worker reads it and ``run_worker.spec`` holds it."""
        return {
            "gpu": self.gpu,
            "perfdb_dir": self.perfdb_dir,
            "backend": self.backend,
            "run_id": self.run_id,
            "collection_adapter": self.collection_adapter,
            "collection": self.collection,
            "points": [
                {"index": point.index, "op": point.op, "inputs": dict(point.inputs)}
                for point in self.points
            ],
            "options": dict(self.options),
            "environment": dict(self.environment),
            "shard_index": self.shard_index,
            "num_shards": self.num_shards,
            "device": self.device,
            "position": self.position,
            "kernel_source": self.kernel_source,
            "source_environment": dict(self.source_environment),
            "framework_build": self.framework_build,
            "operator_libs": dict(self.operator_libs),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> UnitSpec:
        values = dict(data)
        values["points"] = tuple(
            RunPoint(int(point["index"]), point.get("op"), dict(point["inputs"]))
            for point in data["points"]
        )
        values["source_environment"] = dict(data.get("source_environment") or {})
        return cls(**values)

    def unit(self) -> WorkUnit:
        from simopus.sdk.collector.adapters.catalog import get_collection_adapter

        collection_adapter = get_collection_adapter(self.collection_adapter)
        shard = Shard(
            self.points,
            self.shard_index,
            self.num_shards,
            self.device,
            self.kernel_source,
        )
        return WorkUnit(
            collection_adapter,
            collection_adapter.collection(self.collection),
            shard.share(),
        )


def execute_unit(spec: UnitSpec, *, stdout: Any = None, stderr: Any = None) -> int:
    """Execute (a shard of) one work unit in this process, into the run it names.

    ``stdout`` and ``stderr`` are where the processes the task starts write; without them
    they write to the standard output and standard error of this process.

    The run exists already and is ended by whoever registered it. This records the software
    stack on the run (the installed build of the framework and the operator libraries),
    starts the task and executes the pass sequence. The records are kept until the run
    points of this execution are executed, reduced by the Collection and stored: the rows
    through the views of their row classes, the calibration entries by name. Returns how
    many rows this execution stored.
    """
    from simopus.sdk.collector.execution.environment import (
        ensure_collector_pythonpath,
    )
    from simopus.sdk.collector.execution.host import observed_operator_libs
    from simopus.sdk.collector.execution.native_environment import (
        observed_native_source_environment,
    )
    from simopus.sdk.collector.execution.stack import probe_stack
    from simopus.sdk.collector.execution.version import (
        require_framework_runtime_version,
    )
    from simopus.sdk.perfdb import store
    from simopus.sdk.perfdb.engine import configure
    from simopus.sdk.perfdb.initialization import require_perfdb

    database = require_perfdb(spec.perfdb_dir)
    configure(database, writable=True)
    unit = spec.unit()
    collection = unit.collection
    ensure_collector_pythonpath()
    framework_build = require_framework_runtime_version(
        spec.backend, spec.framework_build
    )
    run = store.run(spec.run_id)
    if run is None:
        raise ValueError(f"run {spec.run_id} is not registered in {database}")
    if run["gpu"] != spec.gpu:
        raise ValueError(
            f"run {spec.run_id} was registered on {run['gpu']}, not on {spec.gpu}"
        )
    store.set_run_stack(
        spec.run_id,
        probe_stack(
            framework=spec.backend,
            framework_build=framework_build,
            operator_libs=observed_operator_libs(spec.gpu, spec.operator_libs),
        ),
    )
    context = CollectionContext(
        collection_adapter=unit.collection_adapter(),
        collection=collection,
        gpu=spec.gpu,
        device=spec.device,
        backend=spec.backend,
        # A caller-owned run may execute this Collection more than once. Tasks
        # create their own files only when needed, under a fresh worker path.
        work_dir=run_directory(spec.run_id) / unit.label / uuid4().hex,
        options=spec.options,
        environment=spec.environment,
        logger=logger,
        stdout=stdout,
        stderr=stderr,
        points=unit.points,
    )
    logger.info(
        "%s: %d run point(s), %d pass(es), run %d, task files %s",
        unit.label,
        len(unit.points),
        len(collection.passes),
        spec.run_id,
        context.work_dir,
    )
    collected = Records()
    if unit.points:
        collection.task.prepare(context, unit.points)
        running = collection.task.start(context)
        try:
            for records in running.run(unit.points, collection.passes):
                collected.extend(collection.timer.finish(records))
        finally:
            collected.extend(collection.timer.finish(running.stop()))
    # A process bound to one kernel source must still hold the settings it was
    # started with; otherwise what it measured is not what its rows would name.
    observed_native_source_environment()
    if collection.reduce is None:
        raise CollectArgumentError(
            f"{unit.label}: the Collection has no reduction, so it stores nothing"
        )
    # The reduction sees everything this execution collected, all passes and ranks.
    reduction = collection.reduce(
        Collected(
            collection=collection,
            points=unit.points,
            records=collected,
            gpu=spec.gpu,
            backend=spec.backend,
            options=spec.options,
            run_id=spec.run_id,
            position=spec.position,
            model=unit.collection_adapter.model,
            earlier=lambda row_class: store.run_rows(row_class, spec.run_id),
        )
    )
    # All rows or none: a row the PerfDB refuses leaves no row of the reduction.
    written = store.insert(reduction.rows)
    for name, value in reduction.calibration.items():
        store.put_calibration(name, value)
    return written


# ---------------------------------------------------------------------------- the session


class RunObserver:
    """Receives the Collections of a session, to record more about the run (for example GPU checks)."""

    def started(self, run_id: int, unit: WorkUnit) -> None:
        """Called before a Collection executes; the run is registered."""

    def finishing(self, run_id: int, unit: WorkUnit) -> None:
        """Called after a Collection executed, before the run is ended."""


def worker_environment(spec: UnitSpec) -> dict[str, str]:
    """Return the environment of the worker process that executes ``spec``."""
    from simopus.sdk.collector.execution.environment import collector_subprocess_env

    environment = collector_subprocess_env()
    # The directories of a worker are those of this session: neither the collection nor
    # a kernel source names another scratch or cache directory for one of its workers.
    environment.update(without_directories(spec.environment))
    # The settings that select the kernel source are in place before the worker imports
    # anything, and nothing the job sets replaces them.
    environment.update(without_directories(spec.source_environment))
    return environment


def worker_name(spec: UnitSpec) -> str:
    """Return the name of the worker process that executes ``spec`` within its run.

    Example:
        ``"generic/calibration"`` for the one worker of a Collection, and
        ``"generic/gemm kernel_source=aiter shard=1/2 device=3"`` for the second of two
        parallel workers of the kernel source ``aiter``, on device 3.
    """
    name = f"{spec.collection_adapter}/{spec.collection}"
    if spec.kernel_source is not None:
        name += f" kernel_source={spec.kernel_source}"
    if spec.num_shards > 1:
        name += f" shard={spec.shard_index}/{spec.num_shards}"
    if spec.device is not None:
        name += f" device={spec.device}"
    return name


class _Stream:
    """One standard stream of a worker: a pipe, and what was written to it.

    A thread of the session moves what is written to the pipe into memory as it arrives:
    a worker never waits for the session, and no file holds what it wrote. Only that
    thread reads the pipe, and an interrupt of the session does not reach it. The session
    takes what was written since it last looked, and holds no lock while it does: an
    interrupt at any place leaves nothing locked.

    ``parts`` holds what the session took, in order: the text of a part, its number
    among the parts of all workers and the place in what was written that follows it.
    The next part starts at that place, and a part is taken when it is in the list: an
    interrupt of the session loses no text and takes none twice.

    A process that outlives its worker cannot hold the session. What it writes after
    the session first looked at the ended worker is not taken, and when the session has
    closed the stream nobody reads the pipe: a write to it fails.
    """

    def __init__(self) -> None:
        source, sink = os.pipe()
        self.sink = os.fdopen(sink, "wb", buffering=0)
        self._source = os.fdopen(source, "rb", buffering=0)
        # What /proc/<pid>/fd/<descriptor> links to for a process that has the pipe.
        self.pipe = f"pipe:[{os.fstat(source).st_ino}]"
        # What the thread moved, and what tells the session how far the thread is:
        # whether it holds bytes it took from the pipe and has not added yet, how often
        # it added, and whether it still reads. Only the thread changes them.
        self._written = bytearray()
        self._holding = False
        self._moves = 0
        self._reading = True
        # What ended the thread before the session closed the stream.
        self._failure: BaseException | None = None
        self._closed = False
        self.parts: list[tuple[str, int, int]] = []
        # How many of the parts were passed on.
        self.passed = 0
        # How much was written when the session first looked after the worker had
        # ended: the text of the worker ends there.
        self._end: int | None = None
        self._reader = threading.Thread(target=self._move, daemon=True)
        try:
            self._reader.start()
        except BaseException:
            self.sink.close()
            self._source.close()
            raise

    def _move(self) -> None:
        """Move what is written to the pipe into memory, until the stream is closed."""
        try:
            arriving = select.poll()
            arriving.register(self._source, select.POLLIN)
            # A process that outlived the worker keeps the pipe open: a look every
            # 100 ms notices that the session closed the stream.
            while not self._closed:
                if not arriving.poll(100):
                    continue
                self._holding = True
                data = os.read(self._source.fileno(), _READ_BYTES)
                # What follows the text of the worker is not taken, and neither is
                # what follows a failure: the thread reads on and drops it, so that
                # no process waits for ever at a pipe nobody reads.
                if self._end is None and self._failure is None:
                    try:
                        self._written += data
                    except MemoryError as raised:
                        # The session raises it at its next look.
                        self._failure = raised
                self._moves += 1
                self._holding = False
                if not data:
                    # Nobody has the pipe open for writing any more.
                    return
        except BaseException as raised:
            # The session raises it at its next look.
            self._failure = raised
        finally:
            self._reading = False

    def _catch_up(self) -> None:
        """Wait until the thread has moved what was written before this call.

        It has when the pipe is empty and the thread holds nothing it took from the
        pipe. The session looks in this order, and the thread says that it holds before
        it takes. A pipe that is written to all the time is never empty: there the
        thread has moved what was written before this call once it has moved twice
        since, because one move takes all a pipe holds.

        Raises:
            RuntimeError: the thread failed, so the stream is not read any more.
        """
        moves = self._moves
        while self._reading and self._failure is None:
            (held,) = struct.unpack(
                "i", fcntl.ioctl(self._source, termios.FIONREAD, bytes(4))
            )
            if (not held and not self._holding) or self._moves - moves >= 2:
                return
            time.sleep(0.001)
        if self._failure is not None:
            raise RuntimeError(
                "what a worker writes cannot be read any more"
            ) from self._failure

    def take(self, numbers: Iterator[int], *, whole: bool, ended: bool) -> bool:
        """Take what the worker wrote since the last call; return whether more waits.

        Without ``whole`` the part ends with a complete line, so that the lines of
        parallel workers stay whole; the start of the next line comes with a later
        part. A line longer than one read is taken in pieces. A worker that has
        ``ended`` completes no line and no character any more.
        """
        place = self.parts[-1][2] if self.parts else 0
        self._catch_up()
        size = len(self._written)
        if ended:
            # What a process that outlives the worker writes from now on is not taken.
            if self._end is None:
                self._end = size
            size = min(size, self._end)
        data = bytes(self._written[place : place + min(_READ_BYTES, size - place)])
        more = place + len(data) < size
        last = ended and not more
        if not (whole or last):
            lines = data.rfind(b"\n") + 1
            if lines or not more:
                data = data[:lines]
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        # SQLite functions and its shell end a text at a NUL character.
        text = decoder.decode(data, final=last).replace("\x00", "\ufffd")
        # The bytes of a character the worker has not completed are taken later.
        taken = len(data) - len(decoder.getstate()[0])
        if taken:
            self.parts.append((text, next(numbers), place + taken))
        return more

    def close(self) -> None:
        """Close the stream: its thread ends at its next look, at the latest."""
        self._closed = True
        self.sink.close()

    def wait(self) -> None:
        """Wait until the thread of the closed stream has ended."""
        self._reader.join()
        self._source.close()


def _close(streams: Sequence[_Stream]) -> None:
    """Close ``streams`` and wait until their threads have ended.

    Every stream is closed before the session waits for one of the threads: an
    interrupt of the wait leaves no stream that is read on.
    """
    for stream in streams:
        stream.close()
    for stream in streams:
        stream.wait()


def _writers(streams: Sequence[_Stream]) -> list[int]:
    """Return the processes whose standard output or standard error is one of ``streams``.

    A worker and every process its task starts write to the two streams of the worker,
    so these are the processes of the workers that still run. A process keeps its
    standard streams when it leaves the process group of the one that started it and
    when that one has ended: neither hides it. One that gave both streams away is not
    found, and neither is any where ``/proc`` does not list the processes. Nor is one
    whose first thread has ended while another thread still writes: ``/proc`` shows no
    descriptor of it any more.

    The session itself is none of them. It holds the ends of these pipes that it reads
    from, and one of them is its descriptor 1 or 2 when that descriptor is closed at
    the moment the session makes the streams.
    """
    pipes = {stream.pipe for stream in streams}
    try:
        processes = [int(name) for name in os.listdir("/proc") if name.isdigit()]
    except OSError:
        return []
    writers = []
    for process in processes:
        if process == os.getpid():
            continue
        for descriptor in (1, 2):
            try:
                written = os.readlink(f"/proc/{process}/fd/{descriptor}")
            except OSError:
                # The process of another user, or one that has ended.
                continue
            if written in pipes:
                writers.append(process)
                break
    return writers


# The program of the resource tracker of a Python process. CPython starts the tracker as
# the interpreter with its flags, then ``-c`` and this program, whose number is the
# descriptor the tracker reads (``ensure_running`` of
# ``Lib/multiprocessing/resource_tracker.py``, the same in Python 3.10 to 3.13).
_TRACKER_PROGRAM = re.compile(
    rb"from multiprocessing\.resource_tracker import main;main\(\d+\)"
)


def _resource_tracker(process: int) -> bool:
    """Whether ``process`` is a resource tracker of Python's ``multiprocessing``.

    A process that creates shared memory starts one, and the processes that it starts
    with ``multiprocessing`` share it. The tracker reads a pipe that these processes
    hold. When the last of them has ended, however it ended, the tracker removes the
    memory they left and ends by itself: a tracker that is killed with its process
    removes nothing. Only a process that was started as CPython starts its tracker is
    one: a command line that merely holds these words is that of an ordinary process.
    """
    try:
        command = Path(f"/proc/{process}/cmdline").read_bytes()
    except OSError:
        return False
    # Every argument ends with a NUL character, so the last item is empty.
    arguments = command.split(b"\0")
    return (
        len(arguments) >= 4
        and arguments[-3] == b"-c"
        and _TRACKER_PROGRAM.fullmatch(arguments[-2]) is not None
    )


def _has_ended(process: int) -> bool:
    """Whether ``process`` has ended: it is gone, or only its status is left to take.

    A process that is killed is no longer found among the writers as soon as it begins
    to end, and it holds what it had until it has ended: giving back much memory or a
    GPU context takes seconds, and every thread of the process has to end. Until then
    ``/proc`` lists it with a thread that runs.
    """
    try:
        fields = Path(f"/proc/{process}/stat").read_bytes().rsplit(b")", 1)[1].split()
    except (OSError, IndexError):
        return True
    # The state of its first thread, and the number of its threads.
    return fields[0] in (b"Z", b"X") and fields[17] == b"1"


def _streams() -> tuple[_Stream, _Stream]:
    """Return a stream for standard output and one for standard error."""
    stdout = _Stream()
    try:
        return stdout, _Stream()
    except BaseException:
        _close([stdout])
        raise


def _give(pipe: Any, specification: bytes) -> None:
    """Write ``specification`` to the pipe a worker reads it from, and close the pipe.

    A worker that ended before it read all of it says so with its exit status. The
    session closes the pipe when it gives the start of the worker up, which can be
    while this thread writes.
    """
    try:
        rest = memoryview(specification)
        while rest:
            rest = rest[pipe.write(rest) :]
    except ValueError:
        # The session had closed the pipe before the write.
        pass
    except OSError as raised:
        # The worker has ended, or the session closed the pipe under the write.
        if raised.errno not in (errno.EPIPE, errno.EBADF):
            raise
    finally:
        pipe.close()


@dataclass(slots=True)
class _Worker:
    """What writes to two streams of the session: a started worker process.

    ``given`` is the thread that gives the worker its specification. Without a
    ``process`` the worker stands for a unit that executes in the process of the
    session: the processes its task starts write to the two streams, and nothing writes
    to them any more when the session ends its workers.
    """

    name: str
    process: subprocess.Popen[bytes] | None
    stdout: _Stream
    stderr: _Stream
    given: threading.Thread | None = None


class _Named:
    """The text of one standard stream: the lines of a worker follow a line with its name."""

    def __init__(self) -> None:
        self._writer: str | None = None
        self._in_line = False

    def add(self, worker: str, text: str) -> str:
        """Return ``text`` of ``worker``, under its name when another worker wrote last."""
        if worker != self._writer:
            self._writer = worker
            text = ("\n" if self._in_line else "") + f"==> {worker} <==\n" + text
        self._in_line = not text.endswith("\n")
        return text

    def end(self) -> str:
        """Return what ends the last line, so that what follows the text starts a line."""
        if not self._in_line:
            return ""
        self._in_line = False
        return "\n"


class _Output:
    """One standard stream of the session: what the workers of a call write to it.

    The text goes to the stream of this process as it arrives and to the run when the
    workers have ended: the same text, the lines of a worker under a line
    ``==> <worker name> <==``.
    """

    def __init__(self, name: str) -> None:
        self._name = name
        self._passed_on = _Named()

    def pass_on(self, worker: _Worker) -> None:
        """Write what the session took from ``worker`` to the stream of this process."""
        stream: _Stream = getattr(worker, self._name)
        for text, _number, _place in stream.parts[stream.passed :]:
            stream.passed += 1
            # A stream nobody reads any more does not end a collection: the run gets
            # the text all the same.
            write_text(getattr(sys, self._name), self._passed_on.add(worker.name, text))

    def end(self) -> None:
        """End the last line that was passed on."""
        write_text(getattr(sys, self._name), self._passed_on.end())

    def text(self, workers: Sequence[_Worker]) -> str:
        """Return everything ``workers`` wrote."""
        parts = sorted(
            (number, worker.name, text)
            for worker in workers
            for text, number, _place in getattr(worker, self._name).parts
        )
        stored = _Named()
        texts = [stored.add(worker, text) for _number, worker, text in parts]
        return "".join(texts) + stored.end()


def _start_worker(spec: UnitSpec, started: list[_Worker]) -> subprocess.Popen[bytes]:
    """Start the worker process that executes ``spec``, add it to ``started`` and return it.

    The worker reads its specification from standard input, a pipe. A thread writes it:
    a specification can be more than a pipe holds, and the session does not wait until
    the worker has read it. The thread starts when the worker is in ``started``: a
    worker that an interrupt left out of the list is given nothing, cannot read a
    specification and ends. The worker is told the process id of this session, and
    executes nothing when its parent is another process: the session has ended then.
    """
    name = worker_name(spec)
    specification = json.dumps(spec.to_dict()).encode()
    stdout, stderr = _streams()
    try:
        reads, writes = os.pipe()
        # A file: the thread and this function may both close it.
        pipe = os.fdopen(writes, "wb", buffering=0)
        try:
            try:
                process = subprocess.Popen(
                    [
                        sys.executable,
                        "-m",
                        "simopus.sdk.collector.worker",
                        str(os.getpid()),
                    ],
                    stdin=reads,
                    stdout=stdout.sink,
                    stderr=stderr.sink,
                    env=worker_environment(spec),
                    # Ctrl-C in a terminal reaches the session alone, which ends its
                    # workers in order.
                    start_new_session=True,
                )
            finally:
                os.close(reads)
            worker = _Worker(name, process, stdout, stderr)
            started.append(worker)
        except BaseException:
            pipe.close()
            raise
    except BaseException:
        _close([stdout, stderr])
        raise
    # The worker is in the list: the session ends it and closes its streams then, so
    # what it writes until it is ended is stored.
    try:
        given = threading.Thread(target=_give, args=(pipe, specification), daemon=True)
        given.start()
    except BaseException:
        pipe.close()
        raise
    worker.given = given
    return process


class _Workers:
    """The worker processes of one call, and what becomes of their output."""

    def __init__(self, run_id: int, *, alone: bool) -> None:
        self.run_id = run_id
        # One worker alone is passed on as it writes, also within a line.
        self._alone = alone
        self._numbers = itertools.count()
        self._outputs = {name: _Output(name) for name in ("stdout", "stderr")}
        self.started: list[_Worker] = []
        # The processes the session killed, as long as they have not ended: its
        # workers, and the processes it found writing to a stream of the workers. And
        # when a look first found none of them left: the resource trackers that run
        # then have their grace from there.
        self._killed: set[int] = set()
        self._ended_since: float | None = None

    def running(self) -> list[subprocess.Popen[bytes]]:
        """Return the worker processes that have not ended."""
        return [
            worker.process
            for worker in self.started
            if worker.process is not None and worker.process.poll() is None
        ]

    def _take(self) -> bool:
        """Take what the workers wrote and pass it on; return whether more waits."""
        more = False
        for worker in self.started:
            # A worker that has ended wrote all it writes.
            ended = worker.process is None or worker.process.poll() is not None
            for name, output in self._outputs.items():
                stream: _Stream = getattr(worker, name)
                waits = stream.take(self._numbers, whole=self._alone, ended=ended)
                output.pass_on(worker)
                more = more or waits
        return more

    def follow(self, seconds: float) -> None:
        """Follow the workers for ``seconds``, or until the last of them has ended."""
        deadline = time.monotonic() + seconds
        while True:
            running = self.running()
            if self._take():
                continue
            now = time.monotonic()
            if not running or now >= deadline:
                return
            with contextlib.suppress(subprocess.TimeoutExpired):
                running[0].wait(timeout=min(_FOLLOW_INTERVAL_SEC, deadline - now))

    def _kill_writers(
        self, *, trackers_too: bool = False
    ) -> tuple[list[int], list[int]]:
        """Kill the processes that write to a stream of the workers.

        Returns them, and apart from them the resource trackers of Python that write
        there. A tracker is left to end by itself: it removes the shared memory of the
        processes that were killed, and holds no GPU. It hears of their end when the
        last of them has ended, which can be seconds after the kill, so its grace
        starts at the look that finds no other process writing and every process that
        the session killed ended, its workers too (:func:`_has_ended`). A tracker that
        still runs ``_TRACKER_GRACE_SEC`` seconds later is killed: one whose pipe a
        process holds that the session does not find, one that does not get its work
        done, and one that was still starting, which has removed nothing. With
        ``trackers_too`` every tracker is killed like the rest.
        """
        writers = _writers(
            [
                stream
                for worker in self.started
                for stream in (worker.stdout, worker.stderr)
            ]
        )
        trackers = [process for process in writers if _resource_tracker(process)]
        others = [process for process in writers if process not in trackers]
        self._killed = {
            process for process in (*self._killed, *others) if not _has_ended(process)
        }
        now = time.monotonic()
        if others or self._killed:
            self._ended_since = None
        elif self._ended_since is None:
            self._ended_since = now
        spared = not trackers_too and (
            self._ended_since is None or now - self._ended_since < _TRACKER_GRACE_SEC
        )
        for process in others if spared else writers:
            # One that ended since the look is gone.
            with contextlib.suppress(ProcessLookupError):
                os.kill(process, signal.SIGKILL)
        return others, trackers

    def _stop(self) -> None:
        """Stop the workers that still run, and what the workers started.

        A worker that still runs is told to end, so that its task stops its target, and
        is killed when it has not ended ``_STOP_GRACE_SEC`` seconds later. The processes
        that write to the streams of the workers then are processes a worker left
        running, because it was killed or because its task did not stop them: they are
        killed too. The session then waits until every process it killed has ended
        and none writes to a stream of the workers any more, ``_KILL_WAIT_SEC``
        seconds at most. The resource trackers of Python among the writers have their
        grace within that wait, once the killed processes have ended
        (:meth:`_kill_writers`). When the wait is over, the session kills the trackers
        that still run and names the other processes that have not ended.
        """
        running = self.running()
        try:
            for process in running:
                process.terminate()
            self.follow(_STOP_GRACE_SEC)
        finally:
            # Everything is killed before the session waits for any of it: an interrupt
            # of the wait then leaves no process running that the session found, but
            # the resource trackers. One of them ends when the last process that
            # holds its pipe has ended, which nothing sees to after an interrupt.
            for process in running:
                if process.poll() is None:
                    # A worker ends like a process it left: when it has given back
                    # what it held. Until then /proc lists it, not its descriptors.
                    self._killed.add(process.pid)
                process.kill()
            left, trackers = self._kill_writers()
        deadline = time.monotonic() + _KILL_WAIT_SEC
        while (left or trackers or self._killed) and time.monotonic() < deadline:
            time.sleep(_FOLLOW_INTERVAL_SEC)
            left, trackers = self._kill_writers()
        if left or trackers:
            # The wait is over. A resource tracker that still runs is killed like the
            # rest, whether its grace had started or not, and the session does not
            # wait for it. It is not named below: it ends when it is killed.
            left, _ = self._kill_writers(trackers_too=True)
        for process in running:
            if process.pid not in self._killed:
                # It has ended: its status is taken.
                process.wait()
        left = sorted({*left, *self._killed})
        if left:
            logger.warning(
                "run %d: %d process(es) its workers started do not end: %s",
                self.run_id,
                len(left),
                ", ".join(map(str, left)),
            )

    def end(self) -> None:
        """Stop the workers that still run and what the workers started, and store what
        all of them wrote."""
        from simopus.sdk.perfdb import store

        try:
            try:
                self._stop()
                while self._take():
                    pass
            finally:
                # Also when an interrupt cut the end short.
                streams = [
                    stream
                    for worker in self.started
                    for stream in (worker.stdout, worker.stderr)
                ]
                _close(streams)
                # The thread of a worker that has ended has ended: a worker reads its
                # whole specification before its task starts a process, so nothing
                # holds the pipe of a worker that has ended. A worker that the session
                # killed and that has not ended may not have read its specification:
                # its thread ends when it does, and the session waits for neither.
                for worker in self.started:
                    process = worker.process
                    ended = process is not None and process.poll() is not None
                    if worker.given is not None and ended:
                        worker.given.join()
                # What an interrupt kept the session from taking is in memory: the run
                # gets it all the same.
                for stream in streams:
                    while stream.take(self._numbers, whole=True, ended=True):
                        pass
        finally:
            # Also when an interrupt cut the end short. The run gets the text before the
            # streams of this process get their last line end: they may take nothing.
            store.append_run_output(
                self.run_id,
                **{
                    name: output.text(self.started)
                    for name, output in self._outputs.items()
                },
            )
            for output in self._outputs.values():
                output.end()


@contextmanager
def _ended(workers: _Workers) -> Iterator[None]:
    """End ``workers`` when the block has ended, however it ended.

    What ended the block is what the caller sees. When the output of the workers cannot
    be stored after it, standard error says so.
    """
    try:
        yield
    except BaseException:
        try:
            workers.end()
        except (OSError, SimOpusError) as raised:
            write_text(
                sys.stderr,
                f"the output of the workers of run {workers.run_id} was not stored: "
                f"{type(raised).__name__}: {raised}\n",
            )
        raise
    workers.end()


def _run_workers(lanes: Sequence[Sequence[UnitSpec]], stagger: float) -> None:
    """Execute every spec in its own worker process and wait for all of them.

    The lanes execute at the same time, and the specs of a lane one after the other: the
    next one starts when the worker before it has ended without failure. When a worker
    has failed, no further worker starts, and those that run are waited for. The call
    ends when no worker runs and either a worker has failed or no lane has a spec left
    to start: a worker that ends just after the look that starts the next ones does
    not end the call with the rest of its lane not started.

    The specifications are stored as rows of ``run_worker`` before the first worker
    starts, and every worker reads its own from standard input. What a worker writes to
    standard output and to standard error is written to the same stream of this process
    as it arrives, and added to ``stdout`` and ``stderr`` of its run when the workers
    have ended, also after an error or an interruption. Both hold the same text: the
    lines of a worker under a line ``==> <worker name> <==`` (:func:`worker_name`), which
    is repeated when another worker of the call wrote in between. The workers of one
    lane alone are passed on as they write; of parallel lanes only complete lines are,
    and a line of more than 1 MiB in pieces.

    An interrupt can make the two differ: the stream of this process misses the part
    that was being written to it, and the run can hold text that was not passed on. An
    interrupt that arrives while the session stores the text leaves the run without it.

    No file holds any of this. A session that is killed stores nothing of what the
    workers it was following wrote: that text is where this process wrote it.

    Raises:
        RuntimeError: a worker failed; the message names it and its run.
    """
    from simopus.sdk.perfdb import store

    specs = [spec for lane in lanes for spec in lane]
    run_id = specs[0].run_id
    workers = _Workers(run_id, alone=len(lanes) == 1)
    # Before a worker runs: the session writes nothing to the PerfDB while one does.
    store.add_run_workers(run_id, [spec.to_dict() for spec in specs])
    waiting = [list(lane) for lane in lanes]
    with _ended(workers):
        # The process that runs, or ran last, in each lane.
        last: list[subprocess.Popen[bytes]] = []
        for number, lane in enumerate(waiting):
            if number and stagger:
                workers.follow(stagger)
            last.append(_start_worker(lane.pop(0), workers.started))
        while True:
            # A failed worker stays the last of its lane.
            failed = any(process.poll() for process in last)
            if not failed:
                for number, lane in enumerate(waiting):
                    if lane and last[number].poll() == 0:
                        last[number] = _start_worker(lane.pop(0), workers.started)
            if workers.running():
                workers.follow(_FOLLOW_INTERVAL_SEC)
            elif failed or not any(waiting):
                break
            # Otherwise no worker runs and a lane has more to start: a worker has
            # ended since the look above. The next look starts the next worker of
            # its lane, or finds that the worker failed.
        failures = [
            f"{worker.name}: the worker failed ({worker.process.returncode})"
            for worker in workers.started
            if worker.process is not None and worker.process.returncode
        ]
        if failures:
            raise RuntimeError(
                "; ".join(failures)
                + f"; what the workers wrote is in stdout and stderr of run {run_id}"
            )


def _execute_here(spec: UnitSpec) -> None:
    """Execute ``spec`` in this process.

    The processes its task starts (a rank group, a server) write to two streams of the
    session, as a worker process does. When the unit has ended, also after an error or
    an interruption, what they wrote is written to the same stream of this process and
    added to ``stdout`` and ``stderr`` of the run, under a line ``==> <name> <==``
    (:func:`worker_name`). What this process writes itself is not stored. The process
    keeps its own temporary directory and cache settings: only a worker process has a
    private directory (:func:`simopus.sdk.collector.execution.parallel.worker_directories`).
    """
    workers = _Workers(spec.run_id, alone=True)
    name = worker_name(spec)
    with _ended(workers):
        stdout, stderr = _streams()
        workers.started.append(_Worker(name, None, stdout, stderr))
        execute_unit(spec, stdout=stdout.sink, stderr=stderr.sink)


def _source_groups(
    spec: UnitSpec,
    config: CollectConfig,
    unit: WorkUnit,
    declared: Mapping[str, str],
) -> list[list[UnitSpec]]:
    """Return the worker processes of a unit: groups that run one after the other.

    The specs of one group execute at the same time: they are the shards of the unit
    (:func:`simopus.sdk.collector.execution.parallel.unit_shards`). A unit normally is
    one group. A task that isolates kernel sources gets one group per kernel source of
    its run points, each bound to the environment that selects its source.

    ``declared`` is what the adapter of the model declares for the run
    (``CollectionAdapter.run_environment``). In a Collection of that adapter a kernel
    source does not set a variable the adapter declares: the declared value, which the
    environment of the unit holds, is how the model is served.

    Example:
        Run points of the sources ``aiter, hipblaslt, aiter`` with two parallel workers
        -> ``[[aiter shard 0, aiter shard 1], [hipblaslt shard 0]]``.

    Raises:
        ValueError: a run point names no kernel source, a kernel source is unknown, or
            its environment would change the device placement of the collection.
    """
    task = unit.collection.task
    groups = unit_shards(unit, config)
    if config.parallel_workers > 1 and not getattr(task, "spread", False):
        logger.warning(
            "%s: its task controls device placement; parallel_workers=%d is not used",
            unit.label,
            config.parallel_workers,
        )
    environments: dict[str | None, dict[str, str]] = {None: {}}
    if getattr(task, "isolate_sources", False):
        from simopus.sdk.collector.execution.native_environment import (
            validate_native_source_environment,
        )
        from simopus.sdk.perfdb.dispatch import env_for_kernel_source

        # Every binding is checked before any group can write a measurement.
        served = declared if unit.collection_adapter.model is not None else {}
        environments = {
            source: {
                name: value
                for name, value in env_for_kernel_source(source).items()
                if name not in served
            }
            for group in groups
            if (source := group[0].kernel_source) is not None
        }
        for environment in environments.values():
            validate_native_source_environment(environment)
    return [
        [
            replace(
                spec,
                points=shard.points,
                shard_index=shard.index,
                num_shards=shard.count,
                device=shard.device,
                kernel_source=shard.kernel_source,
                source_environment=environments[shard.kernel_source],
            )
            for shard in group
        ]
        for group in groups
    ]


def _lanes(shards: Sequence[UnitSpec], *, isolate_points: bool) -> list[list[UnitSpec]]:
    """Return the lanes of a group of shards: the workers of each shard, in order.

    A shard is one worker. A task that isolates run points gives every point of a shard
    a worker of its own on the device of the shard; a shard without points has none.

    Example:
        Isolated points ``0, 2`` on device 3 and ``1`` on device 5
        -> ``[[point 0 on 3, point 2 on 3], [point 1 on 5]]``.
    """
    if not isolate_points:
        return [[shard] for shard in shards]
    lanes = [
        [
            replace(shard, points=(point,), shard_index=0, num_shards=1)
            for point in shard.unit().points
        ]
        for shard in shards
    ]
    return [lane for lane in lanes if lane]


def start_invocation(
    perfdb_dir: str | os.PathLike[str],
    command: Sequence[str],
    *,
    plan: Mapping[str, Any] | None = None,
    image: str | None = None,
) -> int:
    """Store one collect command in the PerfDB of ``perfdb_dir`` and return its id.

    ``plan`` is the complete plan the command executes: collecting it again repeats the
    command. ``image`` names the runtime image the command measures in. The Git commit
    of this SimOpus is stored with it. Pass the id to every :func:`collect` call of the
    command.

    Example:
        ``start_invocation("/data/perfdb", ["simopus", "collector", "--run", "--config",
        "job.yaml"], plan=document)`` -> ``3``
    """
    from simopus.sdk.perfdb import store
    from simopus.sdk.perfdb.engine import configure
    from simopus.sdk.perfdb.initialization import require_perfdb

    configure(require_perfdb(perfdb_dir), writable=True)
    return store.start_invocation(
        command, plan=plan, image=image, source_revision=simopus.__revision__
    )


def run_model(config: CollectConfig, units: Sequence[WorkUnit]) -> str | None:
    """Return the model the run of ``config`` belongs to, or ``None``.

    The work of a plan for one model belongs to that model, the operations no model
    owns included. Otherwise the work belongs to the one model whose Collections it
    reaches, or to none.

    Example:
        A plan for ``deepseek-ai/DeepSeek-R1`` -> ``"deepseek-ai/DeepSeek-R1"``, also
        when it only reaches Collections of the generic CollectionAdapter.
    """
    plan = config.collect_plan
    if plan is not None and len(plan.models) == 1:
        return str(plan.models[0])
    models = {unit.collection_adapter.model for unit in units} - {None}
    return models.pop() if len(models) == 1 else None


def collect(
    config: CollectConfig,
    *,
    isolate: bool = False,
    observer: RunObserver | None = None,
    on_run: Callable[[CollectResult], None] | None = None,
    invocation_id: int | None = None,
) -> list[CollectResult]:
    """Collect the work of ``config`` into one new run; return one result per start of a
    target: one per Collection, and one per launch of a Collection whose task launches
    its target once per group of run points (:meth:`Task.starts`).

    Args:
        isolate: Execute every unit in a worker process of its own, so its GPU context is
            gone when the unit ends. Parallel workers and tasks that isolate their
            kernel sources or run points always run in processes of their own.
        observer: Records more about the run (the CLI records its GPU checks this way).
        on_run: Called with the result of every Collection as soon as it ends.
        invocation_id: The collect command the run belongs to (:func:`start_invocation`).

    The run is ended ``completed`` when every Collection completed and ``failed``
    otherwise; an exception that stops the session is raised after the run has been ended
    ``failed``. A run the caller registered (``config.run_id``) is left running.

    A unit that executes in a worker process has its output written to the standard
    output and standard error of this process and stored in the run. A unit that executes
    in this process writes to those streams itself, and nothing of that is stored. What
    the processes its task starts write (a rank group, a server) is stored in the run
    like the output of a worker, and written to the streams of this process when the
    unit has ended.

    Raises:
        CollectArgumentError: the configuration is refused (:func:`plan_work`), or the
            place of the directory of the new run is taken in the scratch directory;
            the run then ends ``failed`` before a worker starts.
    """
    from simopus.sdk.collector.adapters import catalog
    from simopus.sdk.collector.execution.environment import resolve_gpu_sku
    from simopus.sdk.perfdb import store
    from simopus.sdk.perfdb.engine import configure
    from simopus.sdk.perfdb.initialization import require_perfdb

    # A unit is one start of its target. A task that starts its target once per group of
    # run points (a rank group per launch) gives every group a unit of its own, so the
    # run-level row of a start holds the facts of that start.
    units = [
        replace(unit, points=points)
        for unit in plan_work(config)
        for points in unit.collection.task.starts(unit.points)
    ]
    model = run_model(config, units)
    # What the adapter of the model declares for every worker of the run.
    declared = next(
        (
            adapter.run_environment([unit.label for unit in units])
            for adapter in catalog.all_collection_adapters()
            if model is not None and adapter.model == model
        ),
        {},
    )
    gpu = resolve_gpu_sku(config.gpu)
    database = require_perfdb(config.perfdb_dir)
    configure(database, writable=True)
    owns_run = config.run_id is None
    run_id = (
        store.start_run(gpu, model=model, invocation_id=invocation_id)
        if config.run_id is None
        else config.run_id
    )
    registered = store.run(run_id)
    if registered is None:
        raise CollectArgumentError(f"run {run_id} is not registered in {database}")
    if not owns_run and model is not None:
        # A caller-owned run takes the model before anything is measured, or refuses it.
        store.bind_run_model(run_id, model)
    # Every unit of this call is one start of its target, with a place of its own.
    first = store.allocate_starts(run_id, len(units))
    logger.info("run %d on %s started at %s", run_id, gpu, registered["started_at"])
    results: list[CollectResult] = []
    ended = "failed"
    try:
        if owns_run and os.path.lexists(run_directory(run_id)):
            # The run is new, and the place of its directory is taken: its workers
            # would use whatever caches and files are there. Usually an earlier run of
            # this id left its directory: a run of another PerfDB, or one that this
            # PerfDB no longer holds (it was dropped, or the file was replaced or put
            # back from a copy). A file or a link of the name takes the place too,
            # also a link that leads nowhere. The run that is refused here stays in
            # the PerfDB as a failed one, so the next run has the next id and meets
            # the directory of that id: removing the one that is named is not enough
            # where earlier runs left more.
            raise CollectArgumentError(
                f"{run_directory(run_id)} exists, where the new run {run_id} would "
                "have its directory: its workers would use what is there. An earlier "
                f"run of that id may have left it. Run {run_id} ends failed and keeps "
                "its id, so the next run has the next id. Remove that path and the "
                "directories of the other earlier runs beside it, or empty the "
                "scratch directory, while no collection uses it, or name another "
                "scratch directory (SIMOPUS_SCRATCH_DIR), and collect again"
            )
        for position, unit in enumerate(units, start=first):
            spec = UnitSpec(
                gpu=gpu,
                perfdb_dir=str(database.parent),
                backend=config.backend,
                run_id=run_id,
                collection_adapter=unit.collection_adapter.name,
                collection=unit.collection.name,
                points=unit.points,
                options=config.options,
                environment={**config.environment, **declared},
                framework_build=config.framework_build,
                operator_libs=config.operator_libs,
                shard_index=config.shard_index,
                position=position,
                num_shards=config.num_shards,
            )
            stored_before = sum(store.count_run_rows(run_id).values())
            status = "failed"
            error: BaseException | None = None
            try:
                if observer is not None:
                    observer.started(run_id, unit)
                isolate_points = getattr(unit.collection.task, "isolate_points", False)
                groups = [
                    _lanes(group, isolate_points=isolate_points)
                    for group in _source_groups(spec, config, unit, declared)
                ]
                workers = [
                    worker for group in groups for lane in group for worker in lane
                ]
                if (
                    isolate
                    or isolate_points
                    or len(workers) != 1
                    or workers[0].device is not None
                ):
                    for group in groups:
                        if group:
                            _run_workers(group, config.worker_stagger_sec)
                    # The workers wrote through connections of their own.
                    configure(database, writable=True)
                else:
                    _execute_here(spec)
                run = store.run(run_id)
                if run is None or run["stack_id"] is None:
                    raise RuntimeError(
                        f"{unit.label}: the collector recorded no software stack, so "
                        "the run cannot be completed"
                    )
                status = "completed"
            except BaseException as raised:
                error = raised
            try:
                if observer is not None:
                    observer.finishing(run_id, unit)
            except BaseException as raised:
                # What stopped the Collection is what the caller must see; an observer
                # that fails after it is only logged.
                if error is None:
                    error = raised
                else:
                    logger.error(
                        "%s: the run observer failed after the Collection did: %s: %s",
                        unit.label,
                        type(raised).__name__,
                        raised,
                    )
            result = CollectResult(
                database=database,
                run_id=run_id,
                collection_adapter=unit.collection_adapter.name,
                collection=unit.collection.name,
                status=status if owns_run else "running",
                rows=sum(store.count_run_rows(run_id).values()) - stored_before,
            )
            results.append(result)
            if on_run is not None:
                on_run(result)
            if error is not None:
                raise error
        ended = "completed"
    finally:
        if owns_run:
            store.finish_run(run_id, status=ended)
    return results


__all__ = [
    "RunObserver",
    "UnitSpec",
    "collect",
    "execute_unit",
    "plan_work",
    "run_directory",
    "run_model",
    "start_invocation",
    "worker_environment",
    "worker_name",
]
