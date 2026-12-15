"""Tables every PerfDB has: metadata, the run core and calibration.

**Metadata** supports collection and is all an initialized PerfDB holds:

* :class:`Gpu` - one GPU model and its whole hardware description.

**Performance data** supports prediction. Its root is the run core:

* :class:`Stack` - a software stack that was measured;
* :class:`Invocation` - one collect command: its command line, its complete plan, and
  the image and the SimOpus revision it ran with;
* :class:`Run` - one collection: the GPU it ran on, when, the stack it measured and what
  its worker processes wrote;
* :class:`RunModel` - the model a run collected for;
* :class:`RunGpuCheck` - one GPU check around the Collections of a run;
* :class:`RunWorker` - one worker process of a run: what it executes;
* :class:`Calibration` - parameters a prediction reads by key.

The rows a collection stores hang off its run; their tables are derived from the row classes
in :mod:`simopus.sdk.perfdb.schema.rows`. A run is identified by ``run_id``, which only the
database knows; outside it a run is named by the time it started.
"""

from __future__ import annotations

from typing import Optional

from sqlalchemy import CheckConstraint, ForeignKey, text
from sqlalchemy.orm import Mapped, mapped_column

from simopus.sdk.perfdb.schema.types import Flag, TableBase

STRICT = {"sqlite_strict": True}
KEYED = {"sqlite_strict": True, "sqlite_with_rowid": False}

RUN_STATUSES = ("running", "completed", "failed")


class Gpu(TableBase):
    """One GPU model and its hardware description.

    ``description`` is JSON text with a ``gpu`` and a ``node`` section; which facts a
    description holds is up to its author (the rates of ``intra_node_link`` may be unpublished).
    Read a fact with ``json_extract(description, '$.gpu.matrix_flops_per_second.fp8')``.
    """

    __tablename__ = "gpu"
    __table_args__ = (CheckConstraint("json_valid(description)"), STRICT)

    name: Mapped[str] = mapped_column(primary_key=True, doc="GPU name, e.g. mi355x")
    description: Mapped[str] = mapped_column(doc="hardware description (JSON text)")


class Stack(TableBase):
    """A software stack that was measured. Runs that measured the same stack share a row.

    ``pytorch`` and ``amd_driver`` are NULL where a run could not record them.
    """

    __tablename__ = "stack"
    __table_args__ = (STRICT,)

    stack_id: Mapped[int] = mapped_column(primary_key=True)
    framework: Mapped[str] = mapped_column(doc="serving framework, e.g. sglang")
    framework_build: Mapped[str] = mapped_column(doc="framework build")
    rocm: Mapped[str]
    pytorch: Mapped[Optional[str]]
    aiter: Mapped[str]
    composable_kernel: Mapped[str]
    hipblaslt: Mapped[str]
    rccl: Mapped[str]
    amd_driver: Mapped[Optional[str]]


class Invocation(TableBase):
    """One collect command, kept so that it can be repeated.

    ``command`` is the command line as a JSON list. ``plan`` is the complete plan the
    command executed (JSON text): collecting that plan again repeats the command. The job
    refuses a credential-shaped name among its launch parameters; it reads names, not
    values. ``image`` and ``source_revision`` name what the command ran with: the
    runtime image it measured in, as Docker names it, and the commit of its SimOpus,
    as Git names it. They are NULL where the command could not tell.
    """

    __tablename__ = "invocation"
    __table_args__ = (
        CheckConstraint("json_valid(command)", name="invocation_command"),
        CheckConstraint("plan IS NULL OR json_valid(plan)", name="invocation_plan"),
        STRICT,
    )

    invocation_id: Mapped[int] = mapped_column(primary_key=True)
    started_at: Mapped[str] = mapped_column(doc="UTC, YYYY-MM-DDTHH:MM:SS.ffffffZ")
    command: Mapped[str] = mapped_column(doc="command line (JSON list)")
    plan: Mapped[Optional[str]] = mapped_column(doc="complete plan (JSON text)")
    image: Mapped[Optional[str]] = mapped_column(
        doc="runtime image the command measured in"
    )
    source_revision: Mapped[Optional[str]] = mapped_column(
        doc="Git commit of the SimOpus that ran the command"
    )


class Run(TableBase):
    """One collection. Only completed runs are read.

    ``gpu`` is the GPU the collection ran on. ``started_at`` is the time the run was
    registered; it names the run outside the database. ``ended_at`` is NULL while the run is
    running; ``stack_id`` is NULL until the stack has been probed. ``invocation_id`` is
    the collect command the run belongs to, NULL for a run stored without one.
    ``num_starts`` counts the starts of a target the run has given a place: every start a
    ``collect`` call makes (a Collection, a launch of its rank group) takes the next one,
    so starts of several calls into one run never share a place (``position`` of
    ``server_run`` and ``trace_run``).
    ``stdout`` and ``stderr`` are what the worker processes of the run wrote to standard
    output and to standard error, the lines of a worker under a line
    ``==> <worker name> <==``, and what a rank group or a server wrote that the task of
    a Collection started in the process of the session; they are NULL for a run none of
    these processes wrote in. They are the last columns and are read only by name
    (:func:`simopus.sdk.perfdb.store.run_output`), so no other reader of a run pays for
    them.
    """

    __tablename__ = "run"
    __table_args__ = (
        CheckConstraint(
            "status IN ('running', 'completed', 'failed')", name="run_status"
        ),
        CheckConstraint("(status = 'running') = (ended_at IS NULL)", name="run_ended"),
        CheckConstraint(
            "status <> 'completed' OR stack_id IS NOT NULL", name="run_stack"
        ),
        STRICT,
    )

    run_id: Mapped[int] = mapped_column(primary_key=True)
    gpu: Mapped[str] = mapped_column(ForeignKey("gpu.name"))
    status: Mapped[str]
    started_at: Mapped[str] = mapped_column(doc="UTC, YYYY-MM-DDTHH:MM:SS.ffffffZ")
    ended_at: Mapped[Optional[str]]
    stack_id: Mapped[Optional[int]] = mapped_column(ForeignKey("stack.stack_id"))
    invocation_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("invocation.invocation_id")
    )
    num_starts: Mapped[int] = mapped_column(
        default=0,
        server_default=text("0"),
        doc="starts of a target given a place so far",
    )
    stdout: Mapped[Optional[str]] = mapped_column(
        deferred=True, doc="standard output of the worker processes"
    )
    stderr: Mapped[Optional[str]] = mapped_column(
        deferred=True, doc="standard error of the worker processes"
    )


class RunModel(TableBase):
    """The model a run collected for: every row of the run belongs to it.

    A run is bound to its model before anything is measured (``store.bind_run_model``),
    or by the first row of a model-specific Collection it stores.
    """

    __tablename__ = "run_model"
    __table_args__ = (STRICT,)

    run_id: Mapped[int] = mapped_column(ForeignKey("run.run_id"), primary_key=True)
    model_path: Mapped[str] = mapped_column(doc="HuggingFace repo id")


class RunGpuCheck(TableBase):
    """One GPU check of a run: what the check command showed around a Collection.

    ``position`` is the place of the check among the checks of its run. A run of one
    collect command is checked before its first Collection and after every Collection:
    check ``p`` precedes the start with position ``p`` of the run, and the last check
    follows the last Collection. ``command`` is the command line as a JSON list and
    ``output`` what the command wrote, to standard output and standard error together.
    ``exit_status`` is NULL when the command could not be started. ``num_gpus`` and
    ``gpus_idle`` (no process used a GPU) are NULL when the command failed or its output
    could not be read; ``error`` says why the command could not be started or its output
    not read.
    """

    __tablename__ = "run_gpu_check"
    __table_args__ = (
        CheckConstraint("json_valid(command)", name="run_gpu_check_command"),
        CheckConstraint("gpus_idle IN (0, 1)", name="run_gpu_check_gpus_idle"),
        CheckConstraint(
            "(num_gpus IS NULL) = (gpus_idle IS NULL)", name="run_gpu_check_observed"
        ),
        STRICT,
    )

    run_id: Mapped[int] = mapped_column(ForeignKey("run.run_id"), primary_key=True)
    position: Mapped[int] = mapped_column(primary_key=True)
    command: Mapped[str] = mapped_column(doc="command line (JSON list)")
    exit_status: Mapped[Optional[int]]
    num_gpus: Mapped[Optional[int]]
    gpus_idle: Mapped[Optional[bool]] = mapped_column(Flag)
    error: Mapped[Optional[str]]
    output: Mapped[str] = mapped_column(doc="what the command wrote")


class RunWorker(TableBase):
    """One worker process of a run: the unit specification it executes.

    ``position`` is the place of the worker among the workers of its run, in the order
    the collect session starts them. The rows of the workers that run together are
    stored before the first of them starts, so a row does not say that its worker
    started. ``spec`` is what the worker executes, as JSON: the GPU, the PerfDB directory,
    the framework and the run, the CollectionAdapter and the Collection, the run points
    of the Collection (of one kernel source, for a worker bound to it) with their inputs,
    the options of the job and the environment the collection adds, the shard and the
    device of the worker, the kernel source it is bound to with the environment that
    selects it, and the place of this start of the target in the run (``position`` of
    ``server_run`` and ``trace_run``). The session gives the worker the same
    specification on standard input: no file holds it. A Collection that executes in
    the process of the session has no row.
    """

    __tablename__ = "run_worker"
    __table_args__ = (
        CheckConstraint("json_valid(spec)", name="run_worker_spec"),
        STRICT,
    )

    run_id: Mapped[int] = mapped_column(ForeignKey("run.run_id"), primary_key=True)
    position: Mapped[int] = mapped_column(primary_key=True)
    spec: Mapped[str] = mapped_column(doc="unit specification (JSON text)")


class Calibration(TableBase):
    """Parameters a prediction reads by name.

    The code that writes an entry and the code that reads it agree on the name and on the
    content of ``value`` (JSON text); the database knows neither.
    """

    __tablename__ = "calibration"
    __table_args__ = (CheckConstraint("json_valid(value)"), STRICT)

    name: Mapped[str] = mapped_column(primary_key=True)
    value: Mapped[str] = mapped_column(doc="JSON text")


__all__ = [
    "RUN_STATUSES",
    "Calibration",
    "Gpu",
    "Invocation",
    "Run",
    "RunGpuCheck",
    "RunModel",
    "RunWorker",
    "Stack",
]
