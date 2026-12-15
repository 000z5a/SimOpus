"""Worker process of a collection session: execute one work unit into its run.

The session starts ``python -m simopus.sdk.collector.worker <process id of the session>``
and gives it a unit specification (:class:`simopus.sdk.collector.session.UnitSpec`) as
JSON on standard input, a pipe. The run holds the same specification as a row of
``run_worker``. The process id is optional: a worker that is started without it executes
its specification whatever its parent is.
The worker is one runtime instance: one CollectionAdapter with one of its Collections, so
one model, one task and one timer. What it writes to standard output and standard error
is the output the session stores with the run: its own messages are log lines on standard
error, and standard output holds what the target prints. It writes a line when the line
is complete, as the processes its task starts do: they write to the same two streams.
A worker that executes one kernel source binds the settings that select the source before
anything else: a native library may read them once on import. Every worker then takes its
private directory in the scratch directory and names the cache directories of the software
it runs (:func:`simopus.sdk.collector.execution.parallel.worker_directories`), and a
worker that the specification gives a device selects it with Torch, all before importing
the native adapter.

A worker that is told to end (SIGTERM) ends as one that is interrupted: its task stops
the target on the way out. The session tells it so when it ends its workers. On Linux
the kernel does when the session has ended without doing it, however it ended. The
kernel tells of an end that follows the request of the worker: a worker that was given
the process id of its session and whose session had ended before finds another process
as its parent, and ends before it reads its specification. On another system a worker
asks for nothing and compares nothing.
"""

from __future__ import annotations

import ctypes
import json
import logging
import os
import signal
import sys
from dataclasses import replace
from types import FrameType

# The prctl option that names the signal a process gets when its parent has ended.
_PR_SET_PDEATHSIG = 1


def _interrupt(_number: int, _frame: FrameType | None) -> None:
    """End the worker as an interrupt does; its task stops the target on the way out."""
    # The task is stopping its target from here on: nothing interrupts that.
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    raise KeyboardInterrupt


def main(session: int | None = None) -> int:
    """Execute the unit specification on standard input; return the exit status of the
    worker.

    ``session`` is the process that started this worker, when the worker was given it:
    on Linux the worker then executes nothing unless that process is its parent.
    """
    signal.signal(signal.SIGTERM, _interrupt)
    signal.signal(signal.SIGINT, _interrupt)
    if sys.platform == "linux":
        # A session that is killed stops no worker. The kernel tells this one to end.
        ctypes.CDLL(None).prctl(_PR_SET_PDEATHSIG, signal.SIGTERM)
        # The kernel tells of an end from here on. A session that had ended before left
        # this worker to another process, and nothing would end it.
        if session is not None and os.getppid() != session:
            from simopus.utils.streams import write_text

            write_text(
                sys.stderr,
                f"the session of this worker, process {session}, is not its parent: "
                "the worker executes nothing\n",
            )
            return 1

    from simopus.utils.streams import write_whole_lines

    write_whole_lines()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    from simopus.sdk.collector.session import UnitSpec, execute_unit, run_directory

    from simopus.sdk.collector.execution.native_environment import (
        initialize_native_source_environment,
        prepare_native_source_environment,
    )
    from simopus.sdk.collector.execution.parallel import (
        apply_parallel_worker_env,
        without_directories,
        worker_directories,
    )

    spec = UnitSpec.from_dict(json.load(sys.stdin))
    if spec.kernel_source is not None:
        initialize_native_source_environment(
            spec.kernel_source, without_directories(spec.source_environment)
        )
    private = worker_directories(
        run=run_directory(spec.run_id), worker_id=spec.shard_index
    )
    if spec.device is not None:
        apply_parallel_worker_env(private)
        import torch

        torch.cuda.set_device(spec.device)
    # The device binding may have replaced tuning inputs by private copies; the settings
    # as they are now are the ones the worker must still hold when it ends.
    prepare_native_source_environment()
    # The task adds the environment of the collection to the processes it starts, which
    # keep the directories of this worker.
    rows = execute_unit(
        replace(spec, environment=without_directories(spec.environment))
    )
    logging.getLogger("simopus.collector").info(
        "%s/%s: stored %d row(s) in run %d",
        spec.collection_adapter,
        spec.collection,
        rows,
        spec.run_id,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(int(sys.argv[1]) if len(sys.argv) > 1 else None))
