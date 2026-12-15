"""Stop a process that SimOpus started, with the processes that process started.

A program that starts another one as a process group of its own
(``subprocess.Popen(..., start_new_session=True)``) can stop the whole group: a signal
sent to the group reaches the process and every process it started that did not leave
the group, also those that outlived it.
"""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
from typing import Any


def stop(process: subprocess.Popen[Any], grace: float) -> None:
    """Stop the process group that ``process`` leads: SIGTERM, then SIGKILL.

    ``process`` gets ``grace`` seconds to end after SIGTERM. Then the group is killed,
    whether ``process`` has ended or not: the processes that outlived it are in its
    group. An interrupt of the wait kills the group too. A process that is still there
    ``grace`` seconds after the kill is left to the kernel.

    Example:
        ``stop(subprocess.Popen(command, start_new_session=True), grace=20)``
    """
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=grace)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        pass
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
    with contextlib.suppress(subprocess.TimeoutExpired):
        process.wait(timeout=grace)


__all__ = ["stop"]
