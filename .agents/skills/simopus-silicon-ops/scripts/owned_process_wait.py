"""Guarded wait for an already-owned child; see this directory's README.

This helper neither spawns nor signals a process. The caller owns identity,
cleanup, error retention and any measurement qualification decision.
"""

from dataclasses import dataclass
import math
import subprocess
from time import monotonic


@dataclass(frozen=True)
class GuardedExit:
    returncode: int
    guard_error_after_exit: Exception | None = None


def _positive_duration(value):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError("wait durations must be finite positive numbers")
    return value


def wait_with_guard(process, *, timeout, guard, poll_interval=3.0):
    """Keep exit status separate from a guard failure racing with child exit.

    A guard error while the child is live propagates unchanged. If the child
    has exited by the second poll, return its actual code and the original
    error together. Callers must retain and assess that error; this result
    never supplies isolation or timing qualification. BaseException subclasses
    such as KeyboardInterrupt always propagate.
    """
    timeout = _positive_duration(timeout)
    poll_interval = _positive_duration(poll_interval)
    if not callable(guard):
        raise TypeError("a callable ownership guard is required")
    deadline = monotonic() + timeout
    while True:
        code = process.poll()
        if code is not None:
            return GuardedExit(code)
        try:
            guard()
        except Exception as error:
            code = process.poll()
            if code is None:
                raise
            return GuardedExit(code, error)
        code = process.poll()
        if code is not None:
            return GuardedExit(code)
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise subprocess.TimeoutExpired(process.args, timeout)
        try:
            return GuardedExit(process.wait(timeout=min(poll_interval, remaining)))
        except subprocess.TimeoutExpired:
            continue
