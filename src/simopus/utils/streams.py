"""The standard streams of a process, which its caller may have closed or left unread.

A long-running command does not give up its work because a report cannot be written: a
stream the process does not have (``None``), a closed one and a pipe nobody reads any more
take nothing, and the process goes on.
"""

from __future__ import annotations

import contextlib
import fcntl
import io
import os
import select
import subprocess
import sys
from typing import Any, TextIO


def write_text(stream: TextIO | None, text: str) -> None:
    """Write ``text`` to ``stream``, which may take nothing.

    A character the stream cannot encode is written as its escape. An object that stands
    in for a stream needs ``write`` only, as it does for ``print``.

    Example:
        ``write_text(sys.stderr, "run_id=7 generic/gemm\\n")``
    """
    if stream is None:
        return
    try:
        encoding = getattr(stream, "encoding", None) or "utf-8"
        stream.write(text.encode(encoding, "backslashreplace").decode(encoding))
        _flush(stream)
    except BrokenPipeError:
        _silence(stream)
    except (OSError, ValueError):
        pass


def flush_standard_streams() -> None:
    """Write out what this process still holds for standard output and standard error.

    What a process started next writes to the same streams then follows it.
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            _flush(stream)
        except BrokenPipeError:
            _silence(stream)
        except (OSError, ValueError):
            pass


def inherited_streams() -> dict[str, int | None]:
    """Return ``stdout`` and ``stderr`` for a process that writes to the streams of this one.

    What this process holds for the two streams is written out first, so that what the
    other process writes follows it. The other process gets descriptors 1 and 2 of this
    one, whatever object stands for ``sys.stdout`` and ``sys.stderr``. It gets the null
    device where it would fail on its first line: in place of a stream this process
    does not have, and of a descriptor that takes nothing (a closed one, one opened to
    read, a pipe nobody reads any more).

    Example:
        ``subprocess.run(command, **inherited_streams())``
    """
    flush_standard_streams()
    return {
        name: subprocess.DEVNULL
        if getattr(sys, name) is None or _takes_nothing(descriptor)
        else None
        for name, descriptor in (("stdout", 1), ("stderr", 2))
    }


def write_whole_lines() -> None:
    """Let this process write a line of standard output or standard error in one piece.

    Several processes of a collection write to the same two streams. A process that
    writes a line when it is complete keeps it whole among theirs, holds no complete line
    back and loses none when it is killed. Otherwise Python writes standard output in
    blocks, and with ``PYTHONUNBUFFERED`` both streams in the pieces of a ``print``.

    One kind of line stays two pieces. ``print`` writes its line end after its text, and
    Python writes out a text that holds a line end at once: the last line of a ``print``
    of several lines is written before its line end, and what another process writes in
    between follows it on the same line. The same holds for a printed line of 8192 bytes
    or more (131072 with the default buffering of Python 3.14) and, up to Python 3.12,
    for the last line of a message of several lines of an uncaught exception. A log
    record is one piece. The streams of a worker are pipes, which keep a piece whole up
    to 4096 bytes: what another process writes can come inside a longer one.
    """
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(line_buffering=True, write_through=False)


def _flush(stream: Any) -> None:
    flush = getattr(stream, "flush", None)
    if flush is not None:
        flush()


def _silence(stream: Any) -> None:
    """Point the file of ``stream``, a pipe nobody reads any more, at the null device.

    The stream still holds the text it could not write. The interpreter writes that text
    out again when the process ends and, when it cannot, ends with status 120 in place
    of the status of the work. The null device takes it, and what is written later.
    """
    with contextlib.suppress(AttributeError, OSError, ValueError):
        with open(os.devnull, "wb") as null:
            os.dup2(null.fileno(), stream.fileno())


def _takes_nothing(descriptor: int) -> bool:
    """Whether ``descriptor`` is closed, opened to read or a pipe nobody reads any more.

    SQLite opens the null device to read on a free descriptor below 3.
    """
    try:
        if fcntl.fcntl(descriptor, fcntl.F_GETFL) & os.O_ACCMODE == os.O_RDONLY:
            return True
    except OSError:
        return True
    poller = select.poll()
    poller.register(descriptor, 0)
    return any(event & select.POLLERR for _descriptor, event in poller.poll(0))


__all__ = [
    "flush_standard_streams",
    "inherited_streams",
    "write_text",
    "write_whole_lines",
]
