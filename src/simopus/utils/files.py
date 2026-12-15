"""Bounded original-file reads shared by metadata and explicit asset loaders."""

from __future__ import annotations

import json
from typing import Any, Mapping

import os
import stat
from pathlib import Path


def read_bounded_regular_file(
    path: str | Path, max_bytes: int, *, label: str = "asset"
) -> bytes:
    """Read the opened file's size plus one sentinel, retaining path identity.

    Callers own path containment. The ceiling is an admission
    limit, not a requested allocation. No-follow and nonblocking flags protect
    the handle where supported; lstat/fstat joins apply on every platform.
    """
    if type(max_bytes) is not int or max_bytes < 0:
        raise ValueError("file read ceiling must be a nonnegative integer")
    path = Path(path)
    parent = path.parent
    before = parent.lstat()
    if not stat.S_ISDIR(before.st_mode):
        raise ValueError(f"{label} directory must be a real directory")
    flags = (
        os.O_RDONLY
        | getattr(os, "O_BINARY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
    )
    fd = os.open(path, flags)
    with os.fdopen(fd, "rb") as stream:
        opened = os.fstat(stream.fileno())
        current = path.lstat()
        if not stat.S_ISREG(opened.st_mode) or not stat.S_ISREG(current.st_mode):
            raise ValueError(f"{label} is not a regular file")
        if (opened.st_dev, opened.st_ino) != (current.st_dev, current.st_ino):
            raise ValueError(f"{label} was replaced while it was opened")
        if opened.st_size > max_bytes:
            raise ValueError(
                f"{label} holds {opened.st_size} bytes; at most {max_bytes} are read"
            )
        raw = stream.read(opened.st_size + 1)
        after = parent.lstat()
        final = path.lstat()
        if (
            (before.st_dev, before.st_ino) != (after.st_dev, after.st_ino)
            or not stat.S_ISDIR(after.st_mode)
            or not stat.S_ISREG(final.st_mode)
            or (opened.st_dev, opened.st_ino) != (final.st_dev, final.st_ino)
            or len(raw) != opened.st_size
            or final.st_size != opened.st_size
        ):
            raise ValueError(f"{label} path changed while its bytes were retained")
    return raw


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    temporary.replace(path)
