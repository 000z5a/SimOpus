"""The work, scratch and cache directories of SimOpus.

Besides the PerfDB and the results a command names, SimOpus and the software it starts
write in two directories:

- the scratch directory, ``SIMOPUS_SCRATCH_DIR``: what a collection writes while it
  executes and nothing reads once it has ended;
- the cache directory, ``SIMOPUS_CACHE_DIR``: what a later collection or prediction uses
  again, such as compiled binaries and downloaded datasets. Every component keeps its
  files in a subdirectory of its own name.

Without its variable, each is a subdirectory of the work directory, ``SIMOPUS_WORK_DIR``:
``scratch/`` and ``cache/``. Without that variable the work directory is ``work/`` in the
current directory. docs/developer/reference/environment-variables.md lists the variables.
"""

from __future__ import annotations

from pathlib import Path

from simopus.utils.environment import getenv


def _directory(variable: str, default: Path) -> Path:
    given = (getenv(variable, "") or "").strip()
    return (Path(given).expanduser() if given else default).absolute()


def work_dir() -> Path:
    """Return the work directory: ``SIMOPUS_WORK_DIR``, else ``work/`` in the current directory."""
    return _directory("SIMOPUS_WORK_DIR", Path("work"))


def scratch_dir() -> Path:
    """Return the scratch directory: ``SIMOPUS_SCRATCH_DIR``, else ``scratch/`` in the work directory."""
    return _directory("SIMOPUS_SCRATCH_DIR", work_dir() / "scratch")


def cache_dir() -> Path:
    """Return the cache directory: ``SIMOPUS_CACHE_DIR``, else ``cache/`` in the work directory."""
    return _directory("SIMOPUS_CACHE_DIR", work_dir() / "cache")
