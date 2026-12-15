"""Read SimOpus environment variables.

SimOpus names its variables ``SIMOPUS_<MODULE>_<NAME>``, after the module they belong to,
and the directories every module shares ``SIMOPUS_<NAME>_DIR``
(:mod:`simopus.utils.directories`); docs/developer/reference/environment-variables.md
lists them. Product code reads them through :func:`getenv`.
"""

import os

PREFIX = "SIMOPUS_"


def getenv(name: str, default=None):
    """Read one ``SIMOPUS_*`` variable."""
    if not name.startswith(PREFIX):
        raise ValueError(f"SimOpus environment variables start with {PREFIX}: {name}")
    return os.environ.get(name, default)
