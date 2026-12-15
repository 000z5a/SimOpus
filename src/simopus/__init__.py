"""SimOpus: AMD ROCm LLM performance prediction SDK."""

from simopus.schema import ErrorPayload, SimOpusError
from simopus.source_revision import build_version, resolve_source_revision

# Code that no build made has the version written here: `version` of pyproject.toml,
# the number of the next release, then `.dev`. A build gives the package it makes a
# version of its own: "Version" in docs/user/reference/cli.md.
__version__ = build_version() or "0.1.0.dev"
__revision__ = resolve_source_revision()

__all__ = [
    "__revision__",
    "__version__",
    "ErrorPayload",
    "resolve_source_revision",
    "SimOpusError",
]
