"""Resolve the exact framework build of a collection."""

from __future__ import annotations

import importlib.metadata
from collections.abc import Mapping

from simopus.sdk.perfdb.stack_identity import (
    OPERATOR_LIBRARIES,
    framework_release_version,
)


def _framework_build(value: str) -> str:
    """Check that the exact framework build identifies a release used by planning."""
    if not isinstance(value, str):
        raise ValueError("framework_build must be a framework version string")
    value = value.strip()
    framework_release_version(value)
    return value


def declared_software_versions(
    framework_build: str | None, operator_libs: Mapping[str, str]
) -> tuple[str | None, dict[str, str]]:
    """Read the exact software versions a caller declares for the collection host."""
    if framework_build is not None:
        framework_build = _framework_build(framework_build)
    if not isinstance(operator_libs, Mapping):
        raise ValueError("operator_libs must map library names to versions")
    libraries = {}
    for library, version in operator_libs.items():
        if library not in OPERATOR_LIBRARIES:
            raise ValueError(
                f"operator_libs: unknown library {library!r}; expected one of {', '.join(OPERATOR_LIBRARIES)}"
            )
        if not isinstance(version, str) or not version.strip():
            raise ValueError(
                f"operator_libs: {library} needs a nonempty version string"
            )
        libraries[library] = version.strip()
    return framework_build, libraries


def require_framework_runtime_version(
    backend: str, framework_build: str | None = None
) -> str:
    """Return the declared build or the installed version, without importing GPU modules.

    Raises:
        RuntimeError: no build was supplied and the distribution is not installed.
    """
    if framework_build is not None:
        return _framework_build(framework_build)
    try:
        return importlib.metadata.version(backend)
    except importlib.metadata.PackageNotFoundError as error:
        raise RuntimeError(
            f"Cannot detect installed {backend!r} version. Install it as a Python "
            "distribution or provide its exact build with framework_build "
            "(--framework-build on the command line)."
        ) from error
