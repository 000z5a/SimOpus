"""Capture the software stack a run measures.

The stack is probed before measuring and recorded on the run in the PerfDB (table
``stack``).

The measurement process supplies its observed or declared operator-library versions.
"""

from __future__ import annotations

import logging

from simopus.sdk.perfdb.stack_identity import (
    missing_operator_lib_fields,
)

from simopus.sdk.perfdb.schema import UNRECORDED
from simopus.sdk.perfdb.store import STACK_FIELDS

logger = logging.getLogger(__name__)

# Columns of ``stack`` that may be empty.
_OPTIONAL = ("pytorch", "amd_driver")


def probe_stack(
    *,
    framework: str,
    framework_build: str | None = None,
    operator_libs: dict[str, str] | None = None,
) -> dict[str, str | None]:
    """Describe the software stack a run measures: one value per column of ``stack``.

    ``framework`` is the serving framework and ``framework_build`` its build.
    Operator-library versions come from ``operator_libs``. A version that is not known is
    ``"unrecorded"``; ``pytorch`` and ``amd_driver``, which the table may leave empty,
    are ``None``.

    Example:
        ``probe_stack(framework="sglang", framework_build="0.5.22.dev1+g2815eed",
        operator_libs={"rocm": "7.2.0"})`` -> ``{"framework": "sglang",
        "framework_build": "0.5.22.dev1+g2815eed", "rocm": "7.2.0", "pytorch": None,
        "aiter": "unrecorded", ...}``
    """
    libs = operator_libs or {}
    _warn_on_incomplete_operator_libs(libs)
    known = {**libs, "framework": framework, "framework_build": framework_build}
    return {
        name: str(known[name])
        if known.get(name)
        else (None if name in _OPTIONAL else UNRECORDED)
        for name in STACK_FIELDS
    }


def _warn_on_incomplete_operator_libs(libs: dict[str, str]) -> None:
    """Warn when a run would record no usable operator stack.

    Missing versions do not fail collection, but they leave the run's measurements without
    the operator-library versions they were taken on.
    """
    missing = missing_operator_lib_fields(libs)
    if not missing:
        return
    logger.warning(
        "operator_libs is missing %s. The run will not record the complete "
        "operator stack it was measured on. Supply the version in operator_libs "
        "for a library that cannot be identified.",
        ", ".join(missing),
    )
