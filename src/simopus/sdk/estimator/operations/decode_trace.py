"""Optional decode-phase predict tracing (GEMM / attention / all-reduce row picks)."""

from __future__ import annotations

import logging
from typing import Literal

from simopus.utils.environment import getenv

TRACE_ENV = "SIMOPUS_ESTIMATOR_DECODE_TRACE"
# The documented logger name; it predates this module's current path and stays stable.
logger = logging.getLogger("simopus.sdk.log.diagnostics.decode_trace")

DecodeTraceStyle = Literal["off", "full"]

_off_vals = frozenset(("", "0", "false", "no", "off"))
_full_vals = frozenset(("1", "true", "yes", "on", "full", "all", "verbose"))


def decode_trace_style() -> DecodeTraceStyle:
    """
    ``SIMOPUS_ESTIMATOR_DECODE_TRACE``:

    - **off** — unset / false / ``0``
    - **full** — ``1``, ``true``, ``full``, …: log every decode GEMM / all-reduce / attention pick
    """
    raw = getenv(TRACE_ENV, "").strip().lower()
    if raw in _off_vals:
        return "off"
    if raw in _full_vals:
        return "full"
    return "off"


def is_enabled() -> bool:
    return decode_trace_style() != "off"


def is_full_trace() -> bool:
    return decode_trace_style() == "full"


def line(msg: str, *args: object) -> None:
    if is_full_trace():
        logger.info(msg, *args)
