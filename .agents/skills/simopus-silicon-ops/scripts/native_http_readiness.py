"""Owned, unmeasured native HTTP cache reset; see this directory's README.md.

The caller must bind the native deferred-flush API and own the service/phase.
This helper neither launches work nor establishes performance qualification.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import time
import urllib.error
import urllib.request

_REPLY_LIMIT = 16 * 1024**2


def _persist(stream, result):
    payload = (json.dumps(result, indent=2) + "\n").encode()
    offset = 0
    while offset < len(payload):
        n = stream.write(payload[offset:])
        if not n:
            raise OSError("Could not persist native readiness evidence")
        offset += n
    os.fsync(stream.fileno())


def flush_cache_when_idle(
    port: int,
    receipt: str | Path,
    *,
    native_timeout_seconds: float = 60,
    client_timeout_seconds: float = 75,
    opener=None,
):
    """Wait through the source-supported native idle protocol, then verify reset.

    Reserve a new receipt before sending HTTP. Preserve native HTTP errors and
    their bodies; there is no client-side retry or forced reset of busy work.
    """
    if type(port) is not int or not 0 < port < 65536:
        raise ValueError("Expected an explicit loopback service port")
    for value in (native_timeout_seconds, client_timeout_seconds):
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError("Expected finite positive readiness deadlines")
    if client_timeout_seconds <= native_timeout_seconds:
        raise ValueError("HTTP deadline must exceed the native idle deadline")
    path = f"/flush_cache?timeout={native_timeout_seconds:g}"
    request = urllib.request.Request(f"http://127.0.0.1:{port}{path}", method="POST")
    transport = opener if opener is not None else urllib.request.urlopen
    started = time.time_ns()
    elapsed_start = time.monotonic_ns()
    common = dict(
        started_ns=started,
        service_port=port,
        native_timeout_seconds=native_timeout_seconds,
        client_timeout_seconds=client_timeout_seconds,
        native_request_path=path,
    )
    # Unbuffered output keeps an evidence-write failure from masking a native
    # HTTP error later through a buffered close. Existing evidence is untouched.
    with Path(receipt).open("xb", buffering=0) as stream:
        try:
            with transport(request, timeout=client_timeout_seconds) as response:
                result = dict(
                    status=response.status,
                    body=response.read(_REPLY_LIMIT).decode(errors="replace"),
                )
        except Exception as error:
            body = ""
            body_error = None
            if isinstance(error, urllib.error.HTTPError):
                try:
                    body = error.read(_REPLY_LIMIT).decode(errors="replace")
                except Exception as read_error:
                    body = None
                    body_error = repr(read_error)
            result = dict(
                status=error.code
                if isinstance(error, urllib.error.HTTPError)
                else None,
                body=body,
                response_body_read_error=body_error,
                error=repr(error),
                **common,
                ended_ns=time.time_ns(),
                elapsed_ms=(time.monotonic_ns() - elapsed_start) / 1e6,
                native_idle_reset_confirmed=False,
            )
            try:
                _persist(stream, result)
            except Exception as evidence_error:
                error.evidence_persistence_error = repr(evidence_error)
                if hasattr(error, "add_note"):
                    error.add_note(
                        f"Readiness evidence write failed: {evidence_error!r}"
                    )
            raise
        confirmed = result["status"] == 200 and result["body"].startswith(
            "Cache flushed."
        )
        result.update(
            **common,
            ended_ns=time.time_ns(),
            elapsed_ms=(time.monotonic_ns() - elapsed_start) / 1e6,
            native_idle_reset_confirmed=confirmed,
        )
        _persist(stream, result)
    if not confirmed:
        raise ValueError("Native cache flush did not establish an idle reset")
    return result
