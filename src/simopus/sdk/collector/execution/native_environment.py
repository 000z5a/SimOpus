"""The kernel-source binding of one collector worker process.

A native library may read the settings that select a kernel source once, when it is
imported. A worker process that executes one kernel source therefore binds the settings of
that source at its start (:func:`initialize_native_source_environment`), freezes them once
its device and scratch state are in place (:func:`prepare_native_source_environment`) and
keeps them until it ends. Builders select a kernel source through
:func:`native_source_environment`.

Example::

    initialize_native_source_environment("aiter", {"SGLANG_USE_AITER": "1"})
    prepare_native_source_environment()
    with native_source_environment("aiter"):      # the bound source: accepted
        ...
    with native_source_environment("hipblaslt"):  # another source: RuntimeError
        ...
"""

from __future__ import annotations

import os
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace


@dataclass(frozen=True, slots=True)
class _SourceBinding:
    source: str
    requested: dict[str, str]
    effective: dict[str, str] | None = None


_BINDING: _SourceBinding | None = None
_DEVICE_ENVIRONMENT = (
    "HIP_VISIBLE_DEVICES",
    "CUDA_VISIBLE_DEVICES",
    "ROCR_VISIBLE_DEVICES",
)


def validate_native_source_environment(environment: Mapping[str, str]) -> None:
    """Refuse source settings that would change the device placement of the caller.

    Raises:
        ValueError: naming the device variable the settings would change.
    """
    for key in _DEVICE_ENVIRONMENT:
        if key in environment and environment[key] != os.environ.get(key):
            raise ValueError(
                f"Native source environment cannot change device placement: {key}"
            )


def initialize_native_source_environment(
    source: str, environment: dict[str, str]
) -> None:
    """Bind this process to ``source`` and apply its settings; a process binds once.

    Raises:
        RuntimeError: the process is bound already.
        ValueError: the settings would change the device placement.
    """
    global _BINDING
    if _BINDING is not None:
        raise RuntimeError("Native source environment is already bound in this process")
    validate_native_source_environment(environment)
    _BINDING = _SourceBinding(source, dict(environment))
    os.environ.update(environment)


def prepare_native_source_environment() -> None:
    """Freeze the settings of a bound process as they are now.

    The device binding of a worker may have replaced tuning inputs by private copies;
    the settings in effect after it are the ones the process must keep. A process
    without a binding is left as it is.

    Raises:
        RuntimeError: the settings were frozen already.
    """
    global _BINDING
    if _BINDING is None:
        return
    if _BINDING.effective is not None:
        raise RuntimeError("Native source environment was already prepared")
    effective = {key: os.environ[key] for key in _BINDING.requested}
    _BINDING = replace(_BINDING, effective=effective)


def observed_native_source_environment() -> dict[str, str] | None:
    """Return the settings a bound process holds, or ``None`` without a binding.

    Raises:
        RuntimeError: the process environment no longer holds the bound settings.
    """
    if _BINDING is None:
        return None
    expected = _BINDING.requested if _BINDING.effective is None else _BINDING.effective
    observed = {key: os.environ.get(key) for key in expected}
    if observed != expected:
        raise RuntimeError(
            "Native worker backend environment changed during collection"
        )
    return dict(expected)


def requested_native_source_environment() -> dict[str, str] | None:
    """Return the settings a bound process was started with, or ``None``."""
    return None if _BINDING is None else dict(_BINDING.requested)


@contextmanager
def native_source_environment(source: str) -> Iterator[None]:
    """Select the kernel source ``source`` for the duration of the block.

    A bound process accepts its own source only and checks, on entry and on exit, that
    its settings are unchanged. A process without a binding gets the dispatch
    environment of ``source`` until the block ends.

    Raises:
        RuntimeError: the process is bound to another source, is not prepared, or its
            settings changed.
    """
    if _BINDING is None:
        from simopus.sdk.perfdb.dispatch import kernel_source_env

        with kernel_source_env(source):
            yield
        return
    if source != _BINDING.source or _BINDING.effective is None:
        raise RuntimeError(
            f"Native worker is not prepared for kernel_source {source!r}"
        )
    observed_native_source_environment()
    # The dispatch environment is not applied again: that would replace the private
    # copies of tuning inputs by the shared originals.
    yield
    observed_native_source_environment()
