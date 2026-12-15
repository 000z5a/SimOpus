"""The work of one call, the steps of several, and their price on a hardware description."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from simopus.sdk.perfdb.system_spec import SystemSpec

# Bytes of one stored element at each precision a hardware description gives a matrix
# rate of. The compute of a call is summed in this order.
ELEMENT_BYTES = {"fp4": 0.5, "fp8": 1, "bf16": 2, "fp32": 4}
_PRECISIONS = {
    "bfloat16": "bf16",
    "fp8": "fp8",
    "fp8_block": "fp8",
    "fp4": "fp4",
    "mxfp4": "fp4",
    "float32": "fp32",
}


def precision(dtype: str) -> str | None:
    """Return the precision a dtype computes in, ``None`` for one without a matrix rate.

    Example:
        ``precision("fp8_block")`` -> ``"fp8"``; ``precision("int8")`` -> ``None``
    """
    return _PRECISIONS.get(dtype)


@dataclass(frozen=True, slots=True)
class Work:
    """The work of one call, which :func:`price` turns into time.

    ``flops`` counts two for each multiply-add of the matrix products the call computes,
    under the precision it computes them in. ``vector_flops`` counts its other
    arithmetic, one for each elementary operation on an element: an add, a multiply,
    a compare, a divide, a square root or an exponential. ``hbm_bytes`` counts every
    tensor the call reads or writes, once, at its stored width. ``link_bytes`` is what
    must enter one GPU over its links in ``collective_calls`` calls. ``host_calls`` is
    the times the call waits for the host. A collective call and a host call are the
    synchronization points of the work: where the GPU waits for data that is not its
    own, of the other GPUs of its group or of the host.

    Example:
        ``Work(flops={"fp8": 2 * 1024 * 2112 * 7168}, hbm_bytes=34144256)``
    """

    flops: Mapping[str, float] = field(default_factory=dict)
    vector_flops: float = 0.0
    hbm_bytes: float = 0.0
    link_bytes: float = 0.0
    collective_calls: int = 0
    host_calls: int = 0


def price(
    work: Work,
    system_spec: SystemSpec,
    *,
    collective_latency_ms: float = 0.0,
    launch_latency_ms: float = 0.0,
) -> tuple[float, dict[str, float]]:
    """Return the time of ``work`` on the GPU ``system_spec`` describes, and its terms.

    The roofline is the larger of the compute, each precision's FLOPs over its matrix
    rate and the vector FLOPs over the vector rate, and of the HBM bytes over the HBM
    rate. The collective is the link bytes over the rate of all the links of one GPU,
    which no GPU receives faster than, plus ``collective_latency_ms`` a call. The
    launch is ``launch_latency_ms`` for each synchronization point of the work:
    everything a GPU does between two of them can be one kernel, and no kernel starts
    before the data it waits for has arrived. The time is the sum of the three, in
    this order: with both latencies 0 it is the bound of the hardware. Times are in
    milliseconds.

    Example:
        ``price(Work(flops={"bf16": 5e12}, hbm_bytes=8e9), spec)`` on MI355X ->
        ``(2.0, {"compute_ms": 2.0, "hbm_ms": 1.0, "roofline_ms": 2.0,
        "collective_ms": 0.0, "launch_ms": 0.0})``
    """
    # Added one after the other: sum() compensates floats from Python 3.12 on, and
    # the result would differ between the Pythons SimOpus runs on.
    compute = 0.0
    for dtype in ELEMENT_BYTES:
        if dtype in work.flops:
            compute += work.flops[dtype] / system_spec.matrix_flops_per_second(dtype)
    if work.vector_flops:
        compute += work.vector_flops / system_spec.vector_flops_per_second
    compute *= 1000
    memory = 1000 * work.hbm_bytes / system_spec.hbm_bandwidth_bytes_per_second
    # A call that crosses no link needs no link in the description.
    link = (
        1000 * work.link_bytes / system_spec.link_bandwidth_bytes_per_second
        if work.link_bytes
        else 0.0
    )
    terms = dict(
        compute_ms=compute,
        hbm_ms=memory,
        roofline_ms=max(compute, memory),
        collective_ms=work.collective_calls * collective_latency_ms + link,
        launch_ms=(work.collective_calls + work.host_calls) * launch_latency_ms,
    )
    return terms["roofline_ms"] + terms["collective_ms"] + terms["launch_ms"], terms


def price_steps(
    steps: Iterable[tuple[str, Work]],
    system_spec: SystemSpec,
    *,
    collective_latency_ms: float = 0.0,
    launch_latency_ms: float = 0.0,
) -> tuple[float, dict[str, Any]]:
    """Return the time of ``steps`` one after the other on the GPU ``system_spec`` describes, and its terms.

    A step is a ``(name, work)``. It needs the result of the step before it, so the
    works of two steps cannot overlap: each step is priced by itself (:func:`price`),
    the rooflines of the steps are added in their order, and so are their collective
    terms and their launch terms. The time is the sum of the three. The terms hold
    the three sums and, under ``steps``, the terms of each step.

    Example:
        ``price_steps([("project", Work(flops={"bf16": 5e12})), ("read",
        Work(hbm_bytes=8e9))], spec)`` on MI355X -> ``(3.0, {"roofline_ms": 3.0,
        "collective_ms": 0.0, "launch_ms": 0.0, "steps": [...]})``; the two works as
        one are priced at 2.0
    """
    roofline = collective = launch = 0.0
    priced = []
    for _, work in steps:
        _, terms = price(
            work,
            system_spec,
            collective_latency_ms=collective_latency_ms,
            launch_latency_ms=launch_latency_ms,
        )
        roofline += terms["roofline_ms"]
        collective += terms["collective_ms"]
        launch += terms["launch_ms"]
        priced.append(terms)
    return roofline + collective + launch, dict(
        roofline_ms=roofline,
        collective_ms=collective,
        launch_ms=launch,
        steps=priced,
    )
