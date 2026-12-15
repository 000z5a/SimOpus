"""Request cases and reduction of the Collections that time modules inside a server.

DeepSeek V4-Pro and Qwen3.8-Flash-Next time the modules of every decoder layer inside
the real SGLang server (:class:`~simopus.sdk.collector.tasks.server.ServerTask` with
the ``profiler`` timer). What their Collections share is here; which modules they time,
how the server is started, the request case of a work item, the passes and which layers
a work item covers belong to each model.

What a run point is
    One request case: ``batch_size`` prompts of ``input_len`` equal tokens. Several plan
    work items are realized by the same case (the attention and the MoE of every layer
    run in the same forward), so the run point lists the work items it serves under
    ``serves``, each with its operation, its normalized shape and the region template
    its samples carry.

What the samples of a run point are
    One sample per rank, per layer module and per forward of the profiled requests. The
    profile covers every forward between ``/start_profile`` and ``/stop_profile``. The
    pass of a Collection decides whether an execution of the case precedes the profile:
    none for DeepSeek V4-Pro (0 warmups, 1 repetition), one for Qwen3.8-Flash-Next (1 and
    1). Within one execution the first forwards of the case lead:

    * a prefill case (``output_len`` 1) sends its batch twice, with different tokens. The
      forwards of the first batch lead; those of the second follow, one per prefill
      chunk;
    * a decode case (``output_len`` 2) sends its batch once. The prefill of its prefix
      leads and its single decode forward comes last.

    ``profile_stages`` names the stage the work items of the case are about (``EXTEND``
    or ``DECODE``). It is passed to the server's profiler, which in SGLang 0.5.22 records
    every forward whatever the stage list says. The repetition of a sample is the
    position of that forward among the occurrences of its region.

What a row is
    One row per served work item (:func:`layer_rows`), read from the trace of TP rank 0:
    the first occurrence of every layer module is left out, and the row is the median
    duration of all the others, over the layers the work item covers.
"""

from __future__ import annotations

import json
import statistics
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

from simopus.sdk.collector.adapters.base import CollectionError, WorkItem
from simopus.sdk.collector.records import RunPoint, Sample
from simopus.sdk.collector.reduce import Collected, ReductionError

ATTENTION_REGION = "attention_{layer}"
MOE_REGION = "moe_{layer}"

# Prompts are one token repeated. Every request body of every run point uses a token of
# its own, so the server's prefix cache holds no prefix of a prompt before it is sent.
FIRST_TOKEN = 100
TOKENS_PER_POINT = 16

# ``(phase, batch_size, input_len)`` of a request case.
Case = tuple[str, int, int]


def server_phase(op: str) -> str:
    """Return the phase of a server-module operation.

    Example:
        ``server_phase("dsv4_c4_prefill_module")`` -> ``"prefill"``;
        ``server_phase("dsv4_moe_decode_module")`` -> ``"decode"``
    """
    if op.endswith("_prefill_module"):
        return "prefill"
    if op.endswith("_decode_module"):
        return "decode"
    raise CollectionError(f"{op!r} is not a server-module operation")


def is_moe(item: WorkItem) -> bool:
    """Return whether a work item is a MoE: its shape counts tokens, not requests."""
    return "batch_size" not in item.shape


def integer(item: WorkItem, field: str, *, minimum: int = 1) -> int:
    """Return an integer field of a work item's shape.

    Raises:
        CollectionError: the field is missing, not an integer or below ``minimum``.
    """
    value = item.shape.get(field)
    if type(value) is not int or value < minimum:
        raise CollectionError(
            f"{item.op}: {field} must be an integer >= {minimum}, got {value!r}"
        )
    return value


def served_entry(item: WorkItem, served: Mapping[str, Any]) -> dict[str, Any]:
    """Return what a run point records about one work item it serves.

    ``served`` holds what the server realizes; a work item that asks for another value
    of one of its fields cannot be served.

    Raises:
        CollectionError: the server does not realize what the work item asks for.
    """
    for field, realized in served.items():
        if field in item.shape and item.shape[field] != realized:
            raise CollectionError(
                f"{item.op}: the server realizes {field}={realized!r}; the work item "
                f"asks for {item.shape[field]!r}"
            )
    shape = dict(item.shape)
    if item.kernel_source is not None:
        shape.setdefault("kernel_source", item.kernel_source)
    return {
        "op": item.op,
        "region": MOE_REGION if is_moe(item) else ATTENTION_REGION,
        "shape": shape,
    }


def server_layout(served: Mapping[str, Any], *, moe_ep_size: int) -> dict[str, Any]:
    """Return the parallel layout of a server as the ``ServerArgs`` fields SGLang reports.

    ``served`` holds the ``tp_size`` and ``attention_dp_size`` the server realizes, as the
    work items name them, and ``moe_ep_size`` its expert parallelism. SGLang's
    ``tp_size`` counts every rank. The server is one replica and one pipeline stage on
    one node, with no context parallelism and no MoE data parallelism.

    Example:
        ``server_layout({"tp_size": 8, "attention_dp_size": 1}, moe_ep_size=8)`` ->
        ``{"nnodes": 1, "tp_size": 8, "dp_size": 1, "pp_size": 1, "attn_dp_size": 1,
        "attn_cp_size": 1, "dcp_size": 1, "ep_size": 8, "moe_dp_size": 1}``
    """
    return {
        "nnodes": 1,
        "tp_size": served["tp_size"] * served["attention_dp_size"],
        "dp_size": 1,
        "pp_size": 1,
        "attn_dp_size": served["attention_dp_size"],
        "attn_cp_size": 1,
        "dcp_size": 1,
        "ep_size": moe_ep_size,
        "moe_dp_size": 1,
    }


def moe_case(item: WorkItem) -> Case:
    """Return the request case of a MoE work item on its own.

    Alone, a MoE shape is one prompt of its tokens (prefill) or as many decoding requests
    as it has tokens (decode).
    """
    phase = server_phase(item.op)
    tokens = integer(item, "num_tokens")
    return (phase, 1, tokens) if phase == "prefill" else (phase, tokens, 1)


def case_inputs(
    case: Case, serves: Iterable[Mapping[str, Any]], position: int
) -> dict[str, Any]:
    """Return the inputs of the run point of one request case, at ``position``."""
    phase, batch_size, input_len = case
    unique = {json.dumps(entry, sort_keys=True): entry for entry in serves}
    return {
        "phase": phase,
        "batch_size": batch_size,
        "input_len": input_len,
        # A prefill request ends with its prefill; a decode request decodes once.
        "output_len": 1 if phase == "prefill" else 2,
        "profile_stages": ["EXTEND"] if phase == "prefill" else ["DECODE"],
        "token_id": FIRST_TOKEN + TOKENS_PER_POINT * position,
        "serves": [unique[key] for key in sorted(unique)],
    }


def request_cases(
    items: Iterable[WorkItem],
    *,
    entry: Callable[[WorkItem], dict[str, Any]],
    case: Callable[[WorkItem], Case],
) -> tuple[RunPoint, ...]:
    """Turn server-module work items into request cases, one run point per case.

    ``entry(item)`` is what a run point records about an item it serves and ``case(item)``
    the request case of an attention item. Attention items of one case share it. A MoE
    item joins the smallest attention case of its phase that processes its token count
    (``batch_size * input_len`` tokens in a prefill, ``batch_size`` tokens in a decode
    step); without one it gets a case of its own (:func:`moe_case`). Cases are ordered by
    phase (prefill first), batch size and prompt length.

    Raises:
        CollectionError: a work item cannot be served by the server of the Collection.
    """
    cases: dict[Case, list[dict[str, Any]]] = {}
    pending: list[WorkItem] = []
    for item in items:
        if is_moe(item):
            pending.append(item)
        else:
            cases.setdefault(case(item), []).append(entry(item))
    for item in pending:
        phase, tokens = server_phase(item.op), integer(item, "num_tokens")
        matching = [
            found
            for found in cases
            if found[0] == phase
            and found[1] * (found[2] if phase == "prefill" else 1) == tokens
        ]
        joined = min(matching, key=lambda found: found[1:]) if matching else None
        cases.setdefault(joined or moe_case(item), []).append(entry(item))
    ordered = sorted(cases, key=lambda found: (found[0] != "prefill", *found[1:]))
    return tuple(
        RunPoint(index=index, op=None, inputs=case_inputs(found, cases[found], index))
        for index, found in enumerate(ordered)
    )


def server_requests(inputs: Mapping[str, Any], index: int) -> list[dict[str, Any]]:
    """Return the ``/generate`` bodies of execution ``index`` of a server run point.

    One body holds the whole batch: SGLang hands a batch of token-id prompts to its
    scheduler as one message, so its requests are scheduled together. A prefill case
    (``phase`` ``"prefill"``) sends its batch twice: a prefill has no forward after it,
    so the first batch is the warm-up of the second. The token differs for every body,
    or the prefix cache would answer a repeated prompt without running its prefill.
    ``ignore_eos`` keeps a decode request decoding when the model happens to emit
    its end token first.

    Example:
        ``server_requests({"phase": "decode", "batch_size": 2, "input_len": 3,
        "output_len": 2, "token_id": 100}, 1)`` -> ``[{"input_ids": [[101, 101, 101],
        [101, 101, 101]], "sampling_params": {"max_new_tokens": 2, "temperature": 0,
        "ignore_eos": True}}]``; with ``"phase": "prefill"`` and ``"output_len": 1``
        two such bodies, of the tokens 102 and 103.
    """
    batches = 2 if inputs.get("phase") == "prefill" else 1
    if not 0 <= index < TOKENS_PER_POINT // batches:
        raise ValueError(
            f"a server run point has tokens for {TOKENS_PER_POINT // batches} "
            f"executions; execution {index} has none"
        )
    first = int(inputs["token_id"]) + index * batches
    return [
        {
            "input_ids": [
                [token] * int(inputs["input_len"])
                for _ in range(int(inputs["batch_size"]))
            ],
            "sampling_params": {
                "max_new_tokens": int(inputs["output_len"]),
                "temperature": 0,
                "ignore_eos": True,
            },
        }
        for token in range(first, first + batches)
    ]


# ---------------------------------------------------------------------------- reduction

# The TP rank whose trace the rows are read from.
ROW_RANK = 0

# Samples by (run point, rank, region), each list in the order of the occurrences.
ModuleSamples = Mapping[tuple[int, int, str], Sequence[Sample]]
# ``latency(point, entry)``: the latency in milliseconds of one served work item.
ServedLatency = Callable[[RunPoint, Mapping[str, Any]], float]


def module_samples(collected: Collected) -> dict[tuple[int, int, str], list[Sample]]:
    """Return the samples of a server Collection by ``(run point, rank, region)``.

    The samples of one module are in the order of their forwards.

    Example:
        ``module_samples(collected)[0, 0, "attention_7"]`` -> the occurrences of the
        attention module of layer 7 on rank 0 of run point 0, first forward first.
    """
    found: dict[tuple[int, int, str], list[Sample]] = {}
    for sample in collected.records.samples:
        found.setdefault((sample.point, sample.rank, sample.region), []).append(sample)
    for samples in found.values():
        samples.sort(key=lambda sample: (sample.start_ns or 0, sample.repetition))
    return found


def steady_duration_ms(occurrences: Mapping[int, Sequence[Sample]]) -> float:
    """Reduce the occurrences of a module, by layer, to one latency in milliseconds.

    The first occurrence of every layer is its warm-up and is left out; the result is
    the median duration of all the others, of all layers together.

    Example:
        Layer 0 with occurrences of 9, 2 and 4 ms and layer 1 with 8 and 3 ms ->
        median(2, 4, 3) = ``3.0``

    Raises:
        ReductionError: a layer has no occurrence after its first.
    """
    retained = {layer: samples[1:] for layer, samples in occurrences.items()}
    missing = sorted(layer for layer, samples in retained.items() if not samples)
    if missing:
        raise ReductionError(f"layers {missing} have no occurrence after their first")
    return float(
        statistics.median(
            sample.duration_ns / 1e6
            for samples in retained.values()
            for sample in samples
        )
    )


def served_rows(collected: Collected, latency: ServedLatency) -> list[Any]:
    """Return one row per work item the run points of a server Collection serve.

    The row holds the plan shape of the work item and ``latency(point, entry)``, where
    ``entry`` is the item's entry under ``serves``.

    Raises:
        ReductionError: naming the run point and the operation that cannot be reduced.
    """
    rows = []
    for point in collected.points:
        for entry in point.inputs["serves"]:
            op, shape = str(entry["op"]), entry["shape"]
            try:
                value = latency(point, entry)
            except ReductionError as error:
                raise ReductionError(
                    f"run point {point.index}, {op}: {error}"
                ) from None
            rows.append(collected.row(op, shape, latency_ms=round(value, 4)))
    return rows


def layer_rows(
    collected: Collected, layers: Callable[[Mapping[str, Any]], Sequence[int]]
) -> list[Any]:
    """One row per served work item, from the trace of TP rank 0.

    The latency is :func:`steady_duration_ms` of the occurrences of the item's region in
    the layers ``layers(entry)`` names.
    """
    samples = module_samples(collected)

    def latency(point: RunPoint, entry: Mapping[str, Any]) -> float:
        return steady_duration_ms(
            {
                layer: samples.get(
                    (point.index, ROW_RANK, entry["region"].format(layer=layer)), ()
                )
                for layer in layers(entry)
            }
        )

    return served_rows(collected, latency)


__all__ = [
    "ATTENTION_REGION",
    "Case",
    "FIRST_TOKEN",
    "MOE_REGION",
    "ModuleSamples",
    "ROW_RANK",
    "ServedLatency",
    "TOKENS_PER_POINT",
    "case_inputs",
    "integer",
    "is_moe",
    "layer_rows",
    "module_samples",
    "moe_case",
    "request_cases",
    "served_entry",
    "served_rows",
    "server_layout",
    "server_phase",
    "server_requests",
    "steady_duration_ms",
]
