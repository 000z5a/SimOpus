"""DeepSeek V4-Pro: its server modules are measured inside the real server.

The attention module (``self_attn``) and the MoE module (``mlp``) of a decoder layer are not
timed by an isolated probe. The ``server_modules`` Collection starts the SGLang server on the
trained checkpoint, eagerly and on eight tensor-parallel ranks, sends one token-id batch per
run point and records a ``torch.profiler`` trace of it on every rank.

Run points are request cases and rows are read from the trace of TP rank 0, as
:mod:`simopus.sdk.collector.adapters.server_modules` describes. Which layers an attention
operation covers follows from the model configuration: the layers whose ``compress_ratios``
entry equals the ``compression_ratio`` of its shape (:func:`served_layers`).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from functools import lru_cache
from typing import Any

from simopus.sdk.collector.attach.locators import ModulePath
from simopus.sdk.collector.adapters.base import (
    Collection,
    CollectionError,
    CollectionAdapter,
    Pass,
    Region,
    WorkItem,
)
from simopus.sdk.collector.adapters.server_modules import (
    ATTENTION_REGION,
    MOE_REGION,
    Case,
    case_inputs,
    integer,
    is_moe,
    layer_rows,
    moe_case,
    request_cases,
    served_entry,
    server_layout,
    server_phase,
    server_requests,
)
from simopus.sdk.collector.records import RunPoint
from simopus.sdk.collector.reduce import (
    Collected,
    Reduction,
    ReductionError,
)
from simopus.sdk.collector.tasks.server import ServerTask
from simopus.sdk.collector.timers.profiler import ProfilerTimer

MODEL = "deepseek-ai/DeepSeek-V4-Pro"
SERVER_COLLECTION = "server_modules"
TP_RANKS = 8

# The complete attention and MoE module of every decoder layer; their component modules
# (indexer, compressor, projections) are part of the span, not regions of their own.
MODULE_REGIONS = (
    Region.around(
        ATTENTION_REGION,
        ModulePath(r"^model\.(?:model\.)?layers\.(?P<layer>\d+)\.self_attn$"),
    ),
    Region.around(
        MOE_REGION,
        ModulePath(r"^model\.(?:model\.)?layers\.(?P<layer>\d+)\.mlp$"),
    ),
)

# What the server of a server Collection realizes. A work item that asks for anything else
# cannot be served by it.
SERVED = {
    "exec_mode": "eager",
    "tp_size": TP_RANKS,
    "attention_dp_size": 1,
    "moe_tp_size": TP_RANKS,
    "moe_ep_size": 1,
}

# The serving configuration the module costs describe: the DeepSeek V4 attention backend
# with 256-token pages, 8192-token prefill chunks and shared-expert fusion disabled.
# Requests are token ids, so the server needs no tokenizer. The server task adds the model
# path, host, port, the layer markers the module regions need and the layout.
SERVER_ARGUMENTS = (
    "--disable-cuda-graph",
    "--attention-backend",
    "dsv4",
    "--page-size",
    "256",
    "--mem-fraction-static",
    "0.90",
    "--swa-full-tokens-ratio",
    "0.1",
    "--chunked-prefill-size",
    "8192",
    "--disable-shared-experts-fusion",
    "--skip-tokenizer-init",
    "--watchdog-timeout",
    "1800",
)
SERVER_ENVIRONMENT = (
    ("SGLANG_DEFAULT_THINKING", "1"),
    ("SGLANG_DSV4_REASONING_EFFORT", "max"),
    ("SGLANG_USE_ROCM700A", "0"),
    ("SGLANG_DP_USE_GATHERV", "1"),
    ("SGLANG_HACK_FLASHMLA_BACKEND", "unified_kv_triton"),
    ("AITER_BF16_FP8_MOE_BOUND", "0"),
    ("SGLANG_DSV4_FP4_EXPERTS", "true"),
)


# One profiled execution and none before it: the warm-up of a case runs inside its
# profile (see :mod:`~simopus.sdk.collector.adapters.server_modules`), and every layer of
# the model already yields an occurrence of each region.
SERVER_PASSES = (Pass("main", warmups=0, repetitions=1),)


def served_layout(points: Sequence[RunPoint]) -> dict[str, Any]:
    """Return the layout of SERVED, which every run point realizes: every rank in one
    tensor-parallel group, one attention-DP group and the experts tensor-parallel.

    Routing refuses a work item of another layout, so the run points do not change it.
    """
    return server_layout(SERVED, moe_ep_size=SERVED["moe_ep_size"])


def _served_entry(item: WorkItem) -> dict[str, Any]:
    """Return what a run point records about one work item it serves."""
    return served_entry(item, SERVED)


def _case(item: WorkItem) -> Case:
    """Return ``(phase, batch_size, input_len)`` of the request case of one work item."""
    if is_moe(item):
        return moe_case(item)
    phase = server_phase(item.op)
    tokens = integer(item, "num_tokens")
    batch_size = integer(item, "batch_size")
    if phase == "prefill":
        if tokens % batch_size:
            raise CollectionError(
                f"{item.op}: num_tokens {tokens} is not a multiple of batch_size "
                f"{batch_size}"
            )
        return phase, batch_size, tokens // batch_size
    # The prompt is the prefix; the server needs at least one prompt token, also for
    # the zero-prefix point.
    return phase, batch_size, max(1, integer(item, "prefix_len", minimum=0))


def server_inputs(item: WorkItem) -> dict[str, Any]:
    """Return the inputs of the run point that would execute one work item on its own.

    Example:
        ``WorkItem("dsv4_c4_prefill_module", {"batch_size": 2, "num_tokens": 2048, ...})``
        -> ``{"phase": "prefill", "batch_size": 2, "input_len": 1024, "output_len": 1,
        "profile_stages": ["EXTEND"], "token_id": 100, "serves": [{"op":
        "dsv4_c4_prefill_module", "region": "attention_{layer}", "shape": {...}}]}``
    """
    return case_inputs(_case(item), [_served_entry(item)], 0)


def server_run_points(items: Iterable[WorkItem]) -> tuple[RunPoint, ...]:
    """Turn server-module work items into request cases, one run point per case
    (:func:`~simopus.sdk.collector.adapters.server_modules.request_cases`).

    Raises:
        CollectionError: a work item cannot be served by the server of the Collection.
    """
    return request_cases(items, entry=_served_entry, case=_case)


@lru_cache(maxsize=None)
def _compression_ratios(model_path: str) -> tuple[int, ...]:
    """Return the attention compression ratio of every decoder layer of a model."""
    from simopus.sdk.estimator.models.model_config import load_model_config

    config = load_model_config(model_path)
    decoder = config.get("text_config", config)
    return tuple(decoder["compress_ratios"][: int(decoder["num_hidden_layers"])])


def served_layers(entry: Mapping[str, Any]) -> tuple[int, ...]:
    """Return the decoder layers whose module one served work item describes.

    A MoE item describes the MoE module of every layer, an attention item the attention
    module of the layers that compress with its ``compression_ratio``.

    Example:
        The entry of a ``dsv4_c4_prefill_module`` item of DeepSeek V4-Pro ->
        ``(2, 4, ..., 60)``; of a ``dsv4_moe_prefill_module`` item -> ``(0, 1, ..., 60)``

    Raises:
        ReductionError: the model has no layer with that compression ratio.
    """
    shape = entry["shape"]
    ratios = _compression_ratios(str(shape["model_path"]))
    if entry["region"] == MOE_REGION:
        return tuple(range(len(ratios)))
    layers = tuple(
        layer
        for layer, ratio in enumerate(ratios)
        if ratio == shape["compression_ratio"]
    )
    if not layers:
        raise ReductionError(
            f"{shape['model_path']} has no attention layer with compression_ratio="
            f"{shape['compression_ratio']!r}"
        )
    return layers


def reduce_server_modules(collected: Collected) -> Reduction:
    """One row per served work item, from the trace of TP rank 0, over the layers the
    operation covers (:func:`served_layers`)."""
    return Reduction(rows=layer_rows(collected, served_layers))


class DeepSeekV4Pro(CollectionAdapter):
    """DeepSeek V4-Pro: 61 decoder layers, compressed (c4, c128) attention and fused MoE."""

    name = "deepseek-v4-pro"
    model = MODEL
    collections = (
        Collection(
            name=SERVER_COLLECTION,
            ops=(
                "dsv4_c128_prefill_module",
                "dsv4_c4_prefill_module",
                "dsv4_c128_decode_module",
                "dsv4_c4_decode_module",
                "dsv4_moe_prefill_module",
                "dsv4_moe_decode_module",
            ),
            summary=(
                "Attention and MoE module of every layer, traced in the eager TP8 "
                "server on the trained checkpoint."
            ),
            task=ServerTask(
                arguments=SERVER_ARGUMENTS,
                layout=served_layout,
                environment=SERVER_ENVIRONMENT,
                request=server_requests,
                ranks=TP_RANKS,
            ),
            timer=ProfilerTimer(),
            regions=MODULE_REGIONS,
            passes=SERVER_PASSES,
            reduce=reduce_server_modules,
        ),
    )

    def inputs(self, collection: Collection, item: WorkItem) -> Mapping[str, Any]:
        return server_inputs(item)

    def run_points(
        self, collection: Collection, items: Iterable[WorkItem]
    ) -> tuple[RunPoint, ...]:
        return server_run_points(items)


ADAPTERS = (DeepSeekV4Pro,)

__all__ = [
    "DeepSeekV4Pro",
    "MODEL",
    "MODULE_REGIONS",
    "ADAPTERS",
    "SERVED",
    "SERVER_ARGUMENTS",
    "SERVER_COLLECTION",
    "SERVER_ENVIRONMENT",
    "SERVER_PASSES",
    "TP_RANKS",
    "reduce_server_modules",
    "served_layers",
    "served_layout",
    "server_inputs",
    "server_run_points",
]
