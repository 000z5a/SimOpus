"""Qwen3.8-Flash-Next: the two stages of every decoder layer, timed inside the server.

SGLang's ``Qwen4ExpForConditionalGeneration`` runs a decoder layer in two stages, two
methods of ``Qwen4ExpLayerExtensionMixin``. The attention stage reads the hyper-connection
streams, adds the n-gram embedding on the layer that holds it and runs the Gated DeltaNet
or the sparse (QSA) attention; its output leaves it as a partial tensor-parallel sum. The
FFN stage completes that sum, writes it into the streams, reads them for the MoE, runs the
router, the routed experts and the gated shared expert, sums their output over the MoE
group and writes it into the streams. SGLang fuses work across both edges, so the stages,
not their modules, are the measured boundaries. Neither has a module of its own; their
regions are method regions:

=====================  =====================================================================
``attention_<layer>``  From the entry of ``_prepare_attn_stage`` to the entry of
                       ``_run_ffn_stage``
``moe_<layer>``        ``_run_ffn_stage``
=====================  =====================================================================

The ``server_modules`` Collection starts the SGLang server on eight tensor-parallel ranks
with the expert parallelism of its work items (``ep_size`` of its layout), eagerly, and
records a ``torch.profiler`` trace of every run point on every rank. Run points are request
cases and rows are read from the trace of TP rank 0
(:mod:`simopus.sdk.collector.adapters.server_modules`). An attention operation covers the
layers of its layer group, a MoE operation every layer
(:func:`simopus.sdk.estimator.models.umd.templates.qwen4exp.layer_groups`).

The prompts of a request case repeat one token, so the router of the server would send
every token of a forward to the same experts. The server replaces the router's choice by
a balanced one (``SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS``): the routed slots of the tokens
are dealt round-robin over the expert-parallel ranks and the experts of each rank, and the
MoE rows are stored with the distribution ``balanced``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from functools import lru_cache
from typing import Any

from simopus.sdk.collector.attach.locators import CallInfo, Edge, Method
from simopus.sdk.collector.adapters.base import (
    Collection,
    CollectionAdapter,
    CollectionError,
    Pass,
    Region,
    WorkItem,
)
from simopus.sdk.collector.adapters.server_modules import (
    ATTENTION_REGION,
    MOE_REGION,
    Case,
    integer,
    is_moe,
    layer_rows,
    request_cases,
    served_entry,
    server_layout,
    server_phase,
    server_requests,
)
from simopus.sdk.collector.records import RunPoint
from simopus.sdk.collector.reduce import Collected, Reduction
from simopus.sdk.collector.tasks.server import ServerTask
from simopus.sdk.collector.timers.profiler import ProfilerTimer
from simopus.sdk.perfdb.collect_plan import MAX_COLLECT_TOKENS

MODEL = "Qwen/Qwen3.8-Flash-Next"
SERVER_COLLECTION = "server_modules"
TP_RANKS = 8

_STAGES = "sglang.srt.models.qwen4_exp.Qwen4ExpLayerExtensionMixin"


def _layer(call: CallInfo) -> dict[str, int]:
    """Name the occurrence of a stage by the decoder layer the method runs on."""
    return {"layer": call.args[0].layer_id}


STAGE_REGIONS = (
    Region(
        ATTENTION_REGION,
        Edge(Method(_STAGES, "_prepare_attn_stage")),
        Edge(Method(_STAGES, "_run_ffn_stage")),
        label=_layer,
    ),
    Region.around(MOE_REGION, Method(_STAGES, "_run_ffn_stage"), label=_layer),
)

# What the server realizes besides its expert parallelism, which follows from the work
# items. A work item that asks for anything else cannot be served by it; the precision is
# that of the checkpoint, whose configuration the server task requires to be the bundled
# one of the model.
SERVED = {
    "exec_mode": "eager",
    "tp_size": TP_RANKS,
    "attention_dp_size": 1,
    "attn_dtype": "bfloat16",
    "kv_cache_dtype": "bfloat16",
    "quant": "bfloat16",
}

# The serving configuration the stage costs describe: eager, with SGLang's own choice of
# kernels (QSA for the full-attention layers, Triton GDN, 64-token pages, which SGLang sets
# for this model). Without the radix cache every request holds one recurrent-state slot.
# One forward holds as many tokens as the planner puts into one shape, the prompts of a
# decode case included, so the prompts of every request case are one prefill forward.
# Requests are token ids, so the server needs no tokenizer. The task adds the model path,
# host and port, and the layout of the run points (:func:`stage_layout`).
SERVER_ARGUMENTS = (
    "--disable-cuda-graph",
    "--disable-radix-cache",
    "--kv-cache-dtype",
    "bfloat16",
    "--chunked-prefill-size",
    str(MAX_COLLECT_TOKENS),
    "--max-prefill-tokens",
    str(MAX_COLLECT_TOKENS),
    "--skip-tokenizer-init",
    "--watchdog-timeout",
    "1800",
)

# The routing of the MoE rows (``distribution`` ``balanced``). A benchmark switch of SGLang:
# after the router and its top-k ran, one kernel per layer overwrites the routed experts and
# their weights (``select_experts``); a fused shared-expert slot keeps its own.
SERVER_ENVIRONMENT = (("SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS", "1"),)

# One execution of a request case before its profile: the profiled forwards meet kernels
# already built for their batch, also in the one layer of the ``gdn_ple`` group. The
# profile then holds two forwards of every layer, as the reduction expects.
STAGE_PASSES = (Pass("main", warmups=1, repetitions=1),)


def _served_entry(item: WorkItem) -> dict[str, Any]:
    """Return what a run point records about one work item it serves.

    Raises:
        CollectionError: the server does not realize what the work item asks for.
    """
    entry = served_entry(item, SERVED)
    if is_moe(item):
        ep = integer(item, "moe_ep_size")
        if TP_RANKS % ep or integer(item, "moe_tp_size") != TP_RANKS // ep:
            raise CollectionError(
                f"{item.op}: the MoE of the server spans its {TP_RANKS} ranks; the work "
                f"item asks for moe_tp_size {item.shape['moe_tp_size']} and "
                f"moe_ep_size {ep}"
            )
    return entry


def _case(item: WorkItem) -> Case:
    """Return the request case of an attention work item.

    A prefill is ``batch_size`` prompts of ``extend_len`` tokens. A decode request's prompt
    is its prefix, so a decode step follows at least one token.

    Raises:
        CollectionError: a decode work item without a prefix, which no request realizes.
    """
    phase = server_phase(item.op)
    batch_size = integer(item, "batch_size")
    if phase == "prefill":
        return phase, batch_size, integer(item, "extend_len")
    return phase, batch_size, integer(item, "prefix_len")


def server_run_points(items: Iterable[WorkItem]) -> tuple[RunPoint, ...]:
    """Turn the work items of one server into request cases.

    Every run point also names the expert-parallel size of the server
    (``moe_ep_size``), which the MoE work items determine.

    Raises:
        CollectionError: a work item the server cannot realize, work items that need
            servers of different expert-parallel sizes (collect each layout in a
            collect call of its own), or a server without expert parallelism.
    """
    items = list(items)
    sizes = sorted({integer(item, "moe_ep_size") for item in items if is_moe(item)})
    if len(sizes) != 1:
        raise CollectionError(
            f"{SERVER_COLLECTION}: one server realizes one expert-parallel size; the "
            f"work items ask for {sizes or 'none'}; collect each layout in a collect "
            "call of its own"
        )
    if sizes == [1]:
        # Without expert parallelism SGLang normalizes the input of an attention stage
        # at the end of the FFN stage before it, so an attention row of such a server
        # would hold other work than the attention row of the same identity at EP > 1.
        raise CollectionError(
            f"{SERVER_COLLECTION}: the stages of a server without expert parallelism "
            "end elsewhere; collect a layout with moe_ep_size > 1, such as TP8 with "
            "moe_ep_size 8"
        )
    return tuple(
        RunPoint(point.index, point.op, {**point.inputs, "moe_ep_size": sizes[0]})
        for point in request_cases(items, entry=_served_entry, case=_case)
    )


def stage_layout(points: Sequence[RunPoint]) -> dict[str, Any]:
    """Return the layout of the server of the run points: SERVED with the expert-parallel
    size they share (:func:`server_run_points` routes no other run points together).

    Example:
        Run points of ``moe_ep_size`` 8 -> ``{"nnodes": 1, "tp_size": 8, "dp_size": 1,
        "pp_size": 1, "attn_dp_size": 1, "attn_cp_size": 1, "dcp_size": 1, "ep_size": 8,
        "moe_dp_size": 1}``
    """
    return server_layout(SERVED, moe_ep_size=int(points[0].inputs["moe_ep_size"]))


@lru_cache(maxsize=None)
def _layer_groups(model_path: str) -> dict[str, tuple[int, ...]]:
    """Return the decoder layers of every attention layer group of a model."""
    from simopus.sdk.estimator.models.model_config import load_language_backbone_config
    from simopus.sdk.estimator.models.umd.templates.qwen4exp import layer_groups

    return layer_groups(load_language_backbone_config(model_path))


def served_layers(entry: Mapping[str, Any]) -> tuple[int, ...]:
    """Return the decoder layers whose stage one served work item describes.

    A MoE item describes the FFN stage of every layer, an attention item the attention
    stage of the layers of the layer group its operation selects (``layer_group``).

    Example:
        The entry of a ``qwen4exp_gdn_ple_prefill_module`` item -> ``(1,)``
    """
    from simopus.sdk.perfdb.op_registry import spec_by_plan_op

    groups = _layer_groups(str(entry["shape"]["model_path"]))
    if entry["region"] == MOE_REGION:
        return tuple(sorted(layer for layers in groups.values() for layer in layers))
    return groups[dict(spec_by_plan_op(str(entry["op"])).row_filter)["layer_group"]]


def reduce_server_modules(collected: Collected) -> Reduction:
    """One row per served work item, from the trace of TP rank 0, over the layers the
    operation covers (:func:`served_layers`)."""
    return Reduction(rows=layer_rows(collected, served_layers))


class Qwen38FlashNext(CollectionAdapter):
    """Qwen3.8-Flash-Next (BF16): GDN, GDN with the n-gram embedding, QSA and MoE stages."""

    name = "qwen3.8-flash-next"
    model = MODEL
    collections = (
        Collection(
            name=SERVER_COLLECTION,
            ops=tuple(
                f"qwen4exp_{group}_{phase}_module"
                for phase in ("prefill", "decode")
                for group in ("gdn", "gdn_ple", "qsa", "moe")
            ),
            summary=(
                "Attention and FFN stage of every layer, traced in the eager TP8 server "
                "with the expert parallelism of the plan."
            ),
            task=ServerTask(
                arguments=SERVER_ARGUMENTS,
                layout=stage_layout,
                environment=SERVER_ENVIRONMENT,
                request=server_requests,
                ranks=TP_RANKS,
            ),
            timer=ProfilerTimer(),
            regions=STAGE_REGIONS,
            passes=STAGE_PASSES,
            reduce=reduce_server_modules,
        ),
    )

    def run_points(
        self, collection: Collection, items: Iterable[WorkItem]
    ) -> tuple[RunPoint, ...]:
        return server_run_points(items)


ADAPTERS = (Qwen38FlashNext,)

__all__ = [
    "ADAPTERS",
    "MODEL",
    "Qwen38FlashNext",
    "SERVED",
    "SERVER_ARGUMENTS",
    "SERVER_COLLECTION",
    "SERVER_ENVIRONMENT",
    "STAGE_PASSES",
    "STAGE_REGIONS",
    "TP_RANKS",
    "reduce_server_modules",
    "served_layers",
    "server_run_points",
    "stage_layout",
]
