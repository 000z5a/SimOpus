"""The generic CollectionAdapter: operations that do not depend on a model.

GEMM, dense attention, fused MoE, the dense MLP block and the estimator calibration probe
are kernels called directly with synthetic inputs of the planned shape (simple task, simple
timer). The all-reduce needs a rank group (torchrun task).

Every Collection reduces what it collected to one row per run point; the calibration
probe stores calibration entries instead of rows. An eager
GEMM is sampled call by call and reduced over rounds; a GEMM in a CUDA graph and every
other Collection time one window of consecutive calls after the warmups, and the row holds
the mean time of one call.

GEMM and fused MoE are collected per execution mode: the plan field ``exec_mode``
(``eager`` or ``cuda_graph``) selects what is timed and is stored on the row. A plan shape
without it gives a row whose execution mode is ``unrecorded``: an eager GEMM, a fused MoE
in a graph.
"""

from __future__ import annotations

import logging
import statistics
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import replace
from typing import Any

from simopus.sdk.collector.attach.locators import Call
from simopus.sdk.collector.adapters.base import (
    Collection,
    CollectionAdapter,
    Pass,
    Region,
    WorkItem,
)
from simopus.sdk.collector.records import RunPoint
from simopus.sdk.collector.reduce import Collected, Reduction
from simopus.sdk.collector.sglang.calibration.estimator_probe import calibration_points
from simopus.sdk.collector.sglang.moe.fused_moe_bench import (
    DEFAULT_CONFIG_FACT,
    DEFAULT_FUSED_MOE_EXEC_MODE,
)
from simopus.sdk.collector.tasks.simple import SimpleTask
from simopus.sdk.collector.tasks.torchrun import TorchrunTask
from simopus.sdk.collector.timers.simple import SimpleTimer

logger = logging.getLogger("simopus.collector")

_KERNEL = (Region.around("kernel", Call("kernel")),)
_SGLANG = "simopus.sdk.collector.sglang"

# The calibration probe times one fused add + RMSNorm; a layer runs this many of them
# (before attention and before the MLP).
NORMS_PER_LAYER = 2
# All-reduce messages up to the first size count as small and from the second size on as
# large when the pipeline bubble is derived from them.
SMALL_COLLECTIVE_BYTES = 1 << 20
LARGE_COLLECTIVE_BYTES = 16 << 20

# A GEMM over at most this many tokens is so short that timer and launch overhead
# dominate one sample; such points get more warmups and repetitions.
SMALL_GEMM_TOKENS = 8


def _gemm_schedule(point: RunPoint, pass_: Pass) -> Pass:
    if int(point.inputs["m"]) <= SMALL_GEMM_TOKENS:
        pass_ = replace(pass_, warmups=48, repetitions=512, rounds=8)
    if point.inputs.get("exec_mode") == "cuda_graph":
        # A graph replay is timed as one window over as many replays as the eager
        # schedule has timed calls.
        return replace(pass_, repetitions=1, window=pass_.repetitions, rounds=1)
    return pass_


def _fused_moe_schedule(point: RunPoint, pass_: Pass) -> Pass:
    if fused_moe_exec_mode(point.inputs) == "cuda_graph":
        return pass_
    # Eager execution pays launch and sort overhead on every call: more warmups and a
    # longer window than a graph replay needs.
    return replace(pass_, warmups=50, window=50)


def fused_moe_exec_mode(inputs: Mapping[str, Any]) -> str:
    """Return the execution mode a fused-MoE run point is timed in.

    Example:
        ``fused_moe_exec_mode({"exec_mode": "eager"})`` -> ``"eager"``;
        ``fused_moe_exec_mode({})`` -> ``"cuda_graph"``.
    """
    return str(inputs.get("exec_mode") or DEFAULT_FUSED_MOE_EXEC_MODE)


def reduce_gemm(collected: Collected) -> Reduction:
    """One ``Gemm`` row per run point.

    An eager GEMM reduces to the median over rounds of the round medians, a GEMM in a
    CUDA graph to the mean time of one replay in the window. The row names the execution
    mode when the run point does; a point without one was timed eagerly and its row says
    the mode was not recorded.
    """
    return Reduction(
        rows=[
            collected.row(
                "gemm",
                point.inputs,
                latency_ms=round(collected.latency_ms(point, "kernel"), 4),
            )
            for point in _measured(collected)
        ]
    )


def _measured(collected: Collected) -> Iterator[RunPoint]:
    """Yield the run points that were executed.

    A point the stack cannot execute holds an ``unsupported`` fact and no sample; it gives
    no row.
    """
    for point in collected.points:
        if collected.fact(point, "unsupported") is None:
            yield point


def _rows(
    collected: Collected, *, region: str = "kernel", rank: int | None = None
) -> Reduction:
    """One row per executed run point: its plan fields and the mean time of one call.

    Example:
        A point whose only ``kernel`` sample spans a window of 10 calls in 2.5 ms ->
        a row with ``latency_ms == 0.25``.
    """
    return Reduction(
        rows=[
            collected.row(
                point.op,
                point.inputs,
                latency_ms=round(
                    collected.latency_ms(point, region, rank=rank, inner="mean"), 4
                ),
            )
            for point in _measured(collected)
        ]
    )


def reduce_ffn_block(collected: Collected) -> Reduction:
    """One ``FfnBlock`` row per run point: the mean time of one block in the window."""
    return _rows(collected)


def reduce_attn_prefill(collected: Collected) -> Reduction:
    """One ``Attn`` row per run point: the mean time of one prefill forward."""
    return _rows(collected)


def reduce_attn_decode(collected: Collected) -> Reduction:
    """One ``Attn`` row per run point: the mean time of one decode forward.

    A decode forward has one new token per request on a prefix of ``prefix_len`` tokens.
    """
    return _rows(collected)


def reduce_fused_moe(collected: Collected) -> Reduction:
    """One ``FusedMoe`` row per run point: the mean time of one fused-MoE forward.

    The row names the execution mode when the run point does. A point the framework ran
    with its default kernel configuration is reported in the log: its kernel is not the
    one serving runs for a tuned shape.
    """
    for point in _measured(collected):
        if collected.fact(point, DEFAULT_CONFIG_FACT):
            logger.warning(
                "fused_moe run point %d ran with the default MoE kernel configuration: %s",
                point.index,
                dict(point.inputs),
            )
    return _rows(collected)


def reduce_allreduce(collected: Collected) -> Reduction:
    """One ``Allreduce`` row per run point: the mean time of one all-reduce on rank 0.

    Every rank times the same window of collectives; the row is what rank 0 measured.
    """
    return _rows(collected, region="collective", rank=0)


def pipeline_bubble(
    collectives: Iterable[tuple[int, float]],
) -> tuple[float | None, str]:
    """Derive the pipeline bubble per extra rank from all-reduce latencies.

    ``collectives`` are ``(size_bytes, latency_ms)`` of all-reduce rows. The bubble is the
    upper quartile of the small messages over the median of the large ones, kept within
    ``[0.02, 0.15]``. Returns the value (``None`` when it cannot be derived) and how it
    was obtained.

    Example:
        Small messages of 0.1, 0.2 and 0.3 ms and large ones of 4 and 6 ms ->
        ``(0.06, "rccl_small_vs_large_ratio")``
    """
    small: list[float] = []
    large: list[float] = []
    for size_bytes, latency in collectives:
        if size_bytes <= SMALL_COLLECTIVE_BYTES:
            small.append(float(latency))
        elif size_bytes >= LARGE_COLLECTIVE_BYTES:
            large.append(float(latency))
    if not small and not large:
        return None, "skipped_no_rccl_table"
    if len(small) < 3 or len(large) < 2:
        return None, "insufficient_rccl_rows"
    median_large = statistics.median(large)
    if median_large <= 1e-9:
        return None, "invalid_rccl_median"
    ratio = statistics.quantiles(small, n=4)[2] / median_large
    return max(0.02, min(0.15, float(ratio))), "rccl_small_vs_large_ratio"


def layer_overheads(collected: Collected) -> dict[str, dict[str, Any]]:
    """Return the layer-overhead profile of every probed model, by model.

    The per-layer micro overhead is the mean time of one probe call times
    :data:`NORMS_PER_LAYER`.

    Example:
        One model probed with a window of 100 calls in 1.5 ms ->
        ``profiles[model]["micro_overhead_ms_per_layer"] == 0.03``
    """
    profiles: dict[str, dict[str, Any]] = {}
    for point in _measured(collected):
        inputs = point.inputs
        per_call = collected.latency_ms(point, "kernel", inner="mean")
        profile: dict[str, Any] = {
            "source": "silicon_aiter_fused_add_rmsnorm",
            "micro_overhead_ms_per_layer": round(per_call * NORMS_PER_LAYER, 6),
            "micro_overhead_samples": sum(
                sample.calls for sample in collected.samples(point, "kernel")
            ),
            "norms_per_layer": NORMS_PER_LAYER,
            "batch_size": int(inputs["batch_size"]),
            "seq_len": int(inputs["isl"]),
            "hidden_size": int(inputs["hidden_size"]),
            "micro_benchmark_ms_per_iter": round(per_call, 6),
        }
        profiles[str(inputs["model_path"])] = profile
    return profiles


def reduce_calibration(collected: Collected) -> Reduction:
    """The calibration entries of the probe; the Collection stores no row.

    Every probed model gets a ``layer_overhead`` entry (:func:`layer_overheads`). The
    run gets a ``pipeline_bubble`` entry, derived from the all-reduce rows the same
    ``collect`` call stored before the probe (:func:`pipeline_bubble`).

    Example of the entries of one model in run 17::

        {"layer_overhead/17/Qwen/Qwen3-32B": {"hidden_size": 5120, ...},
         "pipeline_bubble/17": {"pp_bubble_per_extra_rank": 0.06,
                                "pp_bubble_source": "rccl_small_vs_large_ratio"}}
    """
    from simopus.sdk.perfdb.calibration import (
        LAYER_OVERHEAD,
        PIPELINE_BUBBLE,
        calibration_name,
    )
    from simopus.sdk.perfdb.schema import Allreduce

    run_id = collected.run_id
    if run_id is None:
        raise ValueError("the calibration entries belong to a run; none was given")
    bubble, source = pipeline_bubble(
        (int(row.size_bytes), float(row.latency_ms))
        for row in collected.earlier(Allreduce)
    )
    shared: dict[str, Any] = {"pp_bubble_source": source}
    if bubble is not None:
        shared["pp_bubble_per_extra_rank"] = round(bubble, 6)
    entries: dict[str, Any] = {calibration_name(PIPELINE_BUBBLE, run_id): shared}
    for model, profile in layer_overheads(collected).items():
        entries[calibration_name(LAYER_OVERHEAD, run_id, model=model)] = profile
    return Reduction(calibration=entries)


class GenericCollectionAdapter(CollectionAdapter):
    """Model-free kernels and collectives."""

    name = "generic"
    model = None
    collections = (
        Collection(
            name="gemm",
            ops=("gemm",),
            summary="One GEMM through the SGLang quantization method of its dtype.",
            task=SimpleTask(
                builder=f"{_SGLANG}.gemm.gemm_kernels:prepare_gemm",
                requirements=f"{_SGLANG}.requirements:gemm_memory",
                spread=True,
                isolate_sources=True,
            ),
            timer=SimpleTimer("perf_counter"),
            regions=_KERNEL,
            # Five rounds of 32 timed calls after one shared warmup block; the schedule
            # turns them into one window of replays for a GEMM in a CUDA graph.
            passes=(Pass("main", warmups=16, repetitions=160, rounds=5),),
            schedule=_gemm_schedule,
            reduce=reduce_gemm,
        ),
        Collection(
            name="ffn_block",
            ops=("ffn_block",),
            summary="A dense MLP block: gate, up and down GEMMs as one target.",
            task=SimpleTask(
                builder=f"{_SGLANG}.moe.ffn_block:prepare_ffn_block",
                requirements=f"{_SGLANG}.moe.requirements:ffn_memory",
                isolate_sources=True,
            ),
            timer=SimpleTimer("perf_counter"),
            regions=_KERNEL,
            # One window of 50 blocks after the warmups (and the graph capture).
            passes=(Pass("main", warmups=16, window=50),),
            reduce=reduce_ffn_block,
        ),
        Collection(
            name="attn_prefill",
            ops=("attn_prefill",),
            summary="Dense (MHA/GQA) attention on the prefill path.",
            task=SimpleTask(
                builder=f"{_SGLANG}.attention.attn_kernels:prepare_attn_prefill",
                requirements=f"{_SGLANG}.attention.requirements:prefill_memory",
                isolate_sources=True,
            ),
            timer=SimpleTimer("perf_counter"),
            regions=_KERNEL,
            passes=(Pass("main", warmups=3, window=10),),
            reduce=reduce_attn_prefill,
        ),
        Collection(
            name="attn_decode",
            ops=("attn_decode",),
            summary="Dense (MHA/GQA) attention on the decode path, with a filled prefix.",
            task=SimpleTask(
                builder=f"{_SGLANG}.attention.attn_kernels:prepare_attn_decode",
                requirements=f"{_SGLANG}.attention.requirements:decode_memory",
                isolate_sources=True,
            ),
            timer=SimpleTimer("perf_counter"),
            regions=_KERNEL,
            passes=(Pass("main", warmups=3, window=10),),
            reduce=reduce_attn_decode,
        ),
        Collection(
            name="fused_moe",
            ops=("fused_moe",),
            summary="Fused MoE through AITER, the kernel serving runs.",
            task=SimpleTask(
                builder=f"{_SGLANG}.moe.fused_moe_bench:prepare_fused_moe",
                requirements=f"{_SGLANG}.moe.requirements:fused_moe_memory",
                isolate_sources=True,
            ),
            timer=SimpleTimer("perf_counter"),
            regions=_KERNEL,
            # One window of 10 graph replays after 5 warmups; the schedule lengthens
            # both for eager execution.
            passes=(Pass("main", warmups=5, window=10),),
            schedule=_fused_moe_schedule,
            reduce=reduce_fused_moe,
        ),
        Collection(
            name="allreduce",
            ops=("allreduce",),
            summary="All-reduce through SGLang's tensor-parallel group.",
            task=TorchrunTask(
                builder=f"{_SGLANG}.comm_hooks:prepare_allreduce",
                fixture=f"{_SGLANG}.comm_hooks:rank_group",
                ranks="tp_size",
                exit="hard",
                requirements=f"{_SGLANG}.requirements:allreduce_memory",
            ),
            timer=SimpleTimer("perf_counter"),
            regions=(Region.around("collective", Call("kernel")),),
            passes=(Pass("main", warmups=3, window=10),),
            reduce=reduce_allreduce,
        ),
        Collection(
            name="calibration",
            ops=("predictor_calibration",),
            summary="Fused add + RMSNorm probe on a model-sized tensor, per plan model.",
            task=SimpleTask(
                builder=f"{_SGLANG}.calibration.estimator_probe:prepare_add_rmsnorm",
                requirements=f"{_SGLANG}.requirements:calibration_memory",
            ),
            timer=SimpleTimer("perf_counter"),
            regions=_KERNEL,
            passes=(Pass("main", warmups=20, window=100),),
            points=calibration_points,
            reduce=reduce_calibration,
        ),
    )

    def inputs(self, collection: Collection, item: WorkItem) -> Mapping[str, Any]:
        inputs = dict(super().inputs(collection, item))
        if collection.name == "allreduce":
            # A collective has no library choice.
            inputs.pop("kernel_source", None)
        return inputs


ADAPTERS = (GenericCollectionAdapter,)
