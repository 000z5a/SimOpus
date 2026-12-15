"""Resolve one op-graph node to a latency at a bound runtime env.

Single source of op construction + query for **both** directions (UMD §3): the same
:class:`OpNode` (op + symbolic shape) that collection enumerates is what prediction queries.
Prediction composition (summation, overlap, correction) lives in the op graph's declarative
composition tree — this module only turns *one node* into *one latency*.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from functools import lru_cache
from inspect import Signature, signature
from types import FunctionType, MappingProxyType
from typing import Any

from simopus.schema import RuntimeValidationError
from simopus.sdk.estimator.results.recorder import record_query
from simopus.sdk.estimator.models.deepseek_mla import (
    build_deepseek_mla_prefill_block,
    build_deepseek_mla_decode_block,
)
from simopus.sdk.estimator.models.umd.description import OpNode
from simopus.sdk.estimator.models.umd.expr import evaluate_shape
from simopus.sdk.estimator.models.umd.mla_kernel_overrides import (
    apply_mla_kernel_source_override,
)
from simopus.sdk.perfdb.op_registry import spec_by_graph
from simopus.sdk.estimator.operations import (
    GEMM,
    Allreduce,
    AttnDecode,
    AttnPrefill,
    KDAModule,
    MLAExtendModule,
    MLARaggedExtendModule,
)
from simopus.sdk.estimator.operations.compute.dsv4_attention import DSV4AttentionModule
from simopus.sdk.estimator.operations.compute.dsv4_moe import DSV4MoEModule
from simopus.sdk.estimator.operations.compute.segment.cost import DSV41DSparkSegment
from simopus.sdk.estimator.operations.compute.ffn_block import FFNBlock
from simopus.sdk.estimator.operations.compute.kimik3_latent_moe import (
    Kimik3DecodeComponent,
    Kimik3LatentMoEModule,
)
from simopus.sdk.estimator.operations.compute.fused_moe import FusedMoe
from simopus.sdk.estimator.operations.compute.qwen4exp_stage import (
    STAGE_OPS,
    Qwen4ExpStage,
)
from simopus.sdk.estimator.operations.execution import (
    execution_mode_check_active,
    execution_mode_of_phase,
)
from simopus.sdk.contracts.database import GEMMQuantMode, MoEQuantMode
from simopus.sdk.perfdb.database import PerfDB
from simopus.sdk.estimator.results.performance_result import PerformanceResult

OperationAdapter = Callable[..., PerformanceResult]


def _query_const_latency(
    _database: PerfDB, node_id: str, shape: Mapping[str, Any]
) -> PerformanceResult:
    latency_ms = float(shape["ms"])
    result = PerformanceResult(
        latency_ms, source="empirical" if latency_ms else "silicon"
    )
    record_query(
        query_id=node_id,
        component="const_latency",
        requested_key={"ms": float(shape["ms"])},
        resolved_key={"ms": float(shape["ms"])},
        source=result.source,
        resolution="exact",
        latency_ms=float(result),
        row_metadata={"basis": "constant" if latency_ms else "structural_zero"},
    )
    return result


def _query_gemm(
    database: PerfDB, node_id: str, shape: Mapping[str, Any]
) -> PerformanceResult:
    return GEMM(
        node_id,
        1.0,
        int(shape["m"]),
        int(shape["n"]),
        int(shape["k"]),
        GEMMQuantMode(str(shape["quant"])),
        exec_mode=str(shape["exec_mode"])
        if shape.get("exec_mode") is not None
        else None,
        # A node that names no mode is priced in the mode of its phase where the runs
        # hold no row without a mode.
        phase_exec_mode=execution_mode_of_phase(),
        **(
            {"kernel_source": str(shape["kernel_source"])}
            if shape.get("kernel_source")
            else {}
        ),
    ).query(database)


def _query_attn_prefill(
    database: PerfDB, node_id: str, shape: Mapping[str, Any]
) -> PerformanceResult:
    return AttnPrefill(
        node_id,
        float(shape.get("scale_factor", 1.0)),
        batch_size=int(shape["batch_size"]),
        extend_len=int(shape["extend_len"]),
        num_heads=int(shape["num_heads"]),
        num_kv_heads=int(shape["num_kv_heads"]),
        head_dim=int(shape["head_dim"]),
        exec_mode=str(shape["exec_mode"]),
        attn_dtype=str(shape["attn_dtype"]),
        kv_cache_dtype=str(shape["kv_cache_dtype"]),
        **(
            {"kernel_source": str(shape["kernel_source"])}
            if shape.get("kernel_source")
            else {}
        ),
        correction_metadata={
            "prefix_attention_correction_scale": float(
                shape.get("prefix_attention_correction_scale", 1.0)
            ),
            "seq_imbalance_correction_scale": float(
                shape.get("seq_imbalance_correction_scale", 1.0)
            ),
            "combined_attention_scale": float(shape.get("scale_factor", 1.0)),
        },
    ).query(database)


def _query_attn_decode(
    database: PerfDB, node_id: str, shape: Mapping[str, Any]
) -> PerformanceResult:
    return AttnDecode(
        node_id,
        1.0,
        batch_size=int(shape["batch_size"]),
        prefix_len=int(shape["prefix_len"]),
        num_heads=int(shape["num_heads"]),
        num_kv_heads=int(shape["num_kv_heads"]),
        head_dim=int(shape["head_dim"]),
        exec_mode=str(shape["exec_mode"]),
        attn_dtype=str(shape["attn_dtype"]),
        kv_cache_dtype=str(shape["kv_cache_dtype"]),
        **(
            {"kernel_source": str(shape["kernel_source"])}
            if shape.get("kernel_source")
            else {}
        ),
    ).query(database)


def _query_allreduce(
    database: PerfDB, node_id: str, shape: Mapping[str, Any]
) -> PerformanceResult:
    return Allreduce(
        node_id,
        1.0,
        tensor_dtype=str(shape["tensor_dtype"]),
        tp_size=int(shape["tp_size"]),
        size_bytes=int(shape["size_bytes"]),
    ).query(database)


def _query_mla_prefill_module(
    database: PerfDB, node_id: str, shape: Mapping[str, Any]
) -> PerformanceResult:
    block = build_deepseek_mla_prefill_block(
        name=node_id,
        scale_factor=float(shape.get("scale_factor", 1.0)),
        num_tokens=int(shape["num_tokens"]),
        tp_size=int(shape["tp_size"]),
        num_heads=int(shape["num_heads"]),
        quant_mode=GEMMQuantMode(str(shape["quant"])),
        attn_dtype=str(shape["attn_dtype"]),
        kv_cache_dtype=str(shape["kv_cache_dtype"]),
        exec_mode=str(shape.get("exec_mode", "eager")),
        kernel_source=(
            str(shape["kernel_source"]) if shape.get("kernel_source") else None
        ),
        attention_type=str(shape.get("attention_type", "mla")),
        model_path=str(shape["model_path"]) if shape.get("model_path") else None,
    )
    return block.query(
        database,
        batch_size=int(shape["batch_size"]),
        s=int(shape["extend_len"]),
        prefix=int(shape.get("prefix_len", 0)),
    )


def _query_mla_decode_module(
    database: PerfDB, node_id: str, shape: Mapping[str, Any]
) -> PerformanceResult:
    block = build_deepseek_mla_decode_block(
        name=node_id,
        scale_factor=1.0,
        num_tokens=int(shape["num_tokens"]),
        tp_size=int(shape["tp_size"]),
        num_heads=int(shape["num_heads"]),
        quant_mode=GEMMQuantMode(str(shape["quant"])),
        attn_dtype=str(shape["attn_dtype"]),
        kv_cache_dtype=str(shape["kv_cache_dtype"]),
        exec_mode=str(shape.get("exec_mode", "eager")),
        kernel_source=(
            str(shape["kernel_source"]) if shape.get("kernel_source") else None
        ),
        attention_type=str(shape.get("attention_type", "mla")),
        strict_exec_mode=bool(shape.get("strict_exec_mode", False)),
        model_path=str(shape["model_path"]) if shape.get("model_path") else None,
    )
    return block.query(
        database,
        batch_size=int(shape["batch_size"]),
        s=int(shape["prefix_len"]),
        beam_width=1,
    )


def _query_mla_extend_module(
    database: PerfDB, node_id: str, shape: Mapping[str, Any]
) -> PerformanceResult:
    return MLAExtendModule(
        node_id,
        float(shape.get("scale_factor", 1.0)),
        model_path=str(shape["model_path"]),
        architecture=str(shape["architecture"]),
        attention_type=str(shape.get("attention_type", "mla")),
        num_heads=int(shape["num_heads"]),
        attn_dtype=str(shape["attn_dtype"]),
        kv_cache_dtype=str(shape["kv_cache_dtype"]),
        gemm_quant_mode=GEMMQuantMode(str(shape["quant"])),
        kv_cache_layout=str(shape["kv_cache_layout"]),
        mask_semantics=str(shape["mask_semantics"]),
        exec_mode=str(shape["exec_mode"]),
        kernel_source=(
            str(shape["kernel_source"]) if shape.get("kernel_source") else None
        ),
    ).query(
        database,
        batch_size=int(shape["batch_size"]),
        extend_len=int(shape["extend_len"]),
        prefix_len=int(shape["prefix_len"]),
    )


def _query_mla_ragged_extend_module(
    database: PerfDB, node_id: str, shape: Mapping[str, Any]
) -> PerformanceResult:
    identity = {
        name: shape[name]
        for name in spec_by_graph("mla_ragged_extend_module").query_key_fields
    }
    return MLARaggedExtendModule(
        node_id,
        identity=identity,
        kernel_source=(
            str(shape["kernel_source"]) if shape.get("kernel_source") else None
        ),
        range_policy=str(shape.get("range_policy", "exact_only")),
        range_scale_factor=float(shape.get("range_scale_factor", 1.0)),
    ).query(database)


def _query_kda_module(
    database: PerfDB, node_id: str, shape: Mapping[str, Any], *, is_prefill: bool
) -> PerformanceResult:
    op = KDAModule(
        node_id,
        is_prefill=is_prefill,
        num_heads=int(shape["num_heads"]),
        head_dim=int(shape["head_dim"]),
        attn_dtype=str(shape["attn_dtype"]),
        conv_state_dtype=str(shape["conv_state_dtype"]),
        temporal_state_dtype=str(shape["temporal_state_dtype"]),
        gemm_quant_mode=GEMMQuantMode(str(shape["quant"])),
        exec_mode=str(shape.get("exec_mode", "eager")),
        model_path=str(shape["model_path"]) if shape.get("model_path") else None,
    )
    return op.query(
        database,
        batch_size=int(shape["batch_size"]),
        s=int(shape.get("extend_len", 1)),
    )


def _query_kda_prefill_module(
    database: PerfDB, node_id: str, shape: Mapping[str, Any]
) -> PerformanceResult:
    return _query_kda_module(database, node_id, shape, is_prefill=True)


def _query_kda_decode_module(
    database: PerfDB, node_id: str, shape: Mapping[str, Any]
) -> PerformanceResult:
    return _query_kda_module(database, node_id, shape, is_prefill=False)


def _query_ffn_block(
    database: PerfDB, node_id: str, shape: Mapping[str, Any]
) -> PerformanceResult:
    # Fused gate+up+down under one CUDA graph. Prefer ffn_block_perf; fall back to the
    # per-op GEMM sum (legacy behavior) when the fused table is absent.
    quant = GEMMQuantMode(str(shape["quant"]))
    hidden = int(shape["hidden_size"])
    inter = int(shape["intermediate_size"])
    tp = int(shape["tp_size"])
    fused = FFNBlock(
        node_id,
        1.0,
        hidden_size=hidden,
        intermediate_size=inter,
        tp_size=tp,
        quant_mode=quant,
        exec_mode=str(shape.get("exec_mode", "cuda_graph")),
        **(
            {"kernel_source": str(shape["kernel_source"])}
            if shape.get("kernel_source")
            else {}
        ),
    ).query(database, num_tokens=int(shape["num_tokens"]))
    if fused is not None:
        return fused
    inter_per_rank = max(1, inter // max(1, tp))
    m = int(shape["num_tokens"])
    # Legacy low-level lookups retain their unspecified GEMM identity. A strict
    # phase query must retain its execution mode even when the fused row is absent.
    gemm_kwargs = (
        {"exec_mode": str(shape.get("exec_mode", "cuda_graph"))}
        if execution_mode_check_active()
        else {}
    )
    gate = GEMM(
        node_id + ".gate", 1.0, m, inter_per_rank, hidden, quant, **gemm_kwargs
    ).query(database)
    up = GEMM(
        node_id + ".up", 1.0, m, inter_per_rank, hidden, quant, **gemm_kwargs
    ).query(database)
    down = GEMM(
        node_id + ".down", 1.0, m, hidden, inter_per_rank, quant, **gemm_kwargs
    ).query(database)
    result = gate + up + down
    record_query(
        query_id=node_id,
        component="ffn_block_fallback",
        role="aggregate",
        requested_key={
            "num_tokens": m,
            "hidden_size": hidden,
            "intermediate_size": inter,
            "tp_size": tp,
            "quant": quant.value,
        },
        resolved_key={"branch": "gemm_sum"},
        source=result.source,
        resolution="fallback",
        latency_ms=float(result),
        exec_mode=str(shape.get("exec_mode", "cuda_graph")),
        substitutions=(
            {
                "field": "implementation",
                "requested": "ffn_block",
                "used": "gemm_sum",
                "reason": "fused ffn_block row unavailable",
            },
        ),
    )
    return result


def _query_fused_moe(
    database: PerfDB, node_id: str, shape: Mapping[str, Any]
) -> PerformanceResult:
    moe_kwargs: dict[str, Any] = {
        "hidden_size": int(shape["hidden_size"]),
        "moe_intermediate_size": int(shape["moe_intermediate_size"]),
        "num_experts_per_tok": int(shape["num_experts_per_tok"]),
        "num_experts": int(shape["num_experts"]),
        "moe_tp_size": int(shape["moe_tp_size"]),
        "moe_ep_size": int(shape["moe_ep_size"]),
        "quant_mode": MoEQuantMode(str(shape["quant"])),
    }
    # Optional serving-representative routing distribution. The runtime
    # binder must resolve policy sentinels such as "auto" before lookup;
    # an unavailable concrete bucket is an exact-data miss.
    if shape.get("distribution") is not None:
        moe_kwargs["workload_distribution"] = str(shape["distribution"])
    if shape.get("kernel_source"):
        moe_kwargs["kernel_source"] = str(shape["kernel_source"])
    if shape.get("exec_mode") is not None:
        moe_kwargs["exec_mode"] = str(shape["exec_mode"])
    else:
        # A node that names no mode is priced in the mode of its phase where the runs
        # hold no row without a mode.
        moe_kwargs["phase_exec_mode"] = execution_mode_of_phase()
    return FusedMoe(node_id, 1.0, **moe_kwargs).query(
        database, num_tokens=int(shape["num_tokens"])
    )


def _query_dsv4_attention_module(
    database: PerfDB,
    node_id: str,
    shape: Mapping[str, Any],
    *,
    is_prefill: bool,
    compression_ratio: int,
) -> PerformanceResult:
    return DSV4AttentionModule(
        node_id,
        1.0,
        is_prefill=is_prefill,
        compression_ratio=compression_ratio,
        num_heads=int(shape["num_heads"]),
        tp_size=int(shape["tp_size"]),
        attention_dp_size=int(shape.get("attention_dp_size", 1)),
        attn_dtype=str(shape["attn_dtype"]),
        kv_cache_dtype=str(shape["kv_cache_dtype"]),
        exec_mode=str(shape.get("exec_mode", "eager")),
    ).query(
        database,
        batch_size=int(shape["batch_size"]),
        s=int(shape["extend_len"] if is_prefill else shape["prefix_len"]),
    )


def _query_dsv4_c128_prefill_module(
    database: PerfDB, node_id: str, shape: Mapping[str, Any]
) -> PerformanceResult:
    return _query_dsv4_attention_module(
        database, node_id, shape, is_prefill=True, compression_ratio=128
    )


def _query_dsv4_c4_prefill_module(
    database: PerfDB, node_id: str, shape: Mapping[str, Any]
) -> PerformanceResult:
    return _query_dsv4_attention_module(
        database, node_id, shape, is_prefill=True, compression_ratio=4
    )


def _query_dsv4_c128_decode_module(
    database: PerfDB, node_id: str, shape: Mapping[str, Any]
) -> PerformanceResult:
    return _query_dsv4_attention_module(
        database, node_id, shape, is_prefill=False, compression_ratio=128
    )


def _query_dsv4_c4_decode_module(
    database: PerfDB, node_id: str, shape: Mapping[str, Any]
) -> PerformanceResult:
    return _query_dsv4_attention_module(
        database, node_id, shape, is_prefill=False, compression_ratio=4
    )


def _query_dsv4_moe_module(
    database: PerfDB,
    node_id: str,
    shape: Mapping[str, Any],
    *,
    is_prefill: bool,
) -> PerformanceResult:
    return DSV4MoEModule(
        node_id,
        1.0,
        is_prefill=is_prefill,
        hidden_size=int(shape["hidden_size"]),
        num_experts=int(shape["num_experts"]),
        num_shared_experts=int(shape["num_shared_experts"]),
        num_experts_per_tok=int(shape["num_experts_per_tok"]),
        moe_intermediate_size=int(shape["moe_intermediate_size"]),
        quant=str(shape["quant"]),
        moe_tp_size=int(shape["moe_tp_size"]),
        moe_ep_size=int(shape["moe_ep_size"]),
        distribution=str(shape["distribution"]),
        exec_mode=str(shape.get("exec_mode", "eager")),
    ).query(database, num_tokens=int(shape["num_tokens"]))


def _query_dsv4_moe_prefill_module(
    database: PerfDB, node_id: str, shape: Mapping[str, Any]
) -> PerformanceResult:
    return _query_dsv4_moe_module(database, node_id, shape, is_prefill=True)


def _query_dsv4_moe_decode_module(
    database: PerfDB, node_id: str, shape: Mapping[str, Any]
) -> PerformanceResult:
    return _query_dsv4_moe_module(database, node_id, shape, is_prefill=False)


def _query_kimik3_latent_moe_module(
    database: PerfDB,
    node_id: str,
    shape: Mapping[str, Any],
    *,
    is_prefill: bool,
) -> PerformanceResult:
    return Kimik3LatentMoEModule(
        node_id,
        1.0,
        is_prefill=is_prefill,
        hidden_size=int(shape["hidden_size"]),
        routed_expert_hidden_size=int(shape["routed_expert_hidden_size"]),
        num_experts=int(shape["num_experts"]),
        num_shared_experts=int(shape["num_shared_experts"]),
        num_experts_per_tok=int(shape["num_experts_per_tok"]),
        moe_intermediate_size=int(shape["moe_intermediate_size"]),
        quant=str(shape["quant"]),
        moe_tp_size=int(shape["moe_tp_size"]),
        moe_ep_size=int(shape["moe_ep_size"]),
        distribution=str(shape["distribution"]),
        kernel_source=shape.get("kernel_source"),
        exec_mode=str(shape.get("exec_mode", "eager")),
    ).query(database, num_tokens=int(shape["num_tokens"]))


def _query_kimik3_latent_moe_prefill_module(
    database: PerfDB, node_id: str, shape: Mapping[str, Any]
) -> PerformanceResult:
    return _query_kimik3_latent_moe_module(database, node_id, shape, is_prefill=True)


def _query_kimik3_latent_moe_decode_module(
    database: PerfDB, node_id: str, shape: Mapping[str, Any]
) -> PerformanceResult:
    return _query_kimik3_latent_moe_module(database, node_id, shape, is_prefill=False)


def _query_kimik3_decode_component(
    database: PerfDB, node_id: str, shape: Mapping[str, Any]
) -> PerformanceResult:
    return Kimik3DecodeComponent(
        node_id,
        component=str(shape["component"]),
        tp_size=int(shape["tp_size"]),
        moe_ep_size=int(shape["moe_ep_size"]),
        exec_mode=str(shape.get("exec_mode", "cuda_graph")),
        kernel_source=str(shape.get("kernel_source", "rocprof")),
    ).query(database, batch_size=int(shape["batch_size"]))


def _query_qwen4exp_stage(op: str) -> OperationAdapter:
    """Return the adapter of one stage operation of a Qwen4-Exp decoder layer."""

    def query(
        database: PerfDB, node_id: str, shape: Mapping[str, Any]
    ) -> PerformanceResult:
        return Qwen4ExpStage(node_id, op=op, shape=shape).query(database)

    return query


def _build_operation_adapter_registry(
    entries: tuple[tuple[str, OperationAdapter], ...],
) -> Mapping[str, OperationAdapter]:
    adapters: dict[str, OperationAdapter] = {}
    for op, adapter in entries:
        if op in adapters:
            raise ValueError(f"duplicate operation adapter for graph op {op!r}")
        adapters[op] = adapter
    return MappingProxyType(adapters)


def _query_native_segment(
    database: PerfDB,
    node_id: str,
    shape: Mapping[str, Any],
    *,
    analytic_model=None,
    repeated_points="latest",
) -> PerformanceResult:
    return DSV41DSparkSegment(
        node_id,
        shape=shape,
        analytic_model=analytic_model,
        repeated_points=repeated_points,
    ).query(database)


OPERATION_ADAPTERS: Mapping[str, OperationAdapter] = _build_operation_adapter_registry(
    (
        ("const_latency", _query_const_latency),
        ("gemm", _query_gemm),
        ("attn_prefill", _query_attn_prefill),
        ("attn_decode", _query_attn_decode),
        ("allreduce", _query_allreduce),
        ("mla_prefill_module", _query_mla_prefill_module),
        ("mla_extend_module", _query_mla_extend_module),
        ("mla_ragged_extend_module", _query_mla_ragged_extend_module),
        ("mla_decode_module", _query_mla_decode_module),
        ("kda_prefill_module", _query_kda_prefill_module),
        ("kda_decode_module", _query_kda_decode_module),
        ("ffn_block", _query_ffn_block),
        ("fused_moe", _query_fused_moe),
        (
            "dsv41_dspark_segment_module",
            _query_native_segment,
        ),
        ("dsv4_c128_prefill_module", _query_dsv4_c128_prefill_module),
        ("dsv4_c4_prefill_module", _query_dsv4_c4_prefill_module),
        ("dsv4_c128_decode_module", _query_dsv4_c128_decode_module),
        ("dsv4_c4_decode_module", _query_dsv4_c4_decode_module),
        ("dsv4_moe_prefill_module", _query_dsv4_moe_prefill_module),
        ("dsv4_moe_decode_module", _query_dsv4_moe_decode_module),
        ("kimik3_latent_moe_prefill_module", _query_kimik3_latent_moe_prefill_module),
        (
            "kimik3_latent_moe_decode_module",
            _query_kimik3_latent_moe_decode_module,
        ),
        ("kimik3_decode_component", _query_kimik3_decode_component),
        *((op, _query_qwen4exp_stage(op)) for op in STAGE_OPS),
    )
)


def validate_operation_kwargs(
    operation_kwargs: Mapping[str, Mapping[str, Any]] | None,
) -> dict[str, dict[str, Any]] | None:
    """Copy runtime-only options accepted by SDK-owned registered adapters.

    Signature binding rejects unknown fields and positional-argument shadows
    before graph/database work. This does not permit adapter replacement.
    """
    if operation_kwargs is None:
        return None
    if not isinstance(operation_kwargs, Mapping):
        raise TypeError("operation_kwargs must be a registered-operation mapping")
    copied = {}
    for op, options in operation_kwargs.items():
        if type(op) is not str or op not in OPERATION_ADAPTERS:
            raise ValueError(f"unknown operation_kwargs operation {op!r}")
        if not isinstance(options, Mapping) or any(type(k) is not str for k in options):
            raise TypeError("operation_kwargs values must be string-keyed mappings")
        keywords = dict(options)
        _validate_adapter_keywords(OPERATION_ADAPTERS[op], keywords)
        copied[op] = keywords
    return copied


def resolve_prediction_shape(
    node: OpNode,
    env: Mapping[str, Any],
    *,
    database: PerfDB | None = None,
) -> dict[str, Any]:
    """Evaluate a node shape and attach prediction-only runtime modifiers.

    These modifiers are intentionally absent from the declarative shape so
    a CollectPlan remains byte-compatible with the collection contract.
    """
    shape = evaluate_shape(node.shape, env)
    if (
        node.op in {"gemm", "fused_moe"}
        and execution_mode_check_active()
        and shape.get("exec_mode") is None
    ):
        shape["exec_mode"] = str(env["exec_mode"])
    if node.op == "attn_prefill":
        shape.update(
            {
                "prefix_attention_correction_scale": float(
                    env.get("prefix_attention_correction_scale", 1.0)
                ),
                "seq_imbalance_correction_scale": float(
                    env.get("seq_imbalance_correction_scale", 1.0)
                ),
                "scale_factor": float(env.get("prefill_attention_scale", 1.0)),
            }
        )
    elif node.op in {"mla_prefill_module", "mla_extend_module"}:
        if database is not None:
            shape = apply_mla_kernel_source_override(
                shape,
                op=node.op,
                gpu=database.system,
                sglang_version=database.stack["framework_build"],
            )
        shape["scale_factor"] = float(env.get("seq_imbalance_correction_scale", 1.0))
    elif node.op == "dsv41_dspark_segment_module":
        # The node declares the coordinates; the forward names its work.
        if "native_work" not in env:
            raise RuntimeValidationError(
                "a DeepSeek V4.1 forward names its work: a static forward needs a "
                "model built with native_segment_assets"
            )
        shape["module_variant"] = env["native_work"]
    return shape


# Internal copies are never accepted by ordinary public entry points. The
# registered adapter/options contract remains checked there, before graph work.
_SDK_ADAPTERS = OPERATION_ADAPTERS
_SDK_SIGNATURE = signature
_SDK_SIGNATURE_CAN_BIND = (
    type(signature) is FunctionType and signature.__module__ == "inspect"
)
_SDK_SIGNATURE_CODE = getattr(signature, "__code__", None)
_SIGNATURE_BINDING_METHODS = (
    Signature.from_callable.__func__,
    Signature.bind,
    Signature._bind,
)
_SIGNATURE_BINDING_CODES = tuple(
    method.__code__ for method in _SIGNATURE_BINDING_METHODS
)
_SDK_VALIDATE_OPERATION_KWARGS = validate_operation_kwargs


class _OperationKwargsBinding:
    __slots__ = ("options", "adapter_states")

    def __init__(self, options, adapter_states):
        self.options = options
        self.adapter_states = adapter_states


def _adapter_signature_state(adapter):
    # SDK adapters are ordinary functions. Custom callable/signature/unwrap
    # extensions retain the legacy introspection path at each boundary.
    if type(adapter) is not FunctionType:
        return None
    attributes = adapter.__dict__
    defaults = adapter.__defaults__
    keyword_defaults = adapter.__kwdefaults__
    if (
        "__signature__" in attributes
        or "__text_signature__" in attributes
        or "__wrapped__" in attributes
        or (defaults is not None and type(defaults) is not tuple)
        or (keyword_defaults is not None and type(keyword_defaults) is not dict)
        or type(adapter.__annotations__) is not dict
        or any(type(key) is not str for key in (keyword_defaults or {}))
    ):
        return None
    return adapter, adapter.__code__, defaults, tuple(keyword_defaults or {})


@lru_cache(maxsize=128)
def _cached_adapter_keyword_binding(
    adapter, code, defaults_count, keyword_defaults, names
):
    # Signature binding checks names/parameter presence, never runtime values.
    # Retain neither option values nor default/annotation objects in this cache.
    signature(adapter).bind(None, None, {}, **dict.fromkeys(names))


def _validate_adapter_keywords(adapter, keywords):
    methods = (
        getattr(Signature.from_callable, "__func__", None),
        Signature.bind,
        Signature._bind,
    )
    state = _adapter_signature_state(adapter)
    if (
        state is not None
        and _SDK_SIGNATURE_CAN_BIND
        and signature is _SDK_SIGNATURE
        and signature.__code__ is _SDK_SIGNATURE_CODE
        and signature.__globals__.get("Signature") is Signature
        and all(
            method is original
            for method, original in zip(methods, _SIGNATURE_BINDING_METHODS)
        )
        and all(
            method.__code__ is code
            for method, code in zip(methods, _SIGNATURE_BINDING_CODES)
        )
        and OPERATION_ADAPTERS is _SDK_ADAPTERS
        and len(keywords) <= 64
        and sum(map(len, keywords)) <= 4096
    ):
        _cached_adapter_keyword_binding(
            state[0], state[1], len(state[2] or ()), state[3], tuple(keywords)
        )
    else:
        signature(adapter).bind(None, None, {}, **keywords)


def _bind_operation_kwargs(original, options, validator):
    if not options:
        return None
    if (
        not _SDK_SIGNATURE_CAN_BIND
        or validator is not _SDK_VALIDATE_OPERATION_KWARGS
        or validate_operation_kwargs is not _SDK_VALIDATE_OPERATION_KWARGS
        or signature is not _SDK_SIGNATURE
        or OPERATION_ADAPTERS is not _SDK_ADAPTERS
        or (
            original is not None
            and (
                type(original) is not dict
                or any(type(v) is not dict for v in original.values())
            )
        )
    ):
        return None
    states = tuple(
        _adapter_signature_state(OPERATION_ADAPTERS[op]) for op in (options or {})
    )
    if any(state is None for state in states):
        return None
    return _OperationKwargsBinding(
        options, tuple(zip(options or {}, states, strict=True))
    )


def _operation_kwargs_binding_current(binding):
    if (
        type(binding) is not _OperationKwargsBinding
        or validate_operation_kwargs is not _SDK_VALIDATE_OPERATION_KWARGS
        or signature is not _SDK_SIGNATURE
        or OPERATION_ADAPTERS is not _SDK_ADAPTERS
    ):
        return False
    for op, before in binding.adapter_states:
        current = _adapter_signature_state(OPERATION_ADAPTERS[op])
        if current is None:
            return False
        if (
            current[0] is not before[0]
            or current[1] is not before[1]
            or current[2] is not before[2]
            or current[3] != before[3]
        ):
            return False
    return True


def _query_once(
    database: PerfDB,
    op: str,
    node_id: str,
    shape: Mapping[str, Any],
    *,
    operation_kwargs: Mapping[str, Mapping[str, Any]] | None = None,
) -> PerformanceResult:
    options = validate_operation_kwargs(operation_kwargs)
    spec = spec_by_graph(op)
    if spec.plan_op is not None and spec.plan_fields:
        shape = spec.normalize_plan_shape(shape)
    try:
        adapter = OPERATION_ADAPTERS[op]
    except KeyError:
        raise NotImplementedError(
            f"op_factory has no operation adapter for graph op {op!r}"
        ) from None
    keywords = options.get(op, {}) if options is not None else {}
    if keywords:
        return adapter(database, node_id, shape, **keywords)
    return adapter(database, node_id, shape)


def _query_once_with_options(database, op, node_id, shape, options):
    """Use a private SDK-owned copy already validated at the caller boundary."""
    spec = spec_by_graph(op)
    if spec.plan_op is not None and spec.plan_fields:
        shape = spec.normalize_plan_shape(shape)
    try:
        adapter = OPERATION_ADAPTERS[op]
    except KeyError:
        raise NotImplementedError(
            f"op_factory has no operation adapter for graph op {op!r}"
        ) from None
    keywords = options.get(op, {}) if options is not None else {}
    if keywords:
        return adapter(database, node_id, shape, **keywords)
    return adapter(database, node_id, shape)


_SDK_QUERY_ONCE = _query_once


def query_collect_shape(
    database: PerfDB,
    plan_op: str,
    shape: Mapping[str, Any],
    *,
    kernel_source: str,
    node_id: str = "collection-readback",
) -> PerformanceResult:
    """Query a collected shape through the same registered prediction adapter.

    Collection-only runtime bindings come from OpSpec, not a per-model reader.
    Callers must inspect query evidence when exact, unsubstituted lookup is required.
    """
    from simopus.sdk.perfdb.op_registry import spec_by_plan_op, validate_kernel_source

    spec = spec_by_plan_op(plan_op)
    if spec.graph_op is None:
        raise ValueError(f"CollectPlan operation {plan_op!r} has no SDK operation")
    validate_kernel_source(
        kernel_source, spec=spec, backend=database.stack["framework"]
    )
    normalized = spec.normalize_plan_shape(shape)
    names = {field.name for field in spec.plan_fields}
    if "num_tokens" in names and "num_tokens" not in normalized:
        tokens = spec.token_count(normalized)
        if tokens is None:
            raise ValueError(f"CollectPlan operation {plan_op!r} lacks token geometry")
        normalized["num_tokens"] = tokens
    if spec.kernel_source_kind == "operator_library" or "kernel_source" in names:
        normalized["kernel_source"] = kernel_source
    return _query_once(database, spec.graph_op, node_id, normalized)


def resolve_node(
    database: PerfDB,
    node: OpNode,
    env: Mapping[str, Any],
    *,
    operation_kwargs: Mapping[str, Mapping[str, Any]] | None = None,
) -> PerformanceResult:
    """Build ``node``'s op from its symbolic shape bound by ``env`` and return latency × count."""
    options = validate_operation_kwargs(operation_kwargs)
    if options:
        binding = _bind_operation_kwargs(
            operation_kwargs, options, validate_operation_kwargs
        )
        if _operation_kwargs_binding_current(binding):
            return _resolve_node_with_options(database, node, env, options, binding)
    shape = resolve_prediction_shape(node, env, database=database)
    if options is None:
        result = _query_once(database, node.op, node.id, shape)
    else:
        result = _query_once(
            database, node.op, node.id, shape, operation_kwargs=options
        )
    acc = result
    for _ in range(int(node.count) - 1):
        acc = (
            acc + result
        )  # match legacy accumulation (e.g. TP allreduce pair = one + one)
    return acc


def _resolve_node_with_bound_options(database, node, env, binding):
    """Internal handoff; extension changes restore the ordinary validation path."""
    options = binding.options
    if not _operation_kwargs_binding_current(binding):
        options = validate_operation_kwargs(options)
        binding = _bind_operation_kwargs(options, options, validate_operation_kwargs)
    return _resolve_node_with_options(database, node, env, options, binding)


def _resolve_node_with_options(database, node, env, options, binding):
    shape = resolve_prediction_shape(node, env, database=database)
    if _query_once is _SDK_QUERY_ONCE and _operation_kwargs_binding_current(binding):
        result = _query_once_with_options(database, node.op, node.id, shape, options)
    elif options is None:
        result = _query_once(database, node.op, node.id, shape)
    else:
        result = _query_once(
            database, node.op, node.id, shape, operation_kwargs=options
        )
    acc = result
    for _ in range(int(node.count) - 1):
        acc = (
            acc + result
        )  # match legacy accumulation (e.g. TP allreduce pair = one + one)
    return acc
