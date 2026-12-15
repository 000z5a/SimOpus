"""DeepSeek family template: DeepSeek-V3 / R1 (MLA + MoE), Kimi K2.

One declarative op-graph is the single source of the op set and symbolic shapes; it drives
*collection* and supplies the per-op DB queries used in *prediction*. Its latency-composition
tree is also shared by prediction and op-trace, including:

- heterogeneous dense / MoE layers (``first_k_dense``),
- decode ``max(shared, routed)`` overlap (vs prefill sum),
- fused per-step TP collective (a non-DB constant, not per-layer),
- whole-decode correction factor, and per-layer micro overhead (non-DB constants).

The small :class:`DeepSeekPredict` phase engine only validates parallelism, binds runtime
variables, and evaluates that declared tree via ``evaluate_composition``; it does not carry a
second copy of the latency math.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from simopus.sdk.contracts.runtime.decode import (
    WHOLE_FORWARD_ANCHOR_PLUS_MLA_CONTRAST,
    DecodeBatchShape,
    DecodeExecutionProfile,
    DecodeForwardResolution,
    resolve_decode_forward_anchor,
)
from simopus.sdk.contracts.runtime.parallelism import (
    resolve_sglang_parallel_layout,
)
from simopus.sdk.contracts.runtime.extend import (
    ExtendExecutionProfile,
    PrefixPredictionOutsideDomainError,
    UnsupportedExecutionProfileError,
    bind_extend_runtime,
    calibration_for_profile,
)
from simopus.sdk.estimator.models.model_config import load_model_config
from simopus.sdk.estimator.models.umd.description import (
    FamilySpec,
    OpGraph,
    OpNode,
    register_family,
)
from simopus.sdk.estimator.models.umd.executor import evaluate_phase_composition
from simopus.sdk.contracts.database import GEMMQuantMode, MoEQuantMode
from simopus.sdk.perfdb.database import PerfDB
from simopus.sdk.contracts.runtime.defaults import (
    DEEPSEEK_RUNTIME_DEFAULTS,
    DEFAULT_ATTN_DTYPE,
    DEFAULT_DECODE_MOE_DISTRIBUTION,
    DEFAULT_DEEPSEEK_KV_CACHE_DTYPE,
)

_RUNTIME_VARS = (
    "B",
    "S",
    "E",
    "P",
    "T",
    "G",
    "tp",
    "attention_dp_size",
    "ep",
    "moe_tp_size",
    "pp",
    "exec_mode",
    "attn_dtype",
    "kv_cache_dtype",
    "moe_distribution",
    "prefix_attention_correction_scale",
    "seq_imbalance_correction_scale",
    "prefill_attention_scale",
    "use_ragged_mla",
    "use_prefix_extend_calibration",
    "ragged_forward_mode",
    "ragged_request_shape_json",
    "prefix_total_tokens",
    "max_extend_len",
    "max_prefix_len",
    "execution_profile_json",
    "strict_exec_mode",
)

_PREFIX_EXTEND_TARGET_IDENTITY_KEY = "__v4_target_identity__"
_PREFIX_EXTEND_TARGET_IDENTITY_FIELDS = (
    "model",
    "model_revision",
    "platform",
    "backend",
    "framework_version",
    "catalog_id",
)


def build_deepseek_geometry(
    hf_id: str,
    *,
    path: str | Path | None = None,
    config_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Extract the canonical MLA + MoE UMD geometry directly from HF ``config.json``."""
    cfg = load_model_config(hf_id, path=path, config_dir=config_dir)
    ext = cfg.get("simopus")
    ext = ext if isinstance(ext, dict) else {}
    architecture = str((cfg.get("architectures") or [""])[0])
    attention_type = (
        "dsa"
        if architecture == "DeepseekV32ForCausalLM"
        or hf_id == "deepseek-ai/DeepSeek-V3.2"
        else "mla"
    )
    return {
        "name": str(ext.get("preset_name") or hf_id.split("/")[-1].lower()),
        "num_layers": int(cfg["num_hidden_layers"]),
        "num_dense_layers": int(cfg.get("first_k_dense_replace", 0)),
        "hidden_size": int(cfg["hidden_size"]),
        "dense_intermediate_size": int(cfg["intermediate_size"]),
        "moe_intermediate_size": int(cfg["moe_intermediate_size"]),
        "num_mla_heads": int(cfg["num_attention_heads"]),
        "num_experts_per_tok": int(cfg["num_experts_per_tok"]),
        "num_experts": int(cfg["n_routed_experts"]),
        "num_shared_experts": int(cfg.get("n_shared_experts", 1)),
        "gemm_quant": str(ext.get("gemm_quant", GEMMQuantMode.fp8_block.value)),
        "moe_quant": str(ext.get("moe_quant", MoEQuantMode.fp8_block.value)),
        "attn_dtype": str(ext.get("attn_dtype", DEFAULT_ATTN_DTYPE)),
        "kv_cache_dtype": str(
            ext.get("kv_cache_dtype", DEFAULT_DEEPSEEK_KV_CACHE_DTYPE)
        ),
        "micro_overhead_ms_per_layer": float(
            ext.get("micro_overhead_ms_per_layer", 0.0)
        ),
        "micro_calib_batch": int(ext.get("micro_calib_batch", 1)),
        "micro_calib_seq": int(ext.get("micro_calib_seq", 128)),
        "pp_bubble_per_extra_rank": float(ext.get("pp_bubble_per_extra_rank", 0.0)),
        "tp_decode_collectives_per_step": float(
            ext.get("tp_decode_collectives_per_step", 1.0)
        ),
        "decode_tp_ar_ms_per_step": float(ext.get("decode_tp_ar_ms_per_step", 3.0)),
        "decode_latency_correction": float(ext.get("decode_latency_correction", 1.08)),
        "decode_tp_ar_ms_per_step_cuda_graph": float(
            ext.get("decode_tp_ar_ms_per_step_cuda_graph", 0.0)
        ),
        "decode_latency_correction_cuda_graph": float(
            ext.get("decode_latency_correction_cuda_graph", 1.0)
        ),
        "attention_type": attention_type,  # MLA module collection bench axis (vs "dsa" for V3.2)
        "decode_runtime_calibrations": dict(ext.get("decode_runtime_calibrations", {})),
        "decode_forward_runtime_calibrations": dict(
            ext.get("decode_forward_runtime_calibrations", {})
        ),
        "strict_exec_mode": False,
        "prefill_runtime_calibrations": dict(
            ext.get("prefill_runtime_calibrations", {})
        ),
        "ragged_runtime_calibrations": dict(ext.get("ragged_runtime_calibrations", {})),
        "prefix_extend_runtime_calibrations": dict(
            ext.get("prefix_extend_runtime_calibrations", {})
        ),
        "kv_cache_layout": "mla_latent",
        "kv_lora_rank": int(cfg["kv_lora_rank"]),
        "qk_rope_head_dim": int(cfg["qk_rope_head_dim"]),
        "kv_rope_dtype": "bfloat16",
    }


# --- declarative op graph (single source of op set + shapes; section 3(B)) ------------
_MLA_HEADS_PER_RANK = ["div", "num_mla_heads", "tp"]
_DENSE_INTER_PER_RANK = ["div", "dense_intermediate_size", "tp"]
_MOE_INTER_PER_RANK = ["div", "moe_intermediate_size", "moe_tp_size"]
_SHARED_INTERMEDIATE = ["mul", "num_shared_experts", "moe_intermediate_size"]
_SHARED_INTER_PER_RANK = ["div", _SHARED_INTERMEDIATE, "moe_tp_size"]


def _tp_ar_size_bytes(tokens: Any) -> list:
    return [
        "max",
        1,
        ["mul", ["max", 1, ["floor_div", ["mul", tokens, "hidden_size"], "tp"]], 2],
    ]


def _mla_module_node(
    node_id: str,
    op: str,
    *,
    seq_key: str,
    seq_var: Any,
    num_tokens: Any,
    cond: Any | None = None,
) -> OpNode:
    # ``num_heads`` = per-rank heads (128 // tp); the module collector runs at tp_size=1 and
    # keys the row by these per-rank heads, so predict's 128//tp lookup meets collection here
    # (the collect adapter forces tp_size=1). model_path/architecture/attention_type remain
    # collection-only axes; the prefill estimator carries prefix_len analytically.
    shape: dict[str, Any] = {
        "batch_size": "B",
        seq_key: seq_var,
        "num_tokens": num_tokens,
        "num_heads": _MLA_HEADS_PER_RANK,
        "tp_size": "tp",
        "quant": "gemm_quant",
        "attn_dtype": "attn_dtype",
        "kv_cache_dtype": "kv_cache_dtype",
        "exec_mode": "exec_mode",
        "model_path": "model_path",
        "architecture": "architecture",
        "attention_type": "attention_type",
    }
    if seq_key == "extend_len":
        shape["prefix_len"] = "P"
    if op == "mla_extend_module":
        shape.update(
            {
                "kv_cache_layout": "kv_cache_layout",
                "mask_semantics": ["lit", "causal_extend"],
            }
        )
    if op == "mla_decode_module":
        shape["strict_exec_mode"] = "strict_exec_mode"
    return OpNode(id=node_id, op=op, layer_group="all", shape=shape, cond=cond)


def _dense_ffn_nodes(*, tokens: Any) -> list[OpNode]:
    return [
        OpNode(
            id="gate",
            op="gemm",
            layer_group="dense",
            shape={
                "m": tokens,
                "n": _DENSE_INTER_PER_RANK,
                "k": "hidden_size",
                "quant": "gemm_quant",
            },
        ),
        OpNode(
            id="up",
            op="gemm",
            layer_group="dense",
            shape={
                "m": tokens,
                "n": _DENSE_INTER_PER_RANK,
                "k": "hidden_size",
                "quant": "gemm_quant",
            },
        ),
        OpNode(
            id="down",
            op="gemm",
            layer_group="dense",
            shape={
                "m": tokens,
                "n": "hidden_size",
                "k": _DENSE_INTER_PER_RANK,
                "quant": "gemm_quant",
            },
        ),
    ]


# Decode FFN execution mode for the fused ffn_block lookup. Decode runs inside a CUDA graph, so
# gate/up/down execute back-to-back with no inter-kernel launch gaps; the cuda_graph fused row is
# the serving-faithful cost. Summing per-op gemm_perf rows (each launch-inclusive, eager-only)
# over-counts ~130x for the tiny decode GEMMs and dominated the decode prediction (shared-expert
# alone was ~72%). Runtime-overridable for A/B validation. op_factory falls back to the per-op GEMM sum
# when ffn_block_perf lacks the (hidden_size, intermediate_size, tp_size) row (data without it is
# read as before).


def _dense_ffn_block_node(*, tokens: Any) -> OpNode:
    """Decode dense FFN as one fused gate+up+down block (ffn_block_perf)."""
    return OpNode(
        id="dense_ffn",
        op="ffn_block",
        layer_group="dense",
        shape={
            "num_tokens": tokens,
            "hidden_size": "hidden_size",
            "intermediate_size": "dense_intermediate_size",
            "tp_size": "tp",
            "quant": "gemm_quant",
            "exec_mode": "exec_mode",
        },
    )


def _shared_ffn_block_node(*, tokens: Any, tp_size: Any = "moe_tp_size") -> OpNode:
    """Decode shared-expert FFN as one fused gate+up+down block (ffn_block_perf), sharded
    over ``tp_size`` ranks."""
    return OpNode(
        id="shared_ffn",
        op="ffn_block",
        layer_group="moe",
        shape={
            "num_tokens": tokens,
            "hidden_size": "hidden_size",
            "intermediate_size": _SHARED_INTERMEDIATE,
            "tp_size": tp_size,
            "quant": "gemm_quant",
            "exec_mode": "exec_mode",
        },
    )


# Routed-MoE workload distribution for the PerfDB query, per phase.
#   prefill: tokens >> experts -> real gate saturates all experts, so `balanced` is faithful.
#   decode : one distribution is not faithful across parallel slices. EP1 uses
#            concentrated `power_law_1.5` (about 108 active experts at batch 32).
#            For EP>1, grouped TopK becomes broad on the critical rank once
#            B*num_experts_per_tok can cover its local expert set; `auto` therefore switches
#            from power-law to balanced at that physical saturation point.
#            Explicit runtime values still override it. See docs/developer/notes/moe-routing.md.
_MOE_DIST_PREFILL = "balanced"


def _moe_ffn_nodes(
    *, tokens: Any, distribution: Any, shared_inter_per_rank: Any = None
) -> list[OpNode]:
    """Build routed MoE work and a shared FFN with its native rank-local width."""
    shared_inter = (
        _SHARED_INTER_PER_RANK
        if shared_inter_per_rank is None
        else shared_inter_per_rank
    )
    return [
        OpNode(
            id="shared_gate_up",
            op="gemm",
            layer_group="moe",
            shape={
                "m": tokens,
                "n": ["mul", 2, shared_inter],
                "k": "hidden_size",
                "quant": "gemm_quant",
            },
        ),
        OpNode(
            id="shared_down",
            op="gemm",
            layer_group="moe",
            shape={
                "m": tokens,
                "n": "hidden_size",
                "k": shared_inter,
                "quant": "gemm_quant",
            },
        ),
        OpNode(
            id="router",
            op="gemm",
            layer_group="moe",
            shape={
                "m": tokens,
                "n": "num_experts",
                "k": "hidden_size",
                "quant": ["lit", "bfloat16"],
            },
        ),
        OpNode(
            id="routed_moe",
            op="fused_moe",
            layer_group="moe",
            shape={
                "num_tokens": tokens,
                "num_experts_per_tok": "num_experts_per_tok",
                "num_experts": "num_experts",
                "hidden_size": "hidden_size",
                "moe_intermediate_size": "moe_intermediate_size",
                "moe_tp_size": "moe_tp_size",
                "moe_ep_size": "ep",
                "quant": "moe_quant",
                "distribution": distribution,
            },
        ),
    ]


def _tp_ar_node(*, tokens: Any) -> OpNode:
    # DeepSeek applies a single TP all-reduce per prefill layer (count=1, unlike dense).
    return OpNode(
        id="tp_ar",
        op="allreduce",
        layer_group="all",
        count=1,
        cond=["gt", "tp", 1],
        shape={
            "size_bytes": _tp_ar_size_bytes(tokens),
            "tp_size": "tp",
            "tensor_dtype": ["lit", "bfloat16"],
        },
    )


def _micro_node(node_id: str, *, tokens: Any) -> OpNode:
    calib_tokens = ["max", 1, ["mul", "micro_calib_batch", "micro_calib_seq"]]
    scaled_ms = [
        "mul",
        "micro_overhead_ms_per_layer",
        ["div", ["mul", 1.0, ["max", 1, tokens]], calib_tokens],
    ]
    return OpNode(id=node_id, op="const_latency", shape={"ms": scaled_ms})


def _decode_step_ar_node(*, tokens: Any) -> OpNode:
    return OpNode(
        id="tp_step_ar",
        op="allreduce",
        layer_group="step",
        cond=["gt", "tp", 1],
        shape={
            "size_bytes": _tp_ar_size_bytes(tokens),
            "tp_size": "tp",
            "tensor_dtype": ["lit", "bfloat16"],
        },
    )


_PREFILL_MLA = [
    "select",
    "use_ragged_mla",
    ["node", "mla_ragged_extend"],
    [
        "select",
        ["gt", "P", 0],
        ["node", "mla_extend"],
        ["node", "mla_prefill"],
    ],
]


_PREFILL_RAW_COMPOSITION = [
    "sum",
    [
        "repeat",
        "dense",
        [
            "sum",
            _PREFILL_MLA,
            ["node", "micro_prefill"],
            ["node", "tp_ar"],
            ["node", "gate"],
            ["node", "up"],
            ["node", "down"],
        ],
    ],
    [
        "repeat",
        "moe",
        [
            "sum",
            _PREFILL_MLA,
            ["node", "micro_prefill"],
            ["node", "tp_ar"],
            ["node", "shared_gate_up"],
            ["node", "shared_down"],
            ["node", "router"],
            ["node", "routed_moe"],
        ],
    ],
]

_PREFILL_RAGGED_MLA_COMPOSITION = [
    "sum",
    ["repeat", "dense", _PREFILL_MLA],
    ["repeat", "moe", _PREFILL_MLA],
]

_PREFILL_RAGGED_RESIDUAL_COMPOSITION = [
    "sum",
    [
        "repeat",
        "dense",
        [
            "sum",
            ["node", "micro_prefill"],
            ["node", "tp_ar"],
            ["node", "gate"],
            ["node", "up"],
            ["node", "down"],
        ],
    ],
    [
        "repeat",
        "moe",
        [
            "sum",
            ["node", "micro_prefill"],
            ["node", "tp_ar"],
            ["node", "shared_gate_up"],
            ["node", "shared_down"],
            ["node", "router"],
            ["node", "routed_moe"],
        ],
    ],
]

_PREFILL_STANDARD_COMPOSITION = [
    "max",
    ["const", 0.0],
    [
        "sum",
        [
            "scale",
            "prefill_latency_correction_selected",
            _PREFILL_RAW_COMPOSITION,
        ],
        ["const", "prefill_latency_intercept_ms_selected"],
    ],
]

# Exact ragged MLA rows already capture prefix/chunk shape effects.  Axis-A
# calibration therefore adjusts only the remaining FFN/MoE/all-reduce composition;
# scaling the whole forward would silently distort the exact MLA table.
_PREFILL_RAGGED_COMPOSITION = [
    "max",
    ["const", 0.0],
    [
        "sum",
        _PREFILL_RAGGED_MLA_COMPOSITION,
        [
            "scale",
            "ragged_residual_latency_correction_selected",
            _PREFILL_RAGGED_RESIDUAL_COMPOSITION,
        ],
        ["const", "ragged_residual_latency_intercept_ms_selected"],
    ],
]

# The affine path separates MLA selection from the positive-prefix residual.
_PREFILL_PREFIX_EXTEND_AFFINE_COMPOSITION = [
    "max",
    ["const", 0.0],
    [
        "sum",
        _PREFILL_RAGGED_MLA_COMPOSITION,
        [
            "max",
            ["const", "prefix_extend_residual_floor_ms_selected"],
            [
                "sum",
                [
                    "scale",
                    "prefix_extend_residual_latency_correction_selected",
                    _PREFILL_RAGGED_RESIDUAL_COMPOSITION,
                ],
                ["const", "prefix_extend_residual_latency_intercept_ms_selected"],
            ],
        ],
    ],
]

# The realization path anchors the whole-forward residual at the exact token/capture
# stratum and lets the exact MLA table account only for request-distribution
# deltas.  There is no interpolation or nearest-stratum fallback.
_PREFILL_PREFIX_EXTEND_REALIZATION_COMPOSITION = [
    "max",
    ["const", 0.0],
    [
        "sum",
        _PREFILL_RAGGED_MLA_COMPOSITION,
        ["const", "prefix_extend_anchor_residual_ms_selected"],
    ],
]

_PREFILL_PREFIX_EXTEND_COMPOSITION = [
    "select",
    "prefix_extend_use_realization_anchor",
    _PREFILL_PREFIX_EXTEND_REALIZATION_COMPOSITION,
    _PREFILL_PREFIX_EXTEND_AFFINE_COMPOSITION,
]

_PREFILL_COMPOSITION = [
    "scale",
    "pp_wall_multiplier",
    [
        "select",
        "use_prefix_extend_calibration",
        _PREFILL_PREFIX_EXTEND_COMPOSITION,
        [
            "select",
            "use_ragged_mla",
            _PREFILL_RAGGED_COMPOSITION,
            _PREFILL_STANDARD_COMPOSITION,
        ],
    ],
]

_DECODE_STEP_COMM = [
    "select",
    ["gt", "tp", 1],
    [
        "select",
        ["gt", "decode_tp_ar_ms_per_step_selected", 0.0],
        ["const", "decode_tp_ar_ms_per_step_selected"],
        [
            "select",
            ["gt", "tp_decode_collectives_per_step", 0.0],
            ["scale", "tp_decode_collectives_per_step", ["node", "tp_step_ar"]],
            ["const", 0.0],
        ],
    ],
    ["const", 0.0],
]

_DECODE_COMPOSITION = [
    "scale",
    "pp_wall_multiplier",
    [
        "scale",
        "decode_latency_correction_selected",
        [
            "sum",
            [
                "repeat",
                "dense",
                [
                    "sum",
                    ["node", "mla_decode"],
                    ["node", "micro_decode"],
                    ["node", "dense_ffn"],
                ],
            ],
            [
                "repeat",
                "moe",
                [
                    "sum",
                    ["node", "mla_decode"],
                    ["node", "micro_decode"],
                    [
                        "max",
                        ["node", "shared_ffn"],
                        ["sum", ["node", "router"], ["node", "routed_moe"]],
                    ],
                ],
            ],
            _DECODE_STEP_COMM,
        ],
    ],
]


def build_deepseek_op_graph(geometry: Mapping[str, Any]) -> OpGraph:
    """Declarative DeepSeek op graph (MLA + dense/MoE FFN + shared expert + router + TP comm).

    Decode has no per-layer allreduce node; its composition chooses a calibrated per-step
    constant or the ``tp_step_ar`` fallback node once per forward.
    """
    prefill_extend = ["sub", "S", "P"]
    # ``T`` is exact request-level work for ragged EXTEND/MIXED.  Homogeneous
    # callers bind it to B*E, preserving the W2 graph and collect plan.
    prefill_tokens = "T"
    prefill = [
        _mla_module_node(
            "mla_prefill",
            "mla_prefill_module",
            seq_key="extend_len",
            seq_var=prefill_extend,
            num_tokens=prefill_tokens,
            cond=["and", ["eq", "P", 0], ["not", "use_ragged_mla"]],
        ),
        _mla_module_node(
            "mla_extend",
            "mla_extend_module",
            seq_key="extend_len",
            seq_var=prefill_extend,
            num_tokens=prefill_tokens,
            cond=["and", ["gt", "P", 0], ["not", "use_ragged_mla"]],
        ),
        OpNode(
            id="mla_ragged_extend",
            op="mla_ragged_extend_module",
            layer_group="all",
            cond="use_ragged_mla",
            shape={
                "model_path": "model_path",
                "architecture": "architecture",
                "attention_type": "attention_type",
                "attn_dtype": "attn_dtype",
                "kv_cache_dtype": "kv_cache_dtype",
                "quant": "gemm_quant",
                "num_heads": _MLA_HEADS_PER_RANK,
                "forward_mode": "ragged_forward_mode",
                "request_shape_json": "ragged_request_shape_json",
                "kv_cache_layout": "kv_cache_layout",
                "mask_semantics": ["lit", "causal_extend"],
                "tp_size": "tp",
                "exec_mode": "exec_mode",
                "num_tokens": "T",
                "range_policy": "ragged_range_policy_selected",
                "range_scale_factor": "ragged_range_scale_selected",
            },
        ),
        _micro_node("micro_prefill", tokens=prefill_tokens),
        *_dense_ffn_nodes(tokens=prefill_tokens),
        *_moe_ffn_nodes(tokens=prefill_tokens, distribution=["lit", _MOE_DIST_PREFILL]),
        _tp_ar_node(tokens=prefill_tokens),
    ]
    # Decode: dense + shared FFN as fused ffn_block (cuda_graph-faithful); routed MoE + router
    # keep their kernel/fused_moe ops. Prefill keeps the per-op GEMM decomposition
    # (large-m GEMMs are accurate and avoid ffn_block extrapolation beyond the decode
    # num_tokens sweep).
    routed = [
        n
        for n in _moe_ffn_nodes(tokens="B", distribution="moe_distribution")
        if n.id in ("router", "routed_moe")
    ]
    decode = [
        _mla_module_node(
            "mla_decode",
            "mla_decode_module",
            seq_key="prefix_len",
            seq_var="G",
            num_tokens="B",
        ),
        _micro_node("micro_decode", tokens="B"),
        _dense_ffn_block_node(tokens="B"),
        _shared_ffn_block_node(tokens="B"),
        *routed,
        _decode_step_ar_node(tokens="B"),
    ]
    return OpGraph(
        prefill=tuple(prefill),
        decode=tuple(decode),
        layer_repeat={
            "all": int(geometry["num_layers"]),
            "dense": int(geometry["num_dense_layers"]),
            "moe": int(geometry["num_layers"]) - int(geometry["num_dense_layers"]),
            "step": 1,
        },
        prefill_composition=_PREFILL_COMPOSITION,
        decode_composition=_DECODE_COMPOSITION,
    )


def _repeat_groups_containing(composition: Any, node_id: str) -> tuple[str, ...]:
    """Layer groups whose ``repeat`` subtree evaluates ``node_id``, in order."""
    groups: list[str] = []

    def contains(expr: Any) -> bool:
        if not isinstance(expr, (list, tuple)) or not expr:
            return False
        if expr[0] == "node":
            return len(expr) > 1 and expr[1] == node_id
        return any(contains(child) for child in expr[1:])

    def visit(expr: Any) -> None:
        if not isinstance(expr, (list, tuple)) or not expr:
            return
        if expr[0] == "repeat" and len(expr) == 3 and contains(expr[2]):
            groups.append(str(expr[1]))
            return
        for child in expr[1:]:
            visit(child)

    visit(composition)
    return tuple(dict.fromkeys(groups))


def _required_finite_calibration_float(
    calibration: Mapping[str, Any],
    field: str,
    *,
    positive: bool = False,
    non_negative: bool = False,
) -> float:
    try:
        value = float(calibration[field])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"affine prefix calibration requires numeric {field}") from exc
    if not math.isfinite(value):
        raise ValueError(f"affine prefix calibration {field} must be finite")
    if positive and value <= 0.0:
        raise ValueError(f"affine prefix calibration {field} must be positive")
    if non_negative and value < 0.0:
        raise ValueError(f"affine prefix calibration {field} must be non-negative")
    return value


def _validate_prefix_extend_domain(domain: Any, env: Mapping[str, Any]) -> None:
    expected_fields = {
        "min_batch_size",
        "max_batch_size",
        "min_total_extend_tokens",
        "max_total_extend_tokens",
        "min_total_prefix_tokens",
        "max_total_prefix_tokens",
        "max_request_extend_len",
        "max_request_prefix_len",
    }
    if not isinstance(domain, Mapping) or set(domain) != expected_fields:
        raise ValueError("affine prefix extend calibration domain fields mismatch")
    facts = {
        "batch_size": int(env["B"]),
        "total_extend_tokens": int(env["T"]),
        "total_prefix_tokens": int(env["prefix_total_tokens"]),
        "max_request_extend_len": int(env["max_extend_len"]),
        "max_request_prefix_len": int(env["max_prefix_len"]),
    }
    for fact_name in (
        "batch_size",
        "total_extend_tokens",
        "total_prefix_tokens",
    ):
        minimum = domain[f"min_{fact_name}"]
        maximum = domain[f"max_{fact_name}"]
        if (
            type(minimum) is not int
            or type(maximum) is not int
            or minimum < 0
            or maximum < minimum
        ):
            raise ValueError(f"invalid affine prefix extend domain for {fact_name}")
        if not minimum <= facts[fact_name] <= maximum:
            raise PrefixPredictionOutsideDomainError(
                "affine prefix extend request is outside the calibrated domain: "
                f"{fact_name}={facts[fact_name]} not in [{minimum}, {maximum}]",
                details={
                    "field": fact_name,
                    "value": facts[fact_name],
                    "minimum": minimum,
                    "maximum": maximum,
                },
            )
    for fact_name in ("max_request_extend_len", "max_request_prefix_len"):
        maximum = domain[fact_name]
        if type(maximum) is not int or maximum < 0:
            raise ValueError(f"invalid affine prefix extend domain for {fact_name}")
        if facts[fact_name] > maximum:
            raise PrefixPredictionOutsideDomainError(
                "affine prefix extend request is outside the calibrated domain: "
                f"{fact_name}={facts[fact_name]} exceeds {maximum}",
                details={
                    "field": fact_name,
                    "value": facts[fact_name],
                    "maximum": maximum,
                },
            )


def _bind_prefix_extend_calibration(
    env: dict[str, Any],
    geometry: Mapping[str, Any],
    *,
    runtime_calibration_key: str,
    exec_mode: str,
) -> None:
    env["prefix_extend_residual_latency_correction_selected"] = 1.0
    env["prefix_extend_residual_latency_intercept_ms_selected"] = 0.0
    env["prefix_extend_residual_floor_ms_selected"] = 0.0
    env["prefix_extend_use_realization_anchor"] = False
    env["prefix_extend_anchor_residual_ms_selected"] = 0.0
    env["prefix_extend_regime_selected"] = "inactive"
    env["prefix_extend_runtime_calibration_key"] = ""
    if not bool(env.get("use_prefix_extend_calibration", False)):
        return

    profile_json = str(env.get("execution_profile_json", ""))
    if not profile_json:
        raise ValueError(
            "affine prefix extend prediction requires an execution profile"
        )
    profile = ExtendExecutionProfile.from_dict(json.loads(profile_json))
    prefix_runtime_key = runtime_calibration_key
    calibrations = geometry.get("prefix_extend_runtime_calibrations", {})
    calibration = calibration_for_profile(calibrations, prefix_runtime_key, profile)
    if calibration is None:
        raise UnsupportedExecutionProfileError(
            f"no exact affine prefix extend calibration for {prefix_runtime_key} "
            "and the execution profile",
            details={
                "calibration_key": prefix_runtime_key,
                "execution_profile": profile.to_dict(),
            },
        )
    component_model = calibration.get("component_model")
    realization_component_models = {
        "whole_forward_anchor_plus_exact_mla_delta_v1",
        "whole_forward_residual_axis_plus_mla_range_v1",
    }
    if component_model in realization_component_models:
        _validate_prefix_calibration_identity(calibrations, calibration)
        _validate_prefix_extend_domain(calibration.get("domain"), env)
        anchors = calibration.get("realization_anchors")
        if not isinstance(anchors, Mapping) or not anchors:
            raise ValueError("realization anchors must be a non-empty mapping")
        num_tokens = int(env["T"])
        try:
            anchor_tokens = sorted(int(key) for key in anchors)
        except (TypeError, ValueError) as exc:
            raise ValueError("realization anchor keys must be integers") from exc
        if any(str(token) not in anchors for token in anchor_tokens):
            raise ValueError("realization anchor keys must be canonical integers")
        policy = calibration.get("residual_anchor_policy", "exact_total_extend_v1")
        selected_tokens: tuple[int, ...]
        weight = 0.0
        if policy == "exact_total_extend_v1":
            selected_tokens = (num_tokens,)
        elif policy == "linear_total_extend_v1":
            lower = max(
                (token for token in anchor_tokens if token <= num_tokens), default=None
            )
            upper = min(
                (token for token in anchor_tokens if token >= num_tokens), default=None
            )
            if lower is None or upper is None:
                selected_tokens = ()
            elif lower == upper:
                selected_tokens = (lower,)
            else:
                selected_tokens = (lower, upper)
                weight = (num_tokens - lower) / (upper - lower)
        elif policy == "ceil_graph_capture_v1":
            upper = min(
                (token for token in anchor_tokens if token >= num_tokens), default=None
            )
            selected_tokens = () if upper is None else (upper,)
        else:
            raise ValueError(
                f"unsupported realization residual anchor policy: {policy!r}"
            )
        if not selected_tokens or any(
            str(token) not in anchors for token in selected_tokens
        ):
            anchor_kind = "exact" if policy == "exact_total_extend_v1" else "compatible"
            raise PrefixPredictionOutsideDomainError(
                f"prefix extend request has no {anchor_kind} realization anchor: "
                f"total_extend_tokens={num_tokens}",
                details={
                    "field": "total_extend_tokens",
                    "value": num_tokens,
                    "policy": policy,
                    "supported": anchor_tokens,
                },
            )
        required_fields = {"residual_ms", "reference_points", "relative_spread"}
        max_spread = _required_finite_calibration_float(
            calibration, "max_anchor_relative_spread", non_negative=True
        )
        residuals: list[float] = []
        for selected_token in selected_tokens:
            anchor = anchors[str(selected_token)]
            if not isinstance(anchor, Mapping) or set(anchor) != required_fields:
                raise ValueError("realization anchor fields mismatch")
            residuals.append(
                _required_finite_calibration_float(
                    anchor, "residual_ms", non_negative=True
                )
            )
            reference_points = anchor["reference_points"]
            relative_spread = _required_finite_calibration_float(
                anchor, "relative_spread", non_negative=True
            )
            if type(reference_points) is not int or reference_points < 2:
                raise ValueError("realization anchor requires at least two references")
            if relative_spread > max_spread:
                raise ValueError("realization anchor exceeds frozen stability gate")
        residual_ms = residuals[0]
        if len(residuals) == 2:
            residual_ms += (residuals[1] - residuals[0]) * weight
        env["prefix_extend_use_realization_anchor"] = True
        env["prefix_extend_anchor_residual_ms_selected"] = residual_ms
        token_label = "_".join(str(token) for token in selected_tokens)
        env["prefix_extend_regime_selected"] = (
            f"realization_anchor_t{token_label}"
            if policy == "exact_total_extend_v1"
            else f"realization_anchor_{policy}_t{token_label}"
        )
        range_policy = calibration.get("ragged_range_policy", "exact_only")
        if range_policy not in {"exact_only", "sum_request_local_b1_v1"}:
            raise ValueError(f"unsupported ragged range policy: {range_policy!r}")
        env["ragged_range_policy_selected"] = range_policy
        range_scale = (
            _required_finite_calibration_float(
                calibration, "ragged_range_scale", positive=True
            )
            if "ragged_range_scale" in calibration
            else 1.0
        )
        if range_scale > 2.0:
            raise ValueError("ragged range scale must be <= 2")
        env["ragged_range_scale_selected"] = range_scale
        env["prefix_extend_runtime_calibration_key"] = prefix_runtime_key
        return
    if component_model != "exact_mla_plus_bounded_residual_v2":
        raise ValueError("prefix extend calibration has unsupported component_model")
    _validate_prefix_extend_domain(calibration.get("domain"), env)
    correction = _required_finite_calibration_float(
        calibration, "residual_latency_correction", positive=True
    )
    intercept = _required_finite_calibration_float(
        calibration, "residual_latency_intercept_ms"
    )
    residual_floor = 0.0
    regime = "ordinary"
    short_graph = calibration.get("short_cuda_graph")
    if short_graph is not None:
        if exec_mode != "cuda_graph":
            raise ValueError(
                "short_cuda_graph calibration is valid only for cuda_graph"
            )
        required_short_fields = {
            "max_total_extend_tokens",
            "residual_floor_ms",
        }
        optional_short_fields = {"single_token_residual_floor_ms"}
        if (
            not isinstance(short_graph, Mapping)
            or not required_short_fields.issubset(short_graph)
            or not set(short_graph).issubset(
                required_short_fields | optional_short_fields
            )
        ):
            raise ValueError("affine short_cuda_graph calibration fields mismatch")
        short_max = short_graph["max_total_extend_tokens"]
        if type(short_max) is not int or short_max < 1:
            raise ValueError(
                "short_cuda_graph max_total_extend_tokens must be positive"
            )
        residual_floor = _required_finite_calibration_float(
            short_graph, "residual_floor_ms", non_negative=True
        )
        single_token_floor = short_graph.get("single_token_residual_floor_ms")
        if int(env["T"]) == 1 and single_token_floor is not None:
            residual_floor = max(
                residual_floor,
                _required_finite_calibration_float(
                    short_graph,
                    "single_token_residual_floor_ms",
                    non_negative=True,
                ),
            )
            regime = "single_token_cuda_graph"
        elif int(env["T"]) <= short_max:
            regime = "short_cuda_graph"
        else:
            residual_floor = 0.0
    env["prefix_extend_residual_latency_correction_selected"] = correction
    env["prefix_extend_residual_latency_intercept_ms_selected"] = intercept
    env["prefix_extend_residual_floor_ms_selected"] = residual_floor
    env["prefix_extend_regime_selected"] = regime
    env["prefix_extend_runtime_calibration_key"] = prefix_runtime_key


def _validate_prefix_calibration_identity(
    calibrations: Mapping[str, Any],
    calibration: Mapping[str, Any],
) -> None:
    """Bind a realization anchor to the exact target carried by its PerfDB calibration."""
    target = calibrations.get(_PREFIX_EXTEND_TARGET_IDENTITY_KEY)
    expected_target_fields = {
        "schema_version",
        *_PREFIX_EXTEND_TARGET_IDENTITY_FIELDS,
        "fit_evidence_identity",
    }
    if not isinstance(target, Mapping) or set(target) != expected_target_fields:
        raise ValueError("prefix calibration target identity is missing or malformed")
    if target.get("schema_version") != 2:
        raise ValueError("prefix calibration target identity schema must be 2")
    for field in (
        "model",
        "platform",
        "backend",
        "framework_version",
        "catalog_id",
    ):
        value = target.get(field)
        if not isinstance(value, str) or not value:
            raise ValueError(
                f"prefix calibration target identity {field!r} must be non-empty"
            )
    revision = target.get("model_revision")
    if (
        not isinstance(revision, str)
        or len(revision) != 40
        or any(character not in "0123456789abcdef" for character in revision)
    ):
        raise ValueError(
            "prefix calibration target identity 'model_revision' is invalid"
        )

    expected = {field: target[field] for field in _PREFIX_EXTEND_TARGET_IDENTITY_FIELDS}
    actual = {
        field: calibration.get(field) for field in _PREFIX_EXTEND_TARGET_IDENTITY_FIELDS
    }
    if actual != expected:
        raise ValueError(
            "prefix calibration target identity mismatch: "
            f"expected={expected!r} actual={actual!r}"
        )

    fit_identity = target.get("fit_evidence_identity")
    expected_fit_fields = {
        "schema",
        "catalog_id",
        "model",
        "model_revision",
        "platform",
        "backend",
        "framework_version",
        "runtime",
        "runtime_compatibility_id",
        "prediction_mode",
    }
    if (
        not isinstance(fit_identity, Mapping)
        or set(fit_identity) != expected_fit_fields
    ):
        raise ValueError("prefix calibration fit evidence is malformed")
    if (
        fit_identity.get("schema") != "simopus_prefix_axis_a_fit_evidence_v1"
        or fit_identity.get("prediction_mode") != "raw_components"
        or calibration.get("fit_evidence_identity") != fit_identity
    ):
        raise ValueError("prefix calibration fit evidence identity mismatch")


def decode_moe_distribution(env: Mapping[str, Any], *, ep: int) -> str:
    """Return the routed-MoE distribution of a decode step, resolving ``auto``.

    ``auto`` is ``power_law_1.5`` unless experts are parallel and the step's routed slots
    cover the experts of a rank, then ``balanced`` (see ``_MOE_DIST_PREFILL``).

    Example:
        ``decode_moe_distribution({"moe_distribution": "auto", "num_experts": 256,
        "B": 64, "num_experts_per_tok": 8}, ep=8)`` -> ``"balanced"``; with ``ep=1``
        -> ``"power_law_1.5"``
    """
    distribution = str(env["moe_distribution"])
    if distribution != "auto":
        return distribution
    local_experts = int(env["num_experts"]) // ep
    routed_slots = int(env["B"]) * int(env["num_experts_per_tok"])
    return "balanced" if ep > 1 and routed_slots >= local_experts else "power_law_1.5"


def bind_deepseek_runtime(
    geometry: Mapping[str, Any], point: Mapping[str, Any]
) -> dict[str, Any]:
    """Augment a raw grid/runtime point with derived ``moe_tp_size`` (SGLang tp/ep resolution)."""
    env = bind_extend_runtime({**DEEPSEEK_RUNTIME_DEFAULTS, **geometry, **point})
    tp = int(point.get("tp", 1))
    ep = int(point.get("ep", 1))
    env["moe_tp_size"] = resolve_sglang_parallel_layout(
        attention_tp=tp,
        attention_dp_size=int(point.get("attention_dp_size", 1)),
        ep_size=ep,
        moe_tp_override=point.get("moe_tp_size"),
    ).moe_tp_size
    exec_mode = str(env["exec_mode"])
    env["exec_mode"] = exec_mode
    env["moe_distribution"] = decode_moe_distribution(env, ep=ep)
    if exec_mode == "cuda_graph":
        env["decode_tp_ar_ms_per_step_selected"] = float(
            geometry.get("decode_tp_ar_ms_per_step_cuda_graph", 0.0)
        )
        env["decode_latency_correction_selected"] = float(
            geometry.get("decode_latency_correction_cuda_graph", 1.0)
        )
    else:
        env["decode_tp_ar_ms_per_step_selected"] = float(
            geometry["decode_tp_ar_ms_per_step"]
        )
        env["decode_latency_correction_selected"] = float(
            geometry["decode_latency_correction"]
        )
    runtime_calibration_key = (
        f"tp={tp},ep={ep},pp={int(point.get('pp', 1))},exec_mode={exec_mode}"
    )
    decode_calibrations = geometry.get("decode_runtime_calibrations", {})
    decode_calibration = (
        decode_calibrations.get(runtime_calibration_key, {})
        if isinstance(decode_calibrations, Mapping)
        else {}
    )
    if isinstance(decode_calibration, Mapping):
        if "decode_tp_ar_ms_per_step" in decode_calibration:
            env["decode_tp_ar_ms_per_step_selected"] = float(
                decode_calibration["decode_tp_ar_ms_per_step"]
            )
        if "decode_latency_correction" in decode_calibration:
            env["decode_latency_correction_selected"] = float(
                decode_calibration["decode_latency_correction"]
            )
    env["decode_runtime_calibration_key"] = runtime_calibration_key
    env["prefill_latency_correction_selected"] = 1.0
    env["prefill_latency_intercept_ms_selected"] = 0.0
    prefill_calibrations = geometry.get("prefill_runtime_calibrations", {})
    prefill_calibration = (
        prefill_calibrations.get(runtime_calibration_key, {})
        if isinstance(prefill_calibrations, Mapping)
        else {}
    )
    # P=0 calibration was fit to monolithic prefill. Replaying its intercept for
    # every cache-hit chunk is unvalidated, so positive-prefix forwards stay neutral.
    if int(env.get("P", 0)) == 0 and isinstance(prefill_calibration, Mapping):
        env["prefill_latency_correction_selected"] = float(
            prefill_calibration.get("prefill_latency_correction", 1.0)
        )
        env["prefill_latency_intercept_ms_selected"] = float(
            prefill_calibration.get("prefill_latency_intercept_ms", 0.0)
        )
        segments = prefill_calibration.get("segments", ())
        if isinstance(segments, (list, tuple)):
            batch_size = int(env.get("B", 1))
            for segment in segments:
                if not isinstance(segment, Mapping):
                    continue
                minimum = int(segment.get("min_batch_size", 1))
                maximum = segment.get("max_batch_size")
                if batch_size < minimum or (
                    maximum is not None and batch_size > int(maximum)
                ):
                    continue
                env["prefill_latency_correction_selected"] = float(
                    segment.get("latency_correction", 1.0)
                )
                env["prefill_latency_intercept_ms_selected"] = float(
                    segment.get("latency_intercept_ms", 0.0)
                )
                break
    env["prefill_runtime_calibration_key"] = runtime_calibration_key
    env["ragged_residual_latency_correction_selected"] = 1.0
    env["ragged_residual_latency_intercept_ms_selected"] = 0.0
    ragged_calibrations = geometry.get("ragged_runtime_calibrations", {})
    ragged_calibration = (
        ragged_calibrations.get(runtime_calibration_key, {})
        if isinstance(ragged_calibrations, Mapping)
        else {}
    )
    if isinstance(ragged_calibration, Mapping):
        correction = float(
            ragged_calibration.get("ragged_residual_latency_correction", 1.0)
        )
        intercept = float(
            ragged_calibration.get("ragged_residual_latency_intercept_ms", 0.0)
        )
        if not math.isfinite(correction) or correction <= 0.0:
            raise ValueError(
                "ragged residual latency correction must be finite and positive"
            )
        if not math.isfinite(intercept):
            raise ValueError("ragged residual latency intercept must be finite")
        env["ragged_residual_latency_correction_selected"] = correction
        env["ragged_residual_latency_intercept_ms_selected"] = intercept
    env["ragged_runtime_calibration_key"] = runtime_calibration_key
    env["ragged_range_policy_selected"] = "exact_only"
    env["ragged_range_scale_selected"] = 1.0
    _bind_prefix_extend_calibration(
        env,
        geometry,
        runtime_calibration_key=runtime_calibration_key,
        exec_mode=exec_mode,
    )
    pp = int(point.get("pp", 1))
    pp_bubble = float(geometry["pp_bubble_per_extra_rank"])
    env["pp"] = pp
    env["pp_wall_multiplier"] = (
        1.0 if pp <= 1 or pp_bubble <= 0.0 else 1.0 + (pp - 1) * pp_bubble
    )
    return env


# --- prediction phase engine (bind runtime, then evaluate declared composition) --------
class DeepSeekPredict:
    """Bind DeepSeek runtime parallelism and evaluate the op graph's composition tree."""

    def __init__(
        self, database: PerfDB, geometry: Mapping[str, Any], op_graph: OpGraph
    ) -> None:
        self.database = database
        self.g = geometry
        self._graph = op_graph
        self._prefill = {n.id: n for n in op_graph.prefill}
        self._decode = {n.id: n for n in op_graph.decode}

    def _compose(
        self,
        composition: Any,
        nodes: Mapping[str, OpNode],
        env: Mapping[str, Any],
        *,
        phase: str,
    ) -> float:
        if composition is None:
            raise ValueError("DeepSeek op graph has no declarative latency composition")
        result = evaluate_phase_composition(
            self.database,
            tuple(nodes.values()),
            composition,
            phase=phase,
            env=env,
            layer_repeat=self._graph.layer_repeat,
        )
        return float(result)

    def _bind(self, point: Mapping[str, Any]) -> dict[str, Any]:
        layout = resolve_sglang_parallel_layout(
            attention_tp=point["tp"],
            attention_dp_size=point["attention_dp_size"],
            ep_size=point["ep"],
            moe_tp_override=point["moe_tp_size"],
            pp_size=point["pp"],
        )
        layout.require_shared_world()
        # The layout above owns the MoE width; the family binding takes it as given.
        explicit = dict(point)
        del explicit["attention_dp_size"]
        explicit["moe_tp_size"] = layout.moe_tp_size
        return bind_deepseek_runtime(self.g, explicit)

    def phase_ms(self, phase: str, point: Mapping[str, Any]) -> float:
        """Bind one runtime point and evaluate the composition of ``phase``."""
        prefill = phase == "prefill"
        return self._compose(
            (
                self._graph.prefill_composition
                if prefill
                else self._graph.decode_composition
            ),
            self._prefill if prefill else self._decode,
            self._bind(point),
            phase=phase,
        )

    def resolve_profiled_decode_forward(
        self,
        *,
        batch: DecodeBatchShape,
        execution_profile: DecodeExecutionProfile,
        tp_size: int = 1,
        moe_tp_size: int | None = None,
        moe_ep_size: int = 1,
        pp_size: int = 1,
        attention_dp_size: int = 1,
        attn_dtype: str = DEFAULT_ATTN_DTYPE,
        kv_cache_dtype: str = DEFAULT_DEEPSEEK_KV_CACHE_DTYPE,
        moe_distribution: str = DEFAULT_DECODE_MOE_DISTRIBUTION,
        **_ignored: Any,
    ) -> DecodeForwardResolution:
        """Resolve one strict decode anchor plus a profile-matched MLA contrast.

        The ordered request vector remains the workload identity.  The current
        component database exposes homogeneous decode MLA rows, so this uses
        the explicit ``mean_visible_history_v1`` reduction for the contrast;
        the calibrated ``max_seq_span`` domain bounds that approximation.
        """
        layout = resolve_sglang_parallel_layout(
            attention_tp=tp_size,
            attention_dp_size=attention_dp_size,
            ep_size=moe_ep_size,
            moe_tp_override=moe_tp_size,
            pp_size=pp_size,
        )
        layout.require_shared_world()
        moe_tp_size = layout.moe_tp_size
        key, calibration, anchor = resolve_decode_forward_anchor(
            self.g.get("decode_forward_runtime_calibrations"),
            profile=execution_profile,
            batch=batch,
            tp=tp_size,
            ep=moe_ep_size,
            pp=pp_size,
            attention_dp=layout.attention_dp,
        )
        reference_seq_len = int(anchor["reference_seq_len"])
        component_prefix_offset = int(
            calibration["component_model"] == WHOLE_FORWARD_ANCHOR_PLUS_MLA_CONTRAST
        )
        mla_layer_groups = _repeat_groups_containing(
            self._graph.decode_composition, "mla_decode"
        )
        if not mla_layer_groups:
            raise ValueError("decode composition does not repeat node 'mla_decode'")
        mla_component = [
            "sum",
            *(["repeat", group, ["node", "mla_decode"]] for group in mla_layer_groups),
        ]

        def component_ms(seq_len: int) -> float:
            env = bind_deepseek_runtime(
                self.g,
                {
                    "B": batch.batch_size,
                    # New v2 fits query past KV. Existing v1 fits retain their
                    # original component coordinates and measured predictions.
                    "G": seq_len - component_prefix_offset,
                    "tp": tp_size,
                    "ep": moe_ep_size,
                    "moe_tp_size": moe_tp_size,
                    "pp": pp_size,
                    "exec_mode": execution_profile.exec_mode,
                    "attn_dtype": attn_dtype,
                    "kv_cache_dtype": kv_cache_dtype,
                    "moe_distribution": moe_distribution,
                    "strict_exec_mode": True,
                },
            )
            return self._compose(
                ["scale", "pp_wall_multiplier", mla_component],
                self._decode,
                env,
                phase="decode",
            )

        reference_component = component_ms(reference_seq_len)
        requested_component = component_ms(batch.representative_seq_len)
        anchor_latency = float(anchor["latency_ms"])
        if component_prefix_offset:
            latency = anchor_latency + (requested_component - reference_component)
        else:
            latency = anchor_latency + requested_component - reference_component
        if not math.isfinite(latency) or latency <= 0.0:
            raise ValueError(
                "profiled decode composition produced a non-positive latency"
            )
        return DecodeForwardResolution(
            calibration_key=key,
            reference_seq_len=reference_seq_len,
            representative_seq_len=batch.representative_seq_len,
            anchor_latency_ms=anchor_latency,
            reference_component_ms=reference_component,
            requested_component_ms=requested_component,
            latency_ms=latency,
            component_prefix_offset=component_prefix_offset,
        )


register_family(
    "DEEPSEEK",
    FamilySpec(
        runtime_vars=_RUNTIME_VARS,
        build_geometry=build_deepseek_geometry,
        build_op_graph=build_deepseek_op_graph,
        build_phase_model=lambda database, geometry, op_graph: DeepSeekPredict(
            database,
            {**DEEPSEEK_RUNTIME_DEFAULTS, **geometry},
            op_graph,
        ),
        bind_runtime=bind_deepseek_runtime,
        runtime_defaults=DEEPSEEK_RUNTIME_DEFAULTS,
        prefix_extend_models=frozenset({"deepseek-ai/DeepSeek-R1"}),
    ),
)
