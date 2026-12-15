"""Dense GQA family template: Qwen3-32B, Llama, Qwen2/3 dense.

Fully declarative: one op-graph drives both collection and prediction (no Python hook).
Its per-layer op set:

- **Attention** — one ``attn_prefill`` (prefill) / ``attn_decode`` (decode)
  op, per-rank head layout ``num_heads = n_heads // tp`` and ``num_kv_heads = ceil(n_kv / tp)``.
- **FFN** — SwiGLU gate/up/down GEMMs; per-rank ``inter = intermediate // tp``.
- **Micro-ops** — a fixed ``micro_overhead_ms_per_layer`` ms per layer (RMSNorm / residual).
- **TP comm** — two all-reduces per layer (bf16), applied only when ``tp > 1``.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from simopus.sdk.contracts.runtime.extend import bind_extend_runtime
from simopus.sdk.estimator.models.umd.description import (
    FamilySpec,
    OpGraph,
    OpNode,
    register_family,
)
from simopus.sdk.estimator.models.model_config import load_model_config
from simopus.sdk.contracts.database import GEMMQuantMode
from simopus.sdk.contracts.runtime.defaults import SERVING_RUNTIME_DEFAULTS

# Runtime variables bound at collection (grid) or prediction (point) time.
_RUNTIME_VARS = (
    "B",
    "S",
    "E",
    "P",
    "G",
    "tp",
    "pp",
    "exec_mode",
    "attn_dtype",
    "kv_cache_dtype",
    "prefix_attention_correction_scale",
    "seq_imbalance_correction_scale",
    "prefill_attention_scale",
)


def build_llama_geometry(
    hf_id: str,
    *,
    path: str | Path | None = None,
    config_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Extract the canonical dense-GQA UMD geometry directly from HF ``config.json``."""
    cfg = load_model_config(hf_id, path=path, config_dir=config_dir)
    ext = cfg.get("simopus")
    ext = ext if isinstance(ext, dict) else {}
    hidden = int(cfg["hidden_size"])
    n_heads = int(cfg["num_attention_heads"])
    qcfg = cfg.get("quantization_config")
    quant_method = (
        str(qcfg.get("quant_method", "")).lower() if isinstance(qcfg, dict) else ""
    )
    ffn_quant = str(
        ext.get("ffn_quant")
        or (
            GEMMQuantMode.fp8.value
            if quant_method == "fp8"
            else GEMMQuantMode.bfloat16.value
        )
    )
    intermediate = ext.get("ffn_intermediate_size", cfg.get("intermediate_size"))
    if intermediate is None:
        raise KeyError(
            f"{hf_id}: missing intermediate_size (and simopus.ffn_intermediate_size)"
        )
    return {
        "num_layers": int(cfg["num_hidden_layers"]),
        "hidden": hidden,
        "n_heads": n_heads,
        "n_kv": int(cfg.get("num_key_value_heads") or n_heads),
        "head_dim": int(
            cfg.get("head_dim") or cfg.get("attention_head_dim") or hidden // n_heads
        ),
        "intermediate": int(intermediate),
        "ffn_quant": ffn_quant,
        # Canonical names (match predictor_calibration.json keys) so the stored calibration binds.
        "micro_overhead_ms_per_layer": float(
            ext.get("micro_overhead_ms_per_layer", 0.0)
        ),
        "pp_bubble_per_extra_rank": float(ext.get("pp_bubble_per_extra_rank", 0.0)),
        "name": str(ext.get("preset_name") or hf_id.split("/")[-1].lower()),
        "kv_cache_layout": "dense_gqa",
    }


# Per-rank sharded geometry (``div`` asserts divisibility).
_HEADS_PER_RANK = ["div", "n_heads", "tp"]
_KV_HEADS_PER_RANK = ["ceil_div", "n_kv", "tp"]


def _tp_ar_size_bytes(tokens: Any) -> list:
    # max(1, max(1, tokens*hidden // tp) * 2), bf16 activations.
    return [
        "max",
        1,
        ["mul", ["max", 1, ["floor_div", ["mul", tokens, "hidden"], "tp"]], 2],
    ]


def _ffn_block_node(*, tokens: Any) -> OpNode:
    # Fused SwiGLU FFN (gate+up+down). op_factory reads ffn_block_perf (gate/up/down captured
    # under one CUDA graph → no inter-kernel launch gaps) and falls back to the per-op GEMM sum
    # when that table is absent, so prefill and legacy (balanced-only) data are unchanged.
    # Use the eager 3-GEMM-together timing: it measures gate/up/down in one timing window
    # (no per-op sync inflation) and empirically matches in-serving decode FFN, whereas an
    # isolated cuda_graph capture is too optimistic (hot cache / no memory contention vs the
    # real 64-layer streamed step) and the per-op gemm_perf sum over-counts per-op launch.
    return OpNode(
        id="ffn_block",
        op="ffn_block",
        shape={
            "num_tokens": tokens,
            "hidden_size": "hidden",
            "intermediate_size": "intermediate",
            "tp_size": "tp",
            "quant": "ffn_quant",
            "exec_mode": ["lit", "eager"],
        },
    )


def _micro_node() -> OpNode:
    return OpNode(
        id="micro", op="const_latency", shape={"ms": "micro_overhead_ms_per_layer"}
    )


def _tp_ar_node(*, tokens: Any, cond: Any = None) -> OpNode:
    return OpNode(
        id="tp_ar",
        op="allreduce",
        count=2,
        cond=cond if cond is not None else ["gt", "tp", 1],
        shape={
            "size_bytes": _tp_ar_size_bytes(tokens),
            "tp_size": "tp",
            "tensor_dtype": ["lit", "bfloat16"],
        },
    )


def _attn_node(
    node_id: str,
    op: str,
    *,
    seq_key: str,
    seq_var: str,
) -> OpNode:
    shape = {
        "batch_size": "B",
        seq_key: seq_var,
        "num_heads": _HEADS_PER_RANK,
        "num_kv_heads": _KV_HEADS_PER_RANK,
        "head_dim": "head_dim",
        "residual_hidden_size": "hidden",
        "exec_mode": "exec_mode",
        "attn_dtype": "attn_dtype",
        "kv_cache_dtype": "kv_cache_dtype",
    }
    return OpNode(
        id=node_id,
        op=op,
        shape=shape,
    )


def _phase_composition(nodes: list[OpNode]) -> list[Any]:
    return [
        "scale",
        "pp_wall_multiplier",
        ["repeat", "all", ["sum", *[["node", node.id] for node in nodes]]],
    ]


def build_llama_op_graph(geometry: Mapping[str, Any]) -> OpGraph:
    """Build the dense GQA op graph. ``geometry`` provides the fixed model dims."""
    prefill_tokens = ["mul", "B", ["sub", "S", "P"]]
    prefill = [
        _attn_node(
            "attn_prefill",
            "attn_prefill",
            seq_key="extend_len",
            seq_var="S",
        ),
        _ffn_block_node(tokens=prefill_tokens),
        _micro_node(),
        _tp_ar_node(tokens=prefill_tokens),
    ]
    # Decode TP all-reduce: physical per-layer only in eager. Under cuda_graph the per-layer
    # all-reduces are captured in the decode graph and overlap with compute, so the per-layer
    # eager-allreduce summation grossly over-counts (2 x num_layers standalone all-reduces). Mirror
    # the DeepSeek decode model, whose cuda_graph per-step AR budget defaults to 0 — i.e. gate
    # the decode all-reduce on eager. See doc: dense cuda_graph decode TP comm.
    decode = [
        _attn_node("attn_decode", "attn_decode", seq_key="prefix_len", seq_var="G"),
        _ffn_block_node(tokens="B"),
        _micro_node(),
        _tp_ar_node(
            tokens="B",
            cond=["and", ["gt", "tp", 1], ["eq", "exec_mode", ["lit", "eager"]]],
        ),
    ]
    return OpGraph(
        prefill=tuple(prefill),
        decode=tuple(decode),
        layer_repeat={"all": int(geometry["num_layers"])},
        prefill_composition=_phase_composition(prefill),
        decode_composition=_phase_composition(decode),
    )


def bind_llama_runtime(
    geometry: Mapping[str, Any], point: Mapping[str, Any]
) -> dict[str, Any]:
    """Bind common runtime fields and the pipeline wall-time multiplier."""
    env = bind_extend_runtime({**geometry, **point})
    pp = int(point.get("pp", 1))
    pp_bubble = float(geometry.get("pp_bubble_per_extra_rank", 0.0))
    env["pp"] = pp
    env["pp_wall_multiplier"] = (
        1.0 if pp <= 1 or pp_bubble <= 0.0 else 1.0 + (pp - 1) * pp_bubble
    )
    return env


register_family(
    "LLAMA",
    FamilySpec(
        runtime_vars=_RUNTIME_VARS,
        build_geometry=build_llama_geometry,
        build_op_graph=build_llama_op_graph,
        bind_runtime=bind_llama_runtime,
        # The certified Qwen serving workflow runs CUDA-graph attention with an FP8 KV cache.
        # Keep CollectPlan aligned with those prediction/runbook categories; FFN remains
        # explicitly eager because its fused microbench has a separate empirical contract.
        runtime_defaults=SERVING_RUNTIME_DEFAULTS,
    ),
)
