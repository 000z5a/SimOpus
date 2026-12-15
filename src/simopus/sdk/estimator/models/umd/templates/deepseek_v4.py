"""DeepSeek V4 Pro target-only CPU UMD contract."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from simopus.sdk.contracts.runtime.extend import bind_extend_runtime
from simopus.sdk.contracts.runtime.parallelism import resolve_sglang_parallel_layout
from simopus.sdk.estimator.models.model_config import load_model_config
from simopus.sdk.estimator.models.umd.description import (
    FamilySpec,
    OpGraph,
    OpNode,
    register_family,
)

_RUNTIME_VARS = (
    "B",
    "S",
    "G",
    "tp",
    "ep",
    "moe_tp_size",
    "exec_mode",
    "attn_dtype",
    "kv_cache_dtype",
)


def build_deepseek_v4_geometry(
    hf_id: str,
    *,
    path: str | Path | None = None,
    config_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Extract V4 geometry and classify exactly the target decoder layers."""
    cfg = load_model_config(hf_id, path=path, config_dir=config_dir)
    num_layers = int(cfg["num_hidden_layers"])
    source_ratios = tuple(int(value) for value in cfg["compress_ratios"])
    if len(source_ratios) < num_layers:
        raise ValueError(
            f"{hf_id}: compress_ratios has {len(source_ratios)} entries; "
            f"requires at least {num_layers}"
        )
    target_ratios = source_ratios[:num_layers]
    unsupported = sorted(set(target_ratios) - {4, 128})
    if unsupported:
        raise ValueError(
            f"{hf_id}: target layers contain unsupported compression ratios {unsupported}"
        )
    c128_layer_ids = tuple(
        index for index, ratio in enumerate(target_ratios) if ratio == 128
    )
    c4_layer_ids = tuple(
        index for index, ratio in enumerate(target_ratios) if ratio == 4
    )
    return {
        "name": hf_id.split("/")[-1].lower(),
        "num_layers": num_layers,
        "hidden_size": int(cfg["hidden_size"]),
        "num_attention_heads": int(cfg["num_attention_heads"]),
        "num_key_value_heads": int(cfg["num_key_value_heads"]),
        "head_dim": int(cfg["head_dim"]),
        "q_lora_rank": int(cfg["q_lora_rank"]),
        "o_lora_rank": int(cfg["o_lora_rank"]),
        "qk_rope_head_dim": int(cfg["qk_rope_head_dim"]),
        "index_n_heads": int(cfg["index_n_heads"]),
        "index_head_dim": int(cfg["index_head_dim"]),
        "index_topk": int(cfg["index_topk"]),
        "num_experts": int(cfg["n_routed_experts"]),
        "num_shared_experts": int(cfg.get("n_shared_experts", 1)),
        "num_experts_per_tok": int(cfg["num_experts_per_tok"]),
        "moe_intermediate_size": int(cfg["moe_intermediate_size"]),
        "expert_dtype": str(cfg["expert_dtype"]),
        "max_position_embeddings": int(cfg["max_position_embeddings"]),
        "sliding_window": int(cfg["sliding_window"]),
        "hc_mult": int(cfg["hc_mult"]),
        "hc_sinkhorn_iters": int(cfg["hc_sinkhorn_iters"]),
        "num_nextn_predict_layers": int(cfg.get("num_nextn_predict_layers", 0)),
        "compression_ratios_source": source_ratios,
        "compression_ratios_target": target_ratios,
        "c128_layer_ids": c128_layer_ids,
        "c4_layer_ids": c4_layer_ids,
        "num_c128_layers": len(c128_layer_ids),
        "num_c4_layers": len(c4_layer_ids),
        "target_only": True,
        "kv_cache_layout": "dsv4_unified",
        # SGLang supports unified-KV HiSparse PD transfer over both NIXL and
        # MORI. Dashboard publication remains calibration-gated per backend.
        "kv_transfer_backends": ("nixl", "mori"),
        "kv_page_size": 256,
        "kv_state_element_bytes": 2,
        "c4_state_ring_size": 8,
        "c128_state_ring_size": 128,
    }


def _attention_shape(*, prefill: bool, ratio: int) -> dict[str, Any]:
    shape: dict[str, Any] = {
        "model_path": "model_path",
        "architecture": "architecture",
        "batch_size": "B",
        "num_tokens": ["mul", "B", "S"] if prefill else "B",
        "compression_ratio": ratio,
        "sliding_window": "sliding_window",
        "num_heads": ["div", "num_attention_heads", "tp"],
        "tp_size": "tp",
        "attention_dp_size": 1,
        "attn_dtype": "attn_dtype",
        "kv_cache_dtype": "kv_cache_dtype",
        "exec_mode": "exec_mode",
    }
    shape["extend_len" if prefill else "prefix_len"] = "S" if prefill else "G"
    if ratio == 4:
        shape["index_topk"] = "index_topk"
    return shape


def _moe_shape(*, prefill: bool) -> dict[str, Any]:
    return {
        "model_path": "model_path",
        "architecture": "architecture",
        "num_tokens": ["mul", "B", "S"] if prefill else "B",
        "hidden_size": "hidden_size",
        "num_experts": "num_experts",
        "num_shared_experts": "num_shared_experts",
        "num_experts_per_tok": "num_experts_per_tok",
        "moe_intermediate_size": "moe_intermediate_size",
        "quant": "expert_dtype",
        "moe_tp_size": "moe_tp_size",
        "moe_ep_size": "ep",
        "distribution": ["lit", "balanced"] if prefill else ["lit", "auto"],
        "exec_mode": "exec_mode",
    }


def build_deepseek_v4_op_graph(geometry: Mapping[str, Any]) -> OpGraph:
    """Declare the six serving half-layer identities frozen by Stage 1."""
    prefill = (
        OpNode(
            "c128_attention",
            "dsv4_c128_prefill_module",
            _attention_shape(prefill=True, ratio=128),
            layer_group="c128",
        ),
        OpNode(
            "c4_attention",
            "dsv4_c4_prefill_module",
            _attention_shape(prefill=True, ratio=4),
            layer_group="c4",
        ),
        OpNode(
            "moe",
            "dsv4_moe_prefill_module",
            _moe_shape(prefill=True),
            layer_group="all",
        ),
    )
    decode = (
        OpNode(
            "c128_attention",
            "dsv4_c128_decode_module",
            _attention_shape(prefill=False, ratio=128),
            layer_group="c128",
        ),
        OpNode(
            "c4_attention",
            "dsv4_c4_decode_module",
            _attention_shape(prefill=False, ratio=4),
            layer_group="c4",
        ),
        OpNode(
            "moe",
            "dsv4_moe_decode_module",
            _moe_shape(prefill=False),
            layer_group="all",
        ),
    )
    return OpGraph(
        prefill=prefill,
        decode=decode,
        layer_repeat={
            "all": int(geometry["num_layers"]),
            "c128": int(geometry["num_c128_layers"]),
            "c4": int(geometry["num_c4_layers"]),
        },
        prefill_composition=[
            "sum",
            ["repeat", "c128", ["node", "c128_attention"]],
            ["repeat", "c4", ["node", "c4_attention"]],
            ["repeat", "all", ["node", "moe"]],
        ],
        decode_composition=[
            "sum",
            ["repeat", "c128", ["node", "c128_attention"]],
            ["repeat", "c4", ["node", "c4_attention"]],
            ["repeat", "all", ["node", "moe"]],
        ],
    )


def bind_deepseek_v4_runtime(
    geometry: Mapping[str, Any], point: Mapping[str, Any]
) -> dict[str, Any]:
    unsupported = {
        key: point[key]
        for key in (
            "mtp",
            "dspark",
            "hisparse",
            "multi_node",
            "prefix_len",
            "cp",
            "wide_ep",
            "pd_transfer",
        )
        if point.get(key) not in (None, False, 0)
    }
    if unsupported:
        raise ValueError(
            f"DeepSeek V4 Stage 2 unsupported runtime options: {unsupported}"
        )
    runtime_point = bind_extend_runtime(point)
    tp = int(runtime_point.get("tp", 1))
    ep = int(runtime_point.get("ep", 1))
    if tp < 1 or ep < 1:
        raise ValueError("tp and ep must be positive")
    moe_tp_size = resolve_sglang_parallel_layout(
        attention_tp=tp,
        attention_dp_size=int(runtime_point.get("attention_dp_size", 1)),
        ep_size=ep,
        moe_tp_override=runtime_point.get("moe_tp_size"),
    ).moe_tp_size
    return {
        **geometry,
        "attn_dtype": "bfloat16",
        "kv_cache_dtype": "fp8",
        "exec_mode": "eager",
        **runtime_point,
        "tp": tp,
        "ep": ep,
        "moe_tp_size": moe_tp_size,
    }


register_family(
    "DEEPSEEKV4",
    FamilySpec(
        runtime_vars=_RUNTIME_VARS,
        build_geometry=build_deepseek_v4_geometry,
        build_op_graph=build_deepseek_v4_op_graph,
        bind_runtime=bind_deepseek_v4_runtime,
        runtime_defaults={
            "B": 1,
            "S": 128,
            "G": 128,
            "tp": 8,
            "ep": 1,
            "exec_mode": "eager",
            "attn_dtype": "bfloat16",
            "kv_cache_dtype": "fp8",
        },
    ),
)
