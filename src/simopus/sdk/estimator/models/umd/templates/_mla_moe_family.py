"""Shared MLA + MoE family helpers for DeepSeek-class and Kimi K3 models."""

from __future__ import annotations

from simopus.sdk.estimator.models.model_config import load_language_backbone_config

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from simopus.sdk.estimator.models.umd.description import FamilySpec, register_family
from simopus.sdk.estimator.models.umd.templates._config_helpers import (
    dense_layer_prefix,
    experts_per_token,
    routed_expert_count,
)
from simopus.sdk.estimator.models.umd.templates.deepseek import (
    DeepSeekPredict,
    _RUNTIME_VARS,
    bind_deepseek_runtime,
    build_deepseek_op_graph,
)
from simopus.sdk.contracts.database import GEMMQuantMode, MoEQuantMode


def build_mla_moe_geometry(
    hf_id: str,
    *,
    path: str | Path | None = None,
    config_dir: str | Path | None = None,
    attention_type: str,
    indexer: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """Normalize HF config into the canonical DeepSeek-class MLA + MoE geometry dict."""
    cfg = load_language_backbone_config(hf_id, path=path, config_dir=config_dir)
    ext = cfg.get("simopus")
    ext = ext if isinstance(ext, dict) else {}
    num_layers = int(cfg["num_hidden_layers"])
    hidden = int(cfg["hidden_size"])
    dense_inter = int(
        cfg.get("intermediate_size") or cfg.get("dense_intermediate_size") or hidden * 4
    )
    moe_intermediate_size = int(
        cfg.get("moe_intermediate_size")
        or cfg.get("shared_intermediate_size")
        or dense_inter
    )
    geometry: dict[str, Any] = {
        "name": str(ext.get("preset_name") or hf_id.split("/")[-1].lower()),
        "num_layers": num_layers,
        "num_dense_layers": dense_layer_prefix(cfg, num_layers=num_layers),
        "hidden_size": hidden,
        "routed_expert_hidden_size": int(
            cfg.get("routed_expert_hidden_size") or hidden
        ),
        "dense_intermediate_size": dense_inter,
        "moe_intermediate_size": moe_intermediate_size,
        "num_mla_heads": int(cfg.get("num_attention_heads", cfg.get("num_heads", 1))),
        "num_experts_per_tok": experts_per_token(cfg),
        "num_experts": routed_expert_count(cfg),
        "num_shared_experts": int(
            cfg.get("n_shared_experts", cfg.get("num_shared_experts", 1))
        ),
        "gemm_quant": str(ext.get("gemm_quant", GEMMQuantMode.fp8_block.value)),
        "moe_quant": str(ext.get("moe_quant", MoEQuantMode.fp8_block.value)),
        "attn_dtype": str(ext.get("attn_dtype", "bfloat16")),
        "kv_cache_dtype": str(ext.get("kv_cache_dtype", "fp8")),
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
        "decode_runtime_calibrations": dict(ext.get("decode_runtime_calibrations", {})),
        "prefill_runtime_calibrations": dict(
            ext.get("prefill_runtime_calibrations", {})
        ),
        "ragged_runtime_calibrations": dict(ext.get("ragged_runtime_calibrations", {})),
        "attention_type": attention_type,
        "exec_mode": str(ext.get("exec_mode", "cuda_graph")),
        "kv_cache_layout": "mla_latent",
        "kv_lora_rank": int(cfg.get("kv_lora_rank", ext.get("kv_lora_rank", 512))),
        "qk_rope_head_dim": int(
            cfg.get("qk_rope_head_dim", ext.get("qk_rope_head_dim", 64))
        ),
        "kv_rope_dtype": str(ext.get("kv_rope_dtype", "bfloat16")),
    }
    if indexer:
        geometry.update(indexer)
    if layer_types := cfg.get("layer_types"):
        geometry["layer_types"] = list(layer_types)
    return geometry


def register_mla_moe_family(name: str, *, build_geometry) -> None:
    register_family(
        name,
        FamilySpec(
            runtime_vars=_RUNTIME_VARS,
            build_geometry=build_geometry,
            build_op_graph=build_deepseek_op_graph,
            build_phase_model=lambda database, geometry, op_graph: DeepSeekPredict(
                database, geometry, op_graph
            ),
            bind_runtime=bind_deepseek_runtime,
        ),
    )
