"""DeepSeek V3.2 / GLM-5.2 / MiniMax-M3 DSA family."""

from __future__ import annotations

from simopus.sdk.estimator.models.model_config import load_language_backbone_config

from pathlib import Path
from typing import Any

from simopus.sdk.estimator.models.umd.templates._mla_moe_family import (
    build_mla_moe_geometry,
    register_mla_moe_family,
)


def _indexer_fields(cfg: dict[str, Any]) -> dict[str, int]:
    fields: dict[str, int] = {}
    for src, dst in (
        ("index_topk", "index_topk"),
        ("index_n_heads", "index_n_heads"),
        ("index_head_dim", "index_head_dim"),
    ):
        if src in cfg:
            fields[dst] = int(cfg[src])
    sparse = cfg.get("sparse_attention_config")
    if isinstance(sparse, dict):
        if "sparse_topk_blocks" in sparse:
            fields["index_topk"] = int(sparse["sparse_topk_blocks"])
        if "sparse_num_index_heads" in sparse:
            fields["index_n_heads"] = int(sparse["sparse_num_index_heads"])
        if "sparse_index_dim" in sparse:
            fields["index_head_dim"] = int(sparse["sparse_index_dim"])
    return fields


def build_deepseek_v32_geometry(
    hf_id: str,
    *,
    path: str | Path | None = None,
    config_dir: str | Path | None = None,
):
    cfg = load_language_backbone_config(hf_id, path=path, config_dir=config_dir)
    architectures = cfg.get("architectures") or []
    architecture = str(architectures[0]) if architectures else ""
    if architecture in {
        "MiniMaxM3SparseForConditionalGeneration",
        "MiniMaxM3SparseForCausalLM",
    }:
        attention_type = "msa"
    else:
        attention_type = "dsa"
    return build_mla_moe_geometry(
        hf_id,
        path=path,
        config_dir=config_dir,
        attention_type=attention_type,
        indexer=_indexer_fields(cfg),
    )


register_mla_moe_family("DEEPSEEKV32", build_geometry=build_deepseek_v32_geometry)
