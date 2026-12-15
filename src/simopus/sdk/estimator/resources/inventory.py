"""Route canonical structure to pure resource builders, independent of latency."""

from __future__ import annotations
from collections.abc import Mapping
from importlib import import_module
from typing import Any
from simopus.sdk.estimator.resources.layouts.common import _unsupported, canonical_dtype
from simopus.sdk.estimator.resources.contracts import (
    ResourceBuildOptions,
    ResourceError,
    ResourceTopology,
)

RESOURCE_LAYOUT_BUILDERS = {
    "LLAMA": ("dense", "_dense"),
    "DEEPSEEK": ("mla", "_deepseek"),
    "DEEPSEEKV32": ("mla", "_deepseek"),
    "QWEN35": ("hybrid", "_qwen35"),
    "QWEN4EXP": ("hybrid", "_qwen4exp"),
    "KIMIK3": ("hybrid", "_kimi"),
    "GLM5NEXT": ("hybrid", "_glm5_next"),
    "DEEPSEEKV4": ("compressed", "_compressed"),
    "DEEPSEEKV41": ("compressed", "_compressed"),
}


def build_resource_inventory(
    config: Mapping[str, Any],
    *,
    architecture: str,
    family: str,
    topology: ResourceTopology,
    kv_cache_dtype: str,
    kv_page_size: int,
    shared_expert_tp_size: int | None = None,
    options: ResourceBuildOptions | None = None,
):
    if not isinstance(topology, ResourceTopology):
        raise ResourceError("invalid_topology", "topology must be ResourceTopology")
    if type(kv_page_size) is not int or kv_page_size < 1:
        raise ResourceError(
            "invalid_model_config", "kv_page_size must be a positive integer"
        )
    options = ResourceBuildOptions() if options is None else options
    if not isinstance(options, ResourceBuildOptions):
        raise ResourceError(
            "invalid_resource_contract", "options must be ResourceBuildOptions"
        )
    if not options.language_model_only:
        raise ResourceError(
            "resource_scope_unsupported",
            "this resource API supports only the declared text decoder scope",
        )
    if family not in RESOURCE_LAYOUT_BUILDERS:
        raise _unsupported(
            "resource family builder is not implemented",
            family=family,
            architecture=architecture,
        )
    hybrid = family in {"QWEN35", "QWEN4EXP", "KIMIK3", "GLM5NEXT"}
    compressed = family in {"DEEPSEEKV4", "DEEPSEEKV41"}
    dsa = family == "DEEPSEEKV32"
    if not hybrid and options.state_slots is not None:
        raise _unsupported("state_slots applies only to recurrent state pools")
    if (not compressed and options.swa_token_capacity is not None) or (
        not compressed and not hybrid and options.max_running_requests is not None
    ):
        raise _unsupported("request/SWA bounds apply only to compressed window pools")
    if not compressed and options.cache_layout not in (
        {"raw", "dsa_scaled_fp8"} if dsa else {"raw"}
    ):
        raise _unsupported("cache layout is incompatible with model family")
    if family in {"LLAMA", "DEEPSEEK", "DEEPSEEKV32"}:
        if isinstance(config.get("vision_config"), Mapping) or isinstance(
            config.get("text_config"), Mapping
        ):
            raise _unsupported(
                "composite architecture has no matching resource builder"
            )
        for feature in (
            "linear_attn_config",
            "compress_ratios",
            "sparse_attention_config",
            "layer_types",
            "is_encoder_decoder",
            "use_sliding_window",
            "sliding_window",
            "routed_expert_hidden_size",
            "latent_moe_use_norm",
            "mla_use_output_gate",
            "attn_output_gate",
        ):
            if (
                feature == "sliding_window"
                and architecture == "Qwen2ForCausalLM"
                and config.get("use_sliding_window") is False
            ):
                continue
            if config.get(feature):
                raise _unsupported(
                    "additional decoder resource layout is not implemented",
                    field=feature,
                )
        if (
            "use_sliding_window" in config
            and type(config["use_sliding_window"]) is not bool
        ):
            raise _unsupported("sliding-window enable flag must be boolean")
        if not dsa and any(
            config.get(key)
            for key in ("mlp_layer_types", "indexer_types", "index_n_heads")
        ):
            raise _unsupported("indexer layout requires the DSA family")
    dtype = canonical_dtype(kv_cache_dtype, cache=True)
    module, name = RESOURCE_LAYOUT_BUILDERS[family]
    builder = getattr(
        import_module("simopus.sdk.estimator.resources.layouts." + module), name
    )
    tensors, caches, runtime = builder(
        config,
        architecture,
        topology,
        dtype,
        kv_page_size,
        shared_expert_tp_size,
        options,
    )
    layout = (
        "logical_decoder_v1:mtp_unloaded:runtime_repacking_excluded"
        if family in {"LLAMA", "DEEPSEEK"} and options == ResourceBuildOptions()
        else f"logical_loaded_v2:{family}:{options.cache_layout}:mtp_unloaded:encoder_kernel_workspace_reserved"
    )
    return tensors, caches, layout, runtime
