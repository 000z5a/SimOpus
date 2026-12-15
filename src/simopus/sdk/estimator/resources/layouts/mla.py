"""Structural family inventory, independent of performance execution."""

from __future__ import annotations
from collections.abc import Mapping
from typing import Any
from simopus.sdk.estimator.resources.contracts import (
    CacheAllocation,
    ResourceBuildOptions,
    ResourceTopology,
    ResourceError,
    TensorStorage,
)
from simopus.sdk.estimator.resources.layouts.common import (
    _Inventory,
    _integer,
    _boolean,
    _divide,
    _unsupported,
    _cache_allocations,
    _runtime_allocations,
    _scale_workspace,
)


def _layer_pattern(config, layers, *, field, choices, default):
    values = config.get(field)
    if values is None:
        return tuple(default)
    if (
        not isinstance(values, (list, tuple))
        or len(values) != layers
        or any(not isinstance(value, str) or value not in choices for value in values)
    ):
        raise ResourceError(
            "invalid_model_config",
            f"{field} must declare one supported type per layer",
            field=field,
        )
    return tuple(values)


def _indexer_pattern(config, layers):
    frequency = _integer(config, "index_topk_freq", default=1)
    offset = config.get("index_skip_topk_offset")
    if offset is not None:
        offset = _integer(config, "index_skip_topk_offset")
    default = tuple(
        "full" if max(layer - (offset or 2) + 1, 0) % frequency == 0 else "shared"
        for layer in range(layers)
    )
    pattern = config.get("index_topk_pattern")
    if pattern is not None and config.get("indexer_types") is None:
        if (
            not isinstance(pattern, (list, tuple))
            or len(pattern) != layers
            or any(
                not isinstance(value, str) or value not in {"F", "S"}
                for value in pattern
            )
        ):
            raise _unsupported("unknown DSA top-k sharing pattern")
        default = tuple("shared" if value == "S" else "full" for value in pattern)
    values = _layer_pattern(
        config,
        layers,
        field="indexer_types",
        choices={"full", "shared"},
        default=default,
    )
    if values[0] != "full":
        raise ResourceError(
            "invalid_model_config", "first indexer layer cannot share top-k"
        )
    return values


def _mlp_pattern(config, layers):
    """Return ``dense`` or ``sparse`` for the FFN of every decoder layer."""
    dense_prefix = _integer(config, "first_k_dense_replace", default=0, minimum=0)
    if dense_prefix > layers:
        raise ResourceError(
            "invalid_model_config", "first_k_dense_replace exceeds decoder layers"
        )
    frequency = _integer(config, "moe_layer_freq", default=1)
    return _layer_pattern(
        config,
        layers,
        field="mlp_layer_types",
        choices={"dense", "sparse"},
        default=(
            "dense" if layer < dense_prefix or layer % frequency else "sparse"
            for layer in range(layers)
        ),
    )


def _deepseek_mlp(inv, layer, sparse, shared_width):
    """Add the dense FFN or the MoE of one DeepSeek-style decoder layer.

    Return its activation elements and workspace bytes per token. A MoE holds its
    router, every routed expert and the shared experts at ``shared_width`` TP.
    """
    config, stage, prefix = inv.config, inv.stage(layer), f"model.layers.{layer}.mlp"
    if not sparse:
        intermediate = _integer(config, "intermediate_size")
        local = _divide(intermediate, inv.topology.tp_size, "intermediate_size")
        inv.ffn(prefix, intermediate, stage)
        return 3 * inv.hidden + 3 * local, _scale_workspace(
            inv.linear_storage, (inv.hidden, inv.hidden, local)
        )
    intermediate = _integer(config, "moe_intermediate_size")
    experts = _integer(config, "n_routed_experts")
    top_k = _integer(config, "num_experts_per_tok")
    if top_k > experts:
        raise ResourceError(
            "invalid_model_config", "num_experts_per_tok exceeds n_routed_experts"
        )
    shared = _integer(config, "n_shared_experts", default=0, minimum=0)
    _divide(experts, inv.topology.ep_size, "n_routed_experts")
    local = _divide(
        intermediate,
        inv.topology.tp_size // inv.topology.ep_size,
        "moe_intermediate_size",
    )
    shared_local = (
        _divide(shared * intermediate, shared_width, "shared intermediate_size")
        if shared
        else 0
    )
    # SGLang's MoEGate is FP32 only under router_fp32; it does not read moe_router_dtype.
    router_dtype = (
        "float32" if config.get("router_fp32") is True else inv.plain.data_dtype
    )
    inv.add(
        f"{prefix}.gate.weight",
        "router",
        (experts, inv.hidden),
        stage,
        storage=TensorStorage("plain", router_dtype),
    )
    if config.get("topk_method") == "noaux_tc":
        inv.add(
            f"{prefix}.gate.e_score_correction_bias",
            "router_bias",
            (experts,),
            stage,
            storage=TensorStorage("plain", "float32"),
        )
    inv.experts(f"{prefix}.experts", inv.hidden, intermediate, experts, stage)
    if shared:
        inv.ffn(
            f"{prefix}.shared_experts",
            shared * intermediate,
            stage,
            width=shared_width,
        )
    # Charge top-k routed copies rather than all resident experts. No EP token
    # balancing is assumed: a rank may receive the entire forward token batch.
    cells = 3 * inv.hidden + top_k * (2 * inv.hidden + 3 * local) + 3 * shared_local
    workspace = 4 * experts + top_k * _scale_workspace(
        inv.linear_storage, (inv.hidden, inv.hidden, local)
    )
    if shared:
        workspace += _scale_workspace(
            inv.linear_storage, (inv.hidden, inv.hidden, shared_local)
        )
    return cells, workspace


def _indexer(inv, prefix, stage, norm_type):
    """Add the DSA indexer of one layer; return its activation and workspace per token.

    A pooled indexer (``index_kpool`` > 1) keeps one compressed key per pool of
    tokens. It adds the position bias and the gate of that compression and keeps its
    head weights in FP32, as SGLang's ``IndexerKPool`` allocates them.
    """
    heads = _integer(inv.config, "index_n_heads")
    head_dim = _integer(inv.config, "index_head_dim")
    kpool = _integer(inv.config, "index_kpool", default=1)
    inv.linear(
        f"{prefix}.wq_b", (heads * head_dim, _integer(inv.config, "q_lora_rank")), stage
    )
    inv.linear(f"{prefix}.wk", (head_dim, inv.hidden), stage)
    inv.linear(
        f"{prefix}.weights_proj",
        (heads, inv.hidden),
        stage,
        storage=TensorStorage("plain", "bfloat16" if kpool == 1 else "float32"),
    )
    # Logical LayerNorm uses FP32 parameters. Backend-specific BF16 conversion
    # or projection fusion is outside the declared loaded-storage inventory.
    norm_storage = (
        inv.plain if norm_type == "rms" else TensorStorage("plain", "float32")
    )
    inv.add(
        f"{prefix}.k_norm.weight",
        "normalization",
        (head_dim,),
        stage,
        storage=norm_storage,
    )
    if norm_type == "layer":
        inv.add(
            f"{prefix}.k_norm.bias",
            "normalization_bias",
            (head_dim,),
            stage,
            storage=norm_storage,
        )
    if kpool > 1:
        inv.add(
            f"{prefix}.index_kpool_compress_ape",
            "compression_weight",
            (kpool, head_dim),
            stage,
            storage=TensorStorage("plain", "float32"),
        )
        inv.add(
            f"{prefix}.index_kpool_compress_gate",
            "compression_weight",
            (head_dim, inv.hidden),
            stage,
            storage=TensorStorage("plain", "bfloat16"),
        )
    # Only projection outputs, the pooling gate and the returned indices are
    # bounded here. Context-dependent score/kernel scratch needs explicit reserve.
    cells = heads * head_dim + head_dim + heads + (kpool > 1) * head_dim
    return cells, 4 * _integer(inv.config, "index_topk")


def _dsa_caches(inv, dtype, page_size, *, kv_rank, rope_dim, pattern, layout):
    if layout == "dsa_scaled_fp8":
        if dtype != "float8_e4m3fn":
            raise _unsupported("scaled DSA cache requires FP8 e4m3 storage")
        _divide(kv_rank, 128, "scaled DSA KV block size")
        cells = kv_rank + kv_rank // 128 * 4 + rope_dim * 2
        main_layout = "dsa_mla_scaled_fp8_paged"
    else:
        cells = kv_rank + rope_dim
        main_layout = "mla_latent_raw_paged"
    return _cache_allocations(
        inv,
        layout=main_layout,
        cells_per_layer=cells,
        dtype=dtype,
        page_size=page_size,
    ) + _index_key_caches(
        inv, page_size, [layer for layer, kind in enumerate(pattern) if kind == "full"]
    )


def _index_key_caches(inv, page_size, layers, max_running_requests=None):
    """Return the replicated FP8 index-key pools of the indexer ``layers``.

    A pool stores one key with its FP32 scale per ``index_kpool`` tokens. A pooled
    index also keeps, per request row, BF16 keys and gate scores of a group not yet
    complete.
    """
    index_dim = _integer(inv.config, "index_head_dim")
    kpool = _integer(inv.config, "index_kpool", default=1)
    if index_dim != 128:
        raise _unsupported("DSA index cache requires 128-dimensional keys")
    tail_bytes = 0
    if kpool > 1:
        if page_size % kpool:
            raise _unsupported(
                "a KV page must hold whole pooled index groups",
                kv_page_size=page_size,
                index_kpool=kpool,
            )
        if max_running_requests is None:
            raise _unsupported("pooled DSA index tails require max_running_requests")
        # The request pool adds a padding row and DSATokenToKVPool one more.
        tail_bytes = 2 * (max_running_requests + 2) * kpool * index_dim * 2
    counts = [0] * inv.topology.pp_size
    for layer in layers:
        counts[inv.stage(layer)] += 1
    caches = []
    for stage, count in enumerate(counts):
        if not count:
            continue
        page_bytes = count * (index_dim + 4) * (page_size // kpool)
        for rank in range(inv.topology.tp_size):
            caches.append(
                CacheAllocation(
                    "index_key",
                    "dsa_index_fp8_scale128_paged"
                    if kpool == 1
                    else "dsa_kpool_index_fp8_scale128_paged",
                    stage * inv.topology.tp_size + rank,
                    page_bytes,
                    page_size,
                    # IndexKeyCache rounds (N + page_size + 1) // page_size.
                    fixed_bytes=page_bytes * (2 if page_size == 1 else 1)
                    + count * tail_bytes,
                )
            )
    return tuple(caches)


def _deepseek(
    config: Mapping[str, Any],
    architecture: str,
    topology: ResourceTopology,
    dtype: str,
    page_size: int,
    shared_tp: int | None,
    options: ResourceBuildOptions | None = None,
):
    options = options or ResourceBuildOptions()
    dsa = architecture in {"DeepseekV32ForCausalLM", "GlmMoeDsaForCausalLM"}
    if (architecture != "DeepseekV3ForCausalLM" and not dsa) or _boolean(
        config, "attention_bias"
    ):
        raise _unsupported(
            "MLA attention tensor layout is not implemented", architecture=architecture
        )
    if options.cache_layout != "raw" and not (
        dsa and options.cache_layout == "dsa_scaled_fp8"
    ):
        raise _unsupported("cache layout is not supported by this MLA architecture")
    if (
        any(
            config.get(field)
            for field in (
                "compress_ratios",
                "sparse_attention_config",
                "linear_attn_config",
                "layer_types",
                "index_kpool_compress",
                "routed_expert_hidden_size",
                "latent_moe_use_norm",
                "mla_use_output_gate",
                "attn_output_gate",
            )
        )
        or _integer(config, "index_kpool", default=1) != 1
    ):
        raise _unsupported("additional MLA cache or weight layout is not implemented")
    inv = _Inventory(config, topology)
    heads = _integer(config, "num_attention_heads")
    local_heads = _divide(heads, topology.tp_size, "num_attention_heads")
    q_nope = _integer(config, "qk_nope_head_dim")
    q_rope = _integer(config, "qk_rope_head_dim", minimum=0)
    v_dim = _integer(config, "v_head_dim")
    kv_rank = _integer(config, "kv_lora_rank")
    q_rank = config.get("q_lora_rank")
    if q_rank is not None:
        q_rank = _integer(config, "q_lora_rank")
    index_pattern = ()
    norm_type = config.get("index_k_norm_type", "layer")
    if dsa:
        if (
            q_rank is None
            or not isinstance(norm_type, str)
            or norm_type not in {"layer", "rms"}
        ):
            raise _unsupported("DSA requires a low-rank query and supported index norm")
        index_pattern = _indexer_pattern(config, inv.layers)
    mlp_pattern = _mlp_pattern(config, inv.layers)
    shared_width = topology.tp_size if shared_tp is None else shared_tp
    if (
        type(shared_width) is not int
        or shared_width < 1
        or topology.tp_size % shared_width
    ):
        raise _unsupported(
            "shared_expert_tp_size must divide target TP",
            shared_expert_tp_size=shared_width,
        )
    # MLA includes low-rank projection outputs and the expanded local heads.
    # The same coefficients cover prefill/decode conservatively without loading
    # a serving backend or the performance graph.
    attention_cells = (
        3 * inv.hidden
        + (q_rank or 0)
        + kv_rank
        + q_rope
        + local_heads * (2 * q_nope + q_rope + 2 * v_dim)
    )
    attention_widths = (
        (inv.hidden, inv.hidden, kv_rank, local_heads * v_dim)
        if q_rank is None
        else (inv.hidden, q_rank, inv.hidden, kv_rank, local_heads * v_dim)
    )
    attention_scales = _scale_workspace(inv.linear_storage, attention_widths)
    activation = [attention_cells] * topology.pp_size
    workspace = [attention_scales] * topology.pp_size
    inv.ends()
    for layer in range(inv.layers):
        stage = inv.stage(layer)
        prefix = f"model.layers.{layer}"
        attention = f"{prefix}.self_attn"
        inv.norms(prefix, stage)
        if q_rank is None:
            inv.linear(
                f"{attention}.q_proj",
                (heads * (q_nope + q_rope), inv.hidden),
                stage,
                axis=0,
            )
        else:
            inv.linear(f"{attention}.q_a_proj", (q_rank, inv.hidden), stage)
            inv.add(
                f"{attention}.q_a_layernorm.weight", "normalization", (q_rank,), stage
            )
            inv.linear(
                f"{attention}.q_b_proj",
                (heads * (q_nope + q_rope), q_rank),
                stage,
                axis=0,
            )
        inv.linear(
            f"{attention}.kv_a_proj_with_mqa", (kv_rank + q_rope, inv.hidden), stage
        )
        inv.add(
            f"{attention}.kv_a_layernorm.weight", "normalization", (kv_rank,), stage
        )
        inv.linear(
            f"{attention}.kv_b_proj", (heads * (q_nope + v_dim), kv_rank), stage, axis=0
        )
        inv.linear(f"{attention}.o_proj", (inv.hidden, heads * v_dim), stage, axis=1)
        if dsa and index_pattern[layer] == "full":
            cells, scratch = _indexer(inv, f"{attention}.indexer", stage, norm_type)
            activation[stage] = max(activation[stage], attention_cells + cells)
            workspace[stage] = max(workspace[stage], attention_scales + scratch)
        cells, scratch = _deepseek_mlp(
            inv, layer, mlp_pattern[layer] == "sparse", shared_width
        )
        activation[stage] = max(activation[stage], cells)
        workspace[stage] = max(workspace[stage], scratch)
    return (
        tuple(inv.tensors),
        _dsa_caches(
            inv,
            dtype,
            page_size,
            kv_rank=kv_rank,
            rope_dim=q_rope,
            pattern=index_pattern,
            layout=options.cache_layout,
        )
        if dsa
        else _cache_allocations(
            inv,
            layout="mla_latent_raw_paged",
            cells_per_layer=kv_rank + q_rope,
            dtype=dtype,
            page_size=page_size,
        ),
        _runtime_allocations(inv, activation, workspace),
    )
