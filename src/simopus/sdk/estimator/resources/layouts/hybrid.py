"""Hybrid GQA/GDN and MLA/KDA inventories from canonical decoder configurations."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from math import isqrt
from typing import Any

from simopus.sdk.estimator.resources.layouts.common import (
    _Inventory,
    _boolean,
    _divide,
    _hc,
    _integer,
    _padded_vocab,
    _runtime_allocations,
    _scale_workspace,
    _unsupported,
)
from simopus.sdk.estimator.resources.layouts.mla import (
    _deepseek_mlp,
    _index_key_caches,
    _indexer,
    _indexer_pattern,
    _layer_pattern,
    _mlp_pattern,
)
from simopus.sdk.estimator.resources.contracts import (
    CacheAllocation,
    ResourceError,
    TensorStorage,
)

_BYTES = {
    "bfloat16": 2,
    "float16": 2,
    "float32": 4,
    "float8_e4m3fn": 1,
    "float8_e5m2": 1,
}


def _decoder(config: Mapping[str, Any]) -> dict[str, Any]:
    text = config.get("text_config")
    if not isinstance(text, Mapping):
        raise _unsupported("hybrid architecture requires a text_config object")
    result = dict(text)
    for key in ("quantization_config", "dtype", "torch_dtype", "tie_word_embeddings"):
        if key not in result and key in config:
            result[key] = config[key]
    return result


def _shared_width(inv: _Inventory, shared_tp: int | None) -> int:
    width = inv.topology.tp_size if shared_tp is None else shared_tp
    if type(width) is not int or width < 1 or inv.topology.tp_size % width:
        raise _unsupported("shared_expert_tp_size must divide target TP")
    return width


def _hybrid_caches(inv, token_bytes, slot_bytes, page_size, options, layout):
    """Return the cache of every rank: ``token_bytes`` by layer are the paged bytes one
    token holds, ``slot_bytes`` by layer the bytes of one request-state slot."""
    if options.cache_layout != "raw":
        raise _unsupported("hybrid attention requires the raw cache layout")
    if options.state_slots is None:
        raise _unsupported("hybrid cache requires explicit state_slots")
    if (
        options.max_running_requests is not None
        and options.state_slots < options.max_running_requests
    ):
        raise _unsupported("state_slots cannot hold max_running_requests")
    page_bytes = [0] * inv.topology.pp_size
    state_bytes = [0] * inv.topology.pp_size
    for layer, value in token_bytes.items():
        page_bytes[inv.stage(layer)] += value * page_size
    for layer, value in slot_bytes.items():
        state_bytes[inv.stage(layer)] += value * (options.state_slots + 1)
    return tuple(
        CacheAllocation(
            "decoder_kv",
            layout,
            stage * inv.topology.tp_size + rank,
            page_bytes[stage],
            page_size,
            fixed_bytes=page_bytes[stage] + state_bytes[stage],
        )
        for stage in range(inv.topology.pp_size)
        for rank in range(inv.topology.tp_size)
    )


def _gqa(inv, cfg, prefix, stage):
    heads = _integer(cfg, "num_attention_heads")
    kv = _integer(cfg, "num_key_value_heads")
    dim = _integer(cfg, "head_dim")
    local_heads = _divide(heads, inv.topology.tp_size, "num_attention_heads")
    if heads % kv:
        raise _unsupported("GQA query heads must be a multiple of KV heads")
    if kv >= inv.topology.tp_size:
        local_kv = _divide(kv, inv.topology.tp_size, "num_key_value_heads")
    else:
        _divide(inv.topology.tp_size, kv, "KV head replication")
        local_kv = 1
    gate = 1 + _boolean(cfg, "attn_output_gate", True)
    for name, width, local in (
        ("q_proj", heads * dim * gate, local_heads * dim * gate),
        ("k_proj", kv * dim, local_kv * dim),
        ("v_proj", kv * dim, local_kv * dim),
    ):
        module = f"{prefix}.{name}"
        inv.add(
            module + ".weight",
            "linear_weight",
            (width, inv.hidden),
            stage,
            local_shape=(local, inv.hidden),
            storage=inv.storage_for(module),
        )
    inv.linear(f"{prefix}.o_proj", (inv.hidden, heads * dim), stage, axis=1)
    for norm in ("q_norm", "k_norm"):
        inv.add(f"{prefix}.{norm}.weight", "normalization", (dim,), stage)
    return (
        local_kv * 2 * dim,
        3 * inv.hidden + (gate + 1) * local_heads * dim + 2 * local_kv * dim,
        _scale_workspace(
            inv.storage_for(f"{prefix}.q_proj"),
            (inv.hidden, inv.hidden, inv.hidden, local_heads * dim),
        ),
    )


def _gdn(inv, cfg, prefix, stage):
    kh = _integer(cfg, "linear_num_key_heads")
    vh = _integer(cfg, "linear_num_value_heads")
    kd = _integer(cfg, "linear_key_head_dim")
    vd = _integer(cfg, "linear_value_head_dim")
    kernel = _integer(cfg, "linear_conv_kernel_dim")
    lk = _divide(kh, inv.topology.tp_size, "linear_num_key_heads")
    lv = _divide(vh, inv.topology.tp_size, "linear_num_value_heads")
    key, value = kh * kd, vh * vd
    for name, width in (
        ("in_proj_qkv", 2 * key + value),
        ("in_proj_z", value),
        ("in_proj_b", vh),
        ("in_proj_a", vh),
    ):
        inv.linear(f"{prefix}.{name}", (width, inv.hidden), stage, axis=0)
    inv.add(
        f"{prefix}.conv1d.weight",
        "convolution",
        (2 * key + value, 1, kernel),
        stage,
        local_shape=((2 * lk * kd + lv * vd), 1, kernel),
    )
    inv.add(
        f"{prefix}.A_log",
        "recurrent_parameter",
        (vh,),
        stage,
        local_shape=(lv,),
        storage=TensorStorage("plain", "float32"),
    )
    inv.add(f"{prefix}.dt_bias", "recurrent_parameter", (vh,), stage, local_shape=(lv,))
    inv.add(f"{prefix}.norm.weight", "normalization", (vd,), stage)
    inv.linear(f"{prefix}.out_proj", (inv.hidden, value), stage, axis=1)
    conv = (2 * lk * kd + lv * vd) * (kernel - 1) * _BYTES[inv.plain.data_dtype]
    temporal_cells = lv * vd * kd
    peak = 3 * inv.hidden + 2 * lk * kd + 4 * lv * vd + 2 * lv
    scales = _scale_workspace(
        inv.storage_for(f"{prefix}.in_proj_qkv"), (inv.hidden, inv.hidden, lv * vd)
    )
    return conv, temporal_cells, peak, scales + 2 * lv * 4


def _moe(inv, cfg, prefix, stage, shared_width, *, kimi=False):
    expert_key = "num_experts"
    experts = _integer(cfg, expert_key)
    num_experts_per_tok = _integer(
        cfg, "num_experts_per_token" if kimi else "num_experts_per_tok"
    )
    if num_experts_per_tok > experts:
        raise _unsupported("experts per token exceeds resident expert count")
    inter = _integer(cfg, "moe_intermediate_size")
    hidden = _integer(cfg, "routed_expert_hidden_size") if kimi else inv.hidden
    inv.add(f"{prefix}.gate.weight", "router", (experts, inv.hidden), stage)
    if kimi and cfg.get("topk_method") == "noaux_tc":
        inv.add(
            f"{prefix}.gate.e_score_correction_bias",
            "router_bias",
            (experts,),
            stage,
            storage=TensorStorage("plain", "float32"),
        )
    inv.experts(f"{prefix}.experts", hidden, inter, experts, stage)
    shared_inter = (
        _integer(cfg, "num_shared_experts", default=0, minimum=0) * inter
        if kimi
        else _integer(cfg, "shared_expert_intermediate_size", default=0, minimum=0)
    )
    if shared_inter:
        inv.ffn(
            f"{prefix}.shared_experts" if kimi else f"{prefix}.shared_expert",
            shared_inter,
            stage,
            width=shared_width,
            storage=inv.plain if kimi else None,
        )
    if kimi:
        for name, shape in (
            ("routed_expert_down_proj", (hidden, inv.hidden)),
            ("routed_expert_up_proj", (inv.hidden, hidden)),
        ):
            inv.linear(f"{prefix}.{name}", shape, stage, storage=inv.plain)
        if _boolean(cfg, "latent_moe_use_norm"):
            inv.add(
                f"{prefix}.routed_expert_norm.weight", "normalization", (hidden,), stage
            )
    else:
        inv.linear(
            f"{prefix}.shared_expert_gate", (1, inv.hidden), stage, storage=inv.plain
        )
    local_inter = _divide(
        inter, inv.topology.tp_size // inv.topology.ep_size, "moe_intermediate_size"
    )
    shared_local = (
        _divide(shared_inter, shared_width, "shared_expert_intermediate_size")
        if shared_inter
        else 0
    )
    peak = (
        3 * inv.hidden
        + num_experts_per_tok * (2 * hidden + 3 * local_inter)
        + 3 * shared_local
    )
    if kimi:
        peak += 2 * hidden
    storage = inv.resolver.for_experts(f"{prefix}.experts", "gate_proj", experts)
    scratch = 4 * experts + num_experts_per_tok * _scale_workspace(
        storage, (hidden, hidden, local_inter)
    )
    return peak, scratch


def _qwen35(config, architecture, topology, dtype, page_size, shared_tp, options):
    if not options.language_model_only:
        raise ResourceError(
            "resource_scope_unsupported",
            "Qwen3.5 resources describe only its text decoder",
        )
    if architecture not in {
        "Qwen3_5MoeForConditionalGeneration",
        "Qwen3_5MoeForCausalLM",
    }:
        raise _unsupported("Qwen3.5 resource architecture is not implemented")
    conditional = architecture == "Qwen3_5MoeForConditionalGeneration"
    cfg = (
        _decoder(config)
        if conditional or isinstance(config.get("text_config"), Mapping)
        else dict(config)
    )
    inv = _Inventory(
        cfg,
        topology,
        checkpoint_module_prefix="model.language_model" if conditional else "model",
    )
    if _boolean(cfg, "attention_bias") or cfg.get("mlp_only_layers"):
        raise _unsupported(
            "Qwen3.5 attention bias or MLP-only layers are not supported"
        )
    types = cfg.get("layer_types")
    if (
        not isinstance(types, list)
        or len(types) != inv.layers
        or any(kind not in ("linear_attention", "full_attention") for kind in types)
    ):
        raise _unsupported("Qwen3.5 layer_types must describe every decoder layer")
    full_ids = [i for i, kind in enumerate(types) if kind == "full_attention"]
    state_ids = [i for i, kind in enumerate(types) if kind == "linear_attention"]
    if not full_ids or not state_ids:
        raise _unsupported("Qwen3.5 hybrid requires full and linear attention layers")
    width = _shared_width(inv, shared_tp)
    inv.ends()
    activation, workspace = [0] * topology.pp_size, [0] * topology.pp_size
    for layer, kind in enumerate(types):
        stage = inv.stage(layer)
        prefix = f"model.layers.{layer}"
        inv.norms(prefix, stage)
        if kind == "full_attention":
            cells, attention, attention_scratch = _gqa(
                inv, cfg, f"{prefix}.self_attn", stage
            )
        else:
            conv, temporal, attention, attention_scratch = _gdn(
                inv, cfg, f"{prefix}.linear_attn", stage
            )
        ffn, scratch = _moe(inv, cfg, f"{prefix}.mlp", stage, width)
        activation[stage] = max(activation[stage], attention, ffn)
        workspace[stage] = max(workspace[stage], scratch, attention_scratch)
    caches = _hybrid_caches(
        inv,
        {layer: cells * _BYTES[dtype] for layer in full_ids},
        {layer: conv + temporal * _BYTES[options.state_dtype] for layer in state_ids},
        page_size,
        options,
        "hybrid_gqa_gdn_paged",
    )
    return tuple(inv.tensors), caches, _runtime_allocations(inv, activation, workspace)


def _primes_after(start: int, count: int) -> list[int]:
    """Return the ``count`` smallest primes above ``start``.

    Example: ``_primes_after(10, 3)`` -> ``[11, 13, 17]``
    """
    primes: list[int] = []
    candidate = start
    while len(primes) < count:
        candidate += 1
        if candidate > 1 and all(
            candidate % divisor for divisor in range(2, isqrt(candidate) + 1)
        ):
            primes.append(candidate)
    return primes


def _hyper_connection(inv, cfg, prefix, stage, *, combine):
    """Add one gated hyper-connection: its norm, low-rank read and, with ``combine``,
    its write. Every rank holds all of it."""
    count = _integer(cfg, "hc_count")
    lowrank = _integer(cfg, "hc_lowrank")
    streams = count * inv.hidden
    inv.add(f"{prefix}.hc_norm.weight", "normalization", (streams,), stage)
    inv.linear(
        f"{prefix}.input_mix_weight_down", (lowrank, streams), stage, storage=inv.plain
    )
    inv.linear(
        f"{prefix}.input_mix_weight_up", (streams, lowrank), stage, storage=inv.plain
    )
    if combine:
        inv.linear(
            f"{prefix}.block_inject_weight", (count, streams), stage, storage=inv.plain
        )


def _qsa_indexer(inv, cfg, prefix, stage):
    """Add the QSA indexer of a full-attention layer.

    Returns the cache bytes one token holds (its keys compressed by the ratio) and those
    of the pending keys of one request (one group of ``ratio`` tokens), both BF16.
    """
    heads = _integer(cfg, "indexer_n_heads")
    kv = _integer(cfg, "indexer_kv_heads")
    dim = _integer(cfg, "indexer_head_dim")
    ratio = _integer(cfg, "indexer_compress_ratio")
    inv.linear(
        f"{prefix}.index_qk_proj",
        ((heads + kv) * dim, inv.hidden),
        stage,
        storage=inv.plain,
    )
    for norm in ("q_layernorm", "k_layernorm"):
        inv.add(f"{prefix}.{norm}.weight", "normalization", (dim,), stage)
    key_bytes = kv * dim * _BYTES["bfloat16"]
    return key_bytes // ratio, ratio * key_bytes


def _ple(inv, cfg, prefix, stage, index):
    """Add the n-gram embedding layer ``index`` (in layer order) of a Qwen4-Exp decoder.

    Its table has ``(ngram_size - 1) * heads_per_ngram`` heads, head ``h`` of layer ``i``
    the ``(i * heads + h + 1)``-th prime above ``ngram_vocab_size_base - 1`` rows, and is
    split by rows over the TP ranks. Returns the bytes of the request state it keeps: the
    history of its short convolution and the n-gram context.
    """
    channels = _integer(cfg, "hc_count") * inv.hidden
    dim = _integer(cfg, "ple_embed_dim")
    ngram = _integer(cfg, "ngram_size")
    heads = (ngram - 1) * _integer(cfg, "heads_per_ngram")
    head_dim = _divide(dim, heads, "ple_embed_dim")
    sizes = _primes_after(
        _integer(cfg, "ngram_vocab_size_base") - 1, (index + 1) * heads
    )[index * heads :]
    multiple = _integer(cfg, "make_ngram_vocab_size_divisible_by")
    rows = -(-sum(sizes) // multiple) * multiple
    inv.add(
        f"{prefix}.ple_embedding.ngram_embedding.weight",
        "embedding",
        (rows, head_dim),
        stage,
        local_shape=(
            _divide(
                _padded_vocab(rows, inv.topology.tp_size), inv.topology.tp_size, "rows"
            ),
            head_dim,
        ),
    )
    inv.linear(f"{prefix}.key_proj", (channels, dim), stage, storage=inv.plain)
    inv.linear(f"{prefix}.value_proj", (inv.hidden, dim), stage, storage=inv.plain)
    for norm in ("norm_key", "norm_query", "norm_conv"):
        inv.add(f"{prefix}.{norm}.weight", "normalization", (channels,), stage)
    kernel = _integer(cfg, "ple_conv_kernel_size")
    inv.add(f"{prefix}.conv1d.weight", "convolution", (channels, 1, kernel), stage)
    history = channels * (kernel - 1) * ngram * _BYTES[inv.plain.data_dtype]
    return history + (ngram - 1) * 8


def _qwen4exp(config, architecture, topology, dtype, page_size, shared_tp, options):
    cfg = _decoder(config)
    inv = _Inventory(cfg, topology, checkpoint_module_prefix="model.language_model")
    types = cfg.get("layer_types")
    if (
        not isinstance(types, list)
        or len(types) != inv.layers
        or any(kind not in ("linear_attention", "full_attention") for kind in types)
    ):
        raise _unsupported("Qwen4-Exp layer_types must describe every decoder layer")
    ple_layers = cfg.get("ple_layer_ids") or []
    if not isinstance(ple_layers, list) or any(
        type(layer) is not int
        or not 1 <= layer <= inv.layers
        or types[layer - 1] != "linear_attention"
        for layer in ple_layers
    ):
        raise _unsupported(
            "Qwen4-Exp ple_layer_ids must name linear-attention layers, counted from 1"
        )
    # ``ple_layer_ids`` counts layers from 1.
    ple = sorted({layer - 1 for layer in ple_layers})
    width = _shared_width(inv, shared_tp)
    streams = _integer(cfg, "hc_count") * inv.hidden
    inv.ends(final_norm=False)
    _hyper_connection(
        inv, cfg, "model.hyper_connection_mixer", topology.pp_size - 1, combine=False
    )
    token_bytes: dict[int, int] = {}
    slot_bytes: dict[int, int] = {}
    activation, workspace = [0] * topology.pp_size, [0] * topology.pp_size
    for layer, kind in enumerate(types):
        stage = inv.stage(layer)
        prefix = f"model.layers.{layer}"
        for name in ("attn_hyper_connection", "mlp_hyper_connection"):
            _hyper_connection(inv, cfg, f"{prefix}.{name}", stage, combine=True)
        slot = (
            _ple(inv, cfg, f"{prefix}.ple", stage, ple.index(layer))
            if layer in ple
            else 0
        )
        if kind == "full_attention":
            cells, attention, attention_scratch = _gqa(
                inv, cfg, f"{prefix}.self_attn", stage
            )
            index_bytes, pending_bytes = _qsa_indexer(
                inv, cfg, f"{prefix}.self_attn.indexer", stage
            )
            token_bytes[layer] = cells * _BYTES[dtype] + index_bytes
            slot += pending_bytes
        else:
            conv, temporal, attention, attention_scratch = _gdn(
                inv, cfg, f"{prefix}.linear_attn", stage
            )
            slot += conv + temporal * _BYTES[options.state_dtype]
        slot_bytes[layer] = slot
        ffn, scratch = _moe(inv, cfg, f"{prefix}.mlp", stage, width)
        # The residual is ``hc_count`` streams wide, and a read normalizes all of them.
        activation[stage] = max(activation[stage], 2 * streams + max(attention, ffn))
        workspace[stage] = max(workspace[stage], scratch, attention_scratch)
    if not token_bytes or len(token_bytes) == inv.layers:
        raise _unsupported("Qwen4-Exp hybrid requires full and linear attention layers")
    caches = _hybrid_caches(
        inv, token_bytes, slot_bytes, page_size, options, "hybrid_qsa_gdn_paged"
    )
    return tuple(inv.tensors), caches, _runtime_allocations(inv, activation, workspace)


def _mla(inv, cfg, prefix, stage):
    heads = _integer(cfg, "num_attention_heads")
    local = _divide(heads, inv.topology.tp_size, "num_attention_heads")
    qrank = _integer(cfg, "q_lora_rank")
    kvrank = _integer(cfg, "kv_lora_rank")
    nope = _integer(cfg, "qk_nope_head_dim")
    rope = _integer(cfg, "qk_rope_head_dim", minimum=0)
    value = _integer(cfg, "v_head_dim")
    inv.linear(f"{prefix}.q_a_proj", (qrank, inv.hidden), stage)
    inv.linear(f"{prefix}.q_b_proj", (heads * (nope + rope), qrank), stage, axis=0)
    inv.linear(f"{prefix}.kv_a_proj_with_mqa", (kvrank + rope, inv.hidden), stage)
    inv.linear(f"{prefix}.kv_b_proj", (heads * (nope + value), kvrank), stage, axis=0)
    inv.linear(f"{prefix}.o_proj", (inv.hidden, heads * value), stage, axis=1)
    for name, size in (("q_a_layernorm", qrank), ("kv_a_layernorm", kvrank)):
        inv.add(f"{prefix}.{name}.weight", "normalization", (size,), stage)
    gate = _boolean(cfg, "mla_use_output_gate")
    if gate:
        inv.linear(f"{prefix}.g_proj", (heads * value, inv.hidden), stage, axis=0)
    peak = (
        3 * inv.hidden
        + qrank
        + kvrank
        + rope
        + local * (2 * nope + rope + (2 + gate) * value)
    )
    scales = _scale_workspace(
        inv.storage_for(f"{prefix}.q_a_proj"),
        (inv.hidden, qrank, inv.hidden, kvrank, local * value),
    )
    return kvrank + rope, peak, scales


def _kda(inv, cfg, prefix, stage):
    lac = cfg["linear_attn_config"]
    heads = _integer(lac, "num_heads")
    dim = _integer(lac, "head_dim")
    local = _divide(heads, inv.topology.tp_size, "KDA num_heads")
    kernel = _integer(lac, "short_conv_kernel_size")
    # The output gate is one full-rank projection or, like the forget gate, a
    # replicated rank-head_dim projection followed by a head-sharded expansion.
    full_rank = _boolean(lac, "use_full_rank_gate")
    low_rank = ("f",) if full_rank else ("f", "g")
    width = heads * dim
    for name in ("q", "k", "v", "g") if full_rank else ("q", "k", "v"):
        inv.linear(f"{prefix}.{name}_proj", (width, inv.hidden), stage, axis=0)
    inv.linear(f"{prefix}.b_proj", (heads, inv.hidden), stage, axis=0)
    for gate in low_rank:
        inv.linear(f"{prefix}.{gate}_a_proj", (dim, inv.hidden), stage)
        inv.linear(f"{prefix}.{gate}_b_proj", (width, dim), stage, axis=0)
    fp32 = TensorStorage("plain", "float32")
    inv.add(
        f"{prefix}.qkv_conv1d.weight",
        "convolution",
        (3 * width, 1, kernel),
        stage,
        local_shape=(3 * local * dim, 1, kernel),
        storage=fp32,
    )
    inv.add(
        f"{prefix}.dt_bias",
        "recurrent_parameter",
        (width,),
        stage,
        local_shape=(local * dim,),
        storage=fp32,
    )
    inv.add(
        f"{prefix}.A_log",
        "recurrent_parameter",
        (heads,),
        stage,
        local_shape=(local,),
        storage=fp32,
    )
    inv.add(f"{prefix}.o_norm.weight", "normalization", (dim,), stage)
    inv.linear(f"{prefix}.o_proj", (inv.hidden, width), stage, axis=1)
    conv = 3 * local * dim * (kernel - 1) * _BYTES[inv.plain.data_dtype]
    temporal = local * dim * dim
    peak = 3 * inv.hidden + 6 * local * dim + len(low_rank) * dim + local
    scales = _scale_workspace(
        inv.storage_for(f"{prefix}.q_proj"),
        (inv.hidden, inv.hidden, *(dim,) * len(low_rank), local * dim),
    )
    return conv, temporal, peak, scales + (local * dim + local) * 4


def _kimi(config, architecture, topology, dtype, page_size, shared_tp, options):
    if not options.language_model_only:
        raise ResourceError(
            "resource_scope_unsupported",
            "Kimi resources describe only its text decoder",
        )
    if architecture != "KimiK3ForConditionalGeneration":
        raise _unsupported("Kimi resource architecture is not implemented")
    cfg = _decoder(config)
    inv = _Inventory(cfg, topology)
    lac = cfg.get("linear_attn_config")
    if not isinstance(lac, Mapping):
        raise _unsupported("Kimi requires linear_attn_config")
    state, full = lac.get("kda_layers"), lac.get("full_attn_layers")
    if (
        not isinstance(state, list)
        or not isinstance(full, list)
        or any(type(v) is not int for v in state + full)
    ):
        raise _unsupported("Kimi attention layer IDs must be integer lists")
    if len(set(state + full)) != inv.layers or sorted(state + full) != list(
        range(1, inv.layers + 1)
    ):
        raise _unsupported("Kimi attention layers must partition 1..num_hidden_layers")
    state_ids, full_ids = [i - 1 for i in state], [i - 1 for i in full]
    if not state_ids or not full_ids:
        raise _unsupported("Kimi hybrid requires KDA and full attention layers")
    state_set = set(state_ids)
    dense = _integer(cfg, "first_k_dense_replace", default=0, minimum=0)
    frequency = _integer(cfg, "moe_layer_freq", default=1)
    if dense > inv.layers:
        raise _unsupported("dense layer prefix exceeds decoder layers")
    width = _shared_width(inv, shared_tp)
    block = _integer(cfg, "attn_res_block_size")
    inv.ends()
    inv.add(
        "model.output_attn_res_norm.weight",
        "normalization",
        (inv.hidden,),
        topology.pp_size - 1,
    )
    inv.linear(
        "model.output_attn_res_proj",
        (1, inv.hidden),
        topology.pp_size - 1,
        storage=inv.plain,
    )
    activation, workspace, persistent = (
        [0] * topology.pp_size,
        [0] * topology.pp_size,
        [0] * topology.pp_size,
    )
    for layer in range(inv.layers):
        stage = inv.stage(layer)
        prefix = f"model.layers.{layer}"
        inv.norms(prefix, stage)
        if layer in state_set:
            conv, temporal, attention, attention_scratch = _kda(
                inv, cfg, f"{prefix}.self_attn", stage
            )
        else:
            cells, attention, attention_scratch = _mla(
                inv, cfg, f"{prefix}.self_attn", stage
            )
        if layer < dense or layer % frequency:
            inter = _integer(cfg, "intermediate_size")
            inv.ffn(f"{prefix}.mlp", inter, stage, storage=inv.plain)
            ffn, scratch = (
                3 * inv.hidden
                + 3 * _divide(inter, topology.tp_size, "intermediate_size"),
                0,
            )
        else:
            ffn, scratch = _moe(inv, cfg, f"{prefix}.mlp", stage, width, kimi=True)
        for norm in ("self_attention_res_norm", "mlp_res_norm"):
            inv.add(f"{prefix}.{norm}.weight", "normalization", (inv.hidden,), stage)
        for proj in ("self_attention_res_proj", "mlp_res_proj"):
            inv.linear(f"{prefix}.{proj}", (1, inv.hidden), stage, storage=inv.plain)
        activation[stage] = max(activation[stage], attention, ffn)
        workspace[stage] = max(workspace[stage], scratch, attention_scratch)
        persistent[stage] = ((layer + 1 + block - 1) // block) * inv.hidden
    caches = _hybrid_caches(
        inv,
        {layer: cells * _BYTES[dtype] for layer in full_ids},
        {layer: conv + temporal * _BYTES[options.state_dtype] for layer in state_ids},
        page_size,
        options,
        "hybrid_mla_kda_paged",
    )
    runtime = tuple(
        replace(
            item,
            persistent_elements_per_token=persistent[item.rank_id // topology.tp_size],
        )
        for item in _runtime_allocations(inv, activation, workspace)
    )
    return tuple(inv.tensors), caches, runtime


def _glm5_next(config, architecture, topology, dtype, page_size, shared_tp, options):
    """Build the GLM-5-Next text decoder: KDA or DSA attention, mHC, DeepSeek FFNs.

    SGLang selects KDA layers by ``linear_attn_config.kda_layers``; ``layer_types``
    must name the same layers. DSA layers keep MLA latent KV and a pooled index-key
    cache; KDA layers keep recurrent state slots.
    """
    cfg = _decoder(config)
    inv = _Inventory(cfg, topology)
    lac = cfg.get("linear_attn_config")
    kda = lac.get("kda_layers") if isinstance(lac, Mapping) else None
    if not isinstance(kda, list) or any(type(layer) is not int for layer in kda):
        raise _unsupported("GLM-5-Next requires integer linear_attn_config.kda_layers")
    # layer_types is required, as the GLM5NEXT family requires it: without it no layer
    # has a kind, and the check below refuses the configuration.
    kinds = _layer_pattern(
        cfg,
        inv.layers,
        field="layer_types",
        choices={"linear_attention", "deepseek_sparse_attention"},
        default=(),
    )
    state_ids = [i for i, kind in enumerate(kinds) if kind == "linear_attention"]
    dsa_ids = [i for i, kind in enumerate(kinds) if kind != "linear_attention"]
    if sorted(kda) != state_ids or not state_ids or not dsa_ids:
        raise _unsupported(
            "GLM-5-Next layer_types must name the kda_layers and both attention kinds"
        )
    if _integer(cfg, "index_kpool") < 2 or not _boolean(cfg, "index_kpool_compress"):
        raise _unsupported("GLM-5-Next DSA requires the compressed pooled index")
    indexers = _indexer_pattern(cfg, inv.layers)
    mlp = _mlp_pattern(cfg, inv.layers)
    mhc = _boolean(cfg, "mhc")
    mult = _integer(cfg, "hc_mult") if mhc else 1
    width = _shared_width(inv, shared_tp)
    inv.ends()
    activation, workspace = [0] * topology.pp_size, [0] * topology.pp_size
    for layer, kind in enumerate(kinds):
        stage = inv.stage(layer)
        prefix = f"model.layers.{layer}"
        attn = f"{prefix}.self_attn"
        inv.norms(prefix, stage)
        if mhc:
            _hc(inv, prefix, stage, mult)
        if kind == "linear_attention":
            conv, temporal, attention, attention_scratch = _kda(inv, cfg, attn, stage)
        else:
            cells, attention, attention_scratch = _mla(inv, cfg, attn, stage)
            if indexers[layer] == "full":
                # The pooled indexer normalizes its keys with an FP32 LayerNorm.
                index_cells, index_scratch = _indexer(
                    inv, f"{attn}.indexer", stage, "layer"
                )
                attention += index_cells
                attention_scratch += index_scratch
        ffn, scratch = _deepseek_mlp(inv, layer, mlp[layer] == "sparse", width)
        # mHC keeps hc_mult residual streams where a plain decoder layer keeps one.
        activation[stage] = max(
            activation[stage], 3 * (mult - 1) * inv.hidden + max(attention, ffn)
        )
        workspace[stage] = max(workspace[stage], scratch, attention_scratch)
    caches = _hybrid_caches(
        inv,
        {layer: cells * _BYTES[dtype] for layer in dsa_ids},
        {layer: conv + temporal * _BYTES[options.state_dtype] for layer in state_ids},
        page_size,
        options,
        "hybrid_mla_kda_paged",
    ) + _index_key_caches(
        inv,
        page_size,
        [layer for layer in dsa_ids if indexers[layer] == "full"],
        options.max_running_requests,
    )
    return tuple(inv.tensors), caches, _runtime_allocations(inv, activation, workspace)
