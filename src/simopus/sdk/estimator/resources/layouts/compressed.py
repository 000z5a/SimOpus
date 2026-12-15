"""Offline paged compressed attention inventories for DeepSeek V4 and V4.1.

The presets declare loaded AMD storage, including page padding, compressor state,
GPU Engram tables, and rotary buffers. Kernel scratch and optional draft modules
remain explicit runtime reserves rather than inferred checkpoint parameters.
"""

from __future__ import annotations

from collections.abc import Mapping

from simopus.sdk.estimator.resources.layouts.common import (
    _boolean,
    _divide,
    _hc,
    _integer,
    _Inventory,
    _runtime_allocations,
    _scale_workspace,
    _unsupported,
)
from simopus.sdk.estimator.resources.contracts import (
    CacheAllocation,
    ResourceBuildOptions,
    ResourceError,
    ResourceTensor,
    TensorPlacement,
    TensorStorage,
)

_BF16 = TensorStorage("plain", "bfloat16")
_FP32 = TensorStorage("plain", "float32")
_INT32 = TensorStorage("plain", "int32")


def _align(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def _layer_ids(config, key, layers):
    values = config.get(key, ())
    if (
        not isinstance(values, (list, tuple))
        or any(type(value) is not int or not 0 <= value < layers for value in values)
        or len(set(values)) != len(values)
    ):
        raise ResourceError("invalid_model_config", f"invalid {key}", field=key)
    return tuple(values)


def _compressed_config(config, is_v41):
    if not is_v41:
        return dict(config)
    text = config.get("text_config")
    if not isinstance(text, Mapping):
        raise ResourceError("invalid_model_config", "V4.1 requires text_config")
    language = dict(text)
    language["quantization_config"] = config.get("quantization_config")
    language.setdefault("torch_dtype", config.get("torch_dtype", config.get("dtype")))
    return language


def _compressor(inv, prefix, stage, ratio, dim):
    overlap = 2 if ratio == 4 else 1
    inv.add(
        f"{prefix}.ape",
        "compression_weight",
        (ratio, overlap * dim),
        stage,
        storage=_FP32,
    )
    inv.linear(
        f"{prefix}.wkv_gate", (2 * overlap * dim, inv.hidden), stage, storage=_BF16
    )
    inv.add(f"{prefix}.norm.weight", "normalization", (dim,), stage, storage=_FP32)


def _rotary(inv, prefix, stage, ratio, rope_dim, positions):
    # complex64 [positions, rope_dim/2] is equivalently two FP32 coordinates.
    inv.add(
        f"{prefix}.freqs_cis",
        "auxiliary_buffer",
        (positions, rope_dim),
        stage,
        storage=_FP32,
        alias=f"rotary_{'compressed' if ratio else 'swa'}",
    )
    scaling = inv.config.get("rope_scaling", {})
    if ratio:
        if not isinstance(scaling, Mapping):
            raise ResourceError(
                "invalid_model_config", "rope_scaling must be an object"
            )
        original = _integer(scaling, "original_max_position_embeddings")
        factor = scaling.get("factor", 1)
        if type(factor) not in (int, float) or factor <= 0:
            raise _unsupported("rotary scale factor must be positive")
        length = original * factor
        if isinstance(length, float) and not length.is_integer():
            raise _unsupported("rotary cache length must be an integer")
        wrapper_positions = int(length)
    else:
        wrapper_positions = positions
    inv.add(
        f"{prefix}.rotary_emb.cos_sin_cache",
        "auxiliary_buffer",
        (wrapper_positions, rope_dim),
        stage,
        storage=_FP32,
        alias=f"rotary_wrapper_{'compressed' if ratio else 'swa'}",
    )
    for name in ("cos_cache", "sin_cache"):
        inv.add(
            f"{prefix}.{name}",
            "auxiliary_buffer",
            (positions, rope_dim // 2),
            stage,
            storage=_BF16,
        )


def _engram(inv, config, slots, mult):
    layers = _layer_ids(config, "engram_layer_ids", inv.layers)
    counts = config.get("engram_num_embeddings", ())
    if (
        not isinstance(counts, (list, tuple))
        or len(counts) != len(layers)
        or any(type(n) is not int or n < 1 for n in counts)
    ):
        raise ResourceError("invalid_model_config", "invalid Engram embedding counts")
    if not layers:
        return
    dim = _integer(config, "engram_head_dim")
    _divide(dim, 32, "engram_head_dim")
    ngram = _integer(config, "engram_max_ngram_size", minimum=2)
    heads = _integer(config, "engram_n_heads")
    table_storage = TensorStorage("fp8_block", "float8_e4m3fn", (1, 32), "uint8")
    for layer, rows in zip(layers, counts):
        if rows < inv.topology.tp_size:
            raise _unsupported("Engram table has empty TP shards")
        stage = inv.stage(layer)
        prefix = f"model.layers.{layer}.engram"
        placements = tuple(
            TensorPlacement(
                stage * inv.topology.tp_size + rank,
                rank,
                stage,
                (
                    rows * (rank + 1) // inv.topology.tp_size
                    - rows * rank // inv.topology.tp_size,
                    dim,
                ),
            )
            for rank in range(inv.topology.tp_size)
        )
        inv.tensors.append(
            ResourceTensor(
                f"{prefix}.embed.weight",
                "embedding",
                (rows, dim),
                table_storage,
                placements,
            )
        )
        inv.linear(
            f"{prefix}.wkv", ((mult + 1) * inv.hidden, (ngram - 1) * heads * dim), stage
        )
        for name in ("q_weight", "k_weight"):
            inv.add(f"{prefix}.{name}", "mixing_weight", (mult, inv.hidden), stage)
    # Hash constants are shared by the language model, not duplicated per layer.
    inv.add(
        "model.engram_hasher.history",
        "auxiliary_buffer",
        (slots + 1, ngram - 1),
        0,
        storage=_INT32,
    )
    for name, shape in (
        ("token_map", (inv.vocab,)),
        ("multipliers", (len(layers), ngram)),
        ("primes", (len(layers), ngram - 1, heads)),
        ("offsets", (len(layers), (ngram - 1) * heads)),
    ):
        inv.add(
            f"model.engram_hasher.{name}",
            "auxiliary_buffer",
            shape,
            0,
            storage=TensorStorage("plain", "int64"),
        )


def _pools(inv, ratios, owners, options, page_size, slots, is_v41):
    swa = options.swa_token_capacity
    state_bytes = 4 if options.state_dtype == "float32" else 2
    row, stride = (528, 512) if is_v41 else (584, 576)
    compressed_row, compressed_stride = (288, 256) if is_v41 else (584, 576)
    swa_page_bytes = _align(page_size * row, stride)
    caches = []
    for stage, count in enumerate(inv.layer_counts):
        # The ordinary AMD preset keeps a separately capped paged SWA pool.
        components = [
            (
                "swa_kv",
                0,
                count * (swa // page_size + 1) * swa_page_bytes,
                options.cache_layout,
            )
        ]
        for ratio in sorted(set(ratios) - {0}):
            owner_count = sum(inv.stage(layer) == stage for layer in owners[ratio])
            if not owner_count:
                continue
            physical_page = page_size // ratio
            page_bytes = _align(physical_page * compressed_row, compressed_stride)
            components.append(
                (
                    f"compressed_kv_r{ratio}",
                    owner_count * page_bytes,
                    owner_count * ratio * page_bytes,
                    "v41_fp4" if is_v41 else "v4_fp8_rope_bf16",
                )
            )
            if ratio in (1, 2, 4):
                # Low-ratio V4.1 pools force FP4; ordinary V4 keeps FP8 index-K.
                index_bytes = 68 if is_v41 else 132
                index_page = 64 if is_v41 else physical_page
                padding_rows = physical_page + index_page if is_v41 else page_size
                components.append(
                    (
                        f"index_k_r{ratio}",
                        owner_count * physical_page * index_bytes,
                        owner_count * padding_rows * index_bytes,
                        "fp4_ue8m0_per32" if is_v41 else "fp8_float32_per128",
                    )
                )
            if ratio == 4:
                size = swa // page_size * 8
                rows = _align(size + 8 + 1, 4)
                fixed = owner_count * rows * 4 * (512 + 128) * state_bytes
            elif ratio == 128:
                rows = _align(slots * 128 + 128 + 1, 128)
                fixed = owner_count * rows * 2 * 512 * state_bytes
            elif ratio == 2:
                rows = _align(slots * 2 + 2 + 1, 2)
                fixed = owner_count * rows * 2 * 512 * 4
            else:
                continue
            components.append(
                (
                    f"compress_state_r{ratio}",
                    0,
                    fixed,
                    "offline_fp32" if ratio == 2 else f"offline_{options.state_dtype}",
                )
            )
        for rank in range(inv.topology.tp_size):
            rank_id = stage * inv.topology.tp_size + rank
            caches.extend(
                CacheAllocation(name, layout, rank_id, slope, page_size, fixed)
                for name, slope, fixed, layout in components
            )
    return tuple(caches)


def _compressed(
    config,
    architecture,
    topology,
    dtype,
    page_size,
    shared_tp,
    options: ResourceBuildOptions,
):
    """Build a target-only inventory for an explicit offline AMD paged preset."""
    is_v41 = architecture == "DeepseekV41ForCausalLM"
    if architecture not in {"DeepseekV4ForCausalLM", "DeepseekV41ForCausalLM"}:
        raise _unsupported(
            "unknown compressed decoder architecture", architecture=architecture
        )
    if is_v41 and not options.language_model_only:
        raise ResourceError(
            "resource_scope_unsupported", "V4.1 resources cover the text decoder only"
        )
    expected = "v41_paged_fp8" if is_v41 else "v4_paged_fp8"
    if options.cache_layout != expected or dtype != "float8_e4m3fn":
        raise _unsupported(
            "compressed decoder requires its explicit FP8 paged preset",
            cache_layout=options.cache_layout,
            expected=expected,
        )
    if (
        page_size % 128
        or options.swa_token_capacity is None
        or options.swa_token_capacity % page_size
    ):
        raise _unsupported(
            "compressed paged cache requires aligned page and explicit SWA capacity"
        )
    if options.state_slots is not None:
        raise _unsupported("compressed pools use max_running_requests, not state_slots")
    if options.max_running_requests is None:
        raise _unsupported("compressed state requires explicit request-slot capacity")
    if options.state_dtype not in {"float32", "bfloat16"}:
        raise _unsupported("compressed state dtype requires float32 or bfloat16")
    slots = options.max_running_requests + 1
    if is_v41 and topology.pp_size != 1:
        raise _unsupported("V4.1 shared compressed cache requires PP=1")
    language = _compressed_config(config, is_v41)
    inv = _Inventory(language, topology)
    if (
        _boolean(language, "attention_bias")
        or _integer(language, "head_dim") != 512
        or _integer(language, "index_head_dim") != 128
    ):
        raise _unsupported(
            "compressed preset requires unbiased 512-dim latent and 128-dim index keys"
        )
    rope = _integer(language, "qk_rope_head_dim")
    if rope != 64 or _integer(language, "num_key_value_heads") != 1:
        raise _unsupported(
            "compressed preset requires one latent head and 64 RoPE dimensions"
        )
    window = _integer(language, "sliding_window")
    if options.swa_token_capacity <= window + page_size:
        raise _unsupported("SWA capacity cannot hold a request and allocation padding")
    ratios = language.get("compress_ratios")
    if not isinstance(ratios, (list, tuple)) or len(ratios) < inv.layers:
        raise ResourceError(
            "invalid_model_config", "compress_ratios must cover all target layers"
        )
    ratios = tuple(ratios[: inv.layers])
    allowed = {0, 1, 2} if is_v41 else {4, 128}
    if any(type(value) is not int or value not in allowed for value in ratios):
        raise _unsupported("unsupported target compression ratios")
    kv_sources = (
        _layer_ids(language, "kv_source_layer_ids", inv.layers)
        if is_v41
        else tuple(range(inv.layers))
    )
    index_sources = (
        _layer_ids(language, "index_source_layer_ids", inv.layers)
        if is_v41
        else tuple(layer for layer, ratio in enumerate(ratios) if ratio == 4)
    )
    if is_v41 and (
        not set(kv_sources) <= set(index_sources)
        or any(ratios[layer] == 0 for layer in index_sources)
    ):
        raise _unsupported("compressed/index source ownership is inconsistent")
    owners = {
        ratio: tuple(layer for layer in kv_sources if ratios[layer] == ratio)
        for ratio in set(ratios) - {0}
    }
    for layer, ratio in enumerate(ratios):
        if ratio and not any(source <= layer for source in owners[ratio]):
            raise _unsupported("compressed reader has no preceding owner", layer=layer)
    heads = _integer(language, "num_attention_heads")
    groups = _integer(language, "o_groups")
    _divide(heads, topology.tp_size, "num_attention_heads")
    _divide(groups, topology.tp_size, "o_groups")
    _divide(heads, groups, "attention groups")
    qrank, orank = _integer(language, "q_lora_rank"), _integer(language, "o_lora_rank")
    mult = _integer(language, "hc_mult")
    index_heads = _integer(language, "index_n_heads")
    inter = _integer(language, "moe_intermediate_size")
    experts = _integer(language, "n_routed_experts")
    num_experts_per_tok = _integer(language, "num_experts_per_tok")
    quant = language.get("quantization_config")
    expert_dtype = language.get("expert_dtype")
    if expert_dtype is None and isinstance(quant, Mapping):
        expert_dtype = quant.get("expert_dtype")
    if num_experts_per_tok > experts or expert_dtype != "fp4":
        raise _unsupported(
            "compressed preset requires declared packed FP4 routed experts"
        )
    expert_storage = TensorStorage("mxfp4_group", "fp4", (1, 32), "uint8")
    shared = _integer(language, "n_shared_experts", default=0, minimum=0)
    shared_width = topology.tp_size if shared_tp is None else shared_tp
    if (
        type(shared_width) is not int
        or shared_width < 1
        or topology.tp_size % shared_width
    ):
        raise _unsupported("invalid shared-expert TP width")
    hash_layers = _integer(language, "num_hash_layers", default=0, minimum=0)
    if hash_layers > inv.layers:
        raise ResourceError(
            "invalid_model_config", "num_hash_layers exceeds decoder layers"
        )
    positions = _integer(language, "max_position_embeddings")
    inv.ends()
    for layer, ratio in enumerate(ratios):
        stage = inv.stage(layer)
        prefix = f"model.layers.{layer}"
        attn = prefix + ".self_attn"
        inv.norms(prefix, stage)
        _hc(inv, prefix, stage, mult)
        for name, shape, axis in (
            ("wq_a", (qrank, inv.hidden), None),
            ("wkv", (512, inv.hidden), None),
            ("wq_b", (heads * 512, qrank), 0),
            ("wo_a", (groups * orank, heads * 512 // groups), 0),
            ("wo_b", (inv.hidden, groups * orank), 1),
        ):
            inv.linear(
                f"{attn}.{name}",
                shape,
                stage,
                axis=axis,
                storage=_BF16 if name == "wo_a" else None,
            )
        for name, dim in (("q_norm", qrank), ("kv_norm", 512)):
            inv.add(f"{attn}.{name}.weight", "normalization", (dim,), stage)
        inv.add(f"{attn}.attn_sink", "attention_sink", (heads,), stage, storage=_FP32)
        _rotary(inv, attn, stage, ratio, rope, positions)
        if not is_v41:
            _compressor(inv, attn + ".compressor", stage, ratio, 512)
        elif layer in kv_sources:
            inv.linear(
                attn + ".compressor.wkv", (512, inv.hidden), stage, storage=_BF16
            )
            if ratio == 2:
                inv.linear(
                    attn + ".compressor.wgate", (512, inv.hidden), stage, storage=_BF16
                )
            inv.add(
                attn + ".compressor.norm.weight",
                "normalization",
                (512,),
                stage,
                storage=_FP32,
            )
        if layer in index_sources:
            ip = attn + ".indexer"
            inv.linear(ip + ".wq_b", (index_heads * 128, qrank), stage)
            inv.linear(
                ip + ".weights_proj", (index_heads, inv.hidden), stage, storage=_BF16
            )
            if not is_v41:
                _compressor(inv, ip + ".compressor", stage, 4, 128)
            elif layer in kv_sources:
                inv.linear(ip + ".wk", (128, 512), stage, storage=_BF16)
                inv.add(
                    ip + ".k_norm.weight", "normalization", (128,), stage, storage=_FP32
                )
        mlp = prefix + ".mlp"
        inv.add(mlp + ".gate.weight", "router", (experts, inv.hidden), stage)
        if layer < hash_layers:
            inv.add(
                mlp + ".topk.tid2eid",
                "routing_table",
                (inv.vocab, num_experts_per_tok),
                stage,
                storage=_INT32,
            )
        else:
            inv.add(
                mlp + ".gate.e_score_correction_bias", "router_bias", (experts,), stage
            )
        inv.experts(
            mlp + ".experts",
            hidden=inv.hidden,
            intermediate=inter,
            experts=experts,
            stage=stage,
            storage=expert_storage,
        )
        if shared:
            inv.ffn(mlp + ".shared_experts", inter * shared, stage, width=shared_width)
    if not is_v41:
        for name, shape in (
            ("fn", (mult, mult * inv.hidden)),
            ("base", (mult,)),
            ("scale", (1,)),
        ):
            inv.add(
                "model.hc_head_" + name,
                "mixing_weight",
                shape,
                topology.pp_size - 1,
                storage=_FP32,
            )
    else:
        _engram(inv, language, slots, mult)
    # mHC retains mult-wide residuals; the attention/FFN peak is one layer.
    local_inter = _divide(
        inter, topology.tp_size // topology.ep_size, "moe_intermediate_size"
    )
    _divide(inv.hidden, 32, "FP4 expert input groups")
    _divide(local_inter, 32, "FP4 expert output groups")
    attention = 2 * heads // topology.tp_size * 512 + qrank + 512 + 4 * 512
    ffn = (
        num_experts_per_tok * (inv.hidden + 3 * local_inter)
        + 3 * inter * shared // shared_width
    )
    peak = 3 * mult * inv.hidden + max(attention, ffn)
    workspace = _scale_workspace(
        inv.linear_storage, (inv.hidden, qrank, groups * orank // topology.tp_size)
    )
    runtime = _runtime_allocations(
        inv, [peak] * topology.pp_size, [workspace] * topology.pp_size
    )
    return (
        tuple(inv.tensors),
        _pools(inv, ratios, owners, options, page_size, slots, is_v41),
        runtime,
    )
