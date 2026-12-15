"""Kimi K3 family template: KDA + Gated MLA + Stable LatentMoE.

HF ``linear_attn_config`` is 1-indexed: ``is_kda_layer(i)`` when ``(i + 1) in kda_layers``.
Gated MLA layers are ``full_attn_layers``. The first FFN is dense and the remaining
layers use Stable LatentMoE, as declared by ``first_k_dense_replace``.

MLA module collect/predict rows stay on the ``kda`` attention-type axis for Gated
MLA compatibility. KDA has separate full-module silicon tables so its recurrent
kernel and projections are never represented by a fitted constant.
"""

from __future__ import annotations

from simopus.sdk.estimator.models.model_config import load_language_backbone_config

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from simopus.sdk.estimator.models.umd.description import (
    FamilySpec,
    OpGraph,
    OpNode,
    register_family,
)
from simopus.sdk.estimator.models.umd.templates._mla_moe_family import (
    build_mla_moe_geometry,
)
from simopus.sdk.estimator.models.umd.templates.deepseek import (
    DeepSeekPredict,
    _DECODE_STEP_COMM,
    _RUNTIME_VARS,
    _decode_step_ar_node,
    _dense_ffn_block_node,
    _dense_ffn_nodes,
    _mla_module_node,
    _micro_node,
    _moe_ffn_nodes,
    _shared_ffn_block_node,
    _tp_ar_node,
    bind_deepseek_runtime,
)
from simopus.sdk.contracts.runtime.defaults import DEEPSEEK_RUNTIME_DEFAULTS


def _one_indexed_layer_ids(raw: Any) -> list[int]:
    if not isinstance(raw, list):
        return []
    return [int(layer) for layer in raw]


def _kimi_attention_layers(
    cfg: Mapping[str, Any], *, num_layers: int
) -> tuple[list[int], list[int]]:
    lac = cfg.get("linear_attn_config")
    lac = lac if isinstance(lac, dict) else {}
    kda_ids = _one_indexed_layer_ids(lac.get("kda_layers"))
    gated_ids = _one_indexed_layer_ids(lac.get("full_attn_layers"))
    if not gated_ids:
        kda_set = set(kda_ids)
        gated_ids = [idx for idx in range(1, num_layers + 1) if idx not in kda_set]
    if not kda_ids:
        gated_set = set(gated_ids)
        kda_ids = [idx for idx in range(1, num_layers + 1) if idx not in gated_set]
    covered = set(kda_ids) | set(gated_ids)
    expected = set(range(1, num_layers + 1))
    if covered != expected or set(kda_ids) & set(gated_ids):
        raise ValueError(
            "Kimi K3 linear_attn_config must partition 1..num_layers into "
            f"kda_layers and full_attn_layers; got kda={len(kda_ids)} "
            f"gated_mla={len(gated_ids)} num_layers={num_layers}"
        )
    return kda_ids, gated_ids


def build_kimik3_geometry(
    hf_id: str,
    *,
    path: str | Path | None = None,
    config_dir: str | Path | None = None,
) -> dict[str, Any]:
    cfg = load_language_backbone_config(hf_id, path=path, config_dir=config_dir)
    ext = cfg.get("simopus")
    ext = ext if isinstance(ext, dict) else {}
    geometry = build_mla_moe_geometry(
        hf_id,
        path=path,
        config_dir=config_dir,
        attention_type="hybrid",
    )
    kda_ids, gated_ids = _kimi_attention_layers(
        cfg, num_layers=int(geometry["num_layers"])
    )
    geometry["attn_dtype"] = str(
        ext.get("attn_dtype", geometry.get("attn_dtype", "bfloat16"))
    )
    # The signed MI355X SGLang recipe serves Kimi K3 with fp8 KV.
    geometry["kv_cache_dtype"] = str(ext.get("kv_cache_dtype", "fp8"))
    geometry["kda_layers"] = kda_ids
    geometry["gated_mla_layers"] = gated_ids
    geometry["linear_attention_layers"] = len(kda_ids)
    geometry["gated_mla_layer_count"] = len(gated_ids)
    lac = cfg.get("linear_attn_config")
    lac = lac if isinstance(lac, dict) else {}
    geometry["kda_num_heads"] = int(lac.get("num_heads", geometry["num_mla_heads"]))
    geometry["kda_head_dim"] = int(lac.get("head_dim", 128))
    geometry["kda_conv_kernel_size"] = int(lac.get("short_conv_kernel_size", 4))
    geometry["kda_conv_state_dtype"] = str(ext.get("kda_conv_state_dtype", "bfloat16"))
    geometry["kda_temporal_state_dtype"] = str(
        ext.get("kda_temporal_state_dtype", "float32")
    )
    # SGLang's MambaRadixCache restores KDA recurrent state copy-on-write and
    # reuses MLA KV for the matched prefix. The extend forward therefore runs
    # KDA on E new tokens while Gated MLA attends over P + E.
    geometry["prefix_cache_supported"] = True
    # K3 has exact (P, E) MLA rows and does not use DeepSeek's profile-bound
    # affine prefix residual. Supplying the observed execution profile must
    # preserve exact-row prediction instead of requiring that unrelated fit.
    geometry["prefix_extend_profile_policy"] = "exact_rows"
    geometry["kv_cache_layout"] = "hybrid_kda_mla"
    # One attention-output and one FFN-output custom AR per layer, plus the
    # post-embedding AR: 2*93+1 = 187 for Kimi-K3.
    geometry["kimik3_decode_allreduce_count"] = 2 * int(geometry["num_layers"]) + 1
    geometry["decode_forward_runtime_calibrations"] = dict(
        ext.get("decode_forward_runtime_calibrations", {})
    )
    return geometry


def _kda_node(node_id: str, op: str, *, is_prefill: bool, sequence: Any) -> OpNode:
    shape: dict[str, Any] = {
        "model_path": "model_path",
        "architecture": "architecture",
        "attn_dtype": "attn_dtype",
        "conv_state_dtype": "kda_conv_state_dtype",
        "temporal_state_dtype": "kda_temporal_state_dtype",
        "quant": "gemm_quant",
        "num_heads": ["div", "kda_num_heads", "tp"],
        "head_dim": "kda_head_dim",
        "batch_size": "B",
        "tp_size": "tp",
        "exec_mode": "exec_mode",
        "num_tokens": "B",
    }
    if is_prefill:
        shape["extend_len"] = sequence
        shape["num_tokens"] = ["mul", "B", sequence]
    else:
        # KDA decode consumes a recurrent state, so its cost is independent of
        # the accumulated KV prefix. One initialized step is sufficient to collect it.
        shape["prefix_len"] = 1
    return OpNode(
        id=node_id,
        op=op,
        layer_group="kda",
        shape=shape,
    )


def _gated_mla_node(
    node_id: str,
    op: str,
    *,
    seq_key: str,
    seq_var: Any,
    num_tokens: Any,
    cond: Any | None = None,
) -> OpNode:
    node = _mla_module_node(
        node_id,
        op,
        seq_key=seq_key,
        seq_var=seq_var,
        num_tokens=num_tokens,
        cond=cond,
    )
    shape = dict(node.shape)
    # Keep the collected MLA axis as ``kda`` (Aiter Gated-MLA dummy / existing PerfDB).
    shape["attention_type"] = ["lit", "kda"]
    # Kimi TP4 has 24 local MLA heads. Aiter rejects that geometry, while the
    # SGLang Triton path executes it exactly; pin this family instead of using
    # the generic Aiter dispatch or nearest-head substitution.
    shape["kernel_source"] = ["lit", "triton"]
    return OpNode(
        id=node.id,
        op=node.op,
        shape=shape,
        count=node.count,
        cond=node.cond,
        layer_group="gated_mla",
    )


_PREFILL_COMPOSITION = [
    "scale",
    "pp_wall_multiplier",
    [
        "max",
        ["const", 0.0],
        [
            "sum",
            [
                "scale",
                "prefill_latency_correction_selected",
                [
                    "sum",
                    ["repeat", "kda", ["sum", ["node", "kda_prefill"]]],
                    ["repeat", "gated_mla", ["sum", ["node", "mla_prefill"]]],
                    [
                        "repeat",
                        "all",
                        ["sum", ["node", "micro_prefill"], ["node", "tp_ar"]],
                    ],
                    [
                        "repeat",
                        "dense",
                        ["sum", ["node", "gate"], ["node", "up"], ["node", "down"]],
                    ],
                    ["repeat", "moe", ["sum", ["node", "latent_moe"]]],
                ],
            ],
            ["const", "prefill_latency_intercept_ms_selected"],
        ],
    ],
]

_TP8_DECODE_COMPOSITION = [
    "sum",
    ["repeat", "kda", ["sum", ["node", "kda_decode"]]],
    ["repeat", "gated_mla", ["sum", ["node", "mla_decode"]]],
    ["repeat", "all", ["sum", ["node", "micro_decode"]]],
    ["repeat", "dense", ["sum", ["node", "dense_ffn"]]],
    [
        "repeat",
        "moe",
        [
            "sum",
            ["node", "moe_front_tail"],
            # Overlapped fused-front path is wall-clock max(routed, shared).
            # Serial CUDA-graph traces pack min(routed, shared) into front_tail
            # so this operator still equals the measured serial sum.
            ["max", ["node", "moe_routed"], ["node", "moe_shared"]],
        ],
    ],
    ["scale", "kimik3_decode_allreduce_count", ["node", "custom_ar"]],
    # Sampler / embedding / graph-local kernels that are not inside any layer.
    ["node", "outside"],
]

_LEGACY_DECODE_COMPOSITION = [
    "sum",
    ["repeat", "kda", ["sum", ["node", "kda_decode_legacy"]]],
    ["repeat", "gated_mla", ["sum", ["node", "mla_decode"]]],
    ["repeat", "all", ["sum", ["node", "micro_decode_legacy"]]],
    ["repeat", "dense", ["sum", ["node", "dense_ffn_legacy"]]],
    [
        "repeat",
        "moe",
        [
            "max",
            ["node", "shared_ffn_legacy"],
            ["sum", ["node", "router_legacy"], ["node", "routed_moe_legacy"]],
        ],
    ],
    _DECODE_STEP_COMM,
]

_DECODE_COMPOSITION = [
    "scale",
    "pp_wall_multiplier",
    [
        "select",
        ["and", ["eq", "tp", 8], ["le", "B", 64]],
        _TP8_DECODE_COMPOSITION,
        _LEGACY_DECODE_COMPOSITION,
    ],
]


def _latent_moe_node(*, tokens: Any, is_prefill: bool) -> OpNode:
    """Complete Stable LatentMoE half-layer from full-model kernel traces."""
    return OpNode(
        id="latent_moe",
        op=(
            "kimik3_latent_moe_prefill_module"
            if is_prefill
            else "kimik3_latent_moe_decode_module"
        ),
        layer_group="moe",
        shape={
            "model_path": "model_path",
            "architecture": "architecture",
            "num_tokens": tokens,
            "hidden_size": "hidden_size",
            "routed_expert_hidden_size": "routed_expert_hidden_size",
            "num_experts": "num_experts",
            "num_shared_experts": "num_shared_experts",
            "num_experts_per_tok": "num_experts_per_tok",
            "moe_intermediate_size": "moe_intermediate_size",
            "quant": ["lit", "mxfp4"],
            "moe_tp_size": "moe_tp_size",
            "moe_ep_size": "ep",
            "distribution": ["lit", "balanced"],
            "exec_mode": ["lit", "eager" if is_prefill else "cuda_graph"],
        },
    )


def _decode_micro_node() -> OpNode:
    """Per-layer norm/residual GPU work."""
    return _decode_component_node("micro_decode", "micro", layer_group="all")


def _decode_component_node(
    node_id: str,
    component: str,
    *,
    layer_group: str,
    kernel_source: str = "rocprof",
) -> OpNode:
    return OpNode(
        id=node_id,
        op="kimik3_decode_component",
        layer_group=layer_group,
        shape={
            "component": ["lit", component],
            "batch_size": "B",
            "tp_size": "tp",
            "moe_ep_size": "ep",
            "exec_mode": ["lit", "cuda_graph"],
            "kernel_source": ["lit", kernel_source],
        },
        cond=["and", ["eq", "tp", 8], ["le", "B", 64]],
    )


def build_kimik3_op_graph(geometry: Mapping[str, Any]) -> OpGraph:
    prefill_extend = ["sub", "S", "P"]
    prefill_tokens = ["mul", "B", prefill_extend]
    kda_layers = int(geometry["linear_attention_layers"])
    gated_layers = int(geometry["gated_mla_layer_count"])
    num_layers = int(geometry["num_layers"])
    dense_layers = int(geometry["num_dense_layers"])
    moe_layers = num_layers - dense_layers
    prefill = [
        _kda_node(
            "kda_prefill",
            "kda_prefill_module",
            is_prefill=True,
            sequence=prefill_extend,
        ),
        _gated_mla_node(
            "mla_prefill",
            "mla_prefill_module",
            seq_key="extend_len",
            seq_var=prefill_extend,
            num_tokens=prefill_tokens,
        ),
        _micro_node("micro_prefill", tokens=prefill_tokens),
        *_dense_ffn_nodes(tokens=prefill_tokens),
        _latent_moe_node(tokens=prefill_tokens, is_prefill=True),
        _tp_ar_node(tokens=prefill_tokens),
    ]
    routed_legacy = [
        OpNode(
            id=f"{node.id}_legacy",
            op=node.op,
            shape=node.shape,
            count=node.count,
            cond=node.cond,
            layer_group=node.layer_group,
        )
        for node in _moe_ffn_nodes(tokens="B", distribution="moe_distribution")
        if node.id in ("router", "routed_moe")
    ]
    decode = [
        _decode_component_node("kda_decode", "kda_compute", layer_group="kda"),
        _gated_mla_node(
            "mla_decode",
            "mla_decode_module",
            seq_key="prefix_len",
            seq_var="G",
            num_tokens="B",
        ),
        _decode_micro_node(),
        _decode_component_node("dense_ffn", "dense_ffn_compute", layer_group="dense"),
        _decode_component_node("moe_front_tail", "moe_front_tail", layer_group="moe"),
        _decode_component_node("moe_routed", "moe_routed", layer_group="moe"),
        _decode_component_node("moe_shared", "moe_shared", layer_group="moe"),
        _decode_component_node("custom_ar", "custom_allreduce", layer_group="step"),
        _decode_component_node("outside", "outside_layers", layer_group="step"),
        _kda_node(
            "kda_decode_legacy",
            "kda_decode_module",
            is_prefill=False,
            sequence=1,
        ),
        _micro_node("micro_decode_legacy", tokens="B"),
        OpNode(
            id="dense_ffn_legacy",
            op=_dense_ffn_block_node(tokens="B").op,
            shape=_dense_ffn_block_node(tokens="B").shape,
            layer_group="dense",
        ),
        OpNode(
            id="shared_ffn_legacy",
            op=_shared_ffn_block_node(tokens="B").op,
            shape=_shared_ffn_block_node(tokens="B").shape,
            layer_group="moe",
        ),
        *routed_legacy,
        _decode_step_ar_node(tokens="B"),
    ]
    return OpGraph(
        prefill=tuple(prefill),
        decode=tuple(decode),
        layer_repeat={
            "kda": kda_layers,
            "gated_mla": gated_layers,
            "all": num_layers,
            "dense": dense_layers,
            "moe": moe_layers,
            "step": 1,
        },
        prefill_composition=_PREFILL_COMPOSITION,
        decode_composition=_DECODE_COMPOSITION,
    )


register_family(
    "KIMIK3",
    FamilySpec(
        # The decode components are traced in a server without attention data
        # parallelism and keyed by tp_size alone: a point describes no attention DP.
        runtime_vars=tuple(var for var in _RUNTIME_VARS if var != "attention_dp_size"),
        build_geometry=build_kimik3_geometry,
        build_op_graph=build_kimik3_op_graph,
        build_phase_model=lambda database, geometry, op_graph: DeepSeekPredict(
            database,
            {**DEEPSEEK_RUNTIME_DEFAULTS, **geometry},
            op_graph,
        ),
        bind_runtime=bind_deepseek_runtime,
        runtime_defaults=DEEPSEEK_RUNTIME_DEFAULTS,
        prefix_extend_models=frozenset({"moonshotai/Kimi-K3"}),
    ),
)
