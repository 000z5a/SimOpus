"""Kimi-K3: full attention (MLA) and delta attention (KDA) modules, LatentMoE, decode trace.

The attention modules are timed like the other MLA models
(:mod:`simopus.sdk.collector.adapters.mla_family`), on a dummy-weight runner that holds only
the language backbone, cut down to two layers and a handful of experts:

* for the MLA Collections both layers are full-attention layers;
* for the KDA Collections layer 0 is a delta-attention layer and layer 1 a full-attention
  layer, which keeps SGLang's KV pool non-empty.

The Collections that need a rank group are declared in
:mod:`simopus.sdk.collector.adapters.kimi_k3_collections`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from simopus.sdk.collector.execution.errors import UnsupportedSiliconCase
from simopus.sdk.collector.adapters import kimi_k3_collections
from simopus.sdk.collector.adapters.base import Collection, WorkItem
from simopus.sdk.collector.adapters.kimi_k3_collections import COLLECTIONS
from simopus.sdk.collector.adapters.mla_family import (
    DECODE,
    FP8_BLOCK_QUANTIZATION,
    KDA,
    KDA_DECODE,
    KDA_PREFILL,
    PREFILL,
    KdaModules,
)
from simopus.sdk.collector.sglang.attention.attention_module_compat import (
    runtime_has_native_kimik3,
)

# The Collections that run on the dummy-weight runner; the rank-group Collections build their
# own targets and are not touched by the runner hooks below.
_ON_RUNNER = KDA | {PREFILL.name, DECODE.name}

# The class SGLang's own Kimi-K3 model uses for delta attention; only it supports capture
# into a CUDA graph.
_NATIVE_KDA = ("sglang.srt.models.kimi_k3", "KimiK3DeltaAttention")


class KimiK3(KdaModules):
    """moonshotai/Kimi-K3."""

    name = "kimi-k3"
    model = "moonshotai/Kimi-K3"
    collections = (PREFILL, DECODE, KDA_PREFILL, KDA_DECODE, *COLLECTIONS)

    # The shipped weights leave self-attention in BF16; quantizing those projections
    # breaks the delta-attention prefill kernel.
    fp8_block_quantization = {
        **FP8_BLOCK_QUANTIZATION,
        "ignored_layers": ["self_attn"],
        "modules_to_not_convert": ["self_attn"],
    }

    @classmethod
    def run_environment(cls, collections: Sequence[str]) -> Mapping[str, str]:
        """Every run measures the kernel paths the server of the model selects.

        ``SGLANG_USE_AITER`` and ``SGLANG_MLA_DECODE_TUNE``: SGLang's Kimi-K3 cookbook
        serves the model on the MI355X with AITER on, the Triton attention backend and
        the tuned launch geometry of the Triton MLA decode kernel. The attention-module
        Collections take the Triton backend from their kernel source, ``triton``, whose
        settings turn AITER off; declared here, AITER stays on in them, so the
        projections, the norm and the gate of a module run as the server runs them.

        ``AITER_SITUV2_A8W4`` runs the MXFP4 experts with FP8 activations, as the
        cookbook serves them: AITER's default path, with BF16 activations, supports no
        expert parallelism. Every run holds it, so the rows of every expert-parallel
        size come from one path; SGLang also reads it when it lays out the expert
        weights.

        ``SGLANG_AITER_K3_OPT`` selects the Kimi-K3 path of the MXFP4 kernels. SGLang
        reads it when its quantization modules are imported, so every worker of a run that
        replays the full model holds it, the generic fused-MoE Collection included. A run
        of the module Collections alone measures the default path.

        Example:
            ``KimiK3.run_environment(["generic/fused_moe", "kimi-k3/trace_decode"])`` ->
            ``{"SGLANG_USE_AITER": "1", "SGLANG_MLA_DECODE_TUNE": "1",
            "AITER_SITUV2_A8W4": "1", "SGLANG_AITER_K3_OPT": "1"}``; without
            ``kimi-k3/trace_decode`` the last one is left out.
        """
        environment = {
            "SGLANG_USE_AITER": "1",
            "SGLANG_MLA_DECODE_TUNE": "1",
            "AITER_SITUV2_A8W4": "1",
        }
        if f"{cls.name}/{kimi_k3_collections.TRACE_DECODE.name}" in collections:
            environment["SGLANG_AITER_K3_OPT"] = "1"
        return environment

    # SGLang's compressed-tensors MoE cannot be built from dummy weights.
    keeps_compressed_tensors = False

    def inputs(self, collection: Collection, item: WorkItem) -> Mapping[str, Any]:
        """Map a work item to run-point inputs.

        The rank-group Collections map their own work items
        (:func:`kimi_k3_collections.run_point_inputs`).
        """
        return kimi_k3_collections.run_point_inputs(
            item, super().inputs(collection, item)
        )

    # ------------------------------------------------------------------ before the load

    def build_config(
        self,
        config: dict[str, Any],
        collection: Collection,
        inputs: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Present the language backbone as SGLang's ``kimi_linear`` model, cut down."""
        if collection.name not in _ON_RUNNER:
            return config
        kda = collection.name in KDA
        if config.get("model_type") == "kimi_k3" and isinstance(
            config.get("text_config"), dict
        ):
            heads = None if inputs is None else inputs.get("num_heads")
            config = language_backbone(
                config["text_config"],
                kda=kda,
                layers=self.dummy_layers,
                kda_heads=None if heads is None else int(heads),
                native=runtime_has_native_kimik3(),
            )
        experts = _experts(kda)
        config.update(experts)
        config["n_routed_experts"] = experts["num_experts"]
        return super().build_config(config, collection, inputs)

    def model_overrides(
        self, collection: Collection, inputs: Mapping[str, Any]
    ) -> dict[str, Any]:
        return _experts(collection.name in KDA)

    # ------------------------------------------------------------------ after the load

    def after_load(self, target: Any, collection: Collection) -> None:
        """Give the full-attention layers what a dummy load leaves out."""
        if collection.name not in _ON_RUNNER:
            return
        absorb_mla_weights(target)
        ensure_rotary_embedding(target)

    def before_graph(
        self, module: Any, collection: Collection, inputs: Mapping[str, Any]
    ) -> None:
        owner = (type(module).__module__, type(module).__name__)
        if collection.name in KDA and owner != _NATIVE_KDA:
            raise UnsupportedSiliconCase(
                "delta attention can be captured into a CUDA graph only as SGLang's own "
                f"Kimi-K3 module, not as {owner[0]}.{owner[1]}"
            )


def _experts(kda: bool) -> dict[str, int]:
    """Return the MoE of the dummy model: small enough to build next to the attention."""
    experts = 1 if kda else 8
    return {
        "num_experts": experts,
        "num_experts_per_token": min(2, experts),
        "num_shared_experts": 1,
        "num_expert_group": 1,
        "topk_group": 1,
    }


def language_backbone(
    text_config: Mapping[str, Any],
    *,
    kda: bool,
    layers: int,
    kda_heads: int | None,
    native: bool,
) -> dict[str, Any]:
    """Return the ``kimi_linear`` configuration of a homogeneous, truncated stack.

    Layer ``i`` is a delta-attention layer when ``i + 1`` is in ``kda_layers``. The two
    layer lists name exactly the layers of the stack, each once: the configuration class
    rejects a missing layer and one beyond the stack.

    Example:
        ``language_backbone(text, kda=True, layers=2, kda_heads=12, native=True)`` has
        ``linear_attn_config == {..., "kda_layers": [1], "full_attn_layers": [2],
        "num_heads": 12}`` and ``num_hidden_layers == 2``.
    """
    config = dict(text_config)
    config["architectures"] = [
        "KimiK3LinearForCausalLM" if native else "KimiLinearForCausalLM"
    ]
    config["model_type"] = "kimi_linear"
    # The MLP of the older model only implements SiLU.
    if not native and config.get("hidden_act") == "situ":
        config["hidden_act"] = "silu"
    linear_attention = config.get("linear_attn_config")
    if isinstance(linear_attention, dict):
        linear_attention = dict(linear_attention)
        if kda:
            layers = max(2, layers)
            linear_attention["kda_layers"] = [1]
            linear_attention["full_attn_layers"] = list(range(2, layers + 1))
            if kda_heads is not None:
                linear_attention["num_heads"] = kda_heads
        else:
            layers = max(1, layers)
            linear_attention["kda_layers"] = []
            linear_attention["full_attn_layers"] = list(range(1, layers + 1))
        config["linear_attn_config"] = linear_attention
        config["num_hidden_layers"] = layers
    return config


def _full_attention_layers(runner: Any) -> list[Any]:
    """Return the full-attention modules of a ``kimi_linear`` runner (none otherwise)."""
    model_config = getattr(runner, "model_config", None)
    hf_config = getattr(model_config, "hf_config", None)
    if hf_config is None or getattr(hf_config, "model_type", None) != "kimi_linear":
        return []
    layer_ids = getattr(hf_config, "full_attention_layer_ids", None)
    if layer_ids is None:
        is_kda = getattr(hf_config, "is_kda_layer", lambda _index: False)
        layer_ids = [
            index
            for index in range(int(hf_config.num_hidden_layers))
            if not is_kda(index)
        ]
    return [runner.model.model.layers[index].self_attn for index in layer_ids]


def absorb_mla_weights(runner: Any) -> None:
    """Synthesize the absorbed MLA decode weights that ``load_weights()`` would compute.

    The scale is always rewritten: the batched Triton GEMM loads it as a rank-1 tensor
    with one entry per head and fails to compile for a scalar.
    """
    import torch

    server_args = getattr(runner, "server_args", None)
    triton = getattr(server_args, "attention_backend", None) == "triton"
    for attention in _full_attention_layers(runner):
        if getattr(attention, "w_kc", None) is None:
            weight = getattr(getattr(attention, "kv_b_proj", None), "weight", None)
            if weight is None:
                continue
            w_kc, w_vc = weight.unflatten(
                0, (-1, attention.qk_nope_head_dim + attention.v_head_dim)
            ).split([attention.qk_nope_head_dim, attention.v_head_dim], dim=1)
            attention.w_kc = w_kc.transpose(1, 2).contiguous().transpose(1, 2)
            attention.w_vc = w_vc.contiguous().transpose(1, 2)
        w_kc = attention.w_kc
        shape = getattr(w_kc, "shape", None)
        heads = int(shape[0]) if shape else 1
        attention.w_scale = torch.ones(
            (heads, 1, 1) if triton else (heads,),
            dtype=torch.bfloat16 if triton else torch.float32,
            device=w_kc.device,
        )


def ensure_rotary_embedding(runner: Any) -> None:
    """Give every full-attention layer a rotary embedding on the model's device and dtype.

    The layers skip RoPE, but the absorbed attention core still reads the embedding's
    cached tables.
    """
    attentions = _full_attention_layers(runner)
    if not attentions:
        return
    from sglang.srt.layers.rotary_embedding import get_rope_wrapper

    hf_config = runner.model_config.hf_config
    parameter = next(runner.model.parameters())
    device, dtype = parameter.device, parameter.dtype
    for attention in attentions:
        if getattr(attention, "rotary_emb", None) is None:
            attention.rotary_emb = get_rope_wrapper(
                attention.qk_rope_head_dim,
                rotary_dim=attention.qk_rope_head_dim,
                max_position=int(getattr(hf_config, "max_position_embeddings", 8192)),
                base=float(getattr(hf_config, "rope_theta", 10000.0)),
                rope_scaling=getattr(hf_config, "rope_scaling", None),
                is_neox_style=not getattr(hf_config, "rope_interleave", True),
                device=device,
            )
        rotary_emb = attention.rotary_emb
        for name in ("cos_cache", "sin_cache", "cos_sin_cache"):
            table = getattr(rotary_emb, name, None)
            if table is None:
                continue
            if getattr(table, "device", None) != device or table.dtype != dtype:
                setattr(rotary_emb, name, table.to(device=device, dtype=dtype))


ADAPTERS = (KimiK3,)
