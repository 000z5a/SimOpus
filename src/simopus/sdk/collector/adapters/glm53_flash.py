"""GLM-5.3-Flash: delta attention (KDA) and sparse attention (DSA), each measured as one module.

The attention modules are timed like those of the other MLA models
(:mod:`simopus.sdk.collector.adapters.mla_family`), on a dummy-weight runner of SGLang's own
``Glm5NextForConditionalGeneration``, the only model class with GLM's delta-attention
layers and pooled sparse-attention index. Its language model is cut down to two decoder
layers with dense FFNs, one of each attention type, so that SGLang's hybrid model has a KV
pool and a recurrent-state pool:

* for the DSA Collections (``mla_prefill``, ``mla_decode``) layer 0 is a sparse-attention
  layer and layer 1 a delta-attention layer;
* for the KDA Collections (``kda_prefill``, ``kda_decode``) layer 0 is a delta-attention
  layer and layer 1 a sparse-attention layer.

The dummy weights have the precision of the checkpoint: block-scaled FP8, with the modules
the checkpoint leaves in BF16 (the delta-attention projections, the sparse-attention
``kv_b_proj`` and indexer projections) renamed from the first decoder layer of each
attention type to the layer of that type in the cut-down stack.

The runner serves the sparse-attention layers as SGLang serves the model: with its
sparse-attention backend (``dsa``) and TileLang kernels in both phases, the only ROCm
kernels that read a pooled index (``index_kpool`` 4). The KDA Collections run without Aiter
(the ``triton`` source of the delta-attention operations), where SGLang pages sparse
attention by single tokens, which a pooled index cannot use: the sparse-attention layer
beside the measured module keeps one index key per token. Serving runs with Aiter, which
differs inside the measured module in one place: the BF16 linears of the delta attention
go through Aiter's GEMMs, and on gfx950 a batch of up to 64 tokens reaches the output
projection (``K`` of at most 2048) through Aiter's Triton ``gemm_a16w16``, where the KDA
rows time ``torch``'s linear.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, ClassVar

from simopus.sdk.collector.adapters.base import Collection
from simopus.sdk.collector.adapters.mla_family import KDA, DsaModules, KdaModules

KDA_LAYER = "linear_attention"
DSA_LAYER = "deepseek_sparse_attention"


def layer_modules(names: Sequence[str], sources: Sequence[int]) -> list[str]:
    """Rename the per-layer entries of a module list for a stack of ``sources`` layers.

    Layer ``i`` of the stack takes the entries of layer ``sources[i]`` of the full model;
    entries outside the decoder layers stay, those of other layers are left out.

    Example:
        ``layer_modules(["lm_head", "model.layers.0.self_attn.b_proj",
        "model.layers.3.self_attn.kv_b_proj"], [3, 0])`` -> ``["lm_head",
        "model.layers.0.self_attn.kv_b_proj", "model.layers.1.self_attn.b_proj"]``
    """
    renamed = [name for name in names if not name.startswith("model.layers.")]
    for layer, source in enumerate(sources):
        prefix = f"model.layers.{source}."
        renamed.extend(
            f"model.layers.{layer}.{name.removeprefix(prefix)}"
            for name in names
            if name.startswith(prefix)
        )
    return renamed


def dummy_stack(
    config: Mapping[str, Any],
    *,
    roles: Sequence[str],
    heads: int | None,
    quant: str | None,
    pooled_index: bool,
) -> dict[str, Any]:
    """Return the configuration of a GLM-5.3-Flash whose layer ``i`` has attention ``roles[i]``.

    Every layer has a dense FFN. ``heads`` sets the heads of both attention types: the
    count of one rank, which the runner builds on one device. ``quant`` is the GEMM
    precision of the run point: ``bfloat16`` drops the quantization of the checkpoint,
    any other keeps it for the layers of the stack. Without ``pooled_index`` the sparse
    attention keeps one index key per token.

    Example:
        ``dummy_stack(config, roles=("linear_attention", "deepseek_sparse_attention"),
        heads=8, quant="fp8_block", pooled_index=False)["text_config"]`` has
        ``num_hidden_layers == 2``, ``linear_attn_config["kda_layers"] == [0]``,
        ``num_attention_heads == 8`` and ``index_kpool == 1``.
    """
    stack = dict(config)
    text = dict(config["text_config"])
    sources = [text["layer_types"].index(role) for role in roles]
    layers = len(roles)
    linear = {
        **text["linear_attn_config"],
        "kda_layers": [i for i, role in enumerate(roles) if role == KDA_LAYER],
        "full_attn_layers": [i for i, role in enumerate(roles) if role != KDA_LAYER],
    }
    if heads is not None:
        linear["num_heads"] = heads
        text["num_attention_heads"] = heads
        text["num_key_value_heads"] = heads
    text.update(
        num_hidden_layers=layers,
        layer_types=list(roles),
        linear_attn_config=linear,
        mlp_layer_types=["dense"] * layers,
        first_k_dense_replace=layers,
        indexer_types=text["indexer_types"][:layers],
    )
    if not pooled_index:
        text.update(
            index_kpool=1,
            index_kpool_compress=False,
            index_kpool_always_select_tail=False,
        )
    stack["text_config"] = text
    if quant == "bfloat16":
        stack.pop("quantization_config", None)
    else:
        quantization = dict(config["quantization_config"])
        quantization["modules_to_not_convert"] = layer_modules(
            quantization["modules_to_not_convert"], sources
        )
        stack["quantization_config"] = quantization
    return stack


class Glm53Flash(KdaModules, DsaModules):
    """zai-org/GLM-5.3-Flash."""

    name = "glm-5.3-flash"
    model = "zai-org/GLM-5.3-Flash"

    # A page holds whole pooled index groups: 64 index keys of 4 tokens each.
    kv_page_size: ClassVar[int] = 256

    def build_config(
        self,
        config: dict[str, Any],
        collection: Collection,
        inputs: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Cut the language model down to the two layers of the Collection."""
        kda = collection.name in KDA
        return dummy_stack(
            config,
            roles=(KDA_LAYER, DSA_LAYER) if kda else (DSA_LAYER, KDA_LAYER),
            heads=None if inputs is None else int(inputs["num_heads"]),
            quant=None if inputs is None else inputs.get("quant"),
            pooled_index=not kda,
        )

    def server_args(
        self,
        collection: Collection,
        inputs: Mapping[str, Any],
        config: Mapping[str, Any],
    ) -> dict[str, Any]:
        return {
            **super().server_args(collection, inputs, config),
            "attention_backend": "dsa",
        }


ADAPTERS = (Glm53Flash,)
