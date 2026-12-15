"""The row classes of the Collections whose tables are derived.

Column names are the CollectPlan field names, so a field has one name in the plan, in the
row and in the table. A column is stored only when the Collection varies it or a prediction
keys on it: what the run determines is a run-level column, what the model determines is in
the model's configuration file, and constants of a Collection are not stored.

A forward adds ``extend_len`` tokens to every request that has ``prefix_len`` tokens in the
KV cache. A prefill forward and a decode forward of one subject have these two coordinates,
so they are rows of one class, told apart by ``phase``; a decode forward adds one token.
"""

from __future__ import annotations

from sqlalchemy.orm import Mapped

from simopus.sdk.perfdb.schema.derive import (
    CollectionRow,
    key,
    model,
    run_level,
    start,
    value,
)

_KERNEL_SOURCE = "what the operation was realized by (aiter, hipblaslt, triton)"
_EXEC_MODE = "execution mode: eager / cuda_graph"
_EXEC_MODE_OPTIONAL = (
    "execution mode: eager / cuda_graph, or unrecorded for a point that names none"
)
_PHASE = "prefill / decode"
_PREFIX_LEN = "tokens of one request in the KV cache before the forward"
_EXTEND_LEN = "tokens the forward adds to one request; 1 in a decode row"
UNRECORDED = "unrecorded"


# --------------------------------------------------------------------------- CollectionAdapter generic


class Gemm(CollectionRow):
    """One GEMM of m x n x k through the linear entry point of its quantization."""

    __row__ = "gemm"
    __collections__ = ("generic/gemm",)

    kernel_source: Mapped[str] = key(_KERNEL_SOURCE)
    quant: Mapped[str] = key("weight quantization")
    exec_mode: Mapped[str] = key(_EXEC_MODE_OPTIONAL)
    m: Mapped[int] = key("rows (tokens)")
    n: Mapped[int] = key()
    k: Mapped[int] = key()
    latency_ms: Mapped[float] = value()


class FfnBlock(CollectionRow):
    """The gate, up and down GEMMs of one dense FFN block, timed as one target."""

    __row__ = "ffn_block"
    __collections__ = ("generic/ffn_block",)

    kernel_source: Mapped[str] = key(_KERNEL_SOURCE)
    quant: Mapped[str] = key("weight quantization")
    exec_mode: Mapped[str] = key(_EXEC_MODE)
    hidden_size: Mapped[int] = key()
    intermediate_size: Mapped[int] = key("before it is divided by tp_size")
    tp_size: Mapped[int] = key("ranks the intermediate size is divided among")
    num_tokens: Mapped[int] = key()
    latency_ms: Mapped[float] = value()


class Attn(CollectionRow):
    """One forward of the dense (MHA / GQA) attention operator, without projections."""

    __row__ = "attn"
    __collections__ = ("generic/attn_prefill", "generic/attn_decode")

    kernel_source: Mapped[str] = key(_KERNEL_SOURCE)
    attn_dtype: Mapped[str] = key()
    kv_cache_dtype: Mapped[str] = key()
    exec_mode: Mapped[str] = key(_EXEC_MODE)
    num_heads: Mapped[int] = key("attention heads per rank")
    num_kv_heads: Mapped[int] = key("KV heads per rank")
    head_dim: Mapped[int] = key()
    phase: Mapped[str] = key(_PHASE)
    batch_size: Mapped[int] = key()
    prefix_len: Mapped[int] = key(_PREFIX_LEN + "; 0 in a prefill row")
    extend_len: Mapped[int] = key(_EXTEND_LEN)
    latency_ms: Mapped[float] = value()


class FusedMoe(CollectionRow):
    """One forward of the fused MoE operator: the routed experts, without the router."""

    __row__ = "fused_moe"
    __collections__ = ("generic/fused_moe",)

    kernel_source: Mapped[str] = key(_KERNEL_SOURCE)
    quant: Mapped[str] = key("expert weight quantization")
    exec_mode: Mapped[str] = key(_EXEC_MODE_OPTIONAL)
    num_experts: Mapped[int] = key()
    num_experts_per_tok: Mapped[int] = key("experts per token")
    hidden_size: Mapped[int] = key()
    moe_intermediate_size: Mapped[int] = key("expert intermediate size")
    moe_tp_size: Mapped[int] = key()
    moe_ep_size: Mapped[int] = key()
    distribution: Mapped[str] = key("token-to-expert distribution")
    num_tokens: Mapped[int] = key("tokens before they are routed")
    latency_ms: Mapped[float] = value()


class Allreduce(CollectionRow):
    """One all-reduce of a tensor-parallel group, as rank 0 timed it."""

    __row__ = "allreduce"
    __collections__ = ("generic/allreduce",)

    tensor_dtype: Mapped[str] = key()
    tp_size: Mapped[int] = key("ranks of the group")
    size_bytes: Mapped[int] = key("message size")
    latency_ms: Mapped[float] = value()


# --------------------------------------------------------------------------- MLA family


class MlaModule(CollectionRow):
    """One forward of the attention module of an MLA-family model on one rank.

    The family is MLA (DeepSeek-R1), its sparse variant DSA (DeepSeek-V3.2, GLM-5.2 and the
    DSA layers of GLM-5.3-Flash) and the MLA layers of Kimi-K3.
    """

    __row__ = "mla_module"
    __collections__ = (
        "<model collection_adapter>/mla_prefill",
        "<model collection_adapter>/mla_decode",
    )

    model_path: Mapped[str] = model()
    kernel_source: Mapped[str] = key(_KERNEL_SOURCE)
    kv_cache_dtype: Mapped[str] = key()
    exec_mode: Mapped[str] = key(_EXEC_MODE)
    num_heads: Mapped[int] = key("attention heads per rank")
    phase: Mapped[str] = key(_PHASE)
    batch_size: Mapped[int] = key()
    prefix_len: Mapped[int] = key(_PREFIX_LEN + "; allocated, not written")
    extend_len: Mapped[int] = key(_EXTEND_LEN)
    latency_ms: Mapped[float] = value()


class MlaExtend(CollectionRow):
    """The MLA module extending a prefix a forward wrote, with its A projection; uniform batch."""

    __row__ = "mla_extend"
    __collections__ = ("deepseek-r1/mla_extend",)

    model_path: Mapped[str] = model()
    kernel_source: Mapped[str] = key(_KERNEL_SOURCE)
    kv_cache_dtype: Mapped[str] = key()
    exec_mode: Mapped[str] = key(_EXEC_MODE)
    num_heads: Mapped[int] = key("attention heads per rank")
    batch_size: Mapped[int] = key()
    prefix_len: Mapped[int] = key(_PREFIX_LEN)
    extend_len: Mapped[int] = key("tokens the forward adds to one request")
    latency_ms: Mapped[float] = value()


# --------------------------------------------------------------------------- CollectionAdapter kimi-k3


class KdaModule(CollectionRow):
    """One forward of the Kimi Delta Attention module on one rank (Kimi-K3, GLM-5.3-Flash)."""

    __row__ = "kda_module"
    __collections__ = (
        "kimi-k3/kda_prefill",
        "kimi-k3/kda_decode",
        "glm-5.3-flash/kda_prefill",
        "glm-5.3-flash/kda_decode",
    )

    model_path: Mapped[str] = model()
    exec_mode: Mapped[str] = key(_EXEC_MODE)
    num_heads: Mapped[int] = key("heads per rank")
    phase: Mapped[str] = key(_PHASE)
    batch_size: Mapped[int] = key()
    extend_len: Mapped[int] = key(_EXTEND_LEN)
    latency_ms: Mapped[float] = value()


class TraceDecode(CollectionRow):
    """One component of a kernel-traced decode step of the whole model, per layer that holds it."""

    __row__ = "trace_decode"
    __run_table__ = "trace_run"
    __collections__ = ("kimi-k3/trace_decode",)

    model_path: Mapped[str] = model()
    position: Mapped[int] = start()
    exec_mode: Mapped[str] = run_level("execution mode of the traced step")
    tp_size: Mapped[int] = run_level("tensor-parallel size of the traced model")
    moe_ep_size: Mapped[int] = run_level("expert-parallel size of the traced model")
    component: Mapped[str] = key("kda_compute, moe_routed, custom_allreduce, ...")
    batch_size: Mapped[int] = key()
    latency_ms: Mapped[float] = value("GPU busy time of the component's kernels")


# ----------------------- server family: modules (deepseek-v4-pro), prompts (deepseek-v4.1-flash)

_SERVER = ("deepseek-v4-pro/server_modules", "qwen3.8-flash-next/server_modules")


class ServerAttnModule(CollectionRow):
    """The attention module of a group of decoder layers, timed inside a server process."""

    __row__ = "server_attn_module"
    __run_table__ = "server_run"
    __collections__ = _SERVER

    model_path: Mapped[str] = model()
    position: Mapped[int] = start()
    attn_dtype: Mapped[str] = run_level("attention compute dtype the plan declares")
    kv_cache_dtype: Mapped[str] = run_level("KV cache dtype the plan declares")
    exec_mode: Mapped[str] = run_level("execution mode of the server")
    tp_size: Mapped[int] = run_level("tensor-parallel size of the server")
    attention_dp_size: Mapped[int] = run_level("attention data-parallel size")
    layer_group: Mapped[str] = key(
        "layers measured: c128, c4 (V4) / r0, r1, r2 (V4.1) / gdn, gdn_ple, qsa (Qwen4-Exp)"
    )
    phase: Mapped[str] = key(_PHASE)
    batch_size: Mapped[int] = key()
    prefix_len: Mapped[int] = key(_PREFIX_LEN + "; 0 in a prefill row")
    extend_len: Mapped[int] = key(_EXTEND_LEN)
    latency_ms: Mapped[float] = value()


class ServerPrompt(CollectionRow):
    """What a server process does with one prompt before its scheduler sees the request.

    The row depends on no fact of ``server_run``. The model of its run names the tokenizer.
    """

    __row__ = "server_prompt"
    __collections__ = ("deepseek-v4.1-flash/server_prompt",)

    model_path: Mapped[str] = model()
    kernel_source: Mapped[str] = key(
        "how the prompt reaches the server: sglang_chat / sglang_generate"
    )
    batch_size: Mapped[int] = key("prompts in handling at once")
    seq_len: Mapped[int] = key("tokens of the prompt")
    latency_ms: Mapped[float] = value()


# ------------------------------------------------------------------- MoE module of a model


class MoeModule(CollectionRow):
    """The MoE module of a model: inside a server (V4-Pro) or Kimi-K3's latent MoE."""

    __row__ = "moe_module"
    __collections__ = (*_SERVER, "kimi-k3/latent_moe")

    model_path: Mapped[str] = model()
    exec_mode: Mapped[str] = key(_EXEC_MODE)
    moe_tp_size: Mapped[int] = key("tensor-parallel size of the MoE")
    moe_ep_size: Mapped[int] = key("expert-parallel size")
    phase: Mapped[str] = key(_PHASE)
    distribution: Mapped[str] = key("token-to-expert distribution")
    num_tokens: Mapped[int] = key()
    latency_ms: Mapped[float] = value()


__all__ = [
    "UNRECORDED",
    "Allreduce",
    "Attn",
    "FfnBlock",
    "FusedMoe",
    "Gemm",
    "KdaModule",
    "MlaExtend",
    "MlaModule",
    "MoeModule",
    "ServerAttnModule",
    "ServerPrompt",
    "TraceDecode",
]
