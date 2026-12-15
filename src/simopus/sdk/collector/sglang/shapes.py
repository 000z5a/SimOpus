"""Typed operation inputs materialized from a CollectPlan; no default shape grids."""

from __future__ import annotations

import dataclasses

from simopus.sdk.contracts.runtime.execution import require_exec_mode


@dataclasses.dataclass(frozen=True, slots=True)
class GemmCase:
    """One GEMM benchmark: ``m x k @ k x n`` with a quantization label."""

    m: int
    n: int
    k: int
    quant: str
    exec_mode: str | None = None

    def __post_init__(self) -> None:
        if self.exec_mode is not None:
            require_exec_mode("exec_mode", self.exec_mode)


@dataclasses.dataclass(frozen=True, slots=True)
class AllreduceCase:
    """One all-reduce benchmark."""

    tensor_dtype: str
    tp_size: int
    size_bytes: int


@dataclasses.dataclass(frozen=True, slots=True)
class AttnPrefillCase:
    """One prefill attention benchmark shape."""

    batch_size: int
    seq_len: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    attn_dtype: str
    kv_cache_dtype: str


@dataclasses.dataclass(frozen=True, slots=True)
class AttnDecodeCase:
    """One decode attention benchmark shape.

    ``prefix_len`` is the pre-filled KV length; ``extend_len`` is always 1.
    """

    batch_size: int
    prefix_len: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    attn_dtype: str
    kv_cache_dtype: str


@dataclasses.dataclass(frozen=True, slots=True)
class MlaPrefillModuleCase:
    """One MLA prefill full-module benchmark shape."""

    model_path: str
    architecture: str
    attention_type: str
    batch_size: int
    seq_len: int
    prefix_len: int
    num_heads: int
    tp_size: int
    attn_dtype: str
    kv_cache_dtype: str
    gemm_type: str


@dataclasses.dataclass(frozen=True, slots=True)
class MlaDecodeModuleCase:
    """One MLA decode full-module benchmark shape."""

    model_path: str
    architecture: str
    attention_type: str
    batch_size: int
    prefix_len: int
    num_heads: int
    tp_size: int
    attn_dtype: str
    kv_cache_dtype: str
    gemm_type: str


@dataclasses.dataclass(frozen=True, slots=True)
class Dsv4AttentionCase:
    """One DeepSeek V4 server attention half-layer benchmark shape."""

    model_path: str
    architecture: str
    phase: str
    batch_size: int
    sequence_length: int
    num_heads: int
    compression_ratio: int
    sliding_window: int
    index_topk: int | None
    tp_size: int
    attention_dp_size: int
    attn_dtype: str
    kv_cache_dtype: str

    def __post_init__(self) -> None:
        if self.phase not in {"prefill", "decode"}:
            raise ValueError(f"unsupported DeepSeek V4 attention phase {self.phase!r}")
        if self.compression_ratio not in {4, 128}:
            raise ValueError(
                f"unsupported DeepSeek V4 compression ratio {self.compression_ratio}"
            )
        expected_topk = 1024 if self.compression_ratio == 4 else None
        if self.index_topk != expected_topk:
            raise ValueError(
                f"c{self.compression_ratio} DeepSeek V4 attention requires "
                f"index_topk={expected_topk!r}"
            )
        if self.sliding_window != 128:
            raise ValueError("DeepSeek V4 attention requires sliding_window=128")


@dataclasses.dataclass(frozen=True, slots=True)
class Dsv4MoeCase:
    """One DeepSeek V4 server MoE half-layer benchmark shape."""

    model_path: str
    architecture: str
    phase: str
    num_tokens: int
    hidden_size: int
    num_experts: int
    num_shared_experts: int
    num_experts_per_tok: int
    moe_intermediate_size: int
    quant: str
    moe_tp_size: int
    moe_ep_size: int
    distribution: str

    def __post_init__(self) -> None:
        if self.phase not in {"prefill", "decode"}:
            raise ValueError(f"unsupported DeepSeek V4 MoE phase {self.phase!r}")
        geometry = (
            self.hidden_size,
            self.num_experts,
            self.num_shared_experts,
            self.num_experts_per_tok,
            self.moe_intermediate_size,
            self.quant,
        )
        if geometry != (7168, 384, 1, 6, 3072, "fp4"):
            raise ValueError(f"unsupported DeepSeek V4 MoE geometry {geometry!r}")
        if self.num_tokens < 1 or self.moe_tp_size < 1 or self.moe_ep_size < 1:
            raise ValueError(
                "DeepSeek V4 MoE num_tokens, moe_tp_size, and moe_ep_size must be "
                "positive"
            )


@dataclasses.dataclass(frozen=True, slots=True)
class Kimik3LatentMoeCase:
    """One Kimi-K3 complete Stable LatentMoE half-layer benchmark shape."""

    model_path: str
    architecture: str
    phase: str
    num_tokens: int
    hidden_size: int
    routed_expert_hidden_size: int
    num_experts: int
    num_shared_experts: int
    num_experts_per_tok: int
    moe_intermediate_size: int
    quant: str
    moe_tp_size: int
    moe_ep_size: int
    distribution: str

    def __post_init__(self) -> None:
        if self.phase not in {"prefill", "decode"}:
            raise ValueError(f"unsupported Kimi-K3 LatentMoE phase {self.phase!r}")
        geometry = (
            self.hidden_size,
            self.routed_expert_hidden_size,
            self.num_experts,
            self.num_shared_experts,
            self.num_experts_per_tok,
            self.moe_intermediate_size,
            self.quant,
        )
        if geometry != (7168, 3584, 896, 2, 16, 3072, "mxfp4"):
            raise ValueError(f"unsupported Kimi-K3 LatentMoE geometry {geometry!r}")
        if self.num_tokens < 1 or self.moe_tp_size < 1 or self.moe_ep_size < 1:
            raise ValueError(
                "Kimi-K3 LatentMoE num_tokens, moe_tp_size, and moe_ep_size must be "
                "positive"
            )


@dataclasses.dataclass(frozen=True, slots=True)
class FusedMoeCase:
    """One fused MoE benchmark shape."""

    model_path: str
    hidden_size: int
    moe_intermediate_size: int
    num_experts_per_tok: int
    num_experts: int
    moe_tp_size: int
    moe_ep_size: int
    num_tokens: int
    moe_dtype: str
    distribution: str
    exec_mode: str | None = None

    def __post_init__(self) -> None:
        if self.exec_mode is not None:
            require_exec_mode("exec_mode", self.exec_mode)


@dataclasses.dataclass(frozen=True, slots=True)
class FfnBlockCase:
    """One fused FFN-block benchmark shape (gate + up + down under one CUDA graph).

    ``intermediate_size`` is the (unsharded) FFN intermediate size; the collector shards it
    by ``tp_size``.
    ``model_path`` is a label for logging/grouping only (the kernel uses numeric geometry).
    """

    model_path: str
    num_tokens: int
    hidden_size: int
    intermediate_size: int
    tp_size: int
    quant: str
    exec_mode: str
