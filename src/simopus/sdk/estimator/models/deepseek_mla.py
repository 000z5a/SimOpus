"""DeepSeek-V3 / R1 MLA geometry and dual-path (module + kernel fallback) builders."""

from __future__ import annotations

from dataclasses import dataclass

from simopus.sdk.estimator.operations.base import Operation
from simopus.sdk.estimator.operations.composite import FallbackOp
from simopus.sdk.estimator.operations.compute.gemm import GEMM
from simopus.sdk.estimator.operations.compute.mla import (
    MlaPrefill,
    MlaDecode,
    MLABmm,
    MLAModule,
)
from simopus.sdk.contracts.database import GEMMQuantMode

# Hugging Face DeepseekV3ForCausalLM geometry (shared by DeepSeek-R1).
DEEPSEEK_HIDDEN_SIZE = 7168
DEEPSEEK_Q_LORA_RANK = 1536
DEEPSEEK_KV_LORA_RANK = 512
DEEPSEEK_MLA_DOWNSCALE = 2112
DEEPSEEK_Q_B_PROJ = 24576
DEEPSEEK_KV_B_PROJ = 32768
DEEPSEEK_MLA_HEADS = 128
DEEPSEEK_MLA_HEAD_DIM = 128
DEEPSEEK_O_PROJ_K = DEEPSEEK_MLA_HEADS * DEEPSEEK_MLA_HEAD_DIM  # 16384
# The dimensions of a head: the query projection gives its query, and the key-value
# projection its key without the rotary part and its value.
DEEPSEEK_QK_HEAD_DIM = DEEPSEEK_Q_B_PROJ // DEEPSEEK_MLA_HEADS  # 192
DEEPSEEK_QK_NOPE_HEAD_DIM = (
    DEEPSEEK_KV_B_PROJ // DEEPSEEK_MLA_HEADS - DEEPSEEK_MLA_HEAD_DIM
)  # 128
DEEPSEEK_QK_ROPE_HEAD_DIM = DEEPSEEK_QK_HEAD_DIM - DEEPSEEK_QK_NOPE_HEAD_DIM  # 64


@dataclass(frozen=True, slots=True)
class DeepSeekMlaGemmShapes:
    """Per-TP MLA linear GEMM (n, k) pairs used in kernel-level fallback."""

    downscale_n: int
    downscale_k: int
    q_b_n: int
    q_b_k: int
    kv_b_n: int
    kv_b_k: int
    o_proj_n: int
    o_proj_k: int


def deepseek_mla_gemm_shapes(*, tp_size: int) -> DeepSeekMlaGemmShapes:
    if tp_size < 1 or DEEPSEEK_MLA_HEADS % tp_size != 0:
        raise ValueError(
            f"tp_size must divide num_heads={DEEPSEEK_MLA_HEADS}, got {tp_size}"
        )
    if DEEPSEEK_Q_B_PROJ % tp_size != 0 or DEEPSEEK_KV_B_PROJ % tp_size != 0:
        raise ValueError(f"q_b/kv_b projections must be divisible by tp_size={tp_size}")
    if DEEPSEEK_O_PROJ_K % tp_size != 0:
        raise ValueError(f"o_proj k must be divisible by tp_size={tp_size}")
    return DeepSeekMlaGemmShapes(
        downscale_n=DEEPSEEK_MLA_DOWNSCALE,
        downscale_k=DEEPSEEK_HIDDEN_SIZE,
        q_b_n=DEEPSEEK_Q_B_PROJ // tp_size,
        q_b_k=DEEPSEEK_Q_LORA_RANK,
        kv_b_n=DEEPSEEK_KV_B_PROJ // tp_size,
        kv_b_k=DEEPSEEK_KV_LORA_RANK,
        o_proj_n=DEEPSEEK_HIDDEN_SIZE,
        o_proj_k=DEEPSEEK_O_PROJ_K // tp_size,
    )


def build_deepseek_mla_projection_gemms(
    *,
    name_prefix: str,
    scale_factor: float,
    num_tokens: int,
    tp_size: int,
    quant_mode: GEMMQuantMode,
) -> list[GEMM]:
    """Four block-FP8 (or bf16) linear GEMMs that surround the MLA attention core."""
    shapes = deepseek_mla_gemm_shapes(tp_size=tp_size)
    m = num_tokens
    return [
        GEMM(
            f"{name_prefix}_downscale_gemm",
            scale_factor,
            m,
            shapes.downscale_n,
            shapes.downscale_k,
            quant_mode,
        ),
        GEMM(
            f"{name_prefix}_q_b_proj_gemm",
            scale_factor,
            m,
            shapes.q_b_n,
            shapes.q_b_k,
            quant_mode,
        ),
        GEMM(
            f"{name_prefix}_kv_b_proj_gemm",
            scale_factor,
            m,
            shapes.kv_b_n,
            shapes.kv_b_k,
            quant_mode,
        ),
        GEMM(
            f"{name_prefix}_o_proj_gemm",
            scale_factor,
            m,
            shapes.o_proj_n,
            shapes.o_proj_k,
            quant_mode,
        ),
    ]


def build_deepseek_mla_prefill_kernel_fallback(
    *,
    name_prefix: str,
    scale_factor: float,
    num_tokens: int,
    tp_size: int,
    num_heads: int,
    quant_mode: GEMMQuantMode,
    attn_dtype: str = "fp8",
    kv_cache_dtype: str = "fp8",
) -> list:
    """Kernel-level MLA prefill chain: 4 GEMMs + ``MlaPrefill`` (no downscale in o_proj path)."""
    gemms = build_deepseek_mla_projection_gemms(
        name_prefix=name_prefix,
        scale_factor=scale_factor,
        num_tokens=num_tokens,
        tp_size=tp_size,
        quant_mode=quant_mode,
    )
    core = MlaPrefill(
        f"{name_prefix}_mla_core",
        scale_factor,
        num_heads=num_heads,
        qk_head_dim=DEEPSEEK_QK_HEAD_DIM,
        v_head_dim=DEEPSEEK_MLA_HEAD_DIM,
        attn_dtype=attn_dtype,
        kv_cache_dtype=kv_cache_dtype,
    )
    return gemms[:3] + [core, gemms[3]]


def build_deepseek_mla_decode_kernel_fallback(
    *,
    name_prefix: str,
    scale_factor: float,
    num_tokens: int,
    tp_size: int,
    num_heads: int,
    quant_mode: GEMMQuantMode,
    attn_dtype: str = "fp8",
    kv_cache_dtype: str = "fp8",
) -> list[Operation]:
    """Kernel-level MLA decode chain: GEMMs + BMM + ``MlaDecode`` + BMM + o_proj."""
    gemms = build_deepseek_mla_projection_gemms(
        name_prefix=name_prefix,
        scale_factor=scale_factor,
        num_tokens=num_tokens,
        tp_size=tp_size,
        quant_mode=quant_mode,
    )
    bmm_pre = MLABmm(
        f"{name_prefix}_bmm_pre",
        scale_factor,
        num_heads=num_heads,
        head_dim=DEEPSEEK_QK_NOPE_HEAD_DIM,
        kv_lora_rank=DEEPSEEK_KV_LORA_RANK,
        if_pre=True,
        quant_mode=quant_mode,
    )
    core = MlaDecode(
        f"{name_prefix}_mla_core",
        scale_factor,
        num_heads=num_heads,
        kv_lora_rank=DEEPSEEK_KV_LORA_RANK,
        qk_rope_head_dim=DEEPSEEK_QK_ROPE_HEAD_DIM,
        attn_dtype=attn_dtype,
        kv_cache_dtype=kv_cache_dtype,
    )
    bmm_post = MLABmm(
        f"{name_prefix}_bmm_post",
        scale_factor,
        num_heads=num_heads,
        head_dim=DEEPSEEK_MLA_HEAD_DIM,
        kv_lora_rank=DEEPSEEK_KV_LORA_RANK,
        if_pre=False,
        quant_mode=quant_mode,
    )
    return gemms[:3] + [bmm_pre, core, bmm_post, gemms[3]]


def build_deepseek_mla_prefill_block(
    *,
    name: str,
    scale_factor: float,
    num_tokens: int,
    tp_size: int,
    num_heads: int,
    quant_mode: GEMMQuantMode = GEMMQuantMode.fp8_block,
    attn_dtype: str = "fp8",
    kv_cache_dtype: str = "fp8",
    kernel_source: str | None = None,
    exec_mode: str = "eager",
    attention_type: str = "mla",
    model_path: str | None = None,
) -> FallbackOp:
    """Primary ``MLAModule`` with kernel-level GEMM+``MlaPrefill`` fallback."""
    primary = MLAModule(
        f"{name}_module",
        scale_factor,
        True,
        num_heads,
        attn_dtype=attn_dtype,
        kv_cache_dtype=kv_cache_dtype,
        gemm_quant_mode=quant_mode,
        kernel_source=kernel_source,
        exec_mode=exec_mode,
        attention_type=attention_type,
        model_path=model_path,
    )
    fallback = build_deepseek_mla_prefill_kernel_fallback(
        name_prefix=name,
        scale_factor=scale_factor,
        num_tokens=num_tokens,
        tp_size=tp_size,
        num_heads=num_heads,
        quant_mode=quant_mode,
        attn_dtype=attn_dtype,
        kv_cache_dtype=kv_cache_dtype,
    )
    return FallbackOp(name, primary, fallback)


def build_deepseek_mla_decode_block(
    *,
    name: str,
    scale_factor: float,
    num_tokens: int,
    tp_size: int,
    num_heads: int,
    quant_mode: GEMMQuantMode = GEMMQuantMode.fp8_block,
    attn_dtype: str = "fp8",
    kv_cache_dtype: str = "fp8",
    kernel_source: str | None = None,
    exec_mode: str = "eager",
    attention_type: str = "mla",
    strict_exec_mode: bool = False,
    model_path: str | None = None,
) -> FallbackOp:
    """Primary ``MLAModule`` with kernel-level decode fallback (GEMM + BMM + MLA + BMM)."""
    primary = MLAModule(
        f"{name}_module",
        scale_factor,
        False,
        num_heads,
        attn_dtype=attn_dtype,
        kv_cache_dtype=kv_cache_dtype,
        gemm_quant_mode=quant_mode,
        kernel_source=kernel_source,
        exec_mode=exec_mode,
        attention_type=attention_type,
        strict_exec_mode=strict_exec_mode,
        model_path=model_path,
    )
    fallback = build_deepseek_mla_decode_kernel_fallback(
        name_prefix=name,
        scale_factor=scale_factor,
        num_tokens=num_tokens,
        tp_size=tp_size,
        num_heads=num_heads,
        quant_mode=quant_mode,
        attn_dtype=attn_dtype,
        kv_cache_dtype=kv_cache_dtype,
    )
    return FallbackOp(name, primary, fallback)
