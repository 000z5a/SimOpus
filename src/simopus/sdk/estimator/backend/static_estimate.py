"""Static prefill / decode wall-time estimates through the single UMD model API."""

from __future__ import annotations

from simopus.sdk.estimator.models.umd.umd_static import UMDStaticModel
from simopus.sdk.estimator.operations.execution import execution_mode_scope

# UMD-driven models are the single static prediction path.
SUPPORTED_STATIC_MODELS = (UMDStaticModel,)


def arch_name(model: UMDStaticModel) -> str:
    return str(model.desc.geometry.get("name", model.name))


def estimate_prefill_ms(
    model: UMDStaticModel,
    *,
    batch_size: int,
    isl: int,
    tp_size: int,
    pp_size: int,
    moe_tp_size: int | None = None,
    moe_ep_size: int = 1,
    attention_dp_size: int = 1,
    exec_mode: str | None = None,
    attn_dtype: str | None = None,
    kv_cache_dtype: str | None = None,
    moe_distribution: str | None = None,
    strict_exec_mode: bool = False,
) -> float:
    """Return unscaled prefill wall time through the family-neutral UMD API."""
    with execution_mode_scope(phase="prefill", strict=strict_exec_mode):
        return model.estimate_prefill_ms(
            batch_size=batch_size,
            isl=isl,
            tp_size=tp_size,
            pp_size=pp_size,
            moe_tp_size=moe_tp_size,
            moe_ep_size=moe_ep_size,
            attention_dp_size=attention_dp_size,
            exec_mode=exec_mode,
            attn_dtype=attn_dtype,
            kv_cache_dtype=kv_cache_dtype,
            moe_distribution=moe_distribution,
        )


def estimate_extend_forward_ms(
    model: UMDStaticModel,
    *,
    batch_size: int,
    extend_len: int,
    prefix_len: int,
    tp_size: int,
    pp_size: int,
    moe_tp_size: int | None = None,
    moe_ep_size: int = 1,
    attention_dp_size: int = 1,
    exec_mode: str | None = None,
    attn_dtype: str | None = None,
    kv_cache_dtype: str | None = None,
    moe_distribution: str | None = None,
    strict_exec_mode: bool = False,
) -> float:
    """Return one prefix-cache extend forward through the family-neutral API."""
    with execution_mode_scope(phase="prefill", strict=strict_exec_mode):
        return model.estimate_extend_forward_ms(
            batch_size=batch_size,
            extend_len=extend_len,
            prefix_len=prefix_len,
            tp_size=tp_size,
            pp_size=pp_size,
            moe_tp_size=moe_tp_size,
            moe_ep_size=moe_ep_size,
            attention_dp_size=attention_dp_size,
            exec_mode=exec_mode,
            attn_dtype=attn_dtype,
            kv_cache_dtype=kv_cache_dtype,
            moe_distribution=moe_distribution,
        )


def estimate_decode_sequence_ms(
    model: UMDStaticModel,
    *,
    batch_size: int,
    isl: int,
    osl: int,
    tp_size: int,
    pp_size: int,
    moe_tp_size: int | None = None,
    moe_ep_size: int = 1,
    attention_dp_size: int = 1,
    exec_mode: str | None = None,
    attn_dtype: str | None = None,
    kv_cache_dtype: str | None = None,
    moe_distribution: str | None = None,
    strict_exec_mode: bool = False,
    mean_acceptance: float | None = None,
) -> float:
    """Return unscaled full decode-sequence wall time through the UMD API."""
    with execution_mode_scope(phase="decode", strict=strict_exec_mode):
        return model.estimate_decode_sequence_ms(
            batch_size=batch_size,
            isl=isl,
            osl=osl,
            mean_acceptance=mean_acceptance,
            tp_size=tp_size,
            pp_size=pp_size,
            moe_tp_size=moe_tp_size,
            moe_ep_size=moe_ep_size,
            attention_dp_size=attention_dp_size,
            exec_mode=exec_mode,
            attn_dtype=attn_dtype,
            kv_cache_dtype=kv_cache_dtype,
            moe_distribution=moe_distribution,
        )
