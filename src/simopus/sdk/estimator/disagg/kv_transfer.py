"""Prefill → decode KV cache transfer latency (SGLang PD / mori)."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from simopus.sdk.estimator.disagg.dsv4_cache import (
    DSV4CacheTransferConfig,
    dsv4_transfer_bytes,
)
from simopus.sdk.estimator.disagg.runtime_config import DisaggRuntimeConfig
from simopus.sdk.estimator.models.umd.description import bind_runtime_point

if TYPE_CHECKING:
    from simopus.sdk.estimator.models.umd.umd_static import UMDStaticModel
    from simopus.sdk.perfdb.database import PerfDB

logger = logging.getLogger(__name__)

# Mori PD bootstrap + buffer setup (ms); tune with silicon ``kv_transfer_bootstrap_ms``.
_DEFAULT_MORI_FIXED_MS = 5.0

_BACKEND_ALIASES = {
    "": "none",
    "off": "none",
    "disabled": "none",
    "auto": "mori",
}


def _storage_bytes_for_dtype(dtype: str) -> int:
    d = str(dtype).lower()
    if d in ("fp8", "fp8_e4m3", "fp8_e5m2", "e4m3", "e5m2"):
        return 1
    if d in ("bfloat16", "bf16", "float16", "fp16"):
        return 2
    if d in ("float32", "fp32"):
        return 4
    return 2


def pd_kv_bytes_deepseek_mla(
    *,
    batch_size: int,
    isl: int,
    num_layers: int,
    kv_cache_dtype: str = "fp8",
    kv_lora_rank: int = 512,
    qk_rope_head_dim: int = 64,
    kv_rope_dtype: str = "bfloat16",
) -> int:
    """
    Bytes moved for one prefill→decode handoff (all layers, MLA latent cache).

    Per token per layer: ``kv_lora_rank * kv_elem`` + ``qk_rope_head_dim * bf16``.
    MLA latent is not head-sharded; TP ranks exchange matching pages in parallel (see
    :func:`estimate_pd_kv_transfer_ms`).
    """
    if batch_size < 1 or isl < 1 or num_layers < 1:
        return 0
    kv_b = _storage_bytes_for_dtype(kv_cache_dtype)
    rope_b = _storage_bytes_for_dtype(kv_rope_dtype)
    per_token_layer = int(kv_lora_rank) * kv_b + int(qk_rope_head_dim) * rope_b
    return int(batch_size) * int(isl) * int(num_layers) * per_token_layer


def pd_kv_bytes_dense_gqa(
    *,
    batch_size: int,
    isl: int,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    tp_size: int,
    kv_cache_dtype: str = "bfloat16",
) -> int:
    """Standard GQA K+V cache bytes (sharded across ``tp_size``)."""
    if batch_size < 1 or isl < 1 or num_layers < 1:
        return 0
    tp = max(1, int(tp_size))
    kv_heads = max(1, int(num_kv_heads))
    heads_per_rank = (kv_heads + tp - 1) // tp
    elem = _storage_bytes_for_dtype(kv_cache_dtype)
    # K and V
    per_token_layer = 2 * heads_per_rank * int(head_dim) * elem
    return int(batch_size) * int(isl) * int(num_layers) * per_token_layer


def pd_state_bytes_kimi_kda(
    *,
    batch_size: int,
    num_layers: int,
    num_heads: int,
    head_dim: int,
    tp_size: int,
    conv_kernel_size: int = 4,
    conv_state_dtype: str = "bfloat16",
    temporal_state_dtype: str = "float32",
) -> int:
    """KDA recurrent state bytes per prefill→decode handoff.

    Mirrors SGLang ``KimiLinearStateShape``: one short-convolution state for
    Q/K/V and one square temporal state per sharded head. Unlike token KV,
    this payload is fixed per request and independent of the input length.
    """
    if batch_size < 1 or num_layers < 1:
        return 0
    tp = max(1, int(tp_size))
    heads_per_rank = (int(num_heads) + tp - 1) // tp
    conv_width = 3 * heads_per_rank * int(head_dim)
    conv_numel = max(0, int(conv_kernel_size) - 1) * conv_width
    temporal_numel = heads_per_rank * int(head_dim) * int(head_dim)
    per_layer = conv_numel * _storage_bytes_for_dtype(
        conv_state_dtype
    ) + temporal_numel * _storage_bytes_for_dtype(temporal_state_dtype)
    return int(batch_size) * int(num_layers) * per_layer


def _resolve_backend(backend: str) -> str:
    key = str(backend or "none").strip().lower()
    return _BACKEND_ALIASES.get(key, key)


def _link_bandwidth_bytes_per_second(
    database: PerfDB | None,
    *,
    override_bps: float | None,
) -> float:
    if override_bps is not None and override_bps > 0:
        return float(override_bps)
    if database is not None:
        spec = database.system_spec.get("node", default={}) or {}
        if isinstance(spec, dict):
            for key in (
                "xgmi_bandwidth_bytes_per_second",
                "intra_node_bandwidth_bps",
                "p2p_bandwidth_bps",
            ):
                val = spec.get(key)
                if val is not None and float(val) > 0:
                    return float(val)
    raise ValueError(
        "KV transfer needs a one-way peer bandwidth in bytes per second. "
        "Set kv_transfer_bandwidth_bps or supply it in the GPU's node description."
    )


def _fixed_latency_ms(runtime: DisaggRuntimeConfig, backend: str) -> float:
    if runtime.kv_transfer_fixed_ms is not None:
        return max(0.0, float(runtime.kv_transfer_fixed_ms))
    if backend == "mori":
        return _DEFAULT_MORI_FIXED_MS
    if backend in ("mooncake", "nixl"):
        return 8.0
    return 0.0


def estimate_pd_kv_transfer_ms(
    *,
    kv_bytes: int,
    runtime: DisaggRuntimeConfig,
    database: PerfDB | None = None,
) -> float:
    """
    Wall-clock KV transfer added to TTFT and prefill worker cycle (ms).

    With ``kv_transfer_tp_parallel=True`` (default), ``tp`` matching P/D links run in
    parallel → volume per link ``≈ kv_bytes / prefill_tp``.
    """
    if runtime.kv_transfer_ms_override is not None:
        return (
            max(0.0, float(runtime.kv_transfer_ms_override))
            * runtime.kv_transfer_latency_factor
        )

    backend = _resolve_backend(runtime.kv_transfer_backend)
    if backend == "none" or kv_bytes <= 0:
        return 0.0
    if backend == "nixl" and (
        runtime.kv_transfer_bandwidth_bps is None
        or runtime.kv_transfer_fixed_ms is None
    ):
        raise ValueError(
            "nixl KV transfer requires measured kv_transfer_bandwidth_bps and "
            "kv_transfer_fixed_ms, or kv_transfer_ms_override"
        )

    tp = max(1, runtime.prefill_tp_size)
    if runtime.kv_transfer_tp_parallel:
        bytes_per_link = (int(kv_bytes) + tp - 1) // tp
    else:
        bytes_per_link = max(1, int(kv_bytes))

    bw = _link_bandwidth_bytes_per_second(
        database, override_bps=runtime.kv_transfer_bandwidth_bps
    )
    bw_ms = bytes_per_link / bw * 1000.0
    fixed = _fixed_latency_ms(runtime, backend)
    if backend not in {"mori", "mooncake", "nixl"}:
        logger.warning(
            "Unknown KV transfer backend %r; using the generic byte/bandwidth "
            "estimate with fixed overhead %.3f ms (%s). "
            "No backend-specific overhead is inferred.",
            backend,
            fixed,
            "explicit override"
            if runtime.kv_transfer_fixed_ms is not None
            else "none supplied",
        )
    out = (fixed + bw_ms) * runtime.kv_transfer_latency_factor
    logger.debug(
        "pd_kv_transfer: backend=%s bytes=%s bytes_per_link=%s bandwidth_B/s=%.3e fixed_ms=%.3f "
        "bw_ms=%.4f factor=%.3f -> %.4f ms",
        backend,
        kv_bytes,
        bytes_per_link,
        bw,
        fixed,
        bw_ms,
        runtime.kv_transfer_latency_factor,
        out,
    )
    return out


def _hybrid_gqa_kv_layers(geometry: dict) -> int:
    """Count layers that store standard GQA KV (full-attention blocks in hybrid stacks)."""
    layer_types = geometry.get("layer_types") or []
    if layer_types:
        return sum(1 for layer in layer_types if str(layer) == "full_attention")
    interval = max(1, int(geometry.get("full_attention_interval", 4)))
    num_layers = int(geometry["num_layers"])
    return sum(1 for idx in range(num_layers) if (idx + 1) % interval == 0)


def pd_kv_bytes_for_model(
    model: UMDStaticModel,
    *,
    runtime: DisaggRuntimeConfig,
) -> int:
    """Total KV payload bytes from the UMD's explicit cache-layout capability."""
    geometry = model.desc.geometry
    layout = geometry.get("kv_cache_layout")
    if layout not in {
        "mla_latent",
        "dense_gqa",
        "hybrid_gqa",
        "hybrid_kda_mla",
        "dsv4_unified",
    }:
        raise ValueError(
            f"{model.desc.model}: unsupported or missing UMD kv_cache_layout {layout!r}"
        )
    if layout == "dsv4_unified":
        backend = _resolve_backend(runtime.kv_transfer_backend)
        supported_backends = tuple(geometry.get("kv_transfer_backends", ()))
        if backend not in supported_backends:
            raise ValueError(
                f"{model.desc.model}: dsv4_unified supports kv_transfer_backend in "
                f"{supported_backends!r}, got {runtime.kv_transfer_backend!r}"
            )
        if runtime.prefill_tp_size != 8 or runtime.decode_tp_size != 8:
            raise ValueError(
                f"{model.desc.model}: dsv4_unified requires equal TP8 prefill/decode pools"
            )
        if not runtime.kv_transfer_tp_parallel:
            raise ValueError(
                f"{model.desc.model}: dsv4_unified requires TP-parallel transfer"
            )
        config = DSV4CacheTransferConfig(
            page_size=int(geometry["kv_page_size"]),
            sliding_window=int(geometry["sliding_window"]),
            c4_layers=int(geometry["num_c4_layers"]),
            c128_layers=int(geometry["num_c128_layers"]),
            head_dim=int(geometry["head_dim"]),
            index_head_dim=int(geometry["index_head_dim"]),
            element_bytes=int(geometry["kv_state_element_bytes"]),
            c4_state_ring_size=int(geometry["c4_state_ring_size"]),
            c128_state_ring_size=int(geometry["c128_state_ring_size"]),
        )
        return dsv4_transfer_bytes(
            batch_size=runtime.prefill_batch_size,
            isl=runtime.isl,
            config=config,
        ).total
    if runtime.kv_cache_dtype is not None:
        kv_cache_dtype = runtime.kv_cache_dtype
    else:
        kv_cache_dtype = str(
            bind_runtime_point(
                model.desc,
                {
                    "B": runtime.prefill_batch_size,
                    "S": runtime.isl,
                    "tp": runtime.prefill_tp_size,
                    "ep": runtime.prefill_moe_ep_size,
                    "moe_tp_size": runtime.prefill_moe_tp_size,
                },
            )["kv_cache_dtype"]
        )
    # The timer takes the total over senders. Each helper below counts the local
    # pages of one rank, including a full copy of a replicated MLA latent.
    if layout == "mla_latent":
        rank_bytes = pd_kv_bytes_deepseek_mla(
            batch_size=runtime.prefill_batch_size,
            isl=runtime.isl,
            num_layers=int(geometry["num_layers"]),
            kv_cache_dtype=kv_cache_dtype,
            kv_lora_rank=int(geometry["kv_lora_rank"]),
            qk_rope_head_dim=int(geometry["qk_rope_head_dim"]),
            kv_rope_dtype=str(geometry["kv_rope_dtype"]),
        )
    elif layout == "hybrid_kda_mla":
        mla_bytes = pd_kv_bytes_deepseek_mla(
            batch_size=runtime.prefill_batch_size,
            isl=runtime.isl,
            num_layers=int(geometry["gated_mla_layer_count"]),
            kv_cache_dtype=kv_cache_dtype,
            kv_lora_rank=int(geometry["kv_lora_rank"]),
            qk_rope_head_dim=int(geometry["qk_rope_head_dim"]),
            kv_rope_dtype=str(geometry["kv_rope_dtype"]),
        )
        kda_bytes = pd_state_bytes_kimi_kda(
            batch_size=runtime.prefill_batch_size,
            num_layers=int(geometry["linear_attention_layers"]),
            num_heads=int(geometry["kda_num_heads"]),
            head_dim=int(geometry["kda_head_dim"]),
            tp_size=runtime.prefill_tp_size,
            conv_kernel_size=int(geometry["kda_conv_kernel_size"]),
            conv_state_dtype=str(geometry["kda_conv_state_dtype"]),
            temporal_state_dtype=str(geometry["kda_temporal_state_dtype"]),
        )
        rank_bytes = mla_bytes + kda_bytes
    else:
        num_layers = (
            _hybrid_gqa_kv_layers(geometry)
            if layout == "hybrid_gqa"
            else int(geometry["num_layers"])
        )
        rank_bytes = pd_kv_bytes_dense_gqa(
            batch_size=runtime.prefill_batch_size,
            isl=runtime.isl,
            num_layers=num_layers,
            num_kv_heads=int(geometry["n_kv"]),
            head_dim=int(geometry["head_dim"]),
            tp_size=runtime.prefill_tp_size,
            kv_cache_dtype=kv_cache_dtype,
        )
    return runtime.prefill_tp_size * rank_bytes


def estimate_disagg_kv_transfer(
    model: UMDStaticModel,
    *,
    runtime: DisaggRuntimeConfig,
    database: PerfDB | None = None,
) -> tuple[float, int]:
    """Return ``(kv_transfer_ms, kv_bytes)`` for static disagg."""
    kv_bytes = pd_kv_bytes_for_model(model, runtime=runtime)
    layout = model.desc.geometry.get("kv_cache_layout")
    backend = _resolve_backend(runtime.kv_transfer_backend)
    if (
        layout == "dsv4_unified"
        and backend == "mori"
        and runtime.kv_transfer_ms_override is None
        and (
            runtime.kv_transfer_bandwidth_bps is None
            or runtime.kv_transfer_fixed_ms is None
        )
    ):
        raise ValueError(
            "mori KV transfer for dsv4_unified requires measured "
            "kv_transfer_bandwidth_bps and kv_transfer_fixed_ms, "
            "or kv_transfer_ms_override"
        )
    kv_ms = estimate_pd_kv_transfer_ms(
        kv_bytes=kv_bytes, runtime=runtime, database=database
    )
    return kv_ms, kv_bytes
