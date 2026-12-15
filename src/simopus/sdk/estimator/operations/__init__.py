"""Operator performance units, loaded only when explicitly requested."""

from importlib import import_module

_EXPORTS = {
    "Allreduce": "simopus.sdk.estimator.operations.allreduce",
    "load_allreduce_data": "simopus.sdk.estimator.operations.allreduce",
    "nearest_allreduce_latency_ms": "simopus.sdk.estimator.operations.allreduce",
    "nearest_allreduce_pick": "simopus.sdk.estimator.operations.allreduce",
    "AttnPrefill": "simopus.sdk.estimator.operations.compute.attention",
    "AttnDecode": "simopus.sdk.estimator.operations.compute.attention",
    "load_attn_prefill_data": "simopus.sdk.estimator.operations.compute.attention",
    "load_attn_decode_data": "simopus.sdk.estimator.operations.compute.attention",
    "GEMM": "simopus.sdk.estimator.operations.compute.gemm",
    "load_gemm_data": "simopus.sdk.estimator.operations.compute.gemm",
    "KDAModule": "simopus.sdk.estimator.operations.compute.kda",
    "FusedMoe": "simopus.sdk.estimator.operations.compute.fused_moe",
    "load_fused_moe_data": "simopus.sdk.estimator.operations.compute.fused_moe",
    "MlaPrefill": "simopus.sdk.estimator.operations.compute.mla",
    "MlaDecode": "simopus.sdk.estimator.operations.compute.mla",
    "MLABmm": "simopus.sdk.estimator.operations.compute.mla",
    "MLAExtendModule": "simopus.sdk.estimator.operations.compute.mla",
    "MLARaggedExtendModule": "simopus.sdk.estimator.operations.compute.mla",
    "MLAModule": "simopus.sdk.estimator.operations.compute.mla",
    "load_prefill_mla_module_data": "simopus.sdk.estimator.operations.compute.mla",
    "load_extend_mla_module_data": "simopus.sdk.estimator.operations.compute.mla",
    "load_ragged_extend_mla_module_data": "simopus.sdk.estimator.operations.compute.mla",
    "load_decode_mla_module_data": "simopus.sdk.estimator.operations.compute.mla",
    "FallbackOp": "simopus.sdk.estimator.operations.composite",
    "Operation": "simopus.sdk.estimator.operations.base",
    "clear_all_op_caches": "simopus.sdk.estimator.operations.base",
}


def __getattr__(name: str):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "AttnPrefill",
    "MlaPrefill",
    "FallbackOp",
    "GEMM",
    "KDAModule",
    "AttnDecode",
    "MlaDecode",
    "MLABmm",
    "MLAExtendModule",
    "MLARaggedExtendModule",
    "MLAModule",
    "FusedMoe",
    "Operation",
    "Allreduce",
    "clear_all_op_caches",
    "load_attn_prefill_data",
    "load_prefill_mla_module_data",
    "load_extend_mla_module_data",
    "load_ragged_extend_mla_module_data",
    "load_gemm_data",
    "load_attn_decode_data",
    "load_decode_mla_module_data",
    "load_fused_moe_data",
    "load_allreduce_data",
    "nearest_allreduce_latency_ms",
    "nearest_allreduce_pick",
]
