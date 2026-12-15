"""Compute operations; importing a query definition does not load cost implementations."""

from importlib import import_module

_EXPORTS = {
    "AttnPrefill": "simopus.sdk.estimator.operations.compute.attention",
    "AttnDecode": "simopus.sdk.estimator.operations.compute.attention",
    "load_attn_prefill_data": "simopus.sdk.estimator.operations.compute.attention",
    "load_attn_decode_data": "simopus.sdk.estimator.operations.compute.attention",
    "GEMM": "simopus.sdk.estimator.operations.compute.gemm",
    "load_gemm_data": "simopus.sdk.estimator.operations.compute.gemm",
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
    "load_decode_mla_module_data": "simopus.sdk.estimator.operations.compute.mla",
    "load_ragged_extend_mla_module_data": "simopus.sdk.estimator.operations.compute.mla",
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
    "GEMM",
    "AttnDecode",
    "MlaDecode",
    "MLABmm",
    "MLAExtendModule",
    "MLARaggedExtendModule",
    "MLAModule",
    "FusedMoe",
    "load_attn_prefill_data",
    "load_gemm_data",
    "load_attn_decode_data",
    "load_prefill_mla_module_data",
    "load_extend_mla_module_data",
    "load_decode_mla_module_data",
    "load_ragged_extend_mla_module_data",
    "load_fused_moe_data",
]
