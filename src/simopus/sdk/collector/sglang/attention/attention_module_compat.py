"""Cross-version native attention-module inputs and disabled cache owners."""

from __future__ import annotations

import importlib
import importlib.util
from typing import Any


def runtime_has_native_kimik3() -> bool:
    """Whether the installed SGLang ships its own Kimi-K3 model (``sglang.srt.models.kimi_k3``).

    The native model captures recurrent KDA decode in a CUDA graph; a runtime with only the
    ``kimi_linear`` model cannot, and its KDA graph rows come from a full-model trace.
    """
    try:
        return importlib.util.find_spec("sglang.srt.models.kimi_k3") is not None
    except ModuleNotFoundError:
        return False


def attention_inputs_api() -> tuple[Any, Any]:
    """Resolve SGLang's real attention-input carrier and TP context owner."""
    legacy = "sglang.srt.layers.communicator"
    try:
        module = importlib.import_module(legacy)
    except ModuleNotFoundError as exc:
        if exc.name is None or not (
            legacy == exc.name or legacy.startswith(exc.name + ".")
        ):
            raise
        module = importlib.import_module("sglang.srt.layers.layer_boundary")
    # Resolve exports separately: a broken API or dependency must not silently
    # replace its context with another runtime's carrier.
    return module.AttentionInputs, module.get_attn_tp_context


def disabled_prefix_cache(params: Any, *, model_runner: Any) -> Any:
    """Construct the real framework cache for a disabled module benchmark."""
    legacy = "sglang.srt.mem_cache.chunk_cache"
    try:
        module = importlib.import_module(legacy)
    except ModuleNotFoundError as exc:
        if exc.name is None or not (
            legacy == exc.name or legacy.startswith(exc.name + ".")
        ):
            raise
    else:
        return module.ChunkCache(params)
    registry = importlib.import_module("sglang.srt.mem_cache.registry")

    from sglang.srt.configs.model_config import is_deepseek_dsa
    from sglang.srt.mem_cache.kv_cache_builder import uses_ssm_state
    from sglang.srt.runtime_context import get_disagg, get_memory, get_parallel

    memory, disagg, parallel = get_memory(), get_disagg(), get_parallel()
    if (
        params.disable is not True
        or model_runner.is_hybrid_swa
        or memory.radix_cache_backend
        or memory.enable_hierarchical_cache
        or memory.enable_unified_cache_external_linker
        or disagg.disaggregation_decode_retraction_backup == "host_pool"
    ):
        raise RuntimeError(
            "Standalone native module cache requires disabled caching "
            "without sliding-window state or external storage"
        )
    context = registry.TreeCacheBuildContext(
        server_args=model_runner.server_args,
        params=params,
        is_hybrid_swa=False,
        # A model with recurrent state (Kimi-K3 KDA) keeps it in the same disabled cache.
        is_hybrid_ssm=uses_ssm_state(model_runner.model_config),
        enable_hierarchical_cache=False,
        disable_radix_cache=True,
        # The native disabled/plain/no-storage branch does not use a worker.
        tp_worker=None,
        model_config=model_runner.model_config,
        tp_size=parallel.tp_size,
        tp_rank=parallel.tp_rank,
        tp_group=parallel.tp_group,
        is_dsa=is_deepseek_dsa(model_runner.model_config.hf_config),
    )
    return registry.create_tree_cache(context)
