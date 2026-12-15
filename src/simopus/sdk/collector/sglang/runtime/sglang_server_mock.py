"""SGLang server-args mocks required before importing fused MoE modules.

SGLang >=0.5.10 expects ``get_global_server_args()`` to be populated when
``fused_moe_triton_config`` loads. Collector single-GPU benchmarks use native
dummy configuration when namespace projection requires it, or a legacy mock.
"""

from __future__ import annotations

from unittest.mock import MagicMock


def _server_args_already_set(server_args_mod: object) -> bool:
    """True when SGLang already published process-global ServerArgs.

    SGLang 0.5.17 moved storage into ``runtime_context``. ``get_global_server_args()``
    is a shim that raises ``ValueError('Global server args is not set yet!')``
    instead of returning ``None``. Do not treat that raise as a hard failure here.
    """
    try:
        global_slot = getattr(server_args_mod, "_global_server_args", None)
    except (ValueError, RuntimeError, AttributeError):
        global_slot = None
    if global_slot is not None:
        return True
    get_global = getattr(server_args_mod, "get_global_server_args", None)
    if not callable(get_global):
        return False
    try:
        return get_global() is not None
    except (ValueError, RuntimeError, AttributeError):
        return False


def ensure_sglang_server_args_mock(
    *,
    page_size: int | None = None,
    kv_cache_dtype: str | None = None,
    attention_backend: str | None = None,
) -> None:
    """Publish standalone single-GPU defaults when SGLang left them unset."""
    try:
        import sglang.srt.server_args as server_args_mod
    except ImportError:
        return

    native_args = getattr(server_args_mod, "ServerArgs", None)
    namespaces = getattr(native_args, "_NS_BY_FIELD", None)
    native_namespaces = isinstance(namespaces, dict) and "tp_size" in namespaces
    requested = {
        name: value
        for name, value in {
            "page_size": page_size,
            "kv_cache_dtype": kv_cache_dtype,
            "attention_backend": attention_backend,
        }.items()
        if value is not None
    }
    refresh_native = native_namespaces and bool(requested)
    if _server_args_already_set(server_args_mod) and not refresh_native:
        return
    try:
        from sglang.srt.runtime_context import get_context

        if get_context().is_config_namespace_published("exec") and not refresh_native:
            return
    except Exception:
        pass

    if native_namespaces:
        # Namespace-based SGLang projects bags from the concrete argument type;
        # MagicMock has no declarations and cannot publish parallel/exec/spec.
        if not set(requested) <= set(namespaces):
            raise RuntimeError(
                "Native SGLang arguments omit requested attention settings"
            )
        server_args_mod.set_global_server_args_for_scheduler(
            native_args(
                model_path="dummy", tp_size=1, pp_size=1, dp_size=1, **requested
            )
        )
        return

    mock = MagicMock()
    mock.enable_deterministic_inference = False
    mock.enable_fused_moe_sum_all_reduce = False
    mock.enable_torch_compile = False
    mock.kt_weight_path = None
    mock.flashinfer_mxfp4_moe_precision = "default"
    mock.speculative_eagle_topk = 0
    mock.speculative_num_draft_tokens = 0
    mock.speculative_num_steps = None
    mock.resolve_once = lambda: None
    set_global = getattr(server_args_mod, "set_global_server_args_for_scheduler", None)
    if callable(set_global):
        set_global(mock)
    elif hasattr(server_args_mod, "_global_server_args"):
        server_args_mod._global_server_args = mock
    try:
        from sglang.srt.runtime_context import get_context

        get_context().set_server_args(mock)
    except Exception:
        return


def ensure_eager_moe_sum_reduce() -> None:
    """Replace ``@torch.compile`` MoE sum-reduce with eager ops (benchmark stability)."""
    try:
        import torch

        try:
            import sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe as fmoe_mod
        except ImportError:
            import sglang.srt.layers.moe.fused_moe_triton.fused_moe as fmoe_mod

        def _eager_moe_sum_reduce(x, out, routed_scaling_factor):
            torch.sum(x, dim=1, out=out)
            out.mul_(routed_scaling_factor)

        if hasattr(fmoe_mod, "moe_sum_reduce_torch_compile"):
            fmoe_mod.moe_sum_reduce_torch_compile = _eager_moe_sum_reduce
    except ImportError:
        return


def prepare_sglang_moe_collector_env() -> None:
    """Call once before timing fused MoE on a single GPU."""
    ensure_sglang_server_args_mock()
    ensure_eager_moe_sum_reduce()
