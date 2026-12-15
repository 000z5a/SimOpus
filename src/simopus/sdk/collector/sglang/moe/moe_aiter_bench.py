"""Fused MoE forwards through native SGLang FusedMoE and AITER.

Native unquantized BF16, block-FP8 and MXFP4 weight methods prepare their own
layouts and select ``AiterRunnerCore`` → ``aiter.fused_moe``
(``ck::kernel_moe_gemm``). The routed inputs are shared; quantization and native
post-load preparation stay with each weight builder.

This is the sole fused-MoE path of collection: there is no Triton ``fused_moe``
path, so the collected kernel cannot drift from the one serving runs.

For balanced and power-law routing with expert parallelism, the benchmark
runs only the tokens assigned to rank zero. Other ranks' slots have zero weight.
"""

from __future__ import annotations

from contextlib import contextmanager
from collections.abc import Callable
from typing import Any, Iterator

import torch

from simopus.sdk.collector.sglang.moe.inputs import FP8_WEIGHT_FILL_ELEMENTS
from simopus.sdk.collector.sglang.moe.inputs import (
    moe_layer_cache_key as _moe_layer_cache_key,
)
from simopus.sdk.collector.execution.errors import UnsupportedSiliconCase
from simopus.sdk.collector.sglang.moe.moe_routing import balanced_logits
from simopus.sdk.collector.sglang.moe.moe_routing import power_law_logits
from simopus.sdk.collector.sglang.moe.moe_routing import rank0_topk
from simopus.sdk.collector.sglang.moe.moe_parallel_patch import (
    patch_single_process_moe_parallel,
)

import sglang.srt.layers.moe.utils as _moe_utils
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.moe.topk import TopKConfig, select_experts
from sglang.srt.layers.moe.utils import MoeRunnerBackend
from sglang.srt.layers.quantization.fp8 import Fp8Config
from sglang.srt.utils import is_hip

_is_hip = is_hip()

_MOE_LAYER_CACHE: dict[tuple[Any, ...], FusedMoE] = {}
_MXFP4_MOE_LAYER_CACHE: dict[tuple[Any, ...], FusedMoE] = {}
# An unquantized layer is built for one run point and never reused; it is kept here only
# so that clearing the cache releases it.
_BFLOAT16_MOE_LAYERS: list[FusedMoE] = []
# Kimi-scale MoE (~896 experts) weights exceed ~180 GiB; keep at most one layer live.
_LARGE_MOE_EXPERT_THRESHOLD = 256


@contextmanager
def _moe_runner_backend(backend: MoeRunnerBackend) -> Iterator[None]:
    """Temporarily select a MoE runner across legacy and runtime-context APIs."""
    if hasattr(_moe_utils, "MOE_RUNNER_BACKEND"):
        previous_backend = _moe_utils.MOE_RUNNER_BACKEND
        _moe_utils.MOE_RUNNER_BACKEND = backend
        try:
            yield
        finally:
            _moe_utils.MOE_RUNNER_BACKEND = previous_backend
        return

    from sglang.srt.runtime_context import get_flags

    moe_flags = get_flags().moe
    previous_backend = moe_flags.runner_backend
    moe_flags.runner_backend = backend
    try:
        yield
    finally:
        moe_flags.runner_backend = previous_backend


def _fp8_dtype() -> torch.dtype:
    return torch.float8_e4m3fnuz if _is_hip else torch.float8_e4m3fn


def _fill_fp8_weight_(
    weight: torch.Tensor, *, chunk_elems: int = FP8_WEIGHT_FILL_ELEMENTS
) -> None:
    """Fill ``weight`` in-place; ROCm lacks ``normal`` for fp8 dtypes."""
    flat = weight.view(-1)
    with torch.no_grad():
        for start in range(0, flat.numel(), chunk_elems):
            end = min(start + chunk_elems, flat.numel())
            flat[start:end].copy_(
                torch.randn(end - start, device=weight.device, dtype=torch.bfloat16)
            )


def _destroy_fused_moe_layer(layer: FusedMoE) -> None:
    """Drop weight tensors so HIP memory is released before the next shape."""
    for name in (
        "w13_weight",
        "w2_weight",
        "w13_weight_scale_inv",
        "w2_weight_scale_inv",
        "w13_weight_scale",
        "w2_weight_scale",
    ):
        tensor = getattr(layer, name, None)
        if tensor is not None:
            setattr(layer, name, None)
    if hasattr(layer, "quant_method"):
        layer.quant_method = None


def clear_moe_layer_cache() -> None:
    """Drop cached MoE layers and release GPU memory between collect shapes."""
    import gc

    for layer in list(_MOE_LAYER_CACHE.values()):
        _destroy_fused_moe_layer(layer)
        del layer
    _MOE_LAYER_CACHE.clear()
    for layer in list(_MXFP4_MOE_LAYER_CACHE.values()):
        _destroy_fused_moe_layer(layer)
    _MXFP4_MOE_LAYER_CACHE.clear()
    for layer in _BFLOAT16_MOE_LAYERS:
        _destroy_fused_moe_layer(layer)
    _BFLOAT16_MOE_LAYERS.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def _publish_moe_runtime_context(
    *, moe_tp_size: int, moe_ep_size: int, world_rank: int | None = None
) -> None:
    """Publish the SGLang execution context required by FusedMoE construction.

    ``world_rank`` is this process's rank in a real process group (0 for a single
    process that builds genuine groups). With it the runtime derives every parallel
    rank from the published widths; without it the caller patches the ranks itself.
    """
    try:
        import inspect
        from sglang.srt import runtime_context
        from sglang.srt.runtime_context import publish
        from sglang.srt.server_args import ServerArgs
    except (ImportError, AttributeError):
        return

    kwargs = {
        # This is a numeric operator probe, not a model loader. Native SGLang
        # resolves this sentinel without model-specific configuration hooks.
        "model_path": "dummy",
        "device": "cuda",
        "dtype": "bfloat16",
        "load_format": "dummy",
        "chunked_prefill_size": 16384,
        "tp_size": moe_tp_size * moe_ep_size,
        "ep_size": moe_ep_size,
    }
    accepted = inspect.signature(ServerArgs).parameters
    server_args = ServerArgs(**{k: v for k, v in kwargs.items() if k in accepted})
    resolve_once = getattr(server_args, "resolve_once", None)
    if callable(resolve_once):
        resolve_once()
    spawn_ranks = getattr(runtime_context, "SpawnRanks", None)
    if world_rank is None or spawn_ranks is None:
        publish(server_args, role="scheduler")
    else:
        publish(
            server_args,
            role="scheduler",
            ranks=spawn_ranks(world_rank=world_rank, gpu_id=world_rank),
        )


def _build_fp8_block_moe_layer(
    *,
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    num_experts_per_tok: int,
    dtype: torch.dtype,
    block_shape: list[int],
    moe_tp_size: int,
    moe_ep_size: int,
    device: torch.device,
) -> FusedMoE:
    """Construct FusedMoE with block-FP8 weights on the aiter runner backend."""
    _publish_moe_runtime_context(moe_tp_size=moe_tp_size, moe_ep_size=moe_ep_size)
    patch_single_process_moe_parallel(moe_tp_size=moe_tp_size, moe_ep_size=moe_ep_size)

    quant_config = Fp8Config(
        is_checkpoint_fp8_serialized=True,
        activation_scheme="dynamic",
        weight_block_size=list(block_shape),
    )
    with _moe_runner_backend(MoeRunnerBackend.AITER):
        try:
            moe_layer = FusedMoE(
                num_experts=num_experts,
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                layer_id=0,
                top_k=num_experts_per_tok,
                params_dtype=dtype,
                reduce_results=False,
                quant_config=quant_config,
                prefix="simopus_fp8_block_moe",
            ).to(device)
        except AssertionError as exc:
            from simopus.sdk.collector.execution.errors import UnsupportedSiliconCase

            raise UnsupportedSiliconCase(
                f"invalid MoE parallel layout experts={num_experts} tp={moe_tp_size} ep={moe_ep_size}"
            ) from exc

    _fp8_dtype()
    with torch.no_grad():
        _fill_fp8_weight_(moe_layer.w13_weight)
        _fill_fp8_weight_(moe_layer.w2_weight)
        moe_layer.w13_weight_scale_inv.copy_(
            torch.rand_like(moe_layer.w13_weight_scale_inv, dtype=torch.float32) * 0.01
            + 0.01
        )
        moe_layer.w2_weight_scale_inv.copy_(
            torch.rand_like(moe_layer.w2_weight_scale_inv, dtype=torch.float32) * 0.01
            + 0.01
        )
    moe_layer.quant_method.process_weights_after_loading(moe_layer)
    return moe_layer


def _build_bfloat16_moe_layer(
    *,
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    num_experts_per_tok: int,
    dtype: torch.dtype,
    moe_tp_size: int,
    moe_ep_size: int,
    device: torch.device,
) -> FusedMoE:
    """Build unquantized weights and let native SGLang prepare its AITER layout."""
    clear_moe_layer_cache()
    _publish_moe_runtime_context(moe_tp_size=moe_tp_size, moe_ep_size=moe_ep_size)
    patch_single_process_moe_parallel(moe_tp_size=moe_tp_size, moe_ep_size=moe_ep_size)
    with _moe_runner_backend(MoeRunnerBackend.AITER):
        layer = FusedMoE(
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            layer_id=0,
            top_k=num_experts_per_tok,
            params_dtype=dtype,
            reduce_results=False,
            quant_config=None,
            prefix="simopus_bfloat16_moe",
        ).to_empty(device=device)
        with torch.no_grad():
            layer.w13_weight.normal_(mean=0.0, std=0.02)
            layer.w2_weight.normal_(mean=0.0, std=0.02)
        layer.quant_method.process_weights_after_loading(layer)
        if (
            hasattr(layer.quant_method, "_aiter_runner")
            and layer.quant_method._aiter_runner is None
        ):
            raise UnsupportedSiliconCase(
                "native unquantized MoE did not select the requested AITER runner"
            )
    return layer


def _build_mxfp4_moe_layer(
    *,
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    num_experts_per_tok: int,
    dtype: torch.dtype,
    moe_tp_size: int,
    moe_ep_size: int,
    device: torch.device,
) -> FusedMoE:
    """Construct Quark's real W4A4 MXFP4 MoE serving path.

    The tensors below intentionally model the serialized checkpoint contract:
    weights are nibble-packed uint8 and scales are OCP e8m0 bytes for groups of
    32.  Quark's scheme then performs the same shuffle and AITER runner setup
    used by a loaded MXFP4 checkpoint.
    """
    _publish_moe_runtime_context(moe_tp_size=moe_tp_size, moe_ep_size=moe_ep_size)
    patch_single_process_moe_parallel(moe_tp_size=moe_tp_size, moe_ep_size=moe_ep_size)
    from types import SimpleNamespace

    try:
        from sglang.srt.layers.quantization.quark.quark import QuarkConfig
    except ImportError as exc:
        raise UnsupportedSiliconCase(
            "installed SGLang has no Quark MXFP4 quantization path"
        ) from exc
    hf_config = SimpleNamespace(model_type="deepseek_v2")
    create_online_config = getattr(QuarkConfig, "_create_online_mxfp4_config", None)
    if create_online_config is not None:
        quant_config = QuarkConfig(
            quant_config=create_online_config(model_type=hf_config.model_type),
            hf_config=hf_config,
            is_prequantized=True,
        )
    else:
        try:
            from sglang.srt.layers.quantization.mxfp4 import Mxfp4Config
        except ImportError as exc:
            raise UnsupportedSiliconCase(
                "installed SGLang has neither Quark online nor serialized MXFP4 support"
            ) from exc
        quant_config = Mxfp4Config(is_checkpoint_mxfp4_serialized=True)
    with _moe_runner_backend(MoeRunnerBackend.AITER):
        try:
            moe_layer = FusedMoE(
                num_experts=num_experts,
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                layer_id=0,
                top_k=num_experts_per_tok,
                params_dtype=dtype,
                reduce_results=False,
                quant_config=quant_config,
                prefix="simopus_mxfp4_moe",
            ).to_empty(device=device)
        except (AssertionError, NotImplementedError, ValueError, RuntimeError) as exc:
            raise UnsupportedSiliconCase(
                "SGLang Quark MXFP4 MoE is unavailable for this runtime or parallel layout"
            ) from exc

    # QuarkW4A4MXFp4MoE creates these as uint8.  randint is used because
    # torch.randn/normal are not implemented for uint8 (or FP4) tensors.
    with torch.no_grad():
        for name in ("w13_weight", "w2_weight"):
            weight = getattr(moe_layer, name, None)
            if weight is None or weight.dtype != torch.uint8:
                raise UnsupportedSiliconCase(
                    f"Quark MXFP4 scheme did not create packed uint8 {name}; "
                    f"parameters={sorted(moe_layer._parameters)}"
                )
            weight.copy_(
                torch.randint(0, 256, weight.shape, device=device, dtype=torch.uint8)
            )
        for name in ("w13_weight_scale", "w2_weight_scale"):
            scale = getattr(moe_layer, name, None)
            if scale is None or scale.dtype != torch.uint8:
                raise UnsupportedSiliconCase(
                    f"Quark MXFP4 scheme did not create uint8 {name}"
                )
            # Avoid zero e8m0 scales while keeping values deterministic enough
            # for a kernel benchmark (the scale encoding is not a float scale).
            scale.copy_(
                torch.randint(120, 136, scale.shape, device=device, dtype=torch.uint8)
            )
        for name in ("w13_weight_bias", "w2_weight_bias"):
            bias = getattr(moe_layer, name, None)
            if bias is not None:
                bias.zero_()
    moe_layer.quant_method.process_weights_after_loading(moe_layer)
    return moe_layer


def _get_or_build_fp8_block_moe_layer(
    *,
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    num_experts_per_tok: int,
    dtype: torch.dtype,
    block_shape: list[int],
    moe_tp_size: int,
    moe_ep_size: int,
    device: torch.device,
) -> FusedMoE:
    # FusedMoE owns EP partitioning; cache pressure follows physical local weights.
    local_experts = num_experts // moe_ep_size
    key = _moe_layer_cache_key(
        num_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_experts_per_tok=num_experts_per_tok,
        block_shape=block_shape,
        moe_tp_size=moe_tp_size,
        moe_ep_size=moe_ep_size,
    )
    key += (str(dtype), str(device), torch.cuda.current_device())
    if local_experts >= _LARGE_MOE_EXPERT_THRESHOLD:
        clear_moe_layer_cache()
    else:
        cached = _MOE_LAYER_CACHE.get(key)
        if cached is not None:
            return cached
        if _MOE_LAYER_CACHE or _MXFP4_MOE_LAYER_CACHE:
            clear_moe_layer_cache()
    layer = _build_fp8_block_moe_layer(
        num_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_experts_per_tok=num_experts_per_tok,
        dtype=dtype,
        block_shape=block_shape,
        moe_tp_size=moe_tp_size,
        moe_ep_size=moe_ep_size,
        device=device,
    )
    if local_experts < _LARGE_MOE_EXPERT_THRESHOLD:
        _MOE_LAYER_CACHE[key] = layer
    return layer


def _get_or_build_mxfp4_moe_layer(**kwargs: Any) -> FusedMoE:
    local_experts = kwargs["num_experts"] // kwargs["moe_ep_size"]
    key = _moe_layer_cache_key(
        num_experts=kwargs["num_experts"],
        hidden_size=kwargs["hidden_size"],
        intermediate_size=kwargs["intermediate_size"],
        num_experts_per_tok=kwargs["num_experts_per_tok"],
        block_shape=[32, 32],
        moe_tp_size=kwargs["moe_tp_size"],
        moe_ep_size=kwargs["moe_ep_size"],
    )
    key += (str(kwargs["dtype"]), str(kwargs["device"]), torch.cuda.current_device())
    if local_experts >= _LARGE_MOE_EXPERT_THRESHOLD:
        clear_moe_layer_cache()
    cached = _MXFP4_MOE_LAYER_CACHE.get(key)
    if cached is not None:
        return cached
    if _MXFP4_MOE_LAYER_CACHE or _MOE_LAYER_CACHE:
        clear_moe_layer_cache()
    layer = _build_mxfp4_moe_layer(**kwargs)
    if local_experts < _LARGE_MOE_EXPERT_THRESHOLD:
        _MXFP4_MOE_LAYER_CACHE[key] = layer
    return layer


def build_fused_moe_forward(
    *,
    quant: str,
    num_tokens: int,
    num_experts: int,
    shard_intermediate_size: int,
    hidden_size: int,
    num_experts_per_tok: int,
    dtype: torch.dtype,
    distributed: str = "balanced",
    moe_tp_size: int = 1,
    moe_ep_size: int = 1,
    global_num_experts: int | None = None,
    power_law_alpha: float | None = None,
    block_shape: list[int] | None = None,
) -> Callable[[], None]:
    """Return one fused-MoE forward on fixed inputs, on the SGLang AITER serving path.

    ``quant`` selects the layer: ``"bfloat16"`` (unquantized weights in the layout
    native SGLang prepares for AITER), ``"fp8_block"`` (``Fp8MoEMethod`` with block
    scales) or ``"fp4"`` / ``"mxfp4"`` (Quark W4A4 MXFP4). ``num_experts`` sizes local
    routing; EP callers supply ``global_num_experts`` because the native layer partitions
    that global count itself. With EP > 1 and a ``balanced`` or ``power_law`` distribution
    the inputs are the tokens and top-k selections EP rank 0 handles.

    The forward runs on static buffers, so it can be captured into a CUDA graph. The caller
    must keep :func:`_moe_runner_backend` set to AITER while it builds and calls the
    forward, and release the layer with :func:`clear_moe_layer_cache`.

    Raises:
        UnsupportedSiliconCase: the stack has no AITER path for ``quant``.
    """
    if distributed not in {"uniform", "balanced", "power_law"}:
        raise ValueError(
            f"unsupported MoE distribution for aiter bench: {distributed!r}"
        )
    exponent = power_law_alpha if distributed == "power_law" else None
    if distributed == "power_law" and exponent is None:
        raise ValueError("power_law_alpha is required for power_law distribution")
    device = torch.device("cuda")
    intermediate_size = shard_intermediate_size // 2 * moe_tp_size
    global_experts = (
        global_num_experts if global_num_experts is not None else num_experts
    )
    layer_arguments = dict(
        num_experts=global_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_experts_per_tok=num_experts_per_tok,
        dtype=dtype,
        moe_tp_size=moe_tp_size,
        moe_ep_size=moe_ep_size,
        device=device,
    )
    if quant == "bfloat16":
        moe_layer = _build_bfloat16_moe_layer(**layer_arguments)
        _BFLOAT16_MOE_LAYERS.append(moe_layer)
    elif quant == "fp8_block":
        moe_layer = _get_or_build_fp8_block_moe_layer(
            block_shape=block_shape or [128, 128], **layer_arguments
        )
    else:
        moe_layer = _get_or_build_mxfp4_moe_layer(**layer_arguments)

    if moe_ep_size > 1 and distributed in {"balanced", "power_law"}:
        topk_static = rank0_topk(
            num_tokens,
            global_experts,
            num_experts_per_tok,
            moe_ep_size,
            exponent,
            device,
        )
        x_static = torch.randn(
            topk_static.topk_ids.shape[0], hidden_size, dtype=dtype, device=device
        )
    else:
        x_static = torch.randn(num_tokens, hidden_size, dtype=dtype, device=device)
        if distributed == "uniform":
            logits = torch.randn(
                num_tokens, num_experts, dtype=torch.float32, device=device
            )
        elif exponent is not None:
            # Without EP, representative routing concentrates tokens on a subset of
            # experts, where ``balanced`` activates every expert (about one token each)
            # and maximises the grouped-GEMM block padding.
            logits = power_law_logits(
                num_tokens, num_experts, num_experts_per_tok, exponent
            ).to(device)
        else:
            logits = balanced_logits(num_tokens, num_experts, num_experts_per_tok).to(
                device
            )
        topk_static = select_experts(
            x_static, logits, TopKConfig(top_k=num_experts_per_tok)
        )

    def forward() -> None:
        moe_layer(x_static, topk_static)

    return forward
