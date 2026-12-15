"""Cross-version SGLang ``ModelRunner`` compatibility helpers."""

from __future__ import annotations

import inspect
from typing import Any


def _publish_runtime_context(
    server_args: Any, *, gpu_id: int | None = None, tp_rank: int | None = None
) -> bool:
    """Publish server args for runtimes that enforce process-wide context."""
    if not callable(getattr(server_args, "resolve_once", None)):
        return False
    try:
        from sglang.srt.runtime_context import publish
    except (ImportError, AttributeError):
        return False
    kwargs: dict[str, Any] = {}
    if gpu_id is not None and "ranks" in inspect.signature(publish).parameters:
        from sglang.srt.runtime_context import SpawnRanks

        if tp_rank is None:
            raise ValueError("A runner rank is required for native SGLang placement")
        kwargs["ranks"] = SpawnRanks(world_rank=tp_rank, gpu_id=gpu_id)
    publish(server_args, role="scheduler", **kwargs)
    return "ranks" in kwargs


def set_request_extend_state(req: Any, fill_ids: Any, *, prefix_len: int) -> None:
    """Populate request fill/extend state across SGLang scheduler APIs."""
    set_extend_range = getattr(req, "set_extend_range", None)
    set_extend_input_len = getattr(req, "set_extend_input_len", None)
    if (
        not callable(set_extend_range)
        and not callable(set_extend_input_len)
        and hasattr(req, "full_untruncated_fill_ids")
        and hasattr(req, "prefix_len")
        and hasattr(req, "extend_end")
    ):
        # Native Req derives its input slice and extend length from this range.
        # Old fill_len/extend_input_len assignments are merely inert aliases.
        req.full_untruncated_fill_ids = fill_ids
        req.prefix_len = prefix_len
        req.extend_end = len(fill_ids)
        return
    req.fill_ids = fill_ids
    if hasattr(req, "full_untruncated_fill_ids"):
        req.full_untruncated_fill_ids = fill_ids
        req.fill_len = len(fill_ids)

    extend_len = len(fill_ids) - prefix_len
    if callable(set_extend_range):
        set_extend_range(prefix_len, len(fill_ids))
        return

    if callable(set_extend_input_len):
        set_extend_input_len(extend_len)
    else:
        req.extend_input_len = extend_len


def init_forward_batch(
    forward_batch_cls: type[Any], batch: Any, model_runner: Any
) -> Any:
    """Build ``ForwardBatch`` when newer runtimes add required keyword flags."""
    kwargs: dict[str, Any] = {}
    parameters = inspect.signature(forward_batch_cls.init_new).parameters
    if "return_hidden_states_before_norm" in parameters:
        kwargs["return_hidden_states_before_norm"] = False
    from simopus.sdk.collector.sglang.attention.attention_runtime_compat import (
        native_kv_translator_class,
    )

    native_cls = native_kv_translator_class(allow_legacy_rebind=True)
    native_kv = native_cls is not None
    translator = getattr(model_runner, "runner_ids", None)
    legacy_rebind = (
        native_kv
        and translator is not None
        and not callable(getattr(native_cls, "bind_own_plan", None))
    )
    if legacy_rebind:
        # Observe the original init_new -> rebind_write_loc call. Never rebind
        # again: legacy unified pools would translate physical IDs twice.
        observed = []
        original = translator.rebind_write_loc
        absent = object()
        previous = vars(translator).get("rebind_write_loc", absent)

        def witness(value):
            if observed:
                raise RuntimeError("Native ForwardBatch rebound its KV writes twice")
            original(value)
            observed.append(value)

        translator.rebind_write_loc = witness
        try:
            forward_batch = forward_batch_cls.init_new(batch, model_runner, **kwargs)
        finally:
            if previous is absent:
                del translator.rebind_write_loc
            else:
                translator.rebind_write_loc = previous
        if len(observed) != 1 or observed[0] is not forward_batch:
            raise RuntimeError("Native ForwardBatch did not bind its legacy KV writes")
    else:
        forward_batch = forward_batch_cls.init_new(batch, model_runner, **kwargs)
    _ensure_non_padded_token_count(forward_batch)
    if native_kv:
        # Native init_new owns this lifecycle. Never create a second plan with
        # different write IDs after the scheduler/allocator has supplied them.
        if not legacy_rebind and getattr(forward_batch, "iteration_ids", None) is None:
            raise RuntimeError("Native SGLang ForwardBatch did not bind a KV plan")
        _verify_native_runner_kv_backends(model_runner)
    return forward_batch


def _native_kv_protocol_available() -> bool:
    from simopus.sdk.collector.sglang.attention.attention_runtime_compat import (
        native_kv_translator_class,
    )

    return native_kv_translator_class(allow_legacy_rebind=True) is not None


def _ensure_native_runner_kv(model_runner: Any) -> None:
    if not _native_kv_protocol_available():
        return
    if getattr(model_runner, "runner_ids", None) is None:
        initialize = getattr(model_runner, "init_runner_ids", None)
        if not callable(initialize):
            raise RuntimeError("Native SGLang runner exposes no KV-index initializer")
        initialize()
    if getattr(model_runner, "runner_ids", None) is None:
        raise RuntimeError("Native SGLang runner did not initialize its KV-index owner")


def _verify_native_runner_kv_backends(model_runner: Any) -> None:
    if not _native_kv_protocol_available():
        return
    _ensure_native_runner_kv(model_runner)
    # Native binding is idempotent, and rejects an already foreign owner.
    # decode_attn_backend may legitimately be None for a single-backend runner.
    model_runner.runner_ids.bind_and_verify_backends(
        [model_runner.attn_backend, getattr(model_runner, "decode_attn_backend", None)]
    )


def _ensure_non_padded_token_count(forward_batch: Any) -> None:
    """SGLang 0.5.19 KDA extend trims ``mixed_qkv`` to ``global_num_token_non_padded_cpu``.

    Dummy module benches build ``ForwardBatch`` without the scheduler's DP padding
    bookkeeping, so that field stays 0 and prefill is launched with 0 tokens —
    ``causal_conv1d`` then hits ``hipErrorIllegalAddress``.
    """
    current = getattr(forward_batch, "global_num_token_non_padded_cpu", None)
    if current not in (None, 0):
        return
    seq_lens = getattr(forward_batch, "extend_seq_lens_cpu", None)
    if seq_lens:
        forward_batch.global_num_token_non_padded_cpu = int(
            sum(int(x) for x in seq_lens)
        )
        return
    input_ids = getattr(forward_batch, "input_ids", None)
    if input_ids is not None and hasattr(input_ids, "shape") and input_ids.shape:
        forward_batch.global_num_token_non_padded_cpu = int(input_ids.shape[0])


def build_model_runner(
    model_runner_cls: type[Any],
    *,
    model_config: Any,
    mem_fraction_static: float,
    gpu_id: int,
    tp_rank: int,
    tp_size: int,
    nccl_port: int,
    server_args: Any,
) -> Any:
    """Construct ``ModelRunner`` across the legacy and ParallelState APIs."""
    native_placement = _publish_runtime_context(
        server_args, gpu_id=gpu_id, tp_rank=tp_rank
    )
    common = {
        "model_config": model_config,
        "mem_fraction_static": mem_fraction_static,
        "gpu_id": gpu_id,
        "nccl_port": nccl_port,
        "server_args": server_args,
    }
    runner_parameters = inspect.signature(model_runner_cls).parameters
    if (
        native_placement
        and "ps" not in runner_parameters
        and "tp_rank" not in runner_parameters
    ):
        # The namespace-based SGLang runner receives topology from publish's
        # native SpawnRanks/config, rather than constructor arguments.
        from sglang.srt.runtime_context import get_parallel

        parallel = get_parallel()
        ep_size = int(server_args.ep_size)
        expected = {
            "tp_rank": tp_rank,
            "tp_size": tp_size,
            "pp_rank": 0,
            "pp_size": 1,
            # The experts of the runner are spread over ep_size of its TP ranks.
            "moe_ep_rank": tp_rank // (tp_size // ep_size),
            "moe_ep_size": ep_size,
        }
        if any(getattr(parallel, name) != value for name, value in expected.items()):
            raise RuntimeError(
                "Published SGLang topology differs from the requested runner"
            )
        unsupported = [
            name
            for name, param in runner_parameters.items()
            if name not in common
            and param.default is inspect.Parameter.empty
            and param.kind
            not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
        ]
        if unsupported:
            raise RuntimeError(
                "Unsupported required SGLang ModelRunner parameters: "
                + ", ".join(unsupported)
            )
        # Native scheduler startup builds real groups and layer state before
        # ModelRunner, whose constructor now only reads those owners.
        from sglang.srt.distributed import bootstrap
        from sglang.srt.runtime_context import get_device

        bootstrap.init_parallel_runtime(
            server_args=server_args,
            device=get_device().device,
            dist_port=nccl_port,
        )
        bootstrap.init_layer_runtime(model_config=model_config)
        return model_runner_cls(**common)
    if "ps" not in runner_parameters:
        return model_runner_cls(
            **common,
            tp_rank=tp_rank,
            tp_size=tp_size,
            pp_rank=0,
            pp_size=1,
            moe_ep_rank=0,
            moe_ep_size=1,
        )

    try:
        from sglang.srt.distributed.parallel_state_wrapper import ParallelState
    except (ImportError, AttributeError) as exc:
        raise RuntimeError(
            "SGLang ModelRunner requires ParallelState, but the installed runtime "
            "does not expose sglang.srt.distributed.parallel_state_wrapper.ParallelState"
        ) from exc

    params = inspect.signature(ParallelState.__init__).parameters
    canonical = {
        "tp_rank": tp_rank,
        "tp_size": tp_size,
        "pp_rank": 0,
        "pp_size": 1,
        "dp_rank": 0,
        "dp_size": 1,
        "attn_tp_rank": tp_rank,
        "attn_tp_size": tp_size,
        "attn_cp_rank": 0,
        "attn_cp_size": 1,
        "attn_dp_rank": 0,
        "attn_dp_size": 1,
        "moe_ep_rank": 0,
        "moe_ep_size": 1,
        "moe_dp_rank": 0,
        "moe_dp_size": 1,
        "dcp_size": 1,
        "gpu_id": gpu_id,
    }
    if "attn_dcp_rank" in params or "attn_dcp_size" in params:
        # Original 0.5.19 ParallelState.trivial and benchmark.one_batch bind
        # these separate decode-CP fields to 0/1 when DCP is disabled.
        if getattr(server_args, "dcp_size", 1) != 1:
            raise ValueError(
                "standalone module probes require decode context parallelism 1"
            )
        canonical.update(attn_dcp_rank=0, attn_dcp_size=1)
    accepts_kwargs = any(
        param.kind is inspect.Parameter.VAR_KEYWORD for param in params.values()
    )
    parallel_kwargs: dict[str, Any] = dict(canonical) if accepts_kwargs else {}
    unsupported_required: list[str] = []
    for name, param in params.items():
        if name == "self" or param.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            continue
        if name in canonical:
            parallel_kwargs[name] = canonical[name]
        elif param.default is inspect.Parameter.empty:
            unsupported_required.append(name)
    if unsupported_required:
        raise RuntimeError(
            "Unsupported required SGLang ParallelState parameters: "
            + ", ".join(unsupported_required)
            + "; add a source-verified mapping instead of guessing defaults"
        )
    parallel_state = ParallelState(**parallel_kwargs)
    return model_runner_cls(**common, ps=parallel_state)


def ensure_model_runner_memory_pools(model_runner: Any) -> None:
    """Allocate pools split out of ``ModelRunner.__init__`` in SGLang 0.5.14."""
    if (
        getattr(model_runner, "req_to_token_pool", None) is not None
        and getattr(model_runner, "token_to_kv_pool_allocator", None) is not None
    ):
        _ensure_native_runner_kv(model_runner)
        return

    alloc_memory_pool = getattr(model_runner, "alloc_memory_pool", None)
    if callable(alloc_memory_pool):
        alloc_memory_pool()
    else:
        init_memory_pool = getattr(model_runner, "init_memory_pool", None)
        if not callable(init_memory_pool):
            raise RuntimeError(
                "SGLang ModelRunner has no initialized memory pools and exposes no "
                "compatible pool allocator"
            )
        init_memory_pool(getattr(model_runner, "pre_model_load_memory", None))

    if (
        getattr(model_runner, "req_to_token_pool", None) is None
        or getattr(model_runner, "token_to_kv_pool_allocator", None) is None
    ):
        raise RuntimeError(
            "SGLang ModelRunner memory-pool allocation did not initialize both pools"
        )
    _ensure_native_runner_kv(model_runner)


def ensure_model_runner_attention_backend(model_runner: Any) -> None:
    """Initialize attention backends split out of the constructor in SGLang 0.5.14."""
    if getattr(model_runner, "attn_backend", None) is not None:
        _verify_native_runner_kv_backends(model_runner)
        return

    init_backends = getattr(model_runner, "init_attention_backends", None)
    if not callable(init_backends):
        init_backends = getattr(model_runner, "init_attention_backend", None)
    if not callable(init_backends):
        raise RuntimeError(
            "SGLang ModelRunner has no initialized attention backend and exposes no "
            "compatible backend initializer"
        )
    init_backends()
    if getattr(model_runner, "attn_backend", None) is None:
        raise RuntimeError(
            "SGLang attention-backend initialization returned no backend"
        )
    _verify_native_runner_kv_backends(model_runner)
