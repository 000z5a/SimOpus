"""Builders that time one attention module of a loaded model: prefill, decode, extend.

Each builder prepares one run point for the simple task. The runner comes from the
fixture (:func:`~simopus.sdk.collector.sglang.attention.mla_module_bench.module_runner`);
the builder constructs SGLang requests and a forward batch on the runner's pools exactly as
serving does, and hands back the forward of the module as the callable ``"module"``.

What the timed interval holds:

==============  ===========================================================================
prefill         the module forward over ``batch_size * extend_len`` new tokens after
                ``prefix_len`` allocated KV slots per request; the QKV latent is a
                prefilled buffer, so the QKV-A projection is not part of it
decode          the module forward over one new token per request against ``prefix_len``
                allocated KV slots; the QKV latent is a prefilled buffer
extend          the module forward over the new tokens of every request, on top of prefix
                KV written by a real forward; the model's own QKV-A projection runs inside
==============  ===========================================================================

Requests, forward batch, forward metadata, input tensors and (for extend) the prefix state
are built before the task starts timing. With ``exec_mode == "cuda_graph"`` the task
captures the forward after warmup and times the replay; a capture that fails raises.

Example::

    prepared = prepare_prefill(
        {"batch_size": 2, "extend_len": 1024, "prefix_len": 0, "num_heads": 128,
         "kv_cache_dtype": "fp8", "quant": "fp8_block", "exec_mode": "eager",
         "kernel_source": "aiter"},
        fixture,
    )
    prepared.calls["module"]()
"""

from __future__ import annotations

import contextlib
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from simopus.sdk.collector.execution.errors import UnsupportedSiliconCase
from simopus.sdk.collector.execution.native_environment import native_source_environment
from simopus.sdk.collector.sglang.attention.module_runtime import ModuleRuntime
from simopus.sdk.collector.tasks.simple import Prepared

# The name of the prepared callable; regions locate it with ``Call("module")``.
CALL = "module"
# Seed of the token ids and hidden states of an extend run point.
EXTEND_SEED = 1731

# With dummy weights the FP8 block scales are tiny: unit-normal hidden states can round
# every KV value to zero in an FP8 cache. The hidden states are multiplied by a power of
# two until the largest KV value reaches this magnitude.
FP8_KV_TARGET_MAX_ABS = 1.0 / 16.0
FP8_MAX_HIDDEN_SCALE = 1 << 16


@dataclass(slots=True)
class _Target:
    """The forward of one run point, ready to be called.

    ``refresh`` rebuilds the inputs one forward consumes; it runs before every eager
    forward and outside the timed interval.
    """

    forward: Callable[[], Any]
    refresh: Callable[[], None] | None = None
    facts: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------- SGLang API


class _Runtime(ModuleRuntime):
    """MLA callable preparation on the shared request runtime."""

    def __init__(self, runner: Any, module: Any, bump_size: int) -> None:
        import torch
        from sglang.srt.utils import BumpAllocator
        from simopus.sdk.collector.sglang.attention import attention_module_compat

        super().__init__(runner)
        self.module = module
        self._inputs, self._tp_context = attention_module_compat.attention_inputs_api()
        self._zero_allocator = BumpAllocator(
            buffer_size=bump_size, dtype=torch.float32, device="cuda"
        )

    def set_inputs(self, hidden_states: Any, forward_batch: Any, latent: Any) -> None:
        """Publish the attention inputs of the next forward.

        The carrier memoizes the QKV latent after its first use, so a forward that must
        run the projection needs a new carrier.
        """
        self._tp_context().set_attn_inputs(
            self._inputs(hidden_states, forward_batch, latent)
        )

    def forward(self, forward_batch: Any, hidden_states: Any, positions: Any) -> Any:
        """Call the module once, inside the forward context of the runner's backend."""
        with self.forward_context():
            return self.module(
                positions=positions,
                hidden_states=hidden_states,
                forward_batch=forward_batch,
                zero_allocator=self._zero_allocator,
            )


def dummy_qkv_latent(module: Any, *, max_tokens: int, dtype: Any, device: str) -> Any:
    """Return a QKV-latent callback that hands out a prefilled buffer.

    It allocates nothing when called, so it is safe inside a graph capture.
    """
    import torch

    q_lora_rank = getattr(module, "q_lora_rank", 1536) or 1536
    kv_lora_rank = getattr(module, "kv_lora_rank", 512)
    qk_rope_head_dim = getattr(module, "qk_rope_head_dim", 64)
    width = int(q_lora_rank) + int(kv_lora_rank) + int(qk_rope_head_dim)
    buffer = torch.empty((max(int(max_tokens), 1), width), dtype=dtype, device=device)
    buffer.normal_()

    def latent(hidden: Any, _forward_batch: Any) -> Any:
        count = int(hidden.shape[0])
        if count > buffer.shape[0]:
            raise RuntimeError(
                f"the QKV latent buffer holds {buffer.shape[0]} tokens, "
                f"{count} were asked for"
            )
        return buffer[:count]

    return latent


def fp8_hidden_scale(kv_max_abs: float) -> float:
    """Return the power of two that lifts dummy-weight KV values out of FP8 underflow.

    Example:
        ``fp8_hidden_scale(0.001)`` -> ``64.0``; ``fp8_hidden_scale(0.5)`` -> ``1.0``

    Raises:
        RuntimeError: the projection produced no finite non-zero value, or would need a
            multiplier above ``2 ** 16``.
    """
    if not math.isfinite(kv_max_abs) or kv_max_abs <= 0.0:
        raise RuntimeError(
            "the QKV-A projection of the dummy model produced no finite non-zero KV "
            "value"
        )
    if kv_max_abs >= FP8_KV_TARGET_MAX_ABS:
        return 1.0
    exponent = math.ceil(math.log2(FP8_KV_TARGET_MAX_ABS / kv_max_abs))
    scale = float(1 << max(exponent, 0))
    if scale > FP8_MAX_HIDDEN_SCALE:
        raise RuntimeError(
            "the QKV-A projection of the dummy model needs an unsafe hidden-state "
            f"scale: kv_max_abs={kv_max_abs:.6g} scale={scale:.0f}"
        )
    return scale


# ---------------------------------------------------------------------------- the frame


def _graph_requested(inputs: Mapping[str, Any]) -> bool:
    exec_mode = str(inputs.get("exec_mode", "eager"))
    if exec_mode not in {"eager", "cuda_graph"}:
        raise ValueError(
            f"exec_mode must be 'eager' or 'cuda_graph', got {exec_mode!r}"
        )
    return exec_mode == "cuda_graph"


def _bump_size(collection: Any) -> int:
    """Size the zero allocator for every forward of the longest pass, with slack."""
    calls = max(
        (
            pass_.warmups + pass_.repetitions * pass_.window
            for pass_ in collection.passes
        ),
        default=0,
    )
    return max(2048, calls + 16)


def _clear_pools(runner: Any) -> None:
    runner.req_to_token_pool.clear()
    runner.token_to_kv_pool_allocator.clear()


def _release_point(runner: Any) -> None:
    import torch

    _clear_pools(runner)
    torch.cuda.empty_cache()


def _out_of_memory(torch: Any) -> tuple[type[BaseException], ...]:
    found = (
        getattr(torch.cuda, "OutOfMemoryError", None),
        getattr(torch, "OutOfMemoryError", None),
    )
    return tuple({error for error in found if error is not None})


def _prepare(
    inputs: Mapping[str, Any],
    fixture: Any,
    spans: Sequence[int],
    build: Callable[[_Runtime], _Target],
) -> Prepared:
    """Build the target of one run point and hand it to the simple task.

    The kernel library of the run point is selected for as long as the point lives. The
    forward runs once here, untimed: a run point the device has no memory for is reported
    as unsupported instead of failing the run.
    """
    import torch

    graph = _graph_requested(inputs)
    sync = torch.cuda.synchronize
    stack = contextlib.ExitStack()
    try:
        stack.enter_context(native_source_environment(str(inputs["kernel_source"])))
        runner, module = fixture.acquire(inputs, spans)
        stack.callback(_release_point, runner)
        _clear_pools(runner)
        if graph:
            fixture.collection_adapter.before_graph(module, fixture.collection, inputs)
        target = build(_Runtime(runner, module, _bump_size(fixture.collection)))
        if target.refresh is not None:
            target.refresh()
        target.forward()
        sync()
    except _out_of_memory(torch) as error:
        stack.close()
        raise UnsupportedSiliconCase(
            f"the device ran out of memory for this run point: {error}"
        ) from error
    except BaseException:
        stack.close()
        raise

    forward, refresh = target.forward, target.refresh
    call: Callable[[], Any] = forward
    before_each: Callable[[], None] = sync
    if refresh is not None and graph:
        # The capture must contain what the refreshed inputs make the forward compute.

        def call() -> Any:
            refresh()
            return forward()

    elif refresh is not None:

        def before_each() -> None:
            sync()
            refresh()

    return Prepared(
        calls={CALL: call},
        sync=sync,
        before_each=before_each,
        close=stack.close,
        facts={"outer_cuda_graph": graph, **fixture.facts, **target.facts},
        graph=graph,
    )


# ---------------------------------------------------------------------------- builders


def prepare_prefill(inputs: Mapping[str, Any], fixture: Any) -> Prepared:
    """Prepare one prefill run point.

    ``inputs`` uses the plan field names ``batch_size``, ``extend_len``, ``prefix_len``
    (default 0), ``exec_mode`` and ``kernel_source``, plus what the fixture reads. The
    ``prefix_len`` KV slots of every request are allocated, not written: they are an
    earlier chunk of the request, which the timed forward continues as SGLang continues
    a chunked prefill.
    """
    batch_size = int(inputs["batch_size"])
    seq_len = int(inputs["extend_len"])
    prefix_len = int(inputs.get("prefix_len", 0))

    def build(runtime: _Runtime) -> _Target:
        import torch

        runner = runtime.runner
        tree_cache = runtime.tree_cache()
        token_ids = [
            torch.randint(0, 10000, (prefix_len + seq_len,)).tolist()
            for _ in range(batch_size)
        ]
        no_prefix = torch.empty((0,), dtype=torch.int64, device="cuda")
        reqs = []
        for index, ids in enumerate(token_ids):
            req = runtime.request(str(index), ids, no_prefix, prefix_len or len(ids))
            req.cached_tokens = 0
            req.already_computed = 0
            reqs.append(req)
        if prefix_len:
            # The requests get their KV rows with the prefix; no forward writes it.
            prefix = runtime.extend_batch(reqs, tree_cache, batch_size * prefix_len)
            slots = prefix.out_cache_loc.split((prefix_len,) * batch_size)
            for req, ids, held in zip(reqs, token_ids, slots, strict=True):
                req.prefix_indices = held.contiguous()
                runtime.set_extend_state(req, ids, prefix_len=prefix_len)
        forward_batch = runtime.extend_batch(reqs, tree_cache, batch_size * seq_len)
        hidden_states = torch.randn(
            batch_size * seq_len,
            runner.model.config.hidden_size,
            dtype=torch.bfloat16,
            device="cuda",
        )
        positions = (
            torch.arange(prefix_len, prefix_len + seq_len, device="cuda")
            .unsqueeze(0)
            .expand(batch_size, -1)
            .contiguous()
            .flatten()
        )
        latent = dummy_qkv_latent(
            runtime.module,
            max_tokens=batch_size * seq_len,
            dtype=torch.bfloat16,
            device="cuda",
        )
        runtime.set_inputs(hidden_states, forward_batch, latent)

        def forward() -> None:
            with torch.no_grad():
                runtime.forward(forward_batch, hidden_states, positions)

        return _Target(forward)

    return _prepare(inputs, fixture, [prefix_len + seq_len] * batch_size, build)


def prepare_decode(inputs: Mapping[str, Any], fixture: Any) -> Prepared:
    """Prepare one decode run point.

    ``inputs`` uses the plan field names ``batch_size``, ``prefix_len``, ``exec_mode``
    and ``kernel_source``, plus what the fixture reads. Every request holds
    ``prefix_len`` allocated KV slots (one when it is zero, so that the request can be
    built) and decodes one token at that position.
    """
    batch_size = int(inputs["batch_size"])
    kv_len = max(int(inputs["prefix_len"]), 1)

    def build(runtime: _Runtime) -> _Target:
        import torch

        runner = runtime.runner
        reqs = []
        for index in range(batch_size):
            token_ids = torch.randint(0, 10000, (kv_len,)).tolist()
            req = runtime.request(
                str(index),
                token_ids,
                torch.empty((0,), dtype=torch.int64),
                len(token_ids),
            )
            req.cached_tokens = 0
            req.already_computed = 0
            reqs.append(req)
        batch = runtime.schedule(reqs, runtime.tree_cache())
        # Allocate the prefix, then switch the batch to decode.
        batch.prepare_for_extend()
        batch.output_ids = torch.randint(
            0, 10000, (batch_size,), dtype=torch.int64, device="cuda"
        )
        batch.prepare_for_decode()
        forward_batch = runtime.forward_batch(batch)
        hidden_states = torch.randn(
            batch_size,
            runner.model.config.hidden_size,
            dtype=torch.bfloat16,
            device="cuda",
        )
        positions = torch.full((batch_size,), kv_len, device="cuda")
        latent = dummy_qkv_latent(
            runtime.module, max_tokens=batch_size, dtype=torch.bfloat16, device="cuda"
        )
        runtime.set_inputs(hidden_states, forward_batch, latent)

        def forward() -> None:
            runtime.forward(forward_batch, hidden_states, positions)

        return _Target(forward)

    return _prepare(inputs, fixture, [kv_len + 1] * batch_size, build)


def prepare_extend(inputs: Mapping[str, Any], fixture: Any) -> Prepared:
    """Prepare one prefix-extend run point whose requests all have the same shape.

    ``inputs`` uses the plan field names ``batch_size``, ``extend_len`` and
    ``prefix_len``; see :func:`prepare_ragged_extend`.
    """
    batch_size = int(inputs["batch_size"])
    return _prepare_extend(
        inputs,
        fixture,
        (int(inputs["extend_len"]),) * batch_size,
        (int(inputs["prefix_len"]),) * batch_size,
    )


def prepare_ragged_extend(inputs: Mapping[str, Any], fixture: Any) -> Prepared:
    """Prepare one prefix-extend run point with a shape per request.

    ``inputs["extend_lens"]`` and ``inputs["prefix_lens"]`` list, request by request, the
    new tokens (at least one) and the cached prefix tokens (zero or more). The prefix KV
    of every request is written by a real forward over its prefix; the timed forward then
    extends the same request slots, as SGLang continues a chunked prefill.
    """
    return _prepare_extend(
        inputs,
        fixture,
        tuple(int(value) for value in inputs["extend_lens"]),
        tuple(int(value) for value in inputs["prefix_lens"]),
    )


def _prepare_extend(
    inputs: Mapping[str, Any],
    fixture: Any,
    extend_lens: tuple[int, ...],
    prefix_lens: tuple[int, ...],
) -> Prepared:
    if (
        not extend_lens
        or len(extend_lens) != len(prefix_lens)
        or any(value < 1 for value in extend_lens)
        or any(value < 0 for value in prefix_lens)
    ):
        raise ValueError(
            "an extend run point needs one extend length >= 1 and one prefix length "
            ">= 0 per request"
        )
    full_lens = tuple(p + e for p, e in zip(prefix_lens, extend_lens, strict=True))
    total_prefix, total_extend = sum(prefix_lens), sum(extend_lens)
    fp8_cache = str(inputs["kv_cache_dtype"]).lower() == "fp8"

    def build(runtime: _Runtime) -> _Target:
        import torch

        runner, module = runtime.runner, runtime.module
        latent = getattr(module, "prepare_qkv_latent", None)
        if not callable(latent):
            raise RuntimeError(
                "an extend run point times the model's own QKV-A projection, but the "
                "measured module has no prepare_qkv_latent"
            )

        torch.manual_seed(EXTEND_SEED)
        token_ids = [
            torch.randint(0, 10000, (full,), device="cpu").tolist()
            for full in full_lens
        ]
        hidden = [
            torch.randn(
                full,
                runner.model.config.hidden_size,
                dtype=torch.bfloat16,
                device="cuda",
            )
            for full in full_lens
        ]

        def no_prefix() -> Any:
            return torch.empty((0,), dtype=torch.int64, device="cuda")

        def calibrate(forward_batch: Any) -> float:
            # The projection does not read the forward batch; any prepared one serves.
            with torch.no_grad():
                probe = latent(torch.cat(hidden, dim=0), forward_batch)
            q_lora_rank = int(getattr(module, "q_lora_rank", 0))
            if q_lora_rank < 1 or q_lora_rank >= int(probe.shape[-1]):
                raise RuntimeError(
                    "the QKV-A projection exposes an invalid q_lora_rank: "
                    f"rank={q_lora_rank} output={tuple(probe.shape)}"
                )
            kv_max_abs = float(
                probe[..., q_lora_rank:].detach().float().abs().max().item()
            )
            scale = fp8_hidden_scale(kv_max_abs)
            for states in hidden:
                states.mul_(scale)
            return scale

        # The prefix state: a real forward over the prefix of every request that has one.
        reqs = []
        for index, (ids, prefix) in enumerate(zip(token_ids, prefix_lens, strict=True)):
            req = runtime.request(f"extend-{index}", ids, no_prefix(), prefix)
            req.cached_tokens = 0
            req.already_computed = 0
            reqs.append(req)
        tree_cache = runtime.tree_cache()
        with_prefix = [index for index, prefix in enumerate(prefix_lens) if prefix > 0]
        hidden_scale = 1.0
        if total_prefix:
            prefix_batch = runtime.extend_batch(
                [reqs[index] for index in with_prefix], tree_cache, total_prefix
            )
            if fp8_cache:
                hidden_scale = calibrate(prefix_batch)
            prefix_hidden = torch.cat(
                [hidden[index][: prefix_lens[index]] for index in with_prefix], dim=0
            )
            prefix_positions = torch.cat(
                [
                    torch.arange(prefix_lens[index], device="cuda")
                    for index in with_prefix
                ]
            )
            runtime.set_inputs(prefix_hidden, prefix_batch, latent)
            with torch.no_grad():
                runtime.forward(prefix_batch, prefix_hidden, prefix_positions)
            torch.cuda.synchronize()
            prefix_slots = prefix_batch.out_cache_loc.detach().clone()
            if prefix_slots.numel() != total_prefix:
                raise RuntimeError(
                    "the prefix forward allocated the wrong number of KV slots: "
                    f"expected={total_prefix} actual={prefix_slots.numel()}"
                )
        else:
            prefix_slots = no_prefix()
        slots = iter(
            prefix_slots.split(tuple(prefix_lens[index] for index in with_prefix))
        )
        for req, ids, prefix in zip(reqs, token_ids, prefix_lens, strict=True):
            req.prefix_indices = next(slots).contiguous() if prefix > 0 else no_prefix()
            runtime.set_extend_state(req, ids, prefix_len=prefix)

        # The extend batch reuses the request slots and the KV pool of the prefix.
        extend_batch = runtime.extend_batch(reqs, tree_cache, total_extend)
        if fp8_cache and not total_prefix:
            hidden_scale = calibrate(extend_batch)
        extend_hidden = torch.cat(
            [
                states[prefix:]
                for states, prefix in zip(hidden, prefix_lens, strict=True)
            ],
            dim=0,
        )
        extend_positions = torch.cat(
            [
                torch.arange(prefix, full, device="cuda")
                for prefix, full in zip(prefix_lens, full_lens, strict=True)
            ]
        )

        def refresh() -> None:
            runtime.set_inputs(extend_hidden, extend_batch, latent)

        def forward() -> None:
            with torch.no_grad():
                runtime.forward(extend_batch, extend_hidden, extend_positions)

        return _Target(forward, refresh, {"hidden_scale": hidden_scale})

    return _prepare(inputs, fixture, full_lens, build)


__all__ = [
    "CALL",
    "dummy_qkv_latent",
    "fp8_hidden_scale",
    "prepare_decode",
    "prepare_extend",
    "prepare_prefill",
    "prepare_ragged_extend",
]
