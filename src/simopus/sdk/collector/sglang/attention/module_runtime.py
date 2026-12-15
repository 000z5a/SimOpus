"""SGLang requests and forward metadata shared by native module collectors."""

from __future__ import annotations

import contextlib
from array import array
from collections.abc import Sequence
from typing import Any


def import_forward_context() -> tuple[Any, Any]:
    """Return SGLang's ``(ForwardContext, forward_context)``, or no-op stand-ins.

    Older SGLang has no forward context; there the wrapper does nothing.
    """
    try:
        from sglang.srt.model_executor.forward_context import (
            ForwardContext,
            forward_context,
        )
    except ModuleNotFoundError:

        class ForwardContext:  # type: ignore[no-redef]
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                pass

        def forward_context(_context: Any) -> Any:  # type: ignore[misc]
            return contextlib.nullcontext()

    return ForwardContext, forward_context


class ModuleRuntime:
    """Build native requests on a runner's KV and recurrent-state pools."""

    def __init__(self, runner: Any) -> None:
        from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
        from sglang.srt.mem_cache.cache_init_params import CacheInitParams
        from sglang.srt.model_executor.forward_batch_info import ForwardBatch
        from sglang.srt.sampling.sampling_params import SamplingParams
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

        from simopus.sdk.collector.sglang.attention import attention_module_compat
        from simopus.sdk.collector.sglang.runtime import model_runner_compat

        self.runner = runner
        self._req, self._schedule_batch = Req, ScheduleBatch
        self._cache_params, self._forward_batch = CacheInitParams, ForwardBatch
        self._sampling = SamplingParams
        self._no_speculation = SpeculativeAlgorithm.NONE
        self._compat = attention_module_compat
        self._runner_compat = model_runner_compat
        self._context_type, self._forward_context = import_forward_context()

    def forward_context(self) -> Any:
        """Return SGLang's forward context of the runner's attention backend.

        SGLang's own forward runs inside it, both the forward metadata and the model:
        layers and backends read the backend and its pools from it.
        """
        return self._forward_context(
            self._context_type(attn_backend=self.runner.attn_backend)
        )

    def tree_cache(self) -> Any:
        """Return the framework's disabled prefix cache on the runner's pools."""
        runner = self.runner
        params = self._cache_params(
            disable=True,
            req_to_token_pool=runner.req_to_token_pool,
            token_to_kv_pool_allocator=runner.token_to_kv_pool_allocator,
            page_size=runner.token_to_kv_pool_allocator.page_size,
        )
        return self._compat.disabled_prefix_cache(params, model_runner=runner)

    def request(
        self, rid: str, token_ids: Sequence[int], prefix_indices: Any, visible: int
    ) -> Any:
        """Return a request that sees the first ``visible`` of its ``token_ids``.

        SGLang derives the sequence length from the fill state, not from an assigned
        list, so the state is set the way SGLang itself sets it.
        """
        req = self._req(
            rid=rid,
            origin_input_text="",
            origin_input_ids=list(token_ids),
            sampling_params=self._sampling(temperature=0, max_new_tokens=1),
        )
        req.prefix_indices = prefix_indices
        self.set_extend_state(req, token_ids[:visible], prefix_len=len(prefix_indices))
        req.logprob_start_len = 0
        return req

    def set_extend_state(
        self, req: Any, fill_ids: Sequence[int], *, prefix_len: int
    ) -> None:
        self._runner_compat.set_request_extend_state(
            req, array("q", list(fill_ids)), prefix_len=prefix_len
        )

    def schedule(self, reqs: Sequence[Any], tree_cache: Any) -> Any:
        """Return a new ``ScheduleBatch`` of ``reqs``."""
        runner = self.runner
        return self._schedule_batch.init_new(
            reqs=list(reqs),
            req_to_token_pool=runner.req_to_token_pool,
            token_to_kv_pool_allocator=runner.token_to_kv_pool_allocator,
            tree_cache=tree_cache,
            model_config=runner.model_config,
            enable_overlap=False,
            spec_algorithm=self._no_speculation,
        )

    def forward_batch(self, batch: Any) -> Any:
        """Return the forward batch of a prepared ``batch``, with backend metadata.

        The metadata is computed in the forward context, as SGLang computes it.
        """
        worker_batch = (
            batch.get_model_worker_batch()
            if hasattr(batch, "get_model_worker_batch")
            else batch
        )
        forward_batch = self._runner_compat.init_forward_batch(
            self._forward_batch, worker_batch, self.runner
        )
        with self.forward_context():
            self.runner.attn_backend.init_forward_metadata(forward_batch)
        return forward_batch

    def extend_batch(
        self, reqs: Sequence[Any], tree_cache: Any, fresh_tokens: int
    ) -> Any:
        """Allocate the new tokens of ``reqs`` and return their forward batch."""
        from simopus.sdk.collector.sglang.runtime.runtime_limits import (
            temporarily_chunked_alloc_extend,
        )

        batch = self.schedule(reqs, tree_cache)
        with temporarily_chunked_alloc_extend(self.runner, fresh_tokens):
            batch.prepare_for_extend()
        return self.forward_batch(batch)
