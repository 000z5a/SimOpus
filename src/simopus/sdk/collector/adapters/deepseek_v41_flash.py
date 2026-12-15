"""DeepSeek V4.1 Flash: collection inside a resident SGLang Engine with DSpark.

The model serves through a speculative (DSpark) worker whose costs cannot be reproduced by
a module called in isolation, so the ``dspark_segments`` Collection runs the real Engine and
marks the worker's own code:

===================  =========================================================================
``dspark_segments``  disjoint segments of one worker call (prefill: preamble, target, draft KV,
                     tail; decode: preamble, proposal, target verify, accept/commit, tail), by
                     GPU event pairs at method edges. TP2, one attention-DP group.
``server_prompt``    what the server does with the prompts of a batch before its scheduler
                     sees their requests, by the host clock. No Engine, no weights, no GPU.
===================  =========================================================================

The work items of a plan are the segments of worker calls. The items of one call are one
run point (:func:`simopus.sdk.collector.adapters.deepseek_v41_dspark.segment_point`): a
batch of equal requests and how much of each is prefilled before the measured forwards
(:mod:`simopus.sdk.collector.sglang.engine.session`).

The ``dspark_segments`` Collection runs one pass, ``B``, that marks every region and records
every observation. Its records are reduced to the native segment rows and the execution-profile
columns prediction reads (:mod:`simopus.sdk.collector.adapters.deepseek_v41_dspark`).

A work item of ``server_prompt`` is one run point: ``batch_size`` prompts of ``seq_len``
tokens that reach the server as its ``kernel_source`` says
(:mod:`simopus.sdk.collector.sglang.server_prompt`).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import replace
from typing import Any

from simopus.sdk.collector.attach.locators import Call, CallInfo, Edge, Method
from simopus.sdk.collector.adapters.base import (
    Collection,
    Observation,
    CollectionAdapter,
    Pass,
    Region,
    WorkItem,
)
from simopus.sdk.collector.adapters.deepseek_v41_dspark import (
    MEASURED_PASS,
    OBSERVATIONS as SEGMENT_OBSERVATIONS,
    WORKER as _WORKER,
    acceptance_environment,
    batch_of as _batch,
    before_sglang_0522,
    host_values as _host_values,
    phase_of,
    reduce_dspark_segments,
    run_facts,
    segment_point,
)
from simopus.sdk.collector.records import RunPoint
from simopus.sdk.collector.reduce import Collected, Reduction
from simopus.sdk.collector.tasks.engine import EngineTask
from simopus.sdk.collector.tasks.simple import SimpleTask
from simopus.sdk.collector.timers.simple import SimpleTimer
from simopus.sdk.perfdb.dspark import GOLDEN_LAW, NATIVE_RUNTIME_ENVIRONMENT

_DSPARK = "sglang.srt.speculative.dspark_components"
_PROMPT = "simopus.sdk.collector.sglang.server_prompt"
_TARGET = Method(
    "sglang.srt.managers.tp_worker.TpModelWorker", "forward_batch_generation"
)
# The method that ends the injection of the draft KV in a prefill call. The worker of
# SGLang 0.5.22 has one for the prefill, after it placed the KV before the target. A worker
# before it places the KV after the target and then calls the injection that the commit
# of a decode step calls too.
_INJECT = Method(
    f"{_DSPARK}.dspark_kv_inject.TargetHiddenKvInjector",
    "inject_target_hidden" if before_sglang_0522() else "inject_prefill",
)
_SEGMENT = Method(
    f"{_DSPARK}.dspark_observability.DsparkStepObservers", "segment", scope="context"
)
_OBSERVE = Method(
    f"{_DSPARK}.dspark_observability.DsparkStepObservers", "observe_verify_step"
)
_ACCEPT = Method(f"{_DSPARK}.dspark_verify.TargetVerifyExecutor", "accept_and_finalize")
_COMMIT = Method(f"{_DSPARK}.dspark_verify.TargetVerifyExecutor", "commit_hidden")
# One decode round as the Engine session drives it: the scheduler's work around the worker
# call (the batch of the round, the result of the forward before it, the sampling launch).
_ROUND = Method(
    "simopus.sdk.collector.sglang.engine.session.EngineSession", "_decode_round"
)
# Where the scheduler turns the accepted lengths of a speculative step into token counts.
_RESULT_TOKENS = Method(
    "sglang.srt.managers.scheduler_components.batch_result_processor."
    "SchedulerBatchResultProcessor",
    "_resolve_spec_v2_tokens",
)

# ServerArgs of the Engine; a collect job may override single fields.
ENGINE_ARGUMENTS: tuple[tuple[str, Any], ...] = (
    ("tp_size", 2),
    ("attn_dp_size", 1),
    ("dp_size", 1),
    ("pp_size", 1),
    ("ep_size", 1),
    ("page_size", 256),
    ("speculative_algorithm", "DSPARK"),
    ("speculative_dspark_block_size", 5),
    ("enable_decoder_swa_bounded_replay", True),
    ("max_running_requests", 64),
    # The kernel selection of the AgentX benchmark's server.
    ("fp8_gemm_runner_backend", "aiter"),
    ("enforce_shared_experts_fusion", True),
)


# The server of the AgentX benchmark renders a chat message with thinking on, and so do
# the chat prompts of the decode run points.
_BENCHMARK_ENVIRONMENT = {
    "SGLANG_DEFAULT_THINKING": "1",
    "SGLANG_DSV41_REASONING_EFFORT": "high",
}


def _environment(
    values: Mapping[str, str | None],
) -> tuple[tuple[str, str | None], ...]:
    return tuple(sorted(values.items()))


def _acceptance_environment(law: str | None) -> Mapping[str, str | None]:
    """Return the variables of the acceptance law the job option ``acceptance_law``
    names: those of ``GOLDEN_LAW`` when the job names none."""
    return acceptance_environment(GOLDEN_LAW if law is None else law)


# ---------------------------------------------------------------------------- edges


class _WorkerCall:
    """The speculative worker call in progress in this scheduler process.

    The worker changes the mode of its batch while it runs (a decode step verifies in
    ``TARGET_VERIFY``), so the phase of a call is noted at its entry and every later
    edge of the call asks for that.
    """

    phase: str | None = None


def _enter_worker(call: CallInfo) -> bool:
    _WorkerCall.phase = phase_of(call)
    return True


def _in_prefill(call: CallInfo) -> bool:
    return _WorkerCall.phase == "prefill"


def _in_decode(call: CallInfo) -> bool:
    return _WorkerCall.phase == "decode"


def _segment(name: str) -> Any:
    def is_segment(call: CallInfo) -> bool:
        kind = call.args[1] if len(call.args) > 1 else call.kwargs.get("name")
        return str(getattr(kind, "value", kind)) == name

    return is_segment


_DRAFT, _VERIFY = _segment("draft"), _segment("target_verify")

# The first edge of the table: it notes the phase of the call for all the others.
_FORWARD = Region(
    "forward", Edge(_WORKER, "entry", _enter_worker), Edge(_WORKER, "exit")
)
_OBSERVER = Region.around("observer", _OBSERVE)
_VERIFY_CALLS = (
    Region.around("accept_and_finalize", _ACCEPT),
    Region.around("commit_hidden", _COMMIT),
)
WORKER_REGIONS = (
    _FORWARD,
    # A prefill call of SGLang 0.5.22 places the draft KV before it calls the target, so
    # the placement is part of the preamble, and injects the KV after the target returns.
    # A call before that release places the KV after the target: the placement is part
    # of ``prefill_draft_kv``, and the preamble holds the bookkeeping of the host alone.
    Region(
        "prefill_preamble",
        Edge(_WORKER, "entry", _in_prefill),
        Edge(_TARGET, "entry", _in_prefill),
    ),
    Region.around("prefill_target", _TARGET, when=_in_prefill),
    Region(
        "prefill_draft_kv",
        Edge(_TARGET, "exit", _in_prefill),
        Edge(_INJECT, "exit", _in_prefill),
    ),
    Region(
        "prefill_tail",
        Edge(_INJECT, "exit", _in_prefill),
        Edge(_WORKER, "exit", _in_prefill),
    ),
    Region(
        "decode_preamble",
        Edge(_WORKER, "entry", _in_decode),
        Edge(_SEGMENT, "entry", _DRAFT),
    ),
    Region.around("decode_proposal", _SEGMENT, when=_DRAFT),
    Region(
        "decode_target",
        Edge(_SEGMENT, "exit", _DRAFT),
        Edge(_SEGMENT, "exit", _VERIFY),
    ),
    Region(
        "decode_accept_commit",
        Edge(_SEGMENT, "exit", _VERIFY),
        Edge(_OBSERVE, "entry"),
    ),
    # The framework's own bookkeeping of the step; it is not part of any region above.
    _OBSERVER,
    Region("decode_tail", Edge(_OBSERVE, "exit"), Edge(_WORKER, "exit", _in_decode)),
    *_VERIFY_CALLS,
    # Encloses the worker call of a decode round; it becomes no row.
    Region.around("decode_round", _ROUND),
)


# ---------------------------------------------------------------------------- observations


def batch_facts(call: CallInfo) -> dict[str, Any]:
    """Facts of the batch a worker call starts with, read before the call changes it."""
    batch = _batch(call)
    mode = batch.forward_mode
    facts: dict[str, Any] = {
        "forward_ct": batch.forward_iter,
        "mode": mode.name,
        "rids": [req.rid for req in batch.reqs],
        "extend_in_global_batch": bool(getattr(batch, "is_extend_in_batch", False)),
        "seq_lens": _host_values(getattr(batch, "seq_lens_cpu", None)),
        "global_num_tokens": _host_values(getattr(batch, "global_num_tokens", None)),
    }
    if mode.is_extend():
        facts["prefix_lens"] = _host_values(batch.prefix_lens)
        facts["extend_lens"] = _host_values(batch.extend_lens)
    return {"batch": facts}


def result_facts(call: CallInfo) -> dict[str, Any]:
    """Facts the worker call returns on the host: whether it ran a captured graph."""
    return {
        "result": {
            "can_run_cuda_graph": bool(
                getattr(call.result, "can_run_cuda_graph", False)
            ),
        }
    }


def accepted_facts(call: CallInfo) -> dict[str, Any]:
    """Accepted draft tokens of a decode step.

    The worker call does not return them: the scheduler derives them from the accepted
    lengths when it processes the result, which is where they are read.
    """
    arguments = dict(zip(("self", "result", "batch"), call.args)) | dict(call.kwargs)
    result, batch = arguments["result"], arguments["batch"]
    return {
        "accepted": {
            "forward_ct": batch.forward_iter,
            "rids": [req.rid for req in batch.reqs],
            "accepted_drafts": _host_values(
                getattr(result, "num_correct_drafts_per_req_cpu", None)
            ),
        }
    }


_WORKER_OBSERVATIONS = (
    Observation("batch", Edge(_WORKER, "entry"), batch_facts),
    Observation("result", Edge(_WORKER, "exit"), result_facts),
    Observation("accepted", Edge(_RESULT_TOKENS, "exit"), accepted_facts),
)

_MARKED_PASS = Pass(MEASURED_PASS, warmups=8, repetitions=32)


def _decode_schedule(point: RunPoint, pass_: Pass) -> Pass:
    """Repeat a step of decode rounds less often: every round after the 160th is measured."""
    if point.inputs.get("phase") != "decode":
        return pass_
    return replace(pass_, warmups=1, repetitions=2)


def reduce_server_prompt(collected: Collected) -> Reduction:
    """One ``ServerPrompt`` row per run point: the median time of its batch of prompts.

    One repetition times the batch from the moment the server has the request bodies of
    all its prompts until the last request is sent to the scheduler: what the prompt
    that is sent last needs. The row holds the median over the repetitions.
    """
    return Reduction(
        rows=[
            collected.row(
                point.op,
                point.inputs,
                latency_ms=collected.latency_ms(point, "prompts"),
            )
            for point in collected.points
        ]
    )


class DeepSeekV41Flash(CollectionAdapter):
    """DeepSeek V4.1 Flash with the DSpark speculative worker."""

    name = "deepseek-v4.1-flash"
    model = "deepseek-ai/DeepSeek-V4.1-Flash"
    collections = (
        Collection(
            name="dspark_segments",
            ops=("dsv41_dspark_segment_module",),
            summary="Disjoint segments of one speculative worker call.",
            task=EngineTask(
                arguments=ENGINE_ARGUMENTS,
                environment=_environment(
                    {**NATIVE_RUNTIME_ENVIRONMENT, **_BENCHMARK_ENVIRONMENT}
                ),
                option_environment=("acceptance_law", _acceptance_environment),
                facts=run_facts,
            ),
            timer=SimpleTimer("cuda_event"),
            regions=WORKER_REGIONS,
            observations=(*_WORKER_OBSERVATIONS, *SEGMENT_OBSERVATIONS),
            passes=(_MARKED_PASS,),
            schedule=_decode_schedule,
            reduce=reduce_dspark_segments,
        ),
        Collection(
            name="server_prompt",
            ops=("server_prompt",),
            summary="What the server does with a batch of prompts before its scheduler.",
            task=SimpleTask(
                builder=f"{_PROMPT}:prepare_server_prompt",
                fixture=f"{_PROMPT}:prompt_tokenizer",
                checkpoint="checkpoint",
            ),
            timer=SimpleTimer("perf_counter"),
            regions=(Region.around("prompts", Call("prompts")),),
            passes=(Pass("main", warmups=2, repetitions=10),),
            reduce=reduce_server_prompt,
        ),
    )

    def inputs(self, collection: Collection, item: WorkItem) -> Mapping[str, Any]:
        if collection.name == "server_prompt":
            return super().inputs(collection, item)
        return segment_point(item.shape)

    def run_points(
        self, collection: Collection, items: Iterable[WorkItem]
    ) -> tuple[RunPoint, ...]:
        """Return one run point per worker call, the decode steps of a prefix first.

        Request ``i`` keeps its prefix stream from point to point, so a point with a
        longer prefix extends what the cache holds of the point before it. A prompt of
        ``server_prompt`` is a run point as the plan lists it.
        """
        points = super().run_points(collection, items)
        if collection.name == "server_prompt":
            return points
        ordered = sorted(
            points,
            key=lambda point: (
                point.inputs["prefix_len"],
                point.inputs["phase"] != "decode",
                point.inputs["batch_size"],
                point.inputs["extend_len"],
                point.inputs["sampling_params"]["max_new_tokens"],
            ),
        )
        return tuple(replace(point, index=index) for index, point in enumerate(ordered))


ADAPTERS = (DeepSeekV41Flash,)
