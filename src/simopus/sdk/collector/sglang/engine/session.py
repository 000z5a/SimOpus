"""Drive requests through a resident SGLang scheduler, one run point at a time.

A session runs inside a scheduler process, while the scheduler's own event loop is blocked
in the RPC that started the collection. It builds the requests of a run point, brings the scheduler to the state the measured forward starts from (native
prefill of the prefix, untimed), and runs the measured forwards through the scheduler's own
``run_batch``: nothing is snapshotted or rewound, and no tensor is written from outside.

One step runs the forwards the run point's ``phase`` names: ``"prefill"`` (the final prefill
chunk), ``"decode"`` (decode rounds, with the prefill done untimed) or
``"prefill+decode"`` (both). ``decode_rounds`` is the number of consecutive decode rounds of
one step, 1 unless given. With native overlap, a ``"prefill+decode"`` step and a step of
several decode rounds launch every forward before the result of the forward before it is
processed, as the overlapped event loop does; the first round of a ``"decode"`` step starts
from a processed prefill.

A run point names a batch of equal requests, and :func:`run_point_requests` generates
them: every request has a prompt of its own. Run-point inputs::

    {"batch_size": 4,
     "prefix_len": 256,                  # tokens of a request prefilled untimed
     "extend_len": 256,                  # tokens of a request the final prefill chunk adds
     "sampling_params": {"max_new_tokens": 1024, "ignore_eos": true},
     "phase": "prefill+decode",
     "decode_rounds": 1,                 # consecutive decode rounds of one step
     "content": "chat"}                  # what the prompts are; random token ids unless given

A decode step costs what its requests generate: a prompt of random token ids decoded
greedily runs into a loop, and its step is shorter than the step of a server that
answers its users. With ``"content": "chat"`` a prompt is what the chat endpoint of the
server sends to the scheduler for one user message (:func:`chat_frame`): a window of the
packaged text (``chat_text.txt``) and a question about it (:class:`ChatText`).

Every repetition gives its requests new request ids.
"""

from __future__ import annotations

import logging
import random
import re
import time
from array import array
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

_LOG = logging.getLogger(__name__)
PHASES = ("prefill", "decode", "prefill+decode")
ABORT_REASON = "collection run point complete"


def checked_phase(value: Any) -> str:
    """Return the phase of a run point; a missing phase means both forwards."""
    phase = "prefill+decode" if value is None else value
    if phase not in PHASES:
        raise ValueError(f"run point phase must be one of {PHASES}, not {value!r}")
    return phase


def checked_decode_rounds(value: Any, phase: str) -> int:
    """Return the decode rounds of one step of a run point; a missing value means one.

    Raises:
        ValueError: not a positive integer, or given for a step that runs no decode.
    """
    if value is None:
        return 1
    if type(value) is not int or value < 1:
        raise ValueError(f"decode_rounds must be a positive integer, not {value!r}")
    if phase == "prefill":
        raise ValueError("decode_rounds needs a phase that runs a decode")
    return value


def _count(inputs: Mapping[str, Any], name: str, minimum: int) -> int:
    value = inputs.get(name)
    if type(value) is not int or value < minimum:
        raise ValueError(
            f"run point {name} must be an integer >= {minimum}, not {value!r}"
        )
    return value


_CONTENT_MARK = "<<content of the message>>"
_QUESTION = (
    "\n\nIn your own words, explain in detail what the text above says about {topic}, "
    "and what follows from it. Write a long and thorough answer."
)


def chat_renderer(tokenizer: Any, hf_config: Any) -> Callable[[str], list[int]]:
    """Return the function that renders the content of one user message to prompt token ids.

    The message is rendered as the chat endpoint of the server renders it
    (``OpenAIServingChat``): DeepSeek V4.1 by the encoding of the server, with the
    thinking mode and the reasoning effort the environment of the process names
    (``SGLANG_DEFAULT_THINKING``, ``SGLANG_DSV41_REASONING_EFFORT``), and a model
    without an encoding of its own by its chat template and its tokenizer. The server
    of SGLang 0.5.22 encodes a DeepSeek V4.1 message with deepseek-recipe; a server
    before it, which has no such adapter, renders the text of the prompt and has the
    tokenizer encode it.

    Raises:
        ValueError: SGLang selects an encoding this function does not render.
    """
    from sglang.srt.entrypoints.openai import chat_encoding
    from sglang.srt.environ import envs

    spec = chat_encoding.resolve_chat_encoding_spec(
        hf_config=hf_config, tokenizer=tokenizer
    )
    if spec == "dsv41":
        thinking = envs.SGLANG_DEFAULT_THINKING.get()
        try:
            from sglang.srt.entrypoints.openai.serving_deepseek_recipe import (
                DeepSeekRecipeChatEncodingAdapter,
            )
        except ModuleNotFoundError as error:
            if error.name != "sglang.srt.entrypoints.openai.serving_deepseek_recipe":
                raise
            from sglang.srt.entrypoints.openai import encoding_dsv41

            effort = chat_encoding.default_dsv41_reasoning_effort_from_env(
                envs.SGLANG_DSV41_REASONING_EFFORT.get()
            )

            def render_text(content: str) -> list[int]:
                prompt, _ = encoding_dsv41.encode_messages(
                    [{"role": "user", "content": content}],
                    thinking_mode="thinking" if thinking else "chat",
                    reasoning_effort=effort,
                    return_multi_modal_data=True,
                )
                return tokenizer.encode(prompt)

            return render_text
        from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest

        adapter = DeepSeekRecipeChatEncodingAdapter(
            chat_encoding_spec=spec,
            tokenizer=tokenizer,
            reasoning_parser=None,
            tool_call_parser=None,
            chat_hooks=None,
            default_chat_template_kwargs=None,
        )

        def render(content: str) -> list[int]:
            messages = [{"role": "user", "content": content}]
            return adapter.encode_messages(
                messages=messages,
                request=ChatCompletionRequest(model="", messages=messages),
                tools=None,
                thinking=thinking,
                image_data=[],
            )

        return render
    if spec is None:
        return lambda content: tokenizer.encode(
            tokenizer.apply_chat_template(
                [{"role": "user", "content": content}],
                tokenize=False,
                add_generation_prompt=True,
            )
        )
    raise ValueError(f"chat prompts are not rendered for the chat encoding {spec!r}")


def chat_frame(tokenizer: Any, hf_config: Any) -> tuple[list[int], list[int]]:
    """Return the token ids before and after the content of one user message.

    They are the ids :func:`chat_renderer` renders around a mark, in place of the ids the
    tokenizer encodes the mark to.

    Raises:
        ValueError: the rendered ids do not hold those of the mark.
    """
    ids = chat_renderer(tokenizer, hf_config)(_CONTENT_MARK)
    mark = tokenizer.encode(_CONTENT_MARK, add_special_tokens=False)
    for start in range(len(ids) - len(mark) + 1):
        if ids[start : start + len(mark)] == mark:
            return ids[:start], ids[start + len(mark) :]
    raise ValueError("the chat encoding renders the content of a message to other ids")


class ChatText:
    """The packaged text as tokens: windows of it, and questions about it.

    The text is tokenized whole, as a server tokenizes a message, and repeated where a
    window reaches its end. A window starts at a paragraph and, where a paragraph allows
    it, ends with a token that ends in a letter or a digit, so that the tokens before and
    after it are those the tokenizer gives the whole message.
    """

    def __init__(self, tokenizer: Any, text: str | None = None) -> None:
        self._tokenizer = tokenizer
        self._text = (
            Path(__file__).with_name("chat_text.txt").read_text(encoding="utf-8")
            if text is None
            else text
        )
        encoded = tokenizer(
            self._text, add_special_tokens=False, return_offsets_mapping=True
        )
        self._ids: list[int] = list(encoded["input_ids"])
        self._size = len(self._ids)
        paragraphs = {0} | {
            match.end() for match in re.finditer(r"\n\n(?=\S)", self._text)
        }
        # The tokens of the first copy that start a paragraph.
        self._starts = [
            index
            for index, (start, _end) in enumerate(encoded["offset_mapping"])
            if start in paragraphs
        ]
        self._topics = sorted(set(re.findall(r"[a-z]{6,}", self._text.lower())))

    def _stream(self, length: int) -> list[int]:
        """Return at least ``length`` tokens of the text, repeated as often as needed."""
        if len(self._ids) < length:
            copies = -(-length // self._size) + 1
            self._ids = self._tokenizer.encode(
                self._text * copies, add_special_tokens=False
            )
        return self._ids

    def question(self, request: int) -> list[int]:
        """Return the question request ``request`` asks: about three words of the text."""
        topic = " ".join(random.Random(request).sample(self._topics, 3))
        return self._tokenizer.encode(
            _QUESTION.format(topic=topic), add_special_tokens=False
        )

    def window(self, request: int, length: int) -> Sequence[int]:
        """Return ``length`` tokens of the text for request ``request``.

        A request has a paragraph of its own to start at, the same for every length
        that ends well there, so a longer window extends a shorter one. A window of
        whole copies of the text ends at a paragraph break wherever it starts.
        """
        first = random.Random(request).randrange(len(self._starts))
        for step in range(len(self._starts)):
            start = self._starts[(first + step) % len(self._starts)]
            ids = self._stream(start + length)
            if self._tokenizer.decode(ids[start + length - 1 : start + length])[
                -1:
            ].isalnum():
                break
        return ids[start : start + length]


def chat_prompt(
    request: int,
    length: int,
    frame: tuple[Sequence[int], Sequence[int]],
    text: ChatText,
) -> list[int]:
    """Return the ``length`` token ids of the prompt of request ``request``.

    The prompt is one user message: ``frame`` (:func:`chat_frame`) around a window of
    ``text`` and a question of its own.

    Raises:
        ValueError: a prompt of ``length`` tokens has no room for text.
    """
    head, tail = frame
    question = text.question(request)
    room = length - len(head) - len(question) - len(tail)
    if room < 1:
        raise ValueError(
            f"a prompt of {length} tokens is too short: a chat prompt needs more "
            f"than {length - room} tokens"
        )
    return [*head, *text.window(request, room), *question, *tail]


def run_point_requests(
    inputs: Mapping[str, Any],
    *,
    vocab_size: int,
    frame: tuple[Sequence[int], Sequence[int]] | None = None,
    text: ChatText | None = None,
) -> dict[str, Any]:
    """Return what :meth:`EngineSession.prepare_requests` takes for a run point.

    The point has ``batch_size`` requests of ``prefix_len + extend_len`` tokens. Request
    ``i`` draws its tokens at random from the vocabulary, from a stream of its own: the
    first ``prefix_len`` tokens of that stream are its prefix, so two run points with the
    same request share what the prefix cache holds of it. Its new tokens come from another
    stream and do not continue the prefix stream, so a longer cached prefix of the request
    never reaches into them. Every rank generates the same requests.

    With ``"content": "chat"`` request ``i`` is one user message instead: ``frame``
    (:func:`chat_frame`) around a window of ``text`` and a question of its own, cut so
    that the prompt has the same number of tokens.

    Example:
        ``run_point_requests({"batch_size": 1, "prefix_len": 2, "extend_len": 1,
        "sampling_params": {"max_new_tokens": 8}, "phase": "prefill"}, vocab_size=100)`` ->
        ``{"payloads": [{"rid": "r0", "cache_salt": "request-0", "input_ids": array("q",
        [49, 97, 53]), "sampling_params": {"max_new_tokens": 8}}],
        "prepare_prefix_lens": [2], "phase": "prefill", "decode_rounds": None}``

    Raises:
        ValueError: a size is not an integer in its range, the point has no sampling
            parameters or names a content this function does not generate, or a chat
            prompt of its length has no room for text.
    """
    batch_size = _count(inputs, "batch_size", 1)
    prefix_len = _count(inputs, "prefix_len", 0)
    extend_len = _count(inputs, "extend_len", 1)
    sampling = inputs.get("sampling_params")
    if not isinstance(sampling, Mapping):
        raise ValueError("run point sampling_params must be a mapping")
    content = inputs.get("content")
    if content not in (None, "chat"):
        raise ValueError(f"run point content must be 'chat' or absent, not {content!r}")
    tokens = range(vocab_size)
    payloads = []
    for index in range(batch_size):
        if content == "chat":
            assert frame is not None and text is not None
            ids = chat_prompt(index, prefix_len + extend_len, frame, text)
        else:
            prefix = random.Random(index).choices(tokens, k=prefix_len + 1)
            new = random.Random(
                ((index + 1) << 48) | (prefix_len << 24) | extend_len
            ).choices(tokens, k=extend_len)
            if new[0] == prefix[prefix_len]:
                new[0] = (new[0] + 1) % vocab_size
            ids = prefix[:prefix_len] + new
        payloads.append(
            {
                "rid": f"r{index}",
                "cache_salt": f"request-{index}",
                "input_ids": array("q", ids),
                "sampling_params": dict(sampling),
            }
        )
    return {
        "payloads": payloads,
        "prepare_prefix_lens": [prefix_len] * batch_size,
        "phase": inputs.get("phase"),
        "decode_rounds": inputs.get("decode_rounds"),
    }


class EngineSession:
    """Requests of one tensor-parallel rank group: every rank runs the same session."""

    def __init__(self, scheduler: Any, *, synchronize: bool = True) -> None:
        from sglang.srt.runtime_context import get_parallel

        self.scheduler = scheduler
        self.rank = get_parallel().tp_rank
        self.synchronize = synchronize
        self.req: Any = None
        self.reqs: list[Any] = []
        self.batch: Any = None
        self.serial = 0
        self.tag = ""
        self.payloads: list[Mapping[str, Any]] = []
        self.prefixes: tuple[int, ...] = ()
        self.modes: set[str] = set()
        self.decode_rounds = 1
        self.facts: list[tuple[str, Any]] = []
        self._pending_aborts: dict[str, bool] = {}
        # What chat prompts are made of; read when the first chat run point comes.
        self._chat: dict[str, Any] = {}

    # ------------------------------------------------------------------ run point

    def kv_tokens(self, inputs: Mapping[str, Any]) -> tuple[int, int]:
        """Return the KV tokens the requests of a run point may hold, and the Engine's.

        A request may hold its prompt and its output budget. The Engine holds what its
        KV pool has room for (``max_total_num_tokens``).

        Example:
            32 requests of 524288 + 256 tokens with a budget of 1280 -> ``(16826368,
            14738176)`` in an Engine whose pool holds 14738176 tokens: the point cannot
            run there.
        """
        sampling = inputs.get("sampling_params")
        budget = (
            sampling.get("max_new_tokens", 0) if isinstance(sampling, Mapping) else 0
        )
        prompt = _count(inputs, "prefix_len", 0) + _count(inputs, "extend_len", 1)
        return (
            _count(inputs, "batch_size", 1) * (prompt + int(budget)),
            int(self.scheduler.max_total_num_tokens),
        )

    def prepare(self, inputs: Mapping[str, Any], *, tag: str) -> None:
        """Take the inputs of one run point and generate its requests."""
        scheduler = self.scheduler
        if inputs.get("content") == "chat" and not self._chat:
            self._chat = dict(
                frame=chat_frame(scheduler.tokenizer, scheduler.model_config.hf_config),
                text=ChatText(scheduler.tokenizer),
            )
        self.prepare_requests(
            run_point_requests(
                inputs, vocab_size=scheduler.model_config.vocab_size, **self._chat
            ),
            tag=tag,
        )

    def prepare_requests(self, inputs: Mapping[str, Any], *, tag: str) -> None:
        """Take the requests of one run point; ``tag`` makes its request ids unique."""
        self.payloads = list(inputs["payloads"])
        self.prefixes = tuple(int(value) for value in inputs["prepare_prefix_lens"])
        if len(self.payloads) != len(self.prefixes) or not self.payloads:
            raise ValueError("a run point needs one prepare prefix per payload")
        phase = checked_phase(inputs.get("phase"))
        self.modes = {"prefill", "decode"} if phase == "prefill+decode" else {phase}
        self.decode_rounds = checked_decode_rounds(inputs.get("decode_rounds"), phase)
        self.tag, self.serial = tag, 0

    def _barrier(self) -> None:
        import torch.distributed

        torch.distributed.barrier(group=self.scheduler.tp_group.cpu_group)

    def _new_request(self, payload: Mapping[str, Any]) -> Any:
        from sglang.srt.managers.schedule_batch import Req
        from sglang.srt.sampling.sampling_params import SamplingParams

        scheduler = self.scheduler
        params = SamplingParams(**payload["sampling_params"])
        params.normalize(scheduler.tokenizer)
        params.verify(scheduler.model_config.vocab_size)
        rid = f"{payload['rid']}-{self.tag}-{self.serial:06d}"
        req = Req(
            rid,
            None,
            array("q", payload["input_ids"]),
            params,
            stream=False,
            eos_token_ids=scheduler.model_config.hf_eos_token_id,
            vocab_size=scheduler.model_config.vocab_size,
            cache_salt=payload.get("cache_salt"),
        )
        # Native admission replaces Req's provisional input-logprob start (0) for the
        # no-logprob generation requests before batch creation.
        req.logprob_start_len = -1
        req.tokenizer = scheduler.tokenizer
        req.init_next_round_input(scheduler.tree_cache)
        return req

    # ------------------------------------------------------------------ state restore

    def restore(self) -> None:
        """Release the previous requests and prefill the prefixes of new ones, untimed."""
        self._release_requests()
        self._barrier()
        started = time.monotonic()
        # One at a time: a request built before a later constructor fails has matched
        # the prefix cache and must stay owned for the next release.
        self.reqs = []
        for payload in self.payloads:
            self.reqs.append(self._new_request(payload))
        boundaries = self.prefixes
        joint = len(self.reqs) > 1
        if joint and self.modes == {"decode"}:
            # Keep one positive final suffix per request for a native batched prefill
            # that establishes the joint speculative state the decode starts from.
            page = self.scheduler.page_size
            boundaries = tuple(
                (len(req.origin_input_ids) - 1) // page * page for req in self.reqs
            )
        self.boundaries = boundaries
        preparation = []
        try:
            for req, boundary in zip(self.reqs, boundaries, strict=True):
                self.req = req
                if joint:
                    # Earlier members may have just published this shared prefix.
                    req.init_next_round_input(
                        None if req.kv.holds_kv else self.scheduler.tree_cache
                    )
                matched = req.prefix_len
                if matched > boundary:
                    raise RuntimeError(
                        "the cached prefix exceeds the requested preparation boundary"
                    )
                chunks = self._prefill_to(req, boundary)
                # Native checkpoints during untimed preparation own cache publication;
                # only the measured suffix must remain unpublished.
                req.skip_radix_cache_insert = True
                preparation.append(
                    dict(
                        rid=req.rid,
                        prefix_len=req.prefix_len,
                        matched_prefix_len=matched,
                        chunks=chunks,
                    )
                )
            self.req = None if joint else self.reqs[0]
            if self.modes == {"decode"}:
                # The decode starts from a finished prefill: run its final chunk untimed.
                self.batch = self._final_extend()
                self._forward(self.batch)
        except BaseException:
            if joint:
                self.req = None
            raise
        self.facts.append(
            (
                "preparation",
                dict(
                    requests=preparation,
                    wall_seconds=time.monotonic() - started,
                ),
            )
        )

    def _prefill_to(self, req: Any, boundary: int) -> int:
        """Run untimed native EXTEND chunks until ``req`` has ``boundary`` cached tokens."""
        scheduler = self.scheduler
        maximum = len(req.origin_input_ids) // scheduler.page_size + 2
        chunks = 0
        while req.prefix_len < boundary:
            if chunks >= maximum:
                raise RuntimeError("prefix preparation exceeded its finite chunk bound")
            self.batch = self._extend_batch(boundary)
            self._forward(self.batch)
            if req.finished():
                raise RuntimeError("the request finished during prefix preparation")
            if self.batch.chunked_req is req:
                scheduler.stash_chunked_request(req)
            chunks += 1
        return chunks

    def _adder(self, tokens: int) -> Any:
        from sglang.srt.runtime_context import get_schedule

        scheduler = self.scheduler
        if hasattr(scheduler, "get_prefill_adder_class"):
            adder = scheduler.get_prefill_adder_class()
        else:
            # A scheduler before SGLang 0.5.22 names no class: it admits with this one.
            from sglang.srt.managers.schedule_policy import PrefillAdder as adder
        return adder(
            scheduler.page_size,
            scheduler.tree_cache,
            scheduler.token_to_kv_pool_allocator,
            scheduler.running_batch,
            scheduler.new_token_ratio_tracker.current,
            scheduler.max_prefill_tokens,
            tokens,
            max_prefill_bs=int(scheduler.max_prefill_bs),
            max_running_requests=scheduler.max_running_requests,
            prefill_max_requests=get_schedule().prefill_max_requests,
            dllm_config=scheduler.dllm_config,
        )

    def _extend_requests(self, *, prepare_ngram: bool = True) -> Any:
        """Admit every request of the point as one ordered native EXTEND batch."""
        from sglang.srt.managers.schedule_batch import ScheduleBatch

        scheduler = self.scheduler
        for req in self.reqs:
            req.init_next_round_input(None if req.kv.holds_kv else scheduler.tree_cache)
        if tuple(req.prefix_len for req in self.reqs) != tuple(self.boundaries):
            raise RuntimeError(
                "the batch prefixes differ from the requested ordered preparation"
            )
        remaining = [
            len(req.full_untruncated_fill_ids) - req.prefix_len for req in self.reqs
        ]
        total = sum(remaining)
        if any(value <= 0 for value in remaining) or (
            scheduler.chunked_prefill_size and total > scheduler.chunked_prefill_size
        ):
            raise ValueError("the final EXTEND of a batch must fit one native chunk")
        adder = self._adder(total)
        for req in self.reqs:
            if req.kv.holds_kv:
                adder.add_chunked_req(req)
            else:
                adder.add_one_req(
                    req,
                    has_chunked_req=False,
                    truncation_align_size=scheduler.truncation_align_size,
                )
        if adder.can_run_list != self.reqs or any(
            req.extend_end != len(req.full_untruncated_fill_ids) for req in self.reqs
        ):
            raise RuntimeError(
                "native admission did not keep the complete ordered batch"
            )
        batch = ScheduleBatch.init_new(
            self.reqs[:],
            scheduler.req_to_token_pool,
            scheduler.token_to_kv_pool_allocator,
            scheduler.tree_cache,
            scheduler.model_config,
            scheduler.enable_overlap,
            scheduler.spec_algorithm,
            chunked_req=None,
        )
        batch.hisparse_coordinator = scheduler.hisparse_coordinator
        batch.contains_last_prefill_chunk = True
        batch.prepare_for_extend()
        # Native preparation owns the final prefix and extend lengths.
        if (
            batch.reqs != self.reqs
            or list(batch.prefix_lens) != [req.prefix_len for req in self.reqs]
            or list(batch.extend_lens) != remaining
        ):
            raise RuntimeError(
                "the native batch differs from the requested ordered preparation"
            )
        if not prepare_ngram:
            return batch
        return scheduler.ngram_embedding_manager.prepare_for_forward(
            batch, chunked_req=None
        )

    def _extend_batch(
        self, limit: int, *, prepare_ngram: bool = True, final: bool = False
    ) -> Any:
        """Admit the current request for one native EXTEND chunk up to ``limit`` tokens.

        ``final`` says the chunk must end the prefill: the step decodes right after it.
        """
        from sglang.srt.managers.schedule_batch import ScheduleBatch

        scheduler, req = self.scheduler, self.req
        req.init_next_round_input(None if req.kv.holds_kv else scheduler.tree_cache)
        remaining = limit - req.prefix_len
        if remaining <= 0:
            raise ValueError("a native EXTEND needs positive remaining input")
        if (
            final
            and scheduler.chunked_prefill_size
            and remaining > scheduler.chunked_prefill_size
        ):
            raise ValueError("the final EXTEND of a request must fit one native chunk")
        adder = self._adder(min(remaining, scheduler.chunked_prefill_size or remaining))
        if req.kv.holds_kv:
            adder.add_chunked_req(req)
        else:
            adder.add_one_req(
                req,
                has_chunked_req=False,
                truncation_align_size=scheduler.truncation_align_size,
            )
        if adder.can_run_list != [req] or not req.prefix_len < req.extend_end <= limit:
            raise RuntimeError(
                "native admission could not reach the requested preparation boundary"
            )
        middle = req.extend_end < len(req.full_untruncated_fill_ids)
        if middle:
            req.inflight_middle_chunks += 1
        batch = ScheduleBatch.init_new(
            [req],
            scheduler.req_to_token_pool,
            scheduler.token_to_kv_pool_allocator,
            scheduler.tree_cache,
            scheduler.model_config,
            scheduler.enable_overlap,
            scheduler.spec_algorithm,
            chunked_req=req if middle else None,
        )
        batch.hisparse_coordinator = scheduler.hisparse_coordinator
        batch.contains_last_prefill_chunk = not middle
        batch.prepare_for_extend()
        if not prepare_ngram:
            return batch
        return scheduler.ngram_embedding_manager.prepare_for_forward(
            batch, chunked_req=req if middle else None
        )

    # ------------------------------------------------------------------ forwards

    def _forward(self, batch: Any) -> Any:
        scheduler = self.scheduler
        batch = scheduler.dp_attn_adapter.maybe_prepare_mlp_sync_batch(batch)
        if self.synchronize:
            self._barrier()
        result = scheduler.run_batch(batch)
        if scheduler.enable_overlap:
            scheduler._apply_war_barrier()
        scheduler.launch_batch_sample_if_needed(result, batch)
        scheduler.process_batch_result(batch, result)
        return result

    def _launch(self, pending: Any) -> Any:
        """Run the current batch in the order of the overlapped event loop.

        ``pending`` is the snapshot and the result of the forward before it, or ``None``:
        that result is processed while this forward runs. Returns the snapshot and the
        result of this forward, which the caller hands to the next one or processes.
        """
        scheduler = self.scheduler
        self.batch = scheduler.dp_attn_adapter.maybe_prepare_mlp_sync_batch(self.batch)
        if self.synchronize:
            self._barrier()
        result = scheduler.run_batch(self.batch)
        scheduler._apply_war_barrier()
        snapshot = self.batch.copy()
        if pending is not None:
            scheduler.process_batch_result(*pending)
        scheduler.launch_batch_sample_if_needed(result, self.batch)
        return snapshot, result

    def _decode_round(self, pending: Any, *, overlapped: bool) -> Any:
        """Run one decode round of the requests; see :meth:`_launch` for ``pending``.

        The run_batch of the round has published the next draft input by the time the
        following round prepares its batch.
        """
        if any(req.finished() for req in self.reqs):
            raise RuntimeError("a request ended before the requested DECODE")
        scheduler = self.scheduler
        self.batch.prepare_for_decode()
        self.batch = scheduler.ngram_embedding_manager.prepare_for_forward(
            self.batch, chunked_req=None
        )
        if overlapped:
            return self._launch(pending)
        self._forward(self.batch)
        return None

    def _final_extend(self) -> Any:
        if len(self.reqs) > 1:
            return self._extend_requests()
        return self._extend_batch(len(self.req.origin_input_ids), final=True)

    def step(self) -> None:
        """Run the forwards one repetition measures."""
        scheduler = self.scheduler
        before = scheduler.forward_ct
        overlapped = scheduler.enable_overlap and (
            self.modes == {"prefill", "decode"} or self.decode_rounds > 1
        )
        pending = None
        if "prefill" in self.modes:
            self.batch = self._final_extend()
            if overlapped:
                pending = self._launch(None)
            else:
                self._forward(self.batch)
        if "decode" in self.modes:
            for _ in range(self.decode_rounds):
                pending = self._decode_round(pending, overlapped=overlapped)
        if pending is not None:
            # No next round is in flight: drain the last result before the release.
            scheduler.process_batch_result(*pending)
        self.facts.append(
            (
                "step",
                dict(
                    rids=[req.rid for req in self.reqs],
                    forward_ids=list(range(before + 1, scheduler.forward_ct + 1)),
                ),
            )
        )
        self.serial += 1

    # ------------------------------------------------------------------ release

    def _release_requests(self) -> None:
        requests = list(self.reqs)
        if not requests:
            return
        from sglang.srt.managers.schedule_batch import FINISH_ABORT
        from sglang.srt.mem_cache.common import release_kv_cache

        scheduler = self.scheduler
        scheduler.device_module.synchronize()
        failure: BaseException | None = None
        failed = []
        aborts = self._pending_aborts
        for req in requests:
            try:
                if not req.finished():
                    aborts.setdefault(req.rid, False)
                    req.to_finish = FINISH_ABORT(ABORT_REASON)
                    req.update_finish_state(0)
                if req.rid in aborts and not aborts[req.rid]:
                    scheduler._release_aborted_request(req)
                    aborts[req.rid] = True
                if req.kv.holds_kv:
                    release_kv_cache(req, scheduler.tree_cache, checkpoint=False)
                if req.rid in aborts:
                    note = getattr(
                        scheduler.model_worker, "note_request_finished", None
                    )
                    if note is not None:
                        note(rid=req.rid, natural_stop=False)
                    del aborts[req.rid]
            except BaseException as error:
                failed.append(req)
                if failure is None:
                    failure = error
                else:
                    _LOG.exception("an additional request cleanup failed")
        self.req = failed[0] if len(failed) == 1 else None
        self.batch = None
        self.reqs = failed
        if failure is not None:
            raise failure

    def release(self) -> None:
        """Release the requests of the current run point."""
        self._release_requests()

    def close(self) -> None:
        self._release_requests()


__all__ = [
    "ABORT_REASON",
    "ChatText",
    "EngineSession",
    "PHASES",
    "chat_frame",
    "chat_prompt",
    "chat_renderer",
    "checked_decode_rounds",
    "checked_phase",
    "run_point_requests",
]
