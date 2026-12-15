"""What an SGLang server does with a prompt before its scheduler sees the request.

A request reaches the application of the server (``http_server.app``) as the bytes of
its body. The application decodes and checks the body. It gives a chat request to the
serving object of its route (``OpenAIServingBase.handle_request``), which converts it in
the default executor of the server's event loop: the chat encoding renders the message
to the prompt token ids. The event loop then makes the tokenized request and sends it
to the scheduler (``TokenizerManager._send_one_request``). A ``/generate`` request that
carries token ids goes to the tokenizer manager (``TokenizerManager.generate_request``)
and is made and sent by the event loop alone.

The builder gives the request bodies of the prompts of a batch to the application of
the installed SGLang at once. The serving object and the tokenizer manager of that
application are stand-ins that convert, make and send as above, with the tokenizer of
a checkpoint. It starts no server, loads no weights and uses no GPU.
"""

from __future__ import annotations

import asyncio
import json
import pickle
from array import array
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

from simopus.sdk.collector.sglang.engine.session import (
    ChatText,
    chat_frame,
    chat_prompt,
    chat_renderer,
)
from simopus.sdk.collector.tasks.base import CollectionContext
from simopus.sdk.collector.tasks.simple import Prepared


@dataclass(frozen=True, slots=True)
class PromptTokenizer:
    """The tokenizer of a checkpoint, and what its chat prompts are made of."""

    tokenizer: Any
    render: Callable[[str], list[int]]
    frame: tuple[list[int], list[int]]
    text: ChatText


def prompt_tokenizer(context: CollectionContext) -> PromptTokenizer:
    """Load the tokenizer and the configuration of the job's checkpoint, as a server does."""
    from sglang.srt.utils.hf_transformers_utils import get_config, get_tokenizer

    checkpoint = str(context.option("checkpoint"))
    tokenizer = get_tokenizer(checkpoint)
    hf_config = get_config(checkpoint, trust_remote_code=False)
    return PromptTokenizer(
        tokenizer,
        chat_renderer(tokenizer, hf_config),
        chat_frame(tokenizer, hf_config),
        ChatText(tokenizer),
    )


class _SchedulerSocket:
    """Stands for the ZMQ socket to the scheduler: a request is serialized and dropped."""

    def send(self, data: bytes, flags: int = 0) -> None:
        """Take the bytes of a serialized request."""

    def send_pyobj(
        self, obj: Any, flags: int = 0, protocol: int = pickle.DEFAULT_PROTOCOL
    ) -> None:
        self.send(pickle.dumps(obj, protocol), flags)


def _post(path: str) -> dict[str, Any]:
    """Return the ASGI scope of a POST request with a JSON body to ``path``."""
    return {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "root_path": "",
        "headers": [(b"content-type", b"application/json")],
        "client": ("127.0.0.1", 0),
        "server": ("127.0.0.1", 30000),
    }


async def _serve(
    application: Any, path: str, body: bytes, outcomes: asyncio.Queue[Any]
) -> None:
    """Give one request body to the application and take its answer.

    ``outcomes`` gets the error of a body the application did not answer with status
    200; the stand-ins of the builder tell it of a request that is sent.
    """
    received = False
    status, said = 0, b""

    async def receive() -> dict[str, Any]:
        nonlocal received
        if received:  # The client stays connected.
            await asyncio.Event().wait()
        received = True
        return {"type": "http.request", "body": body, "more_body": False}

    async def reply(message: Mapping[str, Any]) -> None:
        nonlocal status, said
        if message["type"] == "http.response.start":
            status = message["status"]
        else:
            said += message.get("body", b"")

    try:
        await application(_post(path), receive, reply)
    finally:
        if status != 200:
            outcomes.put_nowait(
                RuntimeError(
                    f"the server answered a request to {path} with status "
                    f"{status}: {said.decode(errors='replace')}"
                )
            )


def _bodies(
    source: str, batch: Sequence[Sequence[int]], fixture: PromptTokenizer
) -> tuple[str, list[bytes]]:
    """Return the route that takes prompts as ``source`` says and the bodies of ``batch``.

    Raises:
        ValueError: ``source`` is no way a prompt reaches the server.
    """
    head, tail = fixture.frame
    requests: list[dict[str, Any]]
    if source == "sglang_chat":
        path = "/v1/chat/completions"
        requests = [
            {
                "model": "default",
                "messages": [
                    {
                        "role": "user",
                        "content": fixture.tokenizer.decode(
                            ids[len(head) : len(ids) - len(tail)]
                        ),
                    }
                ],
                "stream": True,
            }
            for ids in batch
        ]
    elif source == "sglang_generate":
        path = "/generate"
        requests = [{"input_ids": list(ids), "stream": True} for ids in batch]
    else:
        raise ValueError(
            "a prompt reaches the server as 'sglang_chat' or 'sglang_generate', "
            f"not as {source!r}"
        )
    return path, [json.dumps(request).encode() for request in requests]


async def _sent(outcomes: asyncio.Queue[Any], count: int) -> None:
    """Wait until ``count`` requests are sent; raise the error of a refused body."""
    for _ in range(count):
        refused = await outcomes.get()
        if refused is not None:
            raise refused


def prepare_server_prompt(
    inputs: Mapping[str, Any], fixture: PromptTokenizer
) -> Prepared:
    """Prepare ``batch_size`` prompts of ``seq_len`` tokens and their way to the scheduler.

    A prompt is the one of a chat request of the Engine session (:func:`chat_prompt`):
    one user message about a window of the packaged text. The callable ``prompts``
    gives the request bodies of all prompts to the application of the server at once
    and returns when the last request is sent. The body of a request and what the
    server does with it depend on ``kernel_source``:

    * ``sglang_chat`` - a chat completion request with the text of the message. The
      application decodes it; the message is rendered to token ids in the default
      executor of the loop, then the loop makes and sends the request.
    * ``sglang_generate`` - a ``/generate`` request with the token ids of the prompt.
      The application decodes and checks it; the loop makes and sends the request.

    Raises:
        ValueError: the run point names another kernel source, or a prompt of
            ``seq_len`` tokens has no room for text.
        RuntimeError: the application refuses a request body (when ``prompts`` runs).
    """
    from sglang.srt.entrypoints import http_server
    from sglang.srt.managers.io_struct import TokenizedGenerateReqInput, sock_send
    from sglang.srt.sampling.sampling_params import SamplingParams

    tokenizer, render = fixture.tokenizer, fixture.render
    batch = [
        chat_prompt(index, int(inputs["seq_len"]), fixture.frame, fixture.text)
        for index in range(int(inputs["batch_size"]))
    ]
    sampling = SamplingParams()
    sampling.normalize(tokenizer)
    scheduler = _SchedulerSocket()
    # What became of a request body: ``None`` once its request is sent, the error of
    # a body the application refused.
    outcomes: asyncio.Queue[RuntimeError | None] = asyncio.Queue()

    def send(input_ids: Sequence[int]) -> None:
        request = TokenizedGenerateReqInput(
            input_text=None,
            input_ids=array("q", input_ids),
            input_embeds=None,
            mm_inputs=None,
            token_type_ids=None,
            sampling_params=sampling,
            return_logprob=False,
            logprob_start_len=-1,
            top_logprobs_num=0,
            token_ids_logprob=None,
            stream=True,
        )
        request.wrap_pickle_fields()
        sock_send(scheduler, request)
        outcomes.put_nowait(None)

    async def chat(request: Any, raw_request: Any) -> None:
        running = asyncio.get_running_loop()
        content = request.messages[0].content
        send(await running.run_in_executor(None, render, content))

    async def generate(obj: Any, request: Any) -> Any:
        send(obj.input_ids)
        for answer in ():
            yield answer

    path, bodies = _bodies(inputs["kernel_source"], batch, fixture)
    application = http_server.app
    application.state.openai_serving_chat = SimpleNamespace(handle_request=chat)
    http_server.set_global_state(
        SimpleNamespace(
            tokenizer_manager=SimpleNamespace(
                generate_request=generate, create_abort_task=lambda obj: None
            )
        )
    )
    loop = asyncio.new_event_loop()
    answering: list[asyncio.Task[None]] = []

    async def until_sent() -> None:
        answering.extend(
            loop.create_task(_serve(application, path, body, outcomes))
            for body in bodies
        )
        await _sent(outcomes, len(bodies))

    def prompts() -> None:
        loop.run_until_complete(until_sent())

    async def answers() -> None:
        await asyncio.gather(*answering)
        answering.clear()

    def answered() -> None:
        """Let the application end the answers of the requests it was given."""
        loop.run_until_complete(answers())

    def close() -> None:
        answered()
        loop.run_until_complete(loop.shutdown_default_executor())
        loop.close()

    return Prepared(calls={"prompts": prompts}, before_each=answered, close=close)
