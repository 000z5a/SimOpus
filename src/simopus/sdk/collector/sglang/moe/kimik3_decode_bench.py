"""Decode steps of the full model of a checkpoint in a rank group: fixture and builder.

Every rank loads the model of a checkpoint through SGLang's ``ModelRunner`` at the
expert-parallel size of the launch, captures the
decode CUDA graphs of the batch sizes of the launch that the runtime can hold and then, per
run point, extends a :class:`SyntheticBatch` once and replays one decode step per
repetition. Regions located inside the model are marked while the graphs are captured, so
their marks are graph nodes and replay with every decode step; the fixture is therefore
built after the Collection's markers are delivered, and it compiles the marker kernels
before the first mark.

The module names no model: the checkpoint is the collection option ``checkpoint`` and the
choices of a Collection (server arguments, configuration rewrite, what else surrounds the
model while it is built, facts) are arguments of :func:`open_decode_graphs`, which the
Collection's fixture supplies. The ranks load the model with the ``load_format`` the job
gives them (``TorchrunTask.load_format``), SGLang's ``auto`` when it gives none: with
``dummy`` the model gets random weights and the checkpoint needs no weight file.

Example of a fixture and of the task that uses it::

    def decode_graphs(context):
        return open_decode_graphs(context, server_args={"dtype": "bfloat16",
                                                        "mem_fraction_static": 0.88})

    TorchrunTask(builder="...moe.kimik3_decode_bench:prepare_decode",
                 fixture="package.module:decode_graphs", ranks=8, exit="clean")
"""

from __future__ import annotations

import copy
import gc
import inspect
import json
import os
from array import array
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager, ExitStack
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from simopus.sdk.collector.execution.errors import UnsupportedSiliconCase
from simopus.sdk.collector.tasks.simple import Prepared

Scope = Callable[[Any], AbstractContextManager[Mapping[str, Any] | None]]
Describe = Callable[[Mapping[str, Any], Any], Mapping[str, Any]]


class _PoolCache(SimpleNamespace):
    """The prefix cache of a synthetic batch: the pools of the runner, and no prefix.

    ``ScheduleBatch`` takes the request rows and KV slots of its requests from the pools
    its prefix cache holds.
    """

    def supports_swa(self) -> bool:
        return False

    def supports_mamba(self) -> bool:
        return False

    def supports_prefix_sharing(self) -> bool:
        return True

    def evict(self, _params: Any) -> None:
        return None

    def maybe_hand_to_session(self, _request: Any) -> None:
        return None


class SyntheticBatch:
    """Prefill synthetic prompts on a loaded model runner, then decode them step by step.

    The prompts are scheduled as SGLang's scheduler schedules a batch: ``ScheduleBatch``
    takes the KV slots of its requests from the runner's pools before every forward. Their
    token ids come from NumPy's generator, which :func:`open_decode_graphs` seeds, so every
    rank draws the same prompts; the requests sample greedily.

    Example::

        synthetic = SyntheticBatch(runner)
        tokens, batch = synthetic.extend(batch_size=4, input_len=16)
        tokens, logits = synthetic.decode(tokens, batch)
    """

    def __init__(self, runner: Any) -> None:
        self.runner = runner

    def extend(self, batch_size: int, input_len: int) -> tuple[Any, Any]:
        """Free the runner's pools and prefill ``batch_size`` prompts of ``input_len``
        tokens; return the next token of every request and the scheduled batch."""
        import numpy as np
        from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
        from sglang.srt.runtime_context import get_schedule
        from sglang.srt.sampling.sampling_params import SamplingParams
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

        runner = self.runner
        runner.req_to_token_pool.clear()
        runner.token_to_kv_pool_allocator.clear()
        greedy = SamplingParams(temperature=0, max_new_tokens=16)
        prompts = np.random.randint(0, 10000, (batch_size, input_len), dtype=np.int32)
        requests = []
        for index, prompt in enumerate(prompts):
            request = Req(
                rid=index,
                origin_input_text="",
                origin_input_ids=array("q", prompt),
                sampling_params=greedy,
            )
            # The whole prompt is extended, and no log probability is asked for.
            request.full_untruncated_fill_ids = request.origin_input_ids
            request.logprob_start_len = -1
            request.extend_end = len(request.origin_input_ids)
            requests.append(request)
        cache = _PoolCache(
            page_size=get_schedule().page_size,
            device=runner.device,
            req_to_token_pool=runner.req_to_token_pool,
            token_to_kv_pool_allocator=runner.token_to_kv_pool_allocator,
        )
        batch = ScheduleBatch.init_new(
            reqs=requests,
            req_to_token_pool=runner.req_to_token_pool,
            token_to_kv_pool_allocator=runner.token_to_kv_pool_allocator,
            tree_cache=cache,
            model_config=runner.model_config,
            enable_overlap=False,
            spec_algorithm=SpeculativeAlgorithm.NONE,
        )
        batch.prepare_for_extend()
        # The batch stages the prompt ids in host memory; the scheduler copies them.
        batch.input_ids = batch.prefill_input_ids_cpu.to(
            batch.device, non_blocking=True
        )
        batch.prefill_input_ids_cpu = None
        tokens, _ = self._forward(batch)
        return tokens, batch

    def decode(self, tokens: Any, batch: Any) -> tuple[Any, Any]:
        """Add ``tokens``, one per request, to ``batch``; return the next token of every
        request and the logits it was sampled from."""
        import torch

        batch.input_ids = tokens.to(torch.int64)
        batch.prepare_for_decode()
        return self._forward(batch)

    def _forward(self, batch: Any) -> tuple[Any, Any]:
        from sglang.srt.model_executor.forward_batch_info import ForwardBatch

        forward_batch = ForwardBatch.init_new(
            batch, self.runner, return_hidden_states_before_norm=False
        )
        logits = self.runner.forward(forward_batch).logits_output
        return self.runner.sample(logits, forward_batch), logits.next_token_logits


def checkpoint_directory(context: Any) -> Path:
    """Return the checkpoint the collection option ``checkpoint`` names.

    Example: option ``checkpoint: /models/snapshot`` -> ``Path("/models/snapshot")``; the
    directory holds ``config.json`` and, unless the ranks load no weights
    (``TorchrunTask.loads_weights``), the ``*.safetensors`` shards (a Hugging Face
    snapshot directory works as it is).

    Raises:
        ValueError: the option is missing, or the directory is not a checkpoint.
    """
    root = Path(str(context.option("checkpoint")))
    if not (root / "config.json").is_file():
        raise ValueError(f"checkpoint {root} has no config.json")
    weights = context.collection.task.loads_weights(context.options)
    if weights and not any(root.glob("*.safetensors")):
        raise ValueError(f"checkpoint {root} has no *.safetensors weight shards")
    return root


def require_checkpoint(context: Any, points: Sequence[Any] = ()) -> None:
    """Check of the torchrun task: fail before the launch when no checkpoint can load.

    Raises:
        ValueError: see :func:`checkpoint_directory`.
    """
    checkpoint_directory(context)


def checkpoint_view(checkpoint: Path, config: Mapping[str, Any], root: Path) -> None:
    """Create ``root``: the checkpoint's files with ``config`` as its ``config.json``.

    Every file of ``checkpoint`` except ``config.json`` is linked, so the framework loads
    the checkpoint's own weights with the configuration the Collection wants.
    """
    root.mkdir(parents=True)
    for entry in sorted(checkpoint.iterdir()):
        if entry.name != "config.json":
            (root / entry.name).symlink_to(entry.resolve())
    (root / "config.json").write_text(json.dumps(config), encoding="utf-8")


def launch_batch_sizes(work_dir: Path) -> list[int]:
    """Return the batch sizes of the run points of this launch, in ascending order.

    The decode graphs are captured once for the whole launch, before any run point is
    executed, so the fixture reads the run points from the specification the task wrote
    (``<work_dir>/spec.json``).

    Example: run points with ``batch_size`` 4, 1, 4 -> ``[1, 4]``.
    """
    sizes = sorted({int(inputs["batch_size"]) for inputs in _launch_inputs(work_dir)})
    if not sizes:
        raise ValueError(f"{work_dir}/spec.json holds no run point")
    return sizes


def launch_ep_size(work_dir: Path) -> int:
    """Return the expert-parallel size of the run points of this launch.

    The task gives every value of ``moe_ep_size`` a launch of its own
    (``TorchrunTask.launch``), so the model of a launch is built at one width.

    Example: run points with ``moe_ep_size`` 8 -> ``8``.
    """
    return int(_launch_inputs(work_dir)[0]["moe_ep_size"])


def _launch_inputs(work_dir: Path) -> list[dict[str, Any]]:
    spec = json.loads((Path(work_dir) / "spec.json").read_text(encoding="utf-8"))
    return [point["inputs"] for point in spec["points"]]


def warm_marker_kernels(context: Any) -> None:
    """Compile every marker kernel of the Collection before its first mark counts.

    A timer whose marker launches kernels compiles them on first use, which must not
    happen inside a region; other timers have nothing to compile.
    """
    warmup = getattr(context.marker, "warmup", None)
    if warmup is not None:
        warmup()


def build_runner(
    model_dir: Path,
    batch_sizes: Sequence[int],
    *,
    server_args: Mapping[str, Any],
    load_format: str,
    world_size: int,
    ep_size: int,
    rank: int,
    local_rank: int,
    port: int,
) -> Any:
    """Load the model of ``model_dir`` on this rank and capture its decode graphs.

    ``server_args`` are the Collection's SGLang server arguments (it has to state
    ``mem_fraction_static``). What follows from the launch is set here: the model
    directory, its load format and quantization, the tensor-parallel width, the
    expert-parallel width ``ep_size``, and full decode graphs for exactly
    ``batch_sizes`` with no prefill graph and no padding to another size.
    """
    import torch
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.entrypoints.engine import _set_envs_and_config
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.server_args import ServerArgs
    from sglang.srt.utils import configure_logger

    from simopus.sdk.collector.sglang.attention.mla_module_bench import (
        _read_local_quant_method,
    )
    from simopus.sdk.collector.sglang.runtime.model_runner_compat import (
        build_model_runner,
        ensure_model_runner_attention_backend,
        ensure_model_runner_memory_pools,
    )

    batches = [int(size) for size in batch_sizes]
    kwargs = dict(
        server_args,
        model_path=str(model_dir),
        load_format=load_format,
        tp_size=world_size,
        ep_size=ep_size,
        quantization=_read_local_quant_method(str(model_dir)),
        skip_tokenizer_init=True,
        trust_remote_code=False,
        max_running_requests=max(batches),
        disable_piecewise_cuda_graph=True,
        disable_cuda_graph=False,
        disable_cuda_graph_padding=True,
        cuda_graph_bs=batches,
        cuda_graph_max_bs=max(batches),
        cuda_graph_config={
            "decode": {"backend": "full", "bs": batches, "max_bs": max(batches)},
            "prefill": {"backend": "disabled"},
        },
    )
    accepted = inspect.signature(ServerArgs).parameters
    args = ServerArgs(**{k: v for k, v in kwargs.items() if k in accepted})
    if callable(getattr(args, "resolve_once", None)):
        args.resolve_once()
    _set_envs_and_config(args)
    configure_logger(args, prefix=f" TP{rank}")
    runner = build_model_runner(
        ModelRunner,
        model_config=ModelConfig.from_server_args(args),
        mem_fraction_static=float(kwargs["mem_fraction_static"]),
        gpu_id=local_rank,
        tp_rank=rank,
        tp_size=world_size,
        nccl_port=port,
        server_args=args,
    )
    ensure_model_runner_memory_pools(runner)
    ensure_model_runner_attention_backend(runner)
    runner.init_cuda_graphs()
    torch.cuda.synchronize()
    return runner


def require_graph_decode(runner: Any) -> None:
    """Make ``runner`` fail a decode step that does not replay a CUDA graph.

    The Collection times graph replays; a decode step that falls back to eager execution
    must never be recorded in their place.
    """
    native_forward = runner.forward

    def forward(batch: Any, *args: Any, **kwargs: Any) -> Any:
        result = native_forward(batch, *args, **kwargs)
        if batch.forward_mode.is_decode() and result.can_run_graph is not True:
            raise RuntimeError(
                "a decode step ran eagerly instead of replaying its CUDA graph"
            )
        return result

    runner.forward = forward


class DecodeGraphs:
    """The fixture: a loaded model with captured decode graphs, on one rank.

    Attributes:
        batch: The synthetic batch of the loaded model runner.
        batch_sizes: Batch sizes a decode graph was captured for.
        world_size: Number of ranks of the launch.
        input_len: Length of the synthetic prompt extended before decoding.
        facts: Facts about the loaded model, recorded with every run point.
    """

    def __init__(
        self,
        *,
        batch: SyntheticBatch,
        batch_sizes: Sequence[int],
        world_size: int,
        input_len: int,
        facts: Mapping[str, Any],
        stack: ExitStack,
    ) -> None:
        self.batch = batch
        self.batch_sizes = tuple(batch_sizes)
        self.world_size = world_size
        self.input_len = input_len
        self.facts = dict(facts)
        self._stack = stack

    def close(self) -> None:
        """Release the model and leave the rank group, so the process can end normally.

        A profiler that wraps the launch writes its trace when the process retires. The
        runner and its graph closures hold the model in reference cycles: they are
        collected and the device memory is released while the process still owns it,
        before the groups are destroyed.
        """
        import torch
        from sglang.srt.distributed.parallel_state import (
            destroy_distributed_environment,
            destroy_model_parallel,
        )

        torch.cuda.synchronize()
        self._stack.close()
        self.batch = None
        gc.collect()
        torch.cuda.empty_cache()
        destroy_model_parallel()
        destroy_distributed_environment()
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def open_decode_graphs(
    context: Any,
    *,
    server_args: Mapping[str, Any],
    rewrite_config: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    scope: Scope | None = None,
    describe: Describe | None = None,
    input_len: int = 16,
) -> DecodeGraphs:
    """Load the checkpoint on this rank and capture the decode graphs of the launch.

    Args:
        context: The Collection context of the rank; ``context.option("checkpoint")`` is the
            checkpoint directory and ``context.work_dir`` the directory of the launch.
        server_args: SGLang server arguments of the Collection (see :func:`build_runner`).
        rewrite_config: Returns the ``config.json`` the model is loaded with, from a copy
            of the checkpoint's own.
        scope: ``scope(context)`` is entered before the model is built and left when the
            fixture is closed (for example a kernel-library selection, or marks no locator
            can name); what it yields is added to the facts.
        describe: ``describe(checkpoint config, runner)`` returns more facts.
        input_len: Length of the synthetic prompt extended before decoding.

    Every rank draws the same synthetic prompts: the NumPy generator is seeded here.
    """
    import numpy as np
    import torch

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    world_size = int(os.environ["WORLD_SIZE"])
    checkpoint = checkpoint_directory(context)
    batch_sizes = launch_batch_sizes(context.work_dir)
    original = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    config = (
        original if rewrite_config is None else rewrite_config(copy.deepcopy(original))
    )
    # A directory of the launch, which stays when the ranks have exited.
    name = Path(
        str(getattr(context.collection_adapter, "model", None) or checkpoint.name)
    ).name
    view = Path(context.work_dir) / f"checkpoint-view-rank-{rank}" / name
    checkpoint_view(checkpoint, config, view)

    np.random.seed(0)
    warm_marker_kernels(context)
    stack = ExitStack()
    try:
        stack.enter_context(torch.no_grad())
        facts = dict(stack.enter_context(scope(context)) or {}) if scope else {}
        # torchrun hosts the store of the group: with an agent store even rank zero is
        # a client, so a port of its own would wait forever.
        runner = build_runner(
            view,
            batch_sizes,
            server_args=server_args,
            load_format=context.collection.task.load_format(context.options) or "auto",
            world_size=world_size,
            ep_size=launch_ep_size(context.work_dir),
            rank=rank,
            local_rank=local_rank,
            port=int(os.environ["MASTER_PORT"]),
        )
        require_graph_decode(runner)
        # The graph runner owns the captured sizes, including any bucket SGLang added
        # at the request-pool limit. ModelRunner can leave its capture summary empty.
        graph_runner = runner.decode_cuda_graph_runner
        facts["load_format"] = runner.server_args.load_format
        facts["quantization"] = runner.model_config.quantization
        if describe is not None:
            facts.update(describe(original, runner))
    except BaseException:
        stack.close()
        raise
    return DecodeGraphs(
        batch=SyntheticBatch(runner),
        batch_sizes=graph_runner.capture_bs if graph_runner is not None else (),
        world_size=world_size,
        input_len=input_len,
        facts=facts,
        stack=stack,
    )


def prepare_decode(inputs: Mapping[str, Any], fixture: DecodeGraphs) -> Prepared:
    """Prepare one decode run point on this rank.

    ``inputs`` holds ``batch_size`` and optionally ``tp_size`` and ``exec_mode``. The
    untimed setup extends a synthetic batch of ``batch_size`` prompts; the prepared
    callable ``decode`` advances it by one token, replaying the decode graph of that batch
    size. Before every call the ranks meet at a barrier with their GPUs idle, so they
    enter the step together.

    Example:
        ``prepare_decode({"batch_size": 4, "tp_size": 8, "exec_mode": "cuda_graph"},
        fixture).calls["decode"]()`` decodes one token for 4 requests.

    Raises:
        UnsupportedSiliconCase: the run point asks for another execution mode or another
            number of ranks than the fixture was built with.
    """
    batch_size = int(inputs["batch_size"])
    if str(inputs.get("exec_mode", "cuda_graph")) != "cuda_graph":
        raise UnsupportedSiliconCase(
            f"decode steps are graph replays; exec_mode={inputs['exec_mode']!r}"
        )
    if int(inputs.get("tp_size", fixture.world_size)) != fixture.world_size:
        raise UnsupportedSiliconCase(
            f"run point needs tp_size={inputs['tp_size']} but the model is loaded on "
            f"{fixture.world_size} ranks"
        )
    if batch_size not in fixture.batch_sizes:
        raise UnsupportedSiliconCase(
            f"no decode graph was captured for batch_size={batch_size}; captured: "
            f"{list(fixture.batch_sizes)}"
        )

    import torch
    import torch.distributed as distributed

    synthetic = fixture.batch
    state: dict[str, Any] = {}

    def setup() -> None:
        state["tokens"], state["batch"] = synthetic.extend(
            batch_size, fixture.input_len
        )

    def decode() -> None:
        state["tokens"], state["logits"] = synthetic.decode(
            state["tokens"], state["batch"]
        )

    def meet() -> None:
        torch.cuda.synchronize()
        distributed.barrier()
        torch.cuda.synchronize()

    def facts() -> dict[str, Any]:
        observed = dict(fixture.facts)
        if "logits" in state:
            observed["logits_finite"] = bool(torch.isfinite(state["logits"]).all())
        return observed

    return Prepared(
        calls={"decode": decode},
        sync=torch.cuda.synchronize,
        setup=setup,
        before_each=meet,
        close=torch.cuda.synchronize,
        facts=facts,
    )


__all__ = [
    "DecodeGraphs",
    "SyntheticBatch",
    "build_runner",
    "checkpoint_directory",
    "checkpoint_view",
    "launch_batch_sizes",
    "launch_ep_size",
    "open_decode_graphs",
    "prepare_decode",
    "require_checkpoint",
    "require_graph_decode",
    "warm_marker_kernels",
]
