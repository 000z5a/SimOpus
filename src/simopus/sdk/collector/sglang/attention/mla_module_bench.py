"""Build the dummy-weight SGLang ``ModelRunner`` of one attention run point.

The session starts a fresh worker for the point. Its simple task uses
:func:`module_runner` to build the model and its KV pool from the point's inputs.
The collection adapter supplies the model decisions in :class:`RunnerDecisions`.
The worker owns the runner through warmup, graph capture and timed forwards.
"""

from __future__ import annotations

import inspect
import json
import os
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

from simopus.sdk.collector.execution.errors import UnsupportedSiliconCase
from simopus.sdk.collector.tasks.base import CollectionContext

# PerfDB dtype names -> the ``ServerArgs.kv_cache_dtype`` values SGLang accepts.
SGLANG_KV_DTYPE: dict[str, str] = {"bfloat16": "bfloat16", "fp8": "fp8_e4m3"}

# The smallest KV pool a runner is built with, and the slack added to what a run point
# allocates.
MIN_KV_POOL_TOKENS = 4096
MIN_KV_HEADROOM_TOKENS = 1024
# Direct ``ModelRunner`` construction does not resolve this default itself; the allocator
# chunk stays bounded by the pool.
MAX_CHUNKED_PREFILL_TOKENS = 16384


class RunnerDecisions(Protocol):
    """What the fixture asks the CollectionAdapter of its Collection.

    ``inputs`` is always the inputs of the run point the runner is built for.
    """

    name: str
    model: str | None
    # Layers of the dummy model.
    dummy_layers: int
    # Page size of the model's KV allocator: every request occupies whole pages.
    kv_page_size: int
    # The measured module, as a path below ``runner.model`` (digits index a list).
    module_path: str

    def build_config(
        self,
        config: dict[str, Any],
        collection: Any,
        inputs: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Rewrite the bundled HuggingFace configuration for this Collection and run point."""

    def server_args(
        self, collection: Any, inputs: Mapping[str, Any], config: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        """Return the ``ServerArgs`` fields the model adds; ``config`` is the rewritten one."""

    def model_overrides(
        self, collection: Any, inputs: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        """Return the fields the model adds to ``json_model_override_args``."""

    def check_point(self, collection: Any, inputs: Mapping[str, Any]) -> None:
        """Raise ``UnsupportedSiliconCase`` when the model's kernels cannot execute the
        run point."""

    def kv_token_floor(self, collection: Any, inputs: Mapping[str, Any]) -> int:
        """Return the fewest KV slots the runner of this run point is built with."""

    def before_load(self, collection: Any, inputs: Mapping[str, Any]) -> None:
        """Do what the process needs before the runner is built."""

    def after_load(self, target: Any, collection: Any) -> None:
        """Patch the built runner."""

    def before_graph(
        self, module: Any, collection: Any, inputs: Mapping[str, Any]
    ) -> None:
        """Ready ``module`` for capture into a CUDA graph, or raise
        ``UnsupportedSiliconCase`` when it cannot be captured."""


# ---------------------------------------------------------------------------- configuration


def load_bundled_config(model: str) -> dict[str, Any]:
    """Return the bundled HuggingFace configuration of ``model``.

    Collection never downloads a configuration.

    Example:
        ``load_bundled_config("deepseek-ai/DeepSeek-R1")["model_type"]`` -> ``"deepseek_v3"``

    Raises:
        LookupError: no configuration of ``model`` is bundled.
    """
    path = _bundled_file(model, "config")
    if path is None:
        raise LookupError(
            f"no bundled model configuration for {model!r}; add "
            f"{model.replace('/', '--')}_config.json to the model resources"
        )
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _bundled_file(model: str, kind: str) -> Path | None:
    from simopus.sdk.estimator.models.model_config import bundled_model_config_dir

    path = bundled_model_config_dir() / f"{model.replace('/', '--')}_{kind}.json"
    return path if path.is_file() else None


def strip_auto_map(config: Any) -> None:
    """Remove every ``auto_map`` so that loading the configuration runs no remote code."""
    if not isinstance(config, dict):
        return
    config.pop("auto_map", None)
    for value in config.values():
        strip_auto_map(value)


def write_model_directory(
    directory: Path, model: str, config: Mapping[str, Any]
) -> Path:
    """Write ``config`` as the ``config.json`` of a new local model directory.

    The bundled ``hf_quant_config.json`` of ``model`` is copied next to it when there is
    one. Returns ``directory``.
    """
    directory.mkdir(parents=True)
    with (directory / "config.json").open("w", encoding="utf-8") as handle:
        json.dump(config, handle)
    quant_config = _bundled_file(model, "hf_quant_config")
    if quant_config is not None:
        shutil.copyfile(quant_config, directory / "hf_quant_config.json")
    return directory


def _read_local_quant_method(local_model_path: str) -> str | None:
    """Return ``quantization_config.quant_method`` of a local model directory, if any."""
    config_path = os.path.join(local_model_path, "config.json")
    if not os.path.isfile(config_path):
        return None
    with open(config_path, encoding="utf-8") as handle:
        config = json.load(handle)
    for section in (config, config.get("text_config")):
        if not isinstance(section, dict):
            continue
        quantization = section.get("quantization_config")
        if isinstance(quantization, dict) and quantization.get("quant_method"):
            return str(quantization["quant_method"])
    return None


def ensure_quantization_config(hf_config: Any, fields: Mapping[str, Any]) -> None:
    """Make ``hf_config.quantization_config`` carry exactly ``fields``.

    A configuration section does not always survive as an attribute of the loaded
    configuration object. Without its block size SGLang's FP8 method takes the per-channel
    path, which transposes the weights after load.
    """
    current = getattr(hf_config, "quantization_config", None)
    if current is None:
        hf_config.quantization_config = dict(fields)
    elif isinstance(current, dict):
        current.clear()
        current.update(fields)
    else:
        for key, value in fields.items():
            setattr(current, key, value)


def kv_slots(spans: Sequence[int], *, page_size: int = 1) -> int:
    """Return the KV slots that requests of ``spans`` slots each take from a paged pool.

    A paged allocator rounds every request up to whole pages.

    Example:
        ``kv_slots([130, 130], page_size=64)`` -> ``384``
    """
    page = max(1, int(page_size))
    return sum(-(-max(0, int(span)) // page) * page for span in spans)


def kv_pool_tokens(spans: Sequence[int], *, page_size: int = 1, floor: int = 0) -> int:
    """Return the KV pool size for requests that occupy ``spans`` KV slots each.

    The pool holds the slots of the requests (:func:`kv_slots`) with 5 % headroom (at
    least 1024 slots) and never has fewer than 4096 slots.

    Example:
        ``kv_pool_tokens([130, 130], page_size=64)`` -> ``4096`` (384 slots + headroom)
        ``kv_pool_tokens([8192] * 8)`` -> ``68812``
    """
    tokens = max(kv_slots(spans, page_size=page_size), int(floor))
    headroom = max(MIN_KV_HEADROOM_TOKENS, tokens // 20)
    return max(tokens + headroom, MIN_KV_POOL_TOKENS)


def resolve_module(root: Any, path: str) -> Any:
    """Return the object at the dotted ``path`` below ``root``; digits index a sequence.

    Example:
        ``resolve_module(runner.model, "model.layers.0.self_attn")``
    """
    target = root
    for part in path.split("."):
        target = target[int(part)] if part.isdigit() else getattr(target, part)
    return target


# ---------------------------------------------------------------------------- the runner


def load_model_runner(
    server_args: Mapping[str, Any],
    *,
    device: str,
    quantization_config: Mapping[str, Any] | None = None,
    max_attempts: int | None = None,
) -> Any:
    """Build a ``ModelRunner`` from ``ServerArgs`` fields, across SGLang versions.

    ``ServerArgs`` is frozen after construction in newer SGLang, so every field is a
    constructor argument and names the installed build does not take are dropped.
    ``quantization_config`` is re-applied to the loaded configuration when the runner is
    built with FP8 quantization (:func:`ensure_quantization_config`).
    """
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.entrypoints.engine import _set_envs_and_config
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.server_args import ServerArgs
    from sglang.srt.utils import suppress_other_loggers

    from simopus.sdk.collector.sglang.runtime.distributed_cleanup import (
        init_model_runner_with_retry,
    )
    from simopus.sdk.collector.sglang.runtime.model_runner_compat import (
        build_model_runner,
        ensure_model_runner_attention_backend,
        ensure_model_runner_memory_pools,
    )
    from simopus.sdk.collector.sglang.runtime.runtime_limits import (
        ensure_page_size_one_alloc_extend,
    )

    suppress_other_loggers()
    accepted = inspect.signature(ServerArgs).parameters
    arguments = ServerArgs(
        **{key: value for key, value in server_args.items() if key in accepted}
    )
    resolve_once = getattr(arguments, "resolve_once", None)
    if callable(resolve_once):
        resolve_once()
    _set_envs_and_config(arguments)

    model_config = ModelConfig.from_server_args(arguments)
    if server_args.get("quantization") == "fp8" and quantization_config is not None:
        ensure_quantization_config(model_config.hf_config, quantization_config)

    if ":" in device:
        gpu_id = int(device.rsplit(":", 1)[-1])
    else:
        import torch

        gpu_id = torch.cuda.current_device()

    def make_runner(*, nccl_port: int) -> Any:
        return build_model_runner(
            ModelRunner,
            model_config=model_config,
            mem_fraction_static=arguments.mem_fraction_static,
            gpu_id=gpu_id,
            tp_rank=0,
            tp_size=arguments.tp_size,
            nccl_port=nccl_port,
            server_args=arguments,
        )

    runner = init_model_runner_with_retry(
        make_runner, gpu_id=gpu_id, max_attempts=max_attempts
    )
    ensure_model_runner_memory_pools(runner)
    ensure_model_runner_attention_backend(runner)
    ensure_page_size_one_alloc_extend(runner.token_to_kv_pool_allocator)
    return runner


class ModuleRunner:
    """The dummy-weight runner fixture for one run point.

    Attributes:
        collection_adapter: The CollectionAdapter instance the fixture asks for model-specific decisions.
        collection: The Collection the fixture serves.
        facts: What is known about the live runner, to record with a run point.
    """

    def __init__(self, context: CollectionContext) -> None:
        self.collection_adapter: RunnerDecisions = context.collection_adapter  # type: ignore[assignment]
        self.collection = context.collection
        self.facts: dict[str, Any] = {}
        self._target: tuple[Any, Any] | None = None
        self._directory = Path(context.work_dir) / "model-config"
        self._logger = context.logger
        self._dist_init_attempts = context.options.get("dist_init_attempts")

    def acquire(
        self, inputs: Mapping[str, Any], spans: Sequence[int]
    ) -> tuple[Any, Any]:
        """Return ``(runner, measured module)`` for one run point.

        ``spans`` is the number of KV slots each request of the run point occupies.
        Further passes of this point use the same target.

        Raises:
            UnsupportedSiliconCase: the CollectionAdapter says the run point cannot be
                executed, or the KV pool SGLang allocated cannot hold its requests.
        """
        if self._target is not None:
            return self._target
        collection_adapter, collection = self.collection_adapter, self.collection
        collection_adapter.check_point(collection, inputs)
        page_size = collection_adapter.kv_page_size
        tokens = kv_pool_tokens(
            spans,
            page_size=page_size,
            floor=collection_adapter.kv_token_floor(collection, inputs),
        )
        config, server_args, added = self.describe(inputs)
        runner = self._load(inputs, config, server_args, tokens)
        capacity = int(runner.max_total_num_tokens)
        needed = kv_slots(spans, page_size=page_size)
        if needed > capacity:
            raise UnsupportedSiliconCase(
                f"the KV pool of the device holds {capacity} slots; the run point needs {needed}"
            )
        self.facts = {"runner": {"max_total_tokens": capacity, **added}}
        self._target = (
            runner,
            resolve_module(runner.model, collection_adapter.module_path),
        )
        return self._target

    def describe(
        self, inputs: Mapping[str, Any]
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        """Return the model configuration and the ``ServerArgs`` fields of a run point.

        The third value holds the arguments supplied by the collection adapter.
        """
        collection_adapter, collection = self.collection_adapter, self.collection
        if not collection_adapter.model:
            raise ValueError(
                f"CollectionAdapter {collection_adapter.name!r} names no model to build a runner for"
            )
        config = collection_adapter.build_config(
            load_bundled_config(collection_adapter.model), collection, inputs
        )
        strip_auto_map(config)
        heads = int(inputs["num_heads"])
        overrides = {
            "num_hidden_layers": int(collection_adapter.dummy_layers),
            "num_attention_heads": heads,
            "num_key_value_heads": heads,
            **collection_adapter.model_overrides(collection, inputs),
        }
        kv_dtype = str(inputs["kv_cache_dtype"])
        added = dict(collection_adapter.server_args(collection, inputs, config))
        server_args = {
            "dtype": "auto",
            "device": "cuda",
            "load_format": "dummy",
            "tp_size": 1,
            "trust_remote_code": True,
            "disable_radix_cache": True,
            "disable_cuda_graph": True,
            "disable_piecewise_cuda_graph": True,
            "enable_piecewise_cuda_graph": False,
            "kv_cache_dtype": SGLANG_KV_DTYPE.get(kv_dtype, kv_dtype),
            "attention_backend": str(inputs["kernel_source"]),
            "json_model_override_args": json.dumps(overrides),
            **added,
        }
        return config, server_args, added

    def _load(
        self,
        inputs: Mapping[str, Any],
        config: Mapping[str, Any],
        server_args: Mapping[str, Any],
        tokens: int,
    ) -> Any:
        collection_adapter, collection = self.collection_adapter, self.collection
        collection_adapter.before_load(collection, inputs)
        directory = write_model_directory(
            self._directory / f"{collection_adapter.name}-{collection.name}",
            str(collection_adapter.model),
            config,
        )
        sized = {
            **server_args,
            "model_path": str(directory),
            "max_total_tokens": tokens,
            "chunked_prefill_size": min(tokens, MAX_CHUNKED_PREFILL_TOKENS),
        }
        self._logger.info(
            "%s/%s: building a dummy-weight runner (%s)",
            collection_adapter.name,
            collection.name,
            ", ".join(f"{key}={value}" for key, value in sorted(sized.items())),
        )
        quantization_config = config.get("quantization_config")
        runner = load_model_runner(
            sized,
            device="cuda",
            max_attempts=self._dist_init_attempts,
            quantization_config=quantization_config
            if isinstance(quantization_config, Mapping)
            else None,
        )
        collection_adapter.after_load(runner, collection)
        return runner

    def close(self) -> None:
        """Tear down SGLang's distributed resources before the worker exits."""
        from simopus.sdk.collector.sglang.runtime.distributed_cleanup import (
            cleanup_distributed,
        )

        self._target = None
        cleanup_distributed()


def module_runner(context: CollectionContext) -> ModuleRunner:
    """Return the runner fixture of one Collection (the ``fixture`` of its simple task)."""
    return ModuleRunner(context)


__all__ = [
    "ModuleRunner",
    "RunnerDecisions",
    "ensure_quantization_config",
    "kv_pool_tokens",
    "load_bundled_config",
    "load_model_runner",
    "module_runner",
    "resolve_module",
    "strip_auto_map",
    "write_model_directory",
]
