"""The server task: start an SGLang server, send requests, stop it.

The server is a child process group of the collector and writes where the context of
the task says (``CollectionContext.streams()``): to the standard output and standard
error of the process that started it, or to the streams of the session. The parallel
layout of the server follows from the run points it executes (``ServerTask.layout``): it
comes after every other server argument, and the server must report it before any request
is sent. The server's ``PYTHONPATH`` starts with a private directory containing its
probe specification and ``sitecustomize.py``. Every Python process of the server tree
reads the specification at startup, looks up the Collection and lets its timer extend the
framework, at the modules of the loaded model and at located methods. The server records
no observation. The task drives the target over HTTP: the timer starts and stops its
recording through the same control, and the requests of a run point come from the
Collection's ``request`` function.

Example::

    Collection(name="server_modules", ops=(...),
            task=ServerTask(arguments=("--disable-cuda-graph",),
                            layout=lambda points: {"tp_size": 8, "ep_size": 1},
                            request=server_requests, ranks=8),
            timer=ProfilerTimer(),
            regions=(Region.around("attention_{layer}",
                                   ModulePath(r"^model\\.layers\\.(?P<layer>\\d+)\\.self_attn$")),))
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from simopus.sdk.collector.records import Records, RunPoint
from simopus.sdk.collector.tasks.base import (
    DUMMY_LOAD_FORMAT,
    CollectionContext,
    RunningTask,
    Task,
)
from simopus.utils.processes import stop

# Server arguments that make the framework call module hooks, which module locators need.
MODULE_HOOK_ARGUMENTS = ("--enable-layerwise-nvtx-marker",)
# Seconds the server may take to end when it is told to.
_STOP_GRACE_SEC = 120.0

RequestBuilder = Callable[[Mapping[str, Any], int], Sequence[Mapping[str, Any]]]
# ``layout(points)``: the ``ServerArgs`` fields of the parallel layout of a server that
# executes the run points ``points``, such as ``{"tp_size": 8, "ep_size": 1}``.
ServerLayout = Callable[[Sequence[RunPoint]], Mapping[str, Any]]


def configuration_differences(directory: Path, model: str) -> list[str]:
    """Return the fields of the ``config.json`` of ``directory`` that make its rows
    another model's than ``model``: the architecture and the quantization (also of a
    language backbone) where they differ from the configuration SimOpus bundles.

    A server stores its rows under the model of its Collection, so a checkpoint of
    another architecture or precision would be measured under that model's name.
    Fields that do not change the work, such as ``transformers_version``, may differ.

    Example:
        The FP8 checkpoint of a BF16 model -> ``["quantization_config"]``.

    Raises:
        ValueError: the directory holds no readable ``config.json``.
    """
    from simopus.sdk.estimator.models.model_config import load_model_config

    configuration = directory / "config.json"
    try:
        found = json.loads(configuration.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"{configuration} cannot be read: {error}") from error
    if not isinstance(found, Mapping):
        raise ValueError(f"{configuration} does not hold a JSON object")
    bundled = load_model_config(model)

    def work(config: Mapping[str, Any]) -> dict[str, Any]:
        text = config.get("text_config")
        text = text if isinstance(text, Mapping) else {}
        return {
            "architectures": config.get("architectures"),
            "quantization_config": config.get("quantization_config"),
            "text_config.quantization_config": text.get("quantization_config"),
        }

    expected = work(bundled)
    return [name for name, value in work(found).items() if value != expected[name]]


@dataclass(frozen=True, slots=True)
class ServerTask(Task):
    """Start ``sglang.launch_server`` and drive it over HTTP.

    Args:
        arguments: Server arguments besides the model path, host, port and layout.
        layout: ``layout(points)`` returns the ``ServerArgs`` fields of the parallel
            layout that realizes the work of the run points of an execution
            (:attr:`CollectionContext.points`). They are server arguments after all
            others, the job's included (``--tp-size 8`` for ``{"tp_size": 8}``), and a
            server whose ``GET /server_info`` reports other values is stopped before it
            executes anything. The collection adapter routes to one execution only run
            points that one layout realizes.
        environment: Environment variables of the server, as ``(name, value)`` pairs.
        request: ``request(inputs, index)`` returns the bodies to ``POST /generate`` for
            execution number ``index`` of a run point (warmups first); the index lets a
            request differ from the previous one so a prefix cache cannot answer it.
        ranks: TP ranks of the server; every rank writes its own trace.
        checkpoint: Name of the collection option that holds the model directory.
        extra_arguments: Name of the collection option that holds further server
            arguments, as one shell-quoted string.
        startup_timeout: Seconds the server may take until ``GET /health`` answers 200.
        request_timeout: Seconds one request may take.
    """

    kind: ClassVar[str] = "server"
    deliveries: ClassVar[frozenset[str]] = frozenset({"process_start", "http_control"})
    reachable: ClassVar[frozenset[str]] = frozenset({"module", "method"})

    arguments: tuple[str, ...] = ()
    layout: ServerLayout | None = None
    environment: tuple[tuple[str, str], ...] = ()
    request: RequestBuilder | None = None
    ranks: int = 1
    checkpoint: str = "checkpoint"
    extra_arguments: str = "server_arguments"
    startup_timeout: float = 3600.0
    request_timeout: float = 900.0

    def devices(self, point: RunPoint, options: Mapping[str, Any] | None = None) -> int:
        return self.ranks

    def reads(self) -> Mapping[str, frozenset[str] | None]:
        return {self.extra_arguments: None}

    def job_arguments(self, options: Mapping[str, Any]) -> list[str]:
        """Return the server arguments the job adds: its option ``extra_arguments``, split."""
        return shlex.split(str(options.get(self.extra_arguments) or ""))

    def checkpoints(
        self, options: Mapping[str, Any]
    ) -> dict[str, tuple[str | None, bool]]:
        """Return the model directory and whether the server reads its weights.

        With ``--load-format dummy`` it initializes them at random. The last
        ``--load-format`` of its arguments counts, as for the server.
        """
        arguments = [*self.arguments, *self.job_arguments(options)]
        load_format = None
        for index, argument in enumerate(arguments):
            if argument == "--load-format" and index + 1 < len(arguments):
                load_format = arguments[index + 1]
            elif argument.startswith("--load-format="):
                load_format = argument.partition("=")[2]
        return {
            self.checkpoint: (
                options.get(self.checkpoint),
                load_format != DUMMY_LOAD_FORMAT,
            )
        }

    def prepare(self, context: CollectionContext, points: Sequence[RunPoint]) -> None:
        if self.request is None:
            raise ValueError("a server task needs a request function")

    def model_directory(self, context: CollectionContext) -> Path:
        """Return the model directory the server loads: a checkpoint of the model of
        the Collection (:func:`configuration_differences` says how it may differ).

        Raises:
            ValueError: the collection option does not name a directory.
        """
        checkpoint = Path(str(context.option(self.checkpoint)))
        if not checkpoint.is_dir():
            raise ValueError(
                f"collection option {self.checkpoint!r} must name the model directory; "
                f"{checkpoint} is not a directory"
            )
        return checkpoint.resolve()

    def server_layout(self, context: CollectionContext) -> dict[str, Any]:
        """Return the ``ServerArgs`` fields of the layout of the context's run points."""
        return {} if self.layout is None else dict(self.layout(context.points))

    def command(self, context: CollectionContext, port: int) -> list[str]:
        """Return the command that starts the server.

        Example:
            With ``options={"checkpoint": "/models/M"}``, ``arguments=("--page-size",
            "256")`` and a ``layout`` that returns ``{"tp_size": 8}`` for the run points
            of the context: ``[python, "-m", "sglang.launch_server", "--model-path",
            "/models/M", "--host", "127.0.0.1", "--port", "30000", "--page-size", "256",
            ..., "--tp-size", "8"]``
        """
        hooks = any(
            locator.kind == "module"
            for region in context.collection.regions
            for locator in region.locators
        )
        return [
            sys.executable,
            "-m",
            "sglang.launch_server",
            "--model-path",
            str(self.model_directory(context)),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            *self.arguments,
            *(
                argument
                for argument in (MODULE_HOOK_ARGUMENTS if hooks else ())
                if argument not in self.arguments
            ),
            *self.job_arguments(context.options),
            *(
                argument
                for field, value in self.server_layout(context).items()
                for argument in ("--" + field.replace("_", "-"), str(value))
            ),
        ]

    def server_environment(self, context: CollectionContext) -> dict[str, str]:
        """Prepare the startup directory for this server and add it first on ``PYTHONPATH``."""
        from simopus.sdk.collector.execution.environment import collector_subprocess_env

        root = context.work_dir.resolve() / "server"
        root.mkdir(parents=True, exist_ok=True)
        site = Path(tempfile.mkdtemp(prefix="site-", dir=root))
        shutil.copyfile(
            Path(__file__).with_name("server_site") / "sitecustomize.py",
            site / "sitecustomize.py",
        )
        (site / "probe.json").write_text(
            json.dumps(
                {
                    "collection_adapter": context.collection_adapter.name,
                    "collection": context.collection.name,
                }
            ),
            encoding="utf-8",
        )
        environment = collector_subprocess_env()
        environment.update(context.environment)
        environment.update(dict(self.environment))
        inherited = environment.get("PYTHONPATH", "")
        environment["PYTHONPATH"] = str(site) + (
            os.pathsep + inherited if inherited else ""
        )
        return environment

    def start(self, context: CollectionContext) -> RunningTask:
        return _RunningServer(self, context)


def free_port() -> int:
    """Return a TCP port of the loopback interface that is free right now."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        return int(listener.getsockname()[1])


def http_post(url: str, timeout: float) -> Callable[[str, Mapping[str, Any]], Any]:
    """Return ``post(path, body)`` that sends JSON to the server at ``url``."""

    def post(path: str, body: Mapping[str, Any]) -> Any:
        request = Request(
            url + path,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=timeout) as response:
                text = response.read().decode("utf-8", errors="replace")
        except HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")[:2000]
            raise RuntimeError(
                f"POST {path} failed with HTTP {error.code}: {detail}"
            ) from error
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return text

    return post


def require_layout(url: str, layout: Mapping[str, Any], timeout: float) -> None:
    """Fail unless the server at ``url`` runs ``layout``, by its ``GET /server_info``.

    Raises:
        RuntimeError: naming every field the server runs with another value.
    """
    if not layout:
        return
    with urlopen(url + "/server_info", timeout=timeout) as response:
        info = json.loads(response.read().decode("utf-8", errors="replace"))
    other = {
        field: info.get(field)
        for field, value in layout.items()
        if info.get(field) != value
    }
    if other:
        raise RuntimeError(
            f"the server runs {other}, not the layout {dict(layout)} of its "
            "Collection; the server arguments of the job must not change it"
        )


def wait_until_healthy(
    process: subprocess.Popen[bytes], url: str, timeout: float
) -> None:
    """Wait until the server answers its health check; fail if it exits or is too slow."""
    deadline = time.monotonic() + timeout
    while True:
        status = process.poll()
        if status is not None:
            raise RuntimeError(f"the server exited ({status}) before it was ready")
        try:
            with urlopen(url + "/health", timeout=5) as response:
                if response.status == 200:
                    return
        except (URLError, OSError):
            pass
        if time.monotonic() >= deadline:
            raise RuntimeError(f"the server was not ready after {timeout:.0f} s")
        time.sleep(2)


class _RunningServer(RunningTask):
    def __init__(self, task: ServerTask, context: CollectionContext) -> None:
        self._task = task
        self._context = context
        # The profiler of the server writes its trace files here, and they stay: a
        # server never starts in the directory of another one.
        self._traces = context.work_dir / "server" / "traces"
        self._traces.mkdir(parents=True)
        port = free_port()
        self._url = f"http://127.0.0.1:{port}"
        self._post = http_post(self._url, task.request_timeout)
        # Execution number of each run point, counted across passes, so that no two
        # requests of a point are identical.
        self._executions: dict[int, int] = {}
        # The server writes where the context says: to the standard output and standard
        # error of this process, or to the streams of the session.
        self._process: subprocess.Popen[bytes] | None = subprocess.Popen(
            task.command(context, port),
            env=task.server_environment(context),
            start_new_session=True,
            **context.streams(),
        )
        try:
            wait_until_healthy(self._process, self._url, task.startup_timeout)
            require_layout(self._url, task.server_layout(context), task.request_timeout)
        except BaseException:
            self.stop()
            raise

    def execute(self, point: RunPoint, pass_: Any) -> Records:
        task, timer = self._task, self._context.collection.timer
        assert task.request is not None
        first = self._executions.get(point.index, 0)
        self._executions[point.index] = first + pass_.warmups + pass_.repetitions
        for index in range(first, first + pass_.warmups):
            for body in task.request(point.inputs, index):
                self._post("/generate", body)
        # The trace files of a profile stay. The number of its first execution gives
        # every profile of the server a name of its own, also when a run point and pass
        # are executed again.
        profile_id = f"p{point.index}-{pass_.label}-{first}"
        stages = point.inputs.get("profile_stages") or ()
        timer.start_profile(
            self._post, self._traces, profile_id=profile_id, stages=stages
        )
        try:
            for index in range(
                first + pass_.warmups, first + pass_.warmups + pass_.repetitions
            ):
                for body in task.request(point.inputs, index):
                    self._post("/generate", body)
        finally:
            timer.stop_profile(self._post)
        return timer.extract(
            self._traces,
            profile_id=profile_id,
            ranks=task.ranks,
            cursor=(point.index, pass_.label),
        )

    def stop(self) -> Records:
        process, self._process = self._process, None
        if process is not None:
            # The ranks of the server are in its process group.
            stop(process, grace=_STOP_GRACE_SEC)
        return Records()


__all__ = [
    "MODULE_HOOK_ARGUMENTS",
    "ServerLayout",
    "ServerTask",
    "free_port",
    "http_post",
    "require_layout",
    "wait_until_healthy",
]
