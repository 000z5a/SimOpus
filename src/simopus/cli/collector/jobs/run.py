"""Run a collection from the command line: worker processes and GPU checks.

A ``collect`` call is one new run. The run is registered before anything executes, a
worker process per Collection stores the rows the Collection reduced what it collected
to, and the run ends ``completed`` or ``failed``. Nothing is staged, resumed or compared
with what the PerfDB already holds.

The command that started a run is the ``invocation`` row of the PerfDB, with the image and
the SimOpus revision it ran with. The GPU checks around the Collections of a run are its
rows of ``run_gpu_check``. A busy GPU or a check command that fails never stops a
collection and never keeps its rows out of the PerfDB; a check the PerfDB does not store
fails the run, as every other write of the run does.

The lines the command writes about a collection are progress: a stream nobody reads any
more gets none of them, and the collection goes on.
"""

from __future__ import annotations

import re
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

from simopus.sdk import CollectConfig
from simopus.sdk import RunObserver
from simopus.sdk import add_run_gpu_check
from simopus.sdk import collect
from simopus.sdk import list_runs
from simopus.sdk import require_perfdb
from simopus.utils.streams import write_text

# Runs a command and returns its exit status and what it wrote.
CommandRunner = Callable[[Sequence[str]], tuple[int, str]]
DEFAULT_EVIDENCE_COMMAND = (
    "rocm-smi",
    "--showproductname",
    "--showtopo",
    "--showpids",
)
COLLECTOR_IMAGE_FILE = Path("/etc/simopus/collector-image")


def collector_image() -> str | None:
    """Read the base image recorded at image build time, when running in that image."""
    try:
        return COLLECTOR_IMAGE_FILE.read_text(encoding="utf-8").strip() or None
    except FileNotFoundError:
        return None


def run_command(command: Sequence[str]) -> tuple[int, str]:
    """Run ``command``; return its exit status and what it wrote.

    The second value is standard output and standard error together, as text SQLite
    reads to its end: a byte that is no text and a NUL character are replaced.

    Example:
        ``run_command(["rocm-smi", "--showpids"])`` -> ``(0, "... GPU[0] ...")``
    """
    completed = subprocess.run(
        list(command),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
        encoding="utf-8",
        errors="replace",
    )
    return completed.returncode, completed.stdout.replace("\x00", "\ufffd")


@dataclass(frozen=True, slots=True)
class RocmSmiObservation:
    num_gpus: int
    gpus_idle: bool


def parse_rocm_smi_evidence(text: str) -> RocmSmiObservation:
    """Parse GPU count and KFD occupancy conservatively from ROCm SMI output."""
    import json

    indices = {
        int(value)
        for value in re.findall(
            r"\b(?:GPU(?:\[|\s+)|card)(\d+)\]?", text, re.IGNORECASE
        )
    }
    if not indices:
        raise ValueError(
            "rocm-smi evidence did not identify any GPUs; use an evidence command "
            "whose output includes GPU[index]"
        )
    lowered = text.lower()
    json_pid_fields: list[Any] = []
    try:
        payload = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        payload = None

    def visit(value: Any, *, key: str = "") -> None:
        if isinstance(value, Mapping):
            for child_key, child in value.items():
                visit(child, key=str(child_key))
        elif isinstance(value, list):
            if "pid" in key.lower():
                json_pid_fields.append(value)
            else:
                for child in value:
                    visit(child, key=key)
        elif "pid" in key.lower():
            json_pid_fields.append(value)

    if payload is not None:
        visit(payload)
    if json_pid_fields:
        occupied = any(
            value not in (None, "", 0, "0", [], {})
            and "no kfd pids currently running" not in str(value).lower()
            for value in json_pid_fields
        )
        return RocmSmiObservation(num_gpus=len(indices), gpus_idle=not occupied)

    if "pid" in lowered and re.search(r"(?m)^\s*[1-9]\d*\s+\S+", text):
        return RocmSmiObservation(num_gpus=len(indices), gpus_idle=False)
    if "no kfd pids currently running" in lowered:
        return RocmSmiObservation(num_gpus=len(indices), gpus_idle=True)
    raise ValueError(
        "rocm-smi evidence does not prove KFD idleness; expected the explicit "
        "'No KFD PIDs currently running' result or parseable PID data"
    )


def gpu_check(command: Sequence[str], command_runner: CommandRunner) -> dict[str, Any]:
    """Run the GPU check command and return what it showed, as a ``run_gpu_check`` row.

    The result never raises: a command that fails or shows busy GPUs is recorded as such.

    Example:
        Output: ``{"command": ["rocm-smi", ...], "exit_status": 0, "num_gpus": 8,
        "gpus_idle": True, "output": "... GPU[0] ..."}``; a command that cannot be
        started gives ``{"command": [...], "error": "FileNotFoundError: ..."}``.
    """
    check: dict[str, Any] = {"command": list(command)}
    try:
        check["exit_status"], check["output"] = command_runner(command)
        if check["exit_status"] == 0:
            observation = parse_rocm_smi_evidence(check["output"])
            check.update(num_gpus=observation.num_gpus, gpus_idle=observation.gpus_idle)
    except (OSError, ValueError) as error:
        check["error"] = f"{type(error).__name__}: {error}"
    return check


class GpuChecks(RunObserver):
    """Store the GPU checks around the Collections of a run.

    One observer serves one ``collect`` call, which is one run. It checks the GPUs before
    the first Collection of the run and after every Collection, and stores each check as
    one row of ``run_gpu_check``, in that order. A busy GPU or a check command that
    fails never stops a collection and never keeps its rows out of the PerfDB.
    """

    def __init__(
        self, command: Sequence[str], command_runner: CommandRunner, output: TextIO
    ) -> None:
        self._command, self._runner, self._output = command, command_runner, output
        self._checked = False

    def _check(self, run_id: int) -> None:
        add_run_gpu_check(run_id, gpu_check(self._command, self._runner))

    def started(self, run_id: int, unit: Any) -> None:
        write_text(self._output, f"run_id={run_id} {unit.label}\n")
        if not self._checked:
            self._checked = True
            self._check(run_id)

    def finishing(self, run_id: int, unit: Any) -> None:
        self._check(run_id)


def collect_runs(
    config: CollectConfig,
    *,
    invocation_id: int | None = None,
    rocm_smi_command: Sequence[str] = DEFAULT_EVIDENCE_COMMAND,
    command_runner: CommandRunner = run_command,
    output: TextIO = sys.stdout,
) -> list[dict[str, Any]]:
    """Collect the work of ``config`` into one new run of the PerfDB.

    Every start of a target is executed in a worker process of its own (``python -m
    simopus.sdk.collector.worker``), a child of this process. What a worker writes to
    standard output and standard error appears on those of this process while it runs
    and is stored in the run; the GPU checks around the starts are stored with it
    (:class:`GpuChecks`). A completed run is printed with the minute its collection started
    (``collected_at``): a prediction recipe names the run by it.

    Args:
        invocation_id: The collect command the run belongs to.

    Returns:
        One mapping per start of a target, a Collection or a launch of its rank group:
        ``{"database", "run_id", "collection_adapter",
        "collection", "status", "rows"}``.

    Raises:
        RuntimeError: a worker failed; the run is recorded as ``failed``.
    """
    database = require_perfdb(config.perfdb_dir)
    write_text(output, f"database={database}\n")
    results: list[dict[str, Any]] = []

    def record(result: Any) -> None:
        write_text(
            output,
            f"run_id={result.run_id} status={result.status} rows={result.rows}\n",
        )
        results.append(
            {
                "database": str(result.database),
                "run_id": result.run_id,
                "collection_adapter": result.collection_adapter,
                "collection": result.collection,
                "status": result.status,
                "rows": result.rows,
            }
        )

    collect(
        config,
        isolate=True,
        observer=GpuChecks(rocm_smi_command, command_runner, output),
        on_run=record,
        invocation_id=invocation_id,
    )
    stored = {result["run_id"] for result in results}
    for run in list_runs(database.parent):
        if run["run_id"] in stored:
            # The minute a recipe names the run by (perfdb.collected_at).
            write_text(
                output,
                f"run_id={run['run_id']} collected_at={run['started_at'][:16]}Z\n",
            )
    return results


__all__ = [
    "DEFAULT_EVIDENCE_COMMAND",
    "GpuChecks",
    "RocmSmiObservation",
    "collect_runs",
    "collector_image",
    "gpu_check",
    "parse_rocm_smi_evidence",
    "run_command",
]
