"""The private state of a worker process, and run points spread over devices.

A worker process of a collection prepares its directories before it imports a GPU library
(:func:`worker_directories`). The software of a collection then writes in three places:

- A private directory ``w<shard>-<random>/`` among the working files of the run
  (:func:`simopus.sdk.collector.session.run_directory`), in the scratch directory. Its
  ``tmp/`` is the temporary directory of the worker and of every process it starts, so
  what the software of a collection writes temporarily stays there, apart from other runs
  and other workers. The extensions PyTorch builds and the model code Transformers copies
  are there too: PyTorch waits for ever on the lock of a build that died, and
  Transformers copies in place. Nothing removes the directory. Its path is part of the
  path of every Unix socket a library creates there, which the system limits to 107
  bytes.
- ``cache/`` of the run directory, for the caches the workers of one run share and no
  other run may find (:func:`run_cache_environment`): they name an entry by less than
  what produced it, keep what a measurement found, or publish an entry by copying it.
- The cache directory of SimOpus, for the two caches collections share and a later
  collection uses again, also one of another container (:func:`cache_environment`).

AITER is apart from all three: it keeps the modules it compiles, and the FlyDSL kernels
it ships, in its own installation, where the SimOpus image holds them compiled.

A unit that executes in the process of the session has none of this: that process keeps
the environment its caller gave it.

A Collection whose task allows it (``SimpleTask(spread=True)``) can be split over parallel
worker processes: the session gives each worker one shard of the run points and one device
(:func:`unit_shards`), and every worker stores its records in the same
collection run; the database serializes the writes. A worker that is given a device, which
workers bound to one kernel source (``SimpleTask(isolate_sources=True)``) are too, also
gets private copies of its tuning tables (:func:`apply_parallel_worker_env`).
"""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

from simopus.sdk.collector.execution.environment import DISTRIBUTED_LAUNCH_ENV
from simopus.sdk.collector.execution.environment import ensure_collector_pythonpath
from simopus.sdk.collector.records import RunPoint
from simopus.utils.directories import cache_dir

if TYPE_CHECKING:
    from simopus.sdk.collector.contracts import CollectConfig, WorkUnit

logger = logging.getLogger("simopus.collector.parallel")

# What a worker keeps in its private directory: variable -> subdirectory. The temporary
# directory of a process, and that of rocprofv3, which keeps its buffers in the working
# directory unless it is given another.
_OF_THE_WORKER = {
    "TMPDIR": "tmp",
    "ROCPROF_TMPDIR": "tmp",
    "TORCH_EXTENSIONS_DIR": "torch_extensions",
    "HF_MODULES_CACHE": "hf_modules",
}
# What the workers of one run share, in cache/ of the run directory.
_OF_THE_RUN = {
    "XDG_CACHE_HOME": "",
    "SGLANG_CACHE_DIR": "sglang",
    "TILELANG_CACHE_DIR": "tilelang",
    "TORCHINDUCTOR_CACHE_DIR": "torchinductor",
    "TRITON_CACHE_DIR": "triton",
    "TVM_FFI_CACHE_DIR": "tvm-ffi",
}
# What collections share, in the cache directory.
_SHARED = {"AMD_COMGR_CACHE_DIR": "comgr", "SGLANG_JIT_CACHE_DIR": "sglang/jit"}
# The directories of SimOpus itself: a worker has those of its session.
_OF_SIMOPUS = ("SIMOPUS_WORK_DIR", "SIMOPUS_SCRATCH_DIR", "SIMOPUS_CACHE_DIR")


@dataclass(frozen=True, slots=True)
class Shard:
    """What one worker process executes of a unit: a share of run points, on one device.

    The share is taken from ``points``, the run points of the unit or those of one of its
    kernel sources (``kernel_source``): the worker executes the ones whose place among
    them, modulo ``count``, is ``index`` (:meth:`share`). ``device`` is the logical
    device the worker selects; without one it selects none.
    """

    points: tuple[RunPoint, ...]
    index: int = 0
    count: int = 1
    device: int | None = None
    kernel_source: str | None = None

    def share(self) -> tuple[RunPoint, ...]:
        """Return the run points the worker executes, in the order of ``points``.

        Example:
            Points ``a b c d e``: shard 0 of 2 executes ``a c e`` and shard 1 ``b d``.
        """
        selected = [
            point
            for point in self.points
            if self.kernel_source is None
            or point.inputs.get("kernel_source") == self.kernel_source
        ]
        return tuple(
            point
            for place, point in enumerate(selected)
            if place % self.count == self.index
        )


def unit_shards(unit: WorkUnit, config: CollectConfig) -> list[list[Shard]]:
    """Return the shards of ``unit``: what every worker process of the unit executes.

    ``unit`` is one start of a target: the session executes the launches of a Collection
    that starts its target several times (``Task.starts``) as units of their own, and so
    does the assessment. The shards are taken from the share of the unit that the caller
    names for the call (``CollectConfig.shard_index`` and ``num_shards``): all of it
    unless the caller of the SDK names another.

    The groups execute one after the other, and the shards of a group at the same time.
    A unit is one group. A task that isolates kernel sources has one group for every
    kernel source of that share, in the order the sources first appear: a process never
    executes run points of two sources.

    A group is one shard, unless its task spreads run points and the collection has
    parallel workers. Its run points are then split over as many workers as there are
    run points, ``parallel_workers`` at most, each on a device of its own: no worker is
    without a run point, and a task that spreads run points has no shard at all for a
    share without one. One shard alone is given the first device when it is bound to a
    kernel source, or when its task spreads run points and the caller selected the
    devices.

    The session executes these shards: in worker processes, one for every run point of
    a task that isolates run points, or in its own process for one shard without a
    device that the SDK executes without ``isolate``
    (:func:`simopus.sdk.collector.session.collect`). The assessment places the run
    points of a collection on the devices of these shards.

    Example:
        Run points of the sources ``aiter, hipblaslt, aiter`` with two parallel workers
        -> ``[[aiter shard 0 of 2 on device 0, aiter shard 1 of 2 on device 1],
        [hipblaslt shard 0 of 1 on device 0]]``.

    Raises:
        ValueError: the task isolates kernel sources and a run point of the share names
            none.
    """
    task = unit.collection.task
    spread = getattr(task, "spread", False)
    isolated = getattr(task, "isolate_sources", False)
    devices = config.parallel_gpus or range(config.parallel_workers)

    def split(group: Shard) -> list[Shard]:
        points = group.share()
        workers = min(config.parallel_workers, len(points))
        if workers > 1 and spread:
            return [
                Shard(points, index, workers, devices[index], group.kernel_source)
                for index in range(workers)
            ]
        if spread and not points:
            return []
        if isolated or (config.parallel_gpus and spread):
            return [replace(group, device=devices[0])]
        return [group]

    # The shard that the caller names for this call.
    named = Shard(unit.points, config.shard_index, config.num_shards)
    if not isolated:
        return [split(named)]
    by_source: dict[str, list[RunPoint]] = {}
    for point in named.share():
        source = point.inputs.get("kernel_source")
        if not isinstance(source, str) or not source:
            raise ValueError(
                f"{unit.label}: run point {point.index} names no kernel source, which "
                "a task that isolates kernel sources needs"
            )
        by_source.setdefault(source, []).append(point)
    return [
        split(Shard(tuple(points), kernel_source=source))
        for source, points in by_source.items()
    ]


def cache_environment() -> dict[str, str]:
    """Return the variables of the caches that collections share, in the cache directory.

    Each names the directory of one component, ``<cache directory>/<component>``. Only a
    cache that collections can use at the same time and that stays valid for other
    software is here: it names an entry by everything that produced it, its own compiler
    and sources included, and publishes an entry whole, so that a process that dies while
    it writes leaves nothing another process would load.

    - comgr, the device code the ROCm runtime compiles: by far the largest.
    - The kernels SGLang builds when they are first used. Its other caches are not
      shared: ``SGLANG_CACHE_DIR`` is of the run.

    Example:
        With ``SIMOPUS_CACHE_DIR=/perfdb/cache``: ``{"AMD_COMGR_CACHE_DIR":
        "/perfdb/cache/comgr", "SGLANG_JIT_CACHE_DIR": "/perfdb/cache/sglang/jit"}``
    """
    cache = cache_dir()
    return {name: str(cache / place) for name, place in _SHARED.items()}


def run_cache_environment(run: Path) -> dict[str, str]:
    """Return the variables of the caches that only the workers of one run share.

    They are in ``cache/`` of the run directory ``run``, so a run starts without them
    and no other run finds them, as a container did before the cache directory existed.
    Each is unfit to be shared between collections or kept for other software:

    - tvm-ffi names its extension by the minor version of PyTorch only, and publishes it
      by moving it from the temporary directory, which copies it when that directory is
      on another file system: a process could load half of it.
    - TileLang names a kernel without the compiler that built it.
    - Triton and ``torch.compile`` keep the configuration an autotuning run measured to
      be the fastest, beside the kernels they compile: a later collection would measure
      what an earlier one chose.
    - ``SGLANG_CACHE_DIR`` and ``XDG_CACHE_HOME`` hold whatever other software puts
      there, such as what Hugging Face downloads unless ``HF_HOME`` names the caller's
      cache of models.

    Example:
        ``run_cache_environment(Path("/work/scratch/run-7"))["TRITON_CACHE_DIR"]`` ->
        ``"/work/scratch/run-7/cache/triton"``
    """
    cache = run / "cache"
    return {name: str(cache / place) for name, place in _OF_THE_RUN.items()}


def worker_directories(*, run: Path, worker_id: int) -> Path:
    """Give this worker process its private directory in ``run`` and its cache directories.

    The temporary directory of the process and of the processes it starts becomes ``tmp/``
    of the private directory, which this returns; PyTorch builds its extensions and
    Transformers copies model code in that directory too. The software of the collection
    keeps its other caches in ``cache/`` of ``run`` (:func:`run_cache_environment`) and
    in the cache directory of SimOpus (:func:`cache_environment`), whatever the
    environment of the process named for them before. Call it before a GPU library is
    imported, in a process that executes nothing else: a library reads its variables
    once, and Python keeps the temporary directory it found first.

    Example:
        ``worker_directories(run=Path("/work/scratch/run-7"), worker_id=0)`` returns
        ``Path("/work/scratch/run-7/w0-k3v9x2ab")`` and sets ``TMPDIR`` to its ``tmp/``.
    """
    run.mkdir(parents=True, exist_ok=True)
    private = Path(tempfile.mkdtemp(prefix=f"w{worker_id}-", dir=run))
    temporary = private / "tmp"
    temporary.mkdir()
    os.environ.update(
        {name: str(private / place) for name, place in _OF_THE_WORKER.items()},
        **run_cache_environment(run),
        **cache_environment(),
    )
    tempfile.tempdir = str(temporary)
    return private


def without_directories(environment: Mapping[str, str]) -> dict[str, str]:
    """Return ``environment`` without the variables that name the directories of a worker.

    A task adds the environment of its collection to the processes it starts, and a
    worker of one kernel source binds the settings of that source. Neither names a
    directory of the worker or of SimOpus: the processes of a worker keep its
    directories, and the workers of a session those of the session.

    Example:
        ``without_directories({"SGLANG_USE_AITER": "1", "TMPDIR": "/tmp"})`` ->
        ``{"SGLANG_USE_AITER": "1"}``
    """
    directories = {*_OF_THE_WORKER, *_OF_THE_RUN, *_SHARED, *_OF_SIMOPUS}
    return {
        name: value for name, value in environment.items() if name not in directories
    }


def _seed_worker_aiter_tuned_csv(
    *,
    worker_dest: Path,
    filename: str,
    env_var: str,
) -> None:
    """Copy the explicit tuning inputs of ``env_var`` into worker scratch.

    AITER may merge its base table with all model tables, or accept an explicit list of
    paths. Only an explicit list is copied: selecting one guessed table would change the
    kernel serving runs. A member that is not a file is kept as it is, for the native
    loader to fail on or skip.
    """
    raw = os.environ.get(env_var, "").strip()
    if not raw:
        return
    inputs = raw.split(os.pathsep)
    copies: list[str] = []
    for index, value in enumerate(inputs):
        source = Path(value)
        if not source.is_file():
            copies.append(value)
            continue
        destination = (
            worker_dest
            if len(inputs) == 1
            else worker_dest.with_name(f"{Path(filename).stem}-{index}.csv")
        )
        destination.parent.mkdir(parents=True, exist_ok=True)
        if source.resolve() != destination.resolve():
            shutil.copy2(source, destination)
        copies.append(str(destination))
    os.environ[env_var] = os.pathsep.join(copies)


def apply_parallel_worker_env(private: Path) -> None:
    """Keep the tuning tables of a worker that was given a device private.

    Preserve HIP/CUDA/ROCR masks: changing just one can select another device or
    conflict with an existing container mask. The spawned worker selects its
    current device before importing a native adapter. Every explicit list of tuning
    tables is copied into ``aiter_configs/`` of ``private``, the private directory of the
    worker (:func:`worker_directories`); native default discovery stays as it is.
    """
    ensure_collector_pythonpath()
    for key in DISTRIBUTED_LAUNCH_ENV:
        os.environ.pop(key, None)

    aiter_cfg = private / "aiter_configs"
    aiter_cfg.mkdir(parents=True, exist_ok=True)
    # Every explicit list of CSV paths gets a private copy, whatever the kernel family it
    # tunes.
    for index, (key, value) in enumerate(sorted(os.environ.items())):
        if not key.startswith("AITER_CONFIG_") or not value.strip():
            continue
        existing = [Path(p) for p in value.split(os.pathsep) if Path(p).is_file()]
        if not existing or any(p.suffix.lower() != ".csv" for p in existing):
            continue
        filename = f"source-{index}.csv"
        _seed_worker_aiter_tuned_csv(
            worker_dest=aiter_cfg / filename, filename=filename, env_var=key
        )
