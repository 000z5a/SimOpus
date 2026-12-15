"""Inputs and outputs of the public collection API."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from simopus.sdk.collector.execution.version import declared_software_versions
from simopus.sdk.collector.records import RunPoint
from simopus.sdk.contracts import COLLECTED_BACKEND

if TYPE_CHECKING:
    from simopus.sdk.collector.adapters.base import Collection, CollectionAdapter
    from simopus.sdk.perfdb.collect_plan import CollectPlan


class CollectArgumentError(ValueError):
    """Collection options that cannot be used together."""


@dataclass(frozen=True, slots=True)
class CollectConfig:
    """What one ``collect`` call collects, and where it stores it.

    The rows go into ``<perfdb_dir>/perfdb.sqlite``, under one new run: the collection on
    ``gpu`` with the installed build of ``backend``. ``collect_plan``, a UMD CollectPlan,
    names the work: every work item is routed by operation to the Collection that
    supplies it.

    ``collection_adapter`` and ``collections`` restrict the plan to the work one CollectionAdapter (and some of
    its Collections) supplies. ``options`` are launch parameters for tasks (a checkpoint
    directory, a model path); ``environment`` is added to child processes.
    """

    gpu: str
    perfdb_dir: str
    backend: str = COLLECTED_BACKEND
    collect_plan: CollectPlan | None = None
    collection_adapter: str | None = None
    collections: tuple[str, ...] = ()
    options: Mapping[str, Any] = field(default_factory=dict)
    environment: Mapping[str, str] = field(default_factory=dict)
    # Run a caller registered; the invocation stores its rows under it and leaves it running.
    run_id: int | None = None
    # Keep at most this many run points per Collection (the first ones).
    limit: int | None = None
    # Spread independent run points over shards: a worker executes one shard.
    shard_index: int = 0
    num_shards: int = 1
    parallel_workers: int = 1
    parallel_gpus: tuple[int, ...] | None = None
    worker_stagger_sec: float = 2.0
    # Exact versions declared for this execution; the worker probes every omitted component.
    framework_build: str | None = None
    operator_libs: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if type(self.num_shards) is not int or self.num_shards < 1:
            raise CollectArgumentError("num_shards must be a positive integer")
        if (
            type(self.shard_index) is not int
            or not 0 <= self.shard_index < self.num_shards
        ):
            raise CollectArgumentError(
                f"shard_index must be an integer from 0 to {self.num_shards - 1}, "
                f"one of the {self.num_shards} shard(s), not {self.shard_index!r}"
            )
        if type(self.parallel_workers) is not int or self.parallel_workers < 1:
            raise CollectArgumentError("parallel_workers must be a positive integer")
        if (
            self.parallel_gpus is not None
            and len(self.parallel_gpus) < self.parallel_workers
        ):
            raise CollectArgumentError(
                f"parallel_gpus lists {len(self.parallel_gpus)} device(s) but "
                f"parallel_workers is {self.parallel_workers}"
            )
        if self.parallel_gpus is not None and any(
            type(index) is not int or index < 0 for index in self.parallel_gpus
        ):
            raise CollectArgumentError(
                "parallel_gpus requires nonnegative device indices"
            )
        if (
            type(self.worker_stagger_sec) not in (float, int)
            or not math.isfinite(self.worker_stagger_sec)
            or self.worker_stagger_sec < 0
        ):
            raise CollectArgumentError(
                "worker_stagger_sec must be finite and nonnegative"
            )
        build, libraries = declared_software_versions(
            self.framework_build, self.operator_libs
        )
        object.__setattr__(self, "framework_build", build)
        object.__setattr__(self, "operator_libs", libraries)
        if self.backend != COLLECTED_BACKEND:
            raise CollectArgumentError(
                f"the collection adapters execute {COLLECTED_BACKEND}, not {self.backend!r}"
            )


@dataclass(frozen=True, slots=True)
class WorkUnit:
    """The work of one Collection: one CollectionAdapter, one of its Collections, and run points."""

    collection_adapter: type[CollectionAdapter]
    collection: Collection
    points: tuple[RunPoint, ...]

    @property
    def label(self) -> str:
        return f"{self.collection_adapter.name}/{self.collection.name}"


@dataclass(frozen=True, slots=True)
class CollectResult:
    """What one start of a target of a ``collect`` call stored in the run: ``rows`` counts
    its rows. A Collection is one start; a launch of a rank group is one start too."""

    database: Path
    run_id: int
    collection_adapter: str
    collection: str
    status: str
    rows: int


__all__ = [
    "CollectArgumentError",
    "CollectConfig",
    "CollectResult",
    "WorkUnit",
]
