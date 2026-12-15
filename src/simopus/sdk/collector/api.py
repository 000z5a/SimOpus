"""Public collection capabilities; GPU imports remain inside the tasks that need them."""

from __future__ import annotations

from typing import Any

from simopus.sdk.collector.contracts import CollectConfig, CollectResult


def collect_measurements(config: CollectConfig) -> list[CollectResult]:
    """Collect the work of ``config`` into the PerfDB, in the caller's process.

    The work is routed to Collections; the call is one new run of
    ``<config.perfdb_dir>/perfdb.sqlite`` that holds the rows the reductions of its
    Collections produced, and the result has one entry per Collection. Every call is a
    new collection; nothing is resumed. Host and container lifecycle and GPU checks
    belong to the calling workflow.

    Example::

        results = collect_measurements(CollectConfig(
            gpu="mi355x", perfdb_dir="/data/perfdb", collect_plan=plan))
        results[0].rows         # -> 4

    Raises:
        PerfDBLocationError: the directory holds no PerfDB (collection does not create one).
        CollectionError: no Collection supplies a work item.
        CollectArgumentError: the configuration is refused, or the place of the
            directory of the new run is taken in the scratch directory
            (:func:`simopus.sdk.collector.session.collect`).
    """
    from simopus.sdk.collector.session import collect

    return collect(config)


def list_collections() -> list[dict[str, Any]]:
    """Return one catalog entry per Collection of every CollectionAdapter.

    Example of an entry::

        {"collection_adapter": "generic", "model": None, "collection": "gemm", "ops": ["gemm"],
         "task": "simple", "timer": "simple", "clock": "perf_counter",
         "regions": ["kernel"], "passes": ["main"],
         "summary": "One GEMM through the SGLang quantization method of its dtype."}
    """
    from simopus.sdk.collector.adapters.catalog import all_collection_adapters

    return [
        {
            "collection_adapter": collection_adapter.name,
            "model": collection_adapter.model,
            "collection": collection.name,
            "ops": list(collection.ops),
            "task": collection.task.kind,
            "timer": collection.timer.kind,
            "clock": collection.timer.clock,
            "regions": [region.name for region in collection.regions],
            "passes": [pass_.label for pass_ in collection.passes],
            "summary": collection.summary,
        }
        for collection_adapter in all_collection_adapters()
        for collection in collection_adapter.collections
    ]


__all__ = ["collect_measurements", "list_collections"]
