"""The catalog of CollectionAdapter classes, and routing of plan work items to their Collections.

Every model has exactly one CollectionAdapter class; the ``generic`` CollectionAdapter supplies the operations that
do not depend on a model. A plan work item that names a model (its shape has
``model_path``) goes to that model's CollectionAdapter; any other item goes to the generic CollectionAdapter, or,
for an operation the generic CollectionAdapter does not supply, to the plan's model whose CollectionAdapter does.

Example::

    get_collection_adapter("generic").collection_for("gemm").name          # -> "gemm"
    collection_adapter_for_model("moonshotai/Kimi-K3").name             # -> "kimi-k3"
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from typing import Any

from simopus.sdk.collector.contracts import WorkUnit
from simopus.sdk.collector.adapters.base import (
    CollectionError,
    CollectionAdapter,
    WorkItem,
)
from simopus.sdk.collector.records import RunPoint

GENERIC = "generic"
_MODULES = (
    "simopus.sdk.collector.adapters.generic",
    "simopus.sdk.collector.adapters.qwen",
    "simopus.sdk.collector.adapters.deepseek_r1",
    "simopus.sdk.collector.adapters.deepseek_v32",
    "simopus.sdk.collector.adapters.kimi_k3",
    "simopus.sdk.collector.adapters.deepseek_v4_pro",
    "simopus.sdk.collector.adapters.deepseek_v41_flash",
    "simopus.sdk.collector.adapters.glm53_flash",
    "simopus.sdk.collector.adapters.qwen38_flash_next",
)


@lru_cache(maxsize=1)
def all_collection_adapters() -> tuple[type[CollectionAdapter], ...]:
    """Return every CollectionAdapter class, the generic one first.

    Raises:
        CollectionError: two classes share a name or a model, or a Collection is inconsistent.
    """
    import importlib

    found: list[type[CollectionAdapter]] = []
    for module_name in _MODULES:
        module = importlib.import_module(module_name)
        found.extend(module.ADAPTERS)
    names: dict[str, type[CollectionAdapter]] = {}
    models: dict[str, type[CollectionAdapter]] = {}
    for collection_adapter in found:
        if collection_adapter.name in names:
            raise CollectionError(
                f"two CollectionAdapter classes are named {collection_adapter.name!r}"
            )
        names[collection_adapter.name] = collection_adapter
        if collection_adapter.model is not None:
            if collection_adapter.model in models:
                raise CollectionError(
                    f"{collection_adapter.model} has two CollectionAdapter classes: {models[collection_adapter.model].name!r} "
                    f"and {collection_adapter.name!r}"
                )
            models[collection_adapter.model] = collection_adapter
        collection_adapter.check()
    if GENERIC not in names or names[GENERIC].model is not None:
        raise CollectionError(
            "the catalog needs the model-free 'generic' CollectionAdapter"
        )
    return tuple(found)


def get_collection_adapter(name: str) -> type[CollectionAdapter]:
    """Return the CollectionAdapter class called ``name``.

    Raises:
        CollectionError: no CollectionAdapter has that name.
    """
    for collection_adapter in all_collection_adapters():
        if collection_adapter.name == name:
            return collection_adapter
    raise CollectionError(
        f"unknown CollectionAdapter {name!r}; known: {[collection_adapter.name for collection_adapter in all_collection_adapters()]}"
    )


def collection_adapter_for_model(model: str) -> type[CollectionAdapter]:
    """Return the CollectionAdapter class of ``model``.

    Raises:
        CollectionError: the model has no CollectionAdapter.
    """
    for collection_adapter in all_collection_adapters():
        if collection_adapter.model == model:
            return collection_adapter
    raise CollectionError(
        f"model {model!r} has no CollectionAdapter; add one class for it under "
        "simopus/sdk/collector/adapters/"
    )


def supplied_operations() -> dict[str, list[str]]:
    """Return ``{operation: ["collection_adapter/collection", ...]}`` for every operation a Collection supplies."""
    supplied: dict[str, list[str]] = {}
    for collection_adapter in all_collection_adapters():
        for collection in collection_adapter.collections:
            for op in collection.ops:
                supplied.setdefault(op, []).append(
                    f"{collection_adapter.name}/{collection.name}"
                )
    return supplied


def plan_items(plan: Any) -> list[WorkItem]:
    """Return the work items of a plan: one per operation, kernel source and shape."""
    from simopus.sdk.perfdb.op_registry import dispatch_to_registry

    items: list[WorkItem] = []
    for group in plan.tasks:
        op = dispatch_to_registry(group.op)
        for kernel_source in group.kernel_sources:
            for shape in group.normalized_shapes():
                items.append(WorkItem(op=op, shape=shape, kernel_source=kernel_source))
    return items


def route_plan(
    plan: Any, *, collection_adapter: str | None = None, collections: Sequence[str] = ()
) -> list[WorkUnit]:
    """Route every work item of ``plan`` to the Collection that supplies it.

    ``collection_adapter`` and ``collections`` keep only the work of one CollectionAdapter (and of some of its Collections).
    The result has one unit per Collection that received work, in a stable order.

    Raises:
        CollectionError: a work item is supplied by no Collection.
    """
    generic = get_collection_adapter(GENERIC)
    # Work the selection excludes does not have to be routable.
    selected = collection_adapter is not None or bool(collections)
    order: list[tuple[type[CollectionAdapter], str]] = []
    grouped: dict[tuple[type[CollectionAdapter], str], list[WorkItem]] = {}
    for item in plan_items(plan):
        try:
            owner = _supplier(item, plan, generic)
        except CollectionError:
            if selected:
                continue
            raise
        if collection_adapter is not None and owner.name != collection_adapter:
            continue
        collection = owner.collection_for(item.op)
        if collection is None:
            if collections:
                continue
            raise CollectionError(
                f"no Collection of CollectionAdapter {owner.name!r} supplies operation {item.op!r}"
            )
        if collections and collection.name not in collections:
            continue
        key = (owner, collection.name)
        if key not in grouped:
            grouped[key] = []
            order.append(key)
        grouped[key].append(item)
    units = [
        WorkUnit(
            owner,
            owner.collection(name),
            owner().run_points(owner.collection(name), grouped[(owner, name)]),
        )
        for owner, name in order
    ]
    for companion in plan.companion_ops:
        collection = generic.collection_for(str(companion))
        if collection is None or collection.points is None:
            if selected:
                continue
            raise CollectionError(
                f"no Collection supplies the companion operation {companion!r}"
            )
        if collection_adapter not in (None, generic.name) or (
            collections and collection.name not in collections
        ):
            continue
        units.append(
            WorkUnit(
                generic,
                collection,
                authored_points(collection.points(plan), op=str(companion)),
            )
        )
    return [unit for unit in units if unit.points]


def _supplier(
    item: WorkItem, plan: Any, generic: type[CollectionAdapter]
) -> type[CollectionAdapter]:
    """Return the CollectionAdapter that supplies one work item.

    An item whose shape names a model goes to that model's CollectionAdapter. Any other item goes to the
    generic CollectionAdapter when it supplies the operation, and otherwise to the one model of the plan
    whose CollectionAdapter does (a model-specific operation whose shape does not repeat the model).
    """
    model = item.shape.get("model_path")
    if model:
        return collection_adapter_for_model(str(model))
    if generic.collection_for(item.op) is not None:
        return generic
    owners = {
        collection_adapter.model: collection_adapter
        for collection_adapter in all_collection_adapters()
        if collection_adapter.model is not None
    }
    suppliers = [
        owners[str(name)]
        for name in plan.models
        if str(name) in owners and owners[str(name)].collection_for(item.op) is not None
    ]
    if len(suppliers) > 1:
        raise CollectionError(
            f"operation {item.op!r} names no model and is supplied by "
            f"{[owner.name for owner in suppliers]} among the plan's models"
        )
    # With no supplier at all the item stays with the generic CollectionAdapter, which reports it.
    return suppliers[0] if suppliers else generic


def authored_points(
    inputs: Sequence[Any], *, op: str | None = None
) -> tuple[RunPoint, ...]:
    """Number authored inputs as run points.

    Example:
        ``authored_points([{"batch": 1}, {"batch": 2}])`` ->
        ``(RunPoint(0, None, {"batch": 1}), RunPoint(1, None, {"batch": 2}))``
    """
    return tuple(
        RunPoint(index=index, op=op, inputs=dict(value))
        for index, value in enumerate(inputs)
    )


__all__ = [
    "GENERIC",
    "all_collection_adapters",
    "authored_points",
    "get_collection_adapter",
    "collection_adapter_for_model",
    "plan_items",
    "route_plan",
    "supplied_operations",
]
