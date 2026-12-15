"""In-process delivery: put a Collection's markers and observations at their locations.

Every task that runs collector code inside the process where the located code runs (the
simple task itself, a torchrun rank, an Engine worker) delivers the same way: the methods
named by the Collection's ``Method`` and ``GraphNode`` locators are wrapped so that the
timer's marker is called at region edges and observations are captured.

* A ``Method`` edge marks while the delivery is *armed* and the current pass marks the
  region.
* A ``GraphNode`` edge marks whenever its method runs: the mark has to be issued during
  graph capture to become a node of the graph, so the delivery must be installed before the
  graph is captured.

Example::

    delivery = InProcessDelivery(collection, marker, cursor, recorder)
    delivery.install()
    delivery.arm(pass_)
    ...                       # located methods now mark regions and record facts
    delivery.disarm()
    delivery.remove()
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from simopus.sdk.collector.attach.locators import (
    CallInfo,
    Edge,
    GraphNode,
    Hooks,
    Method,
    install_method_hooks,
)
from simopus.sdk.collector.records import Fact, Recorder
from simopus.sdk.collector.timers.base import Cursor, Marker


class InProcessDelivery:
    """Wraps the located methods of one Collection for the lifetime of a target."""

    def __init__(
        self, collection: Any, marker: Marker, cursor: Cursor, recorder: Recorder
    ) -> None:
        self._collection = collection
        self._marker = marker
        self._cursor = cursor
        self._recorder = recorder
        self._pass: Any = None
        self._undo: Callable[[], None] | None = None

    # ------------------------------------------------------------------ lifetime

    def install(self) -> None:
        """Wrap every located method. Call before a graph that holds marks is captured."""
        if self._undo is not None:
            raise RuntimeError("the delivery is already installed")
        self._undo = install_method_hooks(self._table())

    def remove(self) -> None:
        """Restore the wrapped methods."""
        if self._undo is not None:
            self._undo()
            self._undo = None

    def arm(self, pass_: Any) -> None:
        """Let ``Method`` edges mark and observations record, as ``pass_`` selects."""
        self._pass = pass_

    def disarm(self) -> None:
        self._pass = None

    # ------------------------------------------------------------------ hooks

    def _table(self) -> dict[Method, Hooks]:
        table: dict[Method, Hooks] = {}
        # A timer that reads values the framework reports has no marker in the process.
        marked = [] if self._marker is None else self._collection.regions
        for region in marked:
            for edge, mark in (
                (region.start, self._marker.begin),
                (region.end, self._marker.end),
            ):
                locator = edge.locator
                if isinstance(locator, GraphNode):
                    hooks = table.setdefault(locator.method, Hooks())
                    hooks.add(edge.side, self._graph_mark(mark, region, edge))
                elif isinstance(locator, Method):
                    hooks = table.setdefault(locator, Hooks())
                    hooks.add(edge.side, self._mark(mark, region, edge))
        leading: dict[Method, int] = {}
        for observation in self._collection.observations:
            locator = observation.at.locator
            if isinstance(locator, GraphNode):
                locator = locator.method
            if not isinstance(locator, Method):
                continue
            hooks = table.setdefault(locator, Hooks())
            if observation.at.side == "entry":
                # Captured before the marks of the edge, as an exit observation is
                # captured after them: the capture stays outside a region that shares
                # the edge.
                position = leading.get(locator, 0)
                hooks.entry.insert(position, self._observe(observation))
                leading[locator] = position + 1
            else:
                hooks.exit.append(self._observe(observation))
        scope = self._collection.graphs
        if scope is not None and hasattr(self._marker, "capturing"):
            self._graph_scope(table, scope)
        return table

    def _graph_scope(self, table: dict[Method, Hooks], scope: Any) -> None:
        """Tell the marker which graph is being captured and which one replayed."""
        marker = self._marker
        open_captures: dict[int, Any] = {}

        def enter(info: CallInfo) -> None:
            key = scope.key(info)
            if key is not None:
                capture = marker.capturing(key)
                capture.__enter__()
                open_captures[id(info)] = capture

        def leave(info: CallInfo) -> None:
            capture = open_captures.pop(id(info), None)
            if capture is not None:
                capture.__exit__(None, None, None)

        def replayed(info: CallInfo) -> None:
            key = scope.key(info)
            if key is not None:
                marker.replayed(key)

        # The capture scope must enclose every mark issued during the capture.
        capture_hooks = table.setdefault(scope.capture, Hooks())
        capture_hooks.entry.insert(0, enter)
        capture_hooks.exit.append(leave)
        table.setdefault(scope.replay, Hooks()).exit.append(replayed)

    def _mark(
        self, mark: Callable[[str], None], region: Any, edge: Edge
    ) -> Callable[[CallInfo], None]:
        def hook(info: CallInfo) -> None:
            pass_ = self._pass
            if pass_ is None or not pass_.marks(region.name):
                return
            if edge.when is None or edge.when(info):
                mark(region.named(info))

        return hook

    @staticmethod
    def _graph_mark(
        mark: Callable[[str], None], region: Any, edge: Edge
    ) -> Callable[[CallInfo], None]:
        def hook(info: CallInfo) -> None:
            if edge.when is None or edge.when(info):
                mark(region.named(info))

        return hook

    def _observe(self, observation: Any) -> Callable[[CallInfo], None]:
        edge = observation.at

        def hook(info: CallInfo) -> None:
            pass_ = self._pass
            if pass_ is None or not pass_.observe:
                return
            if edge.when is not None and not edge.when(info):
                return
            cursor = self._cursor
            for key, value in (observation.capture(info) or {}).items():
                self._recorder.fact(
                    Fact(
                        key=key,
                        value=value,
                        point=cursor.point,
                        rank=cursor.rank,
                        call_id=info.call_id,
                    )
                )

        return hook


__all__ = ["InProcessDelivery"]
