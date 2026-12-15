"""Locators: where in the measured target an edge sits.

A locator names a code location without saying what happens there. A region uses two edges
(start and end) and an observation uses one; an edge is the entry or the exit of a located
call. This module knows nothing about tasks, timers or models.

Locator kinds:

==============  =====================================================================
``call``        a callable the task itself calls, by the name the task prepared it under
``method``      a method of a class, by import path
``module``      ``torch.nn.Module`` objects of the loaded model, by path pattern
``graph_node``  a node of the compute graph, by name
``marked``      no import path: the target's own code marks the edges
==============  =====================================================================

Example::

    Region.around("segment", Method("sglang.srt.model_executor.model_runner.ModelRunner",
                                    "forward"))
"""

from __future__ import annotations

import importlib
import inspect
import re
from collections.abc import Callable, Hashable, Iterator
from dataclasses import dataclass, field
from typing import Any, ClassVar, Literal

Side = Literal["entry", "exit"]


@dataclass(frozen=True, slots=True)
class Call:
    """A callable the task itself calls; ``name`` is the key of the prepared callable."""

    name: str = "kernel"
    kind: ClassVar[str] = "call"


@dataclass(frozen=True, slots=True)
class Method:
    """A method (or function) named by import path.

    ``owner`` is ``"package.module.Class"`` or, for a module-level function,
    ``"package.module"``. With ``scope="context"`` the location is the context manager the
    method returns: its entry is ``__enter__`` and its exit is ``__exit__``.

    Example:
        ``Method("sglang.srt.model_executor.model_runner.ModelRunner", "forward")``
    """

    owner: str
    name: str
    scope: Literal["call", "context"] = "call"
    kind: ClassVar[str] = "method"


@dataclass(frozen=True, slots=True)
class ModulePath:
    """Modules of the loaded model whose ``named_modules()`` path matches ``pattern``.

    Named groups of the pattern become part of the region name: the region name is a
    ``str.format`` template over them.

    Example:
        ``ModulePath(r"^model\\.layers\\.(?P<layer>\\d+)\\.self_attn$")`` with the region name
        ``"attention_{layer}"`` yields the regions ``attention_0``, ``attention_1`` ...
    """

    pattern: str
    kind: ClassVar[str] = "module"

    def matches(self, model: Any) -> Iterator[tuple[str, Any, dict[str, str]]]:
        """Yield ``(path, module, named groups)`` for every matching module of ``model``."""
        compiled = re.compile(self.pattern)
        for path, module in model.named_modules():
            found = compiled.match(path)
            if found:
                yield path, module, found.groupdict()


@dataclass(frozen=True, slots=True)
class GraphNode:
    """A node of the captured compute graph, placed at a method by import path.

    The mark is issued when the method runs *during graph capture*, so it becomes a node of
    the graph and is replayed with it. ``owner`` and ``name`` are as for :class:`Method`.
    """

    owner: str
    name: str
    kind: ClassVar[str] = "graph_node"

    @property
    def method(self) -> Method:
        return Method(self.owner, self.name)


@dataclass(frozen=True, slots=True)
class Marked:
    """A location no import path can name: the target's own code marks the edges.

    Some code only exists once the target is built, for example a class a factory returns.
    The builder or fixture that creates it calls the marker itself
    (``context.marker.begin(region)`` and ``.end(region)``). ``in_graph`` says that those
    calls happen during graph capture, so the marks are nodes of the graph.
    """

    in_graph: bool = False
    kind: ClassVar[str] = "marked"


@dataclass(frozen=True, slots=True)
class GraphScope:
    """Where the target captures and replays its compute graphs.

    A marker that lives inside a graph has to know which graph is being captured and which
    one replayed. ``capture`` and ``replay`` are the framework methods that do it;
    ``key`` returns the identity of the graph a call concerns, or ``None`` for a graph the
    Collection does not look at.

    Example:
        ``GraphScope(Method("pkg.Backend", "capture_one"), Method("pkg.Backend", "replay"),
        key=lambda call: (id(call.args[0]), call.args[1]))``
    """

    capture: Method
    replay: Method
    key: Callable[[CallInfo], Hashable | None]


Locator = Call | Method | ModulePath | GraphNode | Marked
LOCATOR_KINDS = frozenset(
    kind.kind for kind in (Call, Method, ModulePath, GraphNode, Marked)
)


@dataclass(frozen=True, slots=True)
class Edge:
    """The entry or the exit of a located call.

    ``when`` narrows the edge to the calls it accepts: it receives the located call and
    returns whether this call is an edge. It lets one location serve several regions, for
    example a method called with different arguments.
    """

    locator: Locator
    side: Side = "entry"
    when: Callable[[CallInfo], bool] | None = None


@dataclass(slots=True)
class CallInfo:
    """What a hook sees of one located call."""

    args: tuple[Any, ...]
    kwargs: dict[str, Any]
    call_id: int
    result: Any = None


Hook = Callable[[CallInfo], None]


@dataclass(slots=True)
class Hooks:
    """Callbacks run at the entry and at the exit of one location, in order."""

    entry: list[Hook] = field(default_factory=list)
    exit: list[Hook] = field(default_factory=list)

    def add(self, side: Side, hook: Hook) -> None:
        (self.entry if side == "entry" else self.exit).append(hook)


def resolve_owner(locator: Method) -> Any:
    """Import and return the class or module that owns a :class:`Method` location.

    Example:
        ``resolve_owner(Method("collections.OrderedDict", "move_to_end"))`` ->
        ``collections.OrderedDict``
    """
    parts = locator.owner.split(".")
    for split in range(len(parts), 0, -1):
        try:
            owner: Any = importlib.import_module(".".join(parts[:split]))
        except ImportError:
            continue
        try:
            for name in parts[split:]:
                owner = getattr(owner, name)
        except AttributeError:
            break
        return owner
    raise LookupError(f"cannot locate {locator.owner!r}")


def wrap_with_hooks(
    function: Callable[..., Any], hooks: Hooks, *, scope: str = "call"
) -> Callable[..., Any]:
    """Return ``function`` wrapped so that ``hooks`` run around every call.

    Exit hooks run whether the call returns or raises, so begin and end marks stay paired.
    With ``scope="context"`` the hooks run around the ``with`` body of the context manager
    the call returns, not around the call itself.
    """
    counter = [0]

    def located(*args: Any, **kwargs: Any) -> Any:
        info = CallInfo(args=args, kwargs=kwargs, call_id=counter[0])
        counter[0] += 1
        if scope == "context":
            return _HookedContext(function(*args, **kwargs), hooks, info)
        for hook in hooks.entry:
            hook(info)
        try:
            info.result = function(*args, **kwargs)
            return info.result
        finally:
            for hook in hooks.exit:
                hook(info)

    located.__wrapped__ = function  # type: ignore[attr-defined]
    located.__name__ = getattr(function, "__name__", "located")
    return located


class _HookedContext:
    """A context manager whose ``with`` body is surrounded by hooks."""

    def __init__(self, inner: Any, hooks: Hooks, info: CallInfo) -> None:
        self._inner = inner
        self._hooks = hooks
        self._info = info

    def __enter__(self) -> Any:
        for hook in self._hooks.entry:
            hook(self._info)
        try:
            self._info.result = self._inner.__enter__()
        except BaseException:
            # The ``with`` body is never entered, so ``__exit__`` never runs: close here
            # what the entry hooks opened.
            for hook in self._hooks.exit:
                hook(self._info)
            raise
        return self._info.result

    def __exit__(self, *exc: Any) -> Any:
        try:
            return self._inner.__exit__(*exc)
        finally:
            for hook in self._hooks.exit:
                hook(self._info)


def install_method_hooks(table: dict[Method, Hooks]) -> Callable[[], None]:
    """Patch every located method so its hooks run, and return a function that undoes it.

    Example::

        undo = install_method_hooks({Method("pkg.mod.Worker", "step"): hooks})
        try:
            ...                      # Worker.step now runs the hooks around every call
        finally:
            undo()
    """
    # ``(owner, name, original, own)``: ``own`` is false for an attribute the owner only
    # inherited, which undoing removes again instead of leaving a copy on the owner.
    undo: list[tuple[Any, str, Any, bool]] = []

    def restore() -> None:
        while undo:
            owner, name, original, own = undo.pop()
            if own:
                setattr(owner, name, original)
            else:
                delattr(owner, name)

    try:
        for locator, hooks in table.items():
            owner = resolve_owner(locator)
            # The raw attribute, so a staticmethod or classmethod is seen as one even
            # when a base class defines it.
            original = inspect.getattr_static(owner, locator.name)
            own = locator.name in getattr(owner, "__dict__", {})
            target = original
            binder: Callable[[Any], Any] = lambda function: function  # noqa: E731
            if isinstance(original, staticmethod):
                target, binder = original.__func__, staticmethod
            elif isinstance(original, classmethod):
                target, binder = original.__func__, classmethod
            setattr(
                owner,
                locator.name,
                binder(wrap_with_hooks(target, hooks, scope=locator.scope)),
            )
            undo.append((owner, locator.name, original, own))
    except BaseException:
        restore()
        raise

    return restore


__all__ = [
    "Call",
    "CallInfo",
    "Edge",
    "GraphNode",
    "GraphScope",
    "Hook",
    "Hooks",
    "LOCATOR_KINDS",
    "Locator",
    "Marked",
    "Method",
    "ModulePath",
    "Side",
    "install_method_hooks",
    "resolve_owner",
    "wrap_with_hooks",
]
