"""Patch a module when the process imports it.

Process-start injection runs before the framework is imported, and importing the framework
there would change what the process does. A patch is therefore registered against a module
name: a module that is already imported is patched at once, any other right after the
ordinary import has executed it.

Example::

    patch_on_import({"sglang.srt.utils.nvtx_pytorch_hooks": wrap_hooks})
"""

from __future__ import annotations

import importlib.abc
import importlib.util
import sys
from collections.abc import Callable, Mapping
from typing import Any

Patch = Callable[[Any], None]


class _PatchFinder(importlib.abc.MetaPathFinder):
    """Run each registered patch right after the ordinary import executes its module."""

    def __init__(self) -> None:
        self.patches: dict[str, list[Patch]] = {}
        self._resolving = False

    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
        patches = self.patches.get(fullname)
        if not patches or self._resolving:
            return None
        # Let the ordinary finders locate the module; this finder steps aside meanwhile.
        self._resolving = True
        try:
            spec = importlib.util.find_spec(fullname)
        finally:
            self._resolving = False
        if spec is None or spec.loader is None:
            return spec
        execute = spec.loader.exec_module

        def execute_and_patch(module: Any) -> None:
            execute(module)
            for patch in patches:
                patch(module)

        spec.loader.exec_module = execute_and_patch  # type: ignore[method-assign]
        return spec


def patch_on_import(patches: Mapping[str, Patch]) -> None:
    """Apply every patch to its module as soon as the process has imported it.

    Nothing is imported here, so this is safe in ``sitecustomize.py``, which every Python
    process of a server loads, including helper programs started while the framework is
    being imported.
    """
    finder = next(
        (item for item in sys.meta_path if isinstance(item, _PatchFinder)), None
    )
    if finder is None:
        finder = _PatchFinder()
        sys.meta_path.insert(0, finder)
    for name, patch in patches.items():
        module = sys.modules.get(name)
        if module is not None:
            patch(module)
        finder.patches.setdefault(name, []).append(patch)


__all__ = ["Patch", "patch_on_import"]
