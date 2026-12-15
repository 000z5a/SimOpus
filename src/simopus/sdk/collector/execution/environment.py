"""Collection environment support."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path


DISTRIBUTED_LAUNCH_ENV = (
    "RANK",
    "LOCAL_RANK",
    "WORLD_SIZE",
    "LOCAL_WORLD_SIZE",
    "GROUP_RANK",
    "ROLE_RANK",
    "ROLE_WORLD_SIZE",
    "MASTER_ADDR",
    "MASTER_PORT",
    "TORCHELASTIC_RUN_ID",
    "TORCHELASTIC_RESTART_COUNT",
)


def single_node_subprocess_env() -> dict[str, str]:
    """Start a fresh local group without inheriting another launcher's ranks."""
    env = collector_subprocess_env()
    for key in DISTRIBUTED_LAUNCH_ENV:
        env.pop(key, None)
    return env


def resolve_gpu_sku(gpu_sku: str) -> str:
    """Normalize the GPU SKU used to register a collection run."""
    if not isinstance(gpu_sku, str) or not gpu_sku.strip():
        raise ValueError("GPU SKU is required")
    return gpu_sku.strip().lower()


def resolve_collector_repo_root() -> Path | None:
    """SimOpus checkout whose ``src/`` holds ``simopus.sdk.collector`` (for subprocess PYTHONPATH).

    An installed package needs no extra path and returns ``None``.
    """
    # Child imports follow the SDK that is actually loaded, not an unrelated
    # checkout named by an inherited COLLECTOR_REPO_ROOT.
    for src in Path(__file__).resolve().parents:
        if src.name == "src" and (src / "simopus" / "sdk" / "collector").is_dir():
            return src.parent
    return None


def collector_pythonpath_entries() -> list[str]:
    """Checkout path that must be on ``PYTHONPATH`` for ``torchrun`` / spawn workers."""
    root = resolve_collector_repo_root()
    return [] if root is None else [str(root / "src")]


def collector_subprocess_env(
    *, base: Mapping[str, str] | None = None
) -> dict[str, str]:
    """Environment for child processes that import ``simopus.sdk.collector.*`` (e.g. ``torchrun``)."""
    env = dict(os.environ if base is None else base)
    extra = collector_pythonpath_entries()
    prior = env.get("PYTHONPATH", "")
    if prior:
        extra.extend(prior.split(os.pathsep))
    if extra:
        env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(extra))
    return env


def ensure_collector_pythonpath() -> None:
    """Update ``os.environ`` so spawn workers and subprocesses can import ``simopus.sdk.collector``."""
    entries = collector_pythonpath_entries()
    if not entries:
        return
    prior = os.environ.get("PYTHONPATH", "")
    merged: list[str] = list(entries)
    if prior:
        merged.extend(prior.split(os.pathsep))
    os.environ["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(merged))
