"""Observe effective resources without retaining a HIP context in the caller."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from collections.abc import Mapping

from simopus.sdk.collector.assessment.contracts import NodeDevice, NodeResources

# Run in the same environment as the measurement child. A small disposable
# process resolves HIP visibility itself; SMI indices are not HIP device order.
_PROBE = """
import importlib.metadata, json
result = {"devices": [], "hip_version": None, "framework_version": None, "error": None, "runtime_missing": False}
try:
    result["framework_version"] = importlib.metadata.version("sglang")
except importlib.metadata.PackageNotFoundError:
    pass
try:
    import torch
    result["hip_version"] = torch.version.hip
    if torch.version.hip is not None:
        for index in range(torch.cuda.device_count()):
            free, total = torch.cuda.mem_get_info(index)
            result["devices"].append({"name": torch.cuda.get_device_name(index),
                                      "total_bytes": total, "free_bytes": free})
except ImportError as error:
    result["runtime_missing"] = True
    result["error"] = str(error)
except (RuntimeError, OSError) as error:
    result["error"] = str(error)
print("simopus-node: " + json.dumps(result))
"""


def _host_limits() -> tuple[float | None, int | None]:
    cpus: float | None = (
        len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else os.cpu_count()
    )
    memory = None
    try:
        values = dict(
            line.split(":", 1)
            for line in Path("/proc/meminfo").read_text().splitlines()
        )
        memory = int(values["MemAvailable"].split()[0]) * 1024
    except (OSError, KeyError, ValueError):
        pass
    # Container cgroup limits may be tighter than the host's MemAvailable.
    # Read the current v2 cgroup and its visible ancestors, not an assumed host.
    try:
        relative = next(
            line[3:]
            for line in Path("/proc/self/cgroup").read_text().splitlines()
            if line.startswith("0::")
        )
        root = Path("/sys/fs/cgroup")
        current = (root / relative.lstrip("/")).resolve()
        if not current.is_relative_to(root) or not current.is_dir():
            current = root
        while current.is_relative_to(root):
            try:
                limit = (current / "memory.max").read_text().strip()
                if limit != "max":
                    available = max(
                        0, int(limit) - int((current / "memory.current").read_text())
                    )
                    memory = available if memory is None else min(memory, available)
            except (OSError, ValueError):
                pass
            try:
                quota, period = (current / "cpu.max").read_text().split()
                if quota != "max":
                    bound = int(quota) / int(period)
                    cpus = bound if cpus is None else min(cpus, bound)
            except (OSError, ValueError):
                pass
            if current == root:
                break
            current = current.parent
    except (OSError, StopIteration):
        pass
    return cpus, memory


def observe_collection_node(
    *, environment: Mapping[str, str] | None = None
) -> NodeResources:
    """Read effective host limits and query HIP in one bounded child process.

    This initializes a temporary HIP context to observe actual visible devices,
    but launches no model or benchmark. The child exits before this call returns.
    Environment overrides apply only to that child, just as for collection.
    """
    cpus, memory = _host_limits()
    try:
        result = subprocess.run(
            [sys.executable, "-c", _PROBE],
            env={**os.environ, **(environment or {})},
            capture_output=True,
            text=True,
            timeout=45,
            check=False,
        )
        if result.returncode:
            raise ValueError(
                f"device observation exited {result.returncode}: {result.stderr[-1000:]}"
            )
        line = next(
            line
            for line in reversed(result.stdout.splitlines())
            if line.startswith("simopus-node: ")
        )
        data = json.loads(line.removeprefix("simopus-node: "))
        return NodeResources(
            devices=tuple(NodeDevice(**item) for item in data["devices"]),
            cpu_count=cpus,
            available_memory_bytes=memory,
            framework_version=data["framework_version"],
            hip_version=data["hip_version"],
            error=data["error"],
            runtime_missing=data.get("runtime_missing", False),
        )
    except (
        OSError,
        subprocess.TimeoutExpired,
        ValueError,
        KeyError,
        StopIteration,
    ) as error:
        return NodeResources(
            cpu_count=cpus, available_memory_bytes=memory, error=str(error)
        )
