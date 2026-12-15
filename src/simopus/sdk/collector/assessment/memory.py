"""Stage peaks and actual process/device placement for collection allocations."""

from __future__ import annotations

from dataclasses import asdict

from simopus.sdk.collector.assessment.contracts import (
    AssessmentFinding,
    MemoryRequirement,
    NodeResources,
)


class MemoryAssessment:
    """Combine sequential cases, concurrent workers and rank-local descriptions.

    Each description includes all coexisting storage at its stage. Native
    adapters own lifetimes, aliases and retained model/Graph pools; this owner
    does not infer them from a model name or multiply a local probe by TP.
    """

    def __init__(self, node: NodeResources):
        self.node = node
        self.stages: dict[tuple, dict] = {}
        self.host: dict[tuple, int] = {}
        self.required_host: dict[tuple, int] = {}
        self.unknown_host: set[tuple] = set()
        self.findings: list[AssessmentFinding] = []

    def add(self, operation, requirements, devices, *, worker=0):
        for requirement in requirements:
            if not isinstance(requirement, MemoryRequirement):
                raise TypeError(
                    "adapter memory description must return MemoryRequirement"
                )
            ranks = (
                (requirement.rank,)
                if requirement.rank is not None
                else tuple(range(len(devices)))
            )
            if not ranks:
                ranks = (None,)
            for rank in ranks:
                if rank is not None and rank >= len(devices):
                    raise ValueError(
                        "allocation rank exceeds the described participant count"
                    )
                device = None if rank is None else devices[rank]
                key = (operation, requirement.stage, worker, rank)
                row = {
                    "operation": operation,
                    **asdict(requirement),
                    "worker": worker,
                    "rank": rank,
                    "device_index": device,
                    "required_per_device_bytes": (
                        requirement.native_bytes + requirement.collector_bytes
                    ),
                }
                previous = self.stages.get(key)
                if (
                    previous is None
                    or row["required_per_device_bytes"]
                    > previous["required_per_device_bytes"]
                ):
                    self.stages[key] = row
                slot = (operation, worker, rank)
                if requirement.host_bytes is None or requirement.unknown:
                    self.unknown_host.add(slot)
                if requirement.host_bytes is not None:
                    self.host[slot] = max(
                        self.host.get(slot, 0), requirement.host_bytes
                    )
                    if not requirement.budget_only:
                        self.required_host[slot] = max(
                            self.required_host.get(slot, 0), requirement.host_bytes
                        )
            for unknown in requirement.unknown:
                self.findings.append(
                    AssessmentFinding(
                        operation,
                        "unknown",
                        f"{requirement.stage}: {unknown} is not included in the calculated allocation.",
                    )
                )

    def finish(self):
        # A worker's cases/stages are sequential. Different workers on the same
        # device can overlap, so their individual peaks require a combined budget.
        worker_peaks: dict[tuple, dict] = {}
        for row in self.stages.values():
            key = (row["operation"], row["device_index"], row["worker"], row["rank"])
            if (
                key not in worker_peaks
                or row["required_per_device_bytes"]
                > worker_peaks[key]["required_per_device_bytes"]
            ):
                worker_peaks[key] = row
        device_peaks: dict[tuple, list[dict]] = {}
        for (operation, device, _, _), row in worker_peaks.items():
            device_peaks.setdefault((operation, device), []).append(row)
        for (operation, index), rows in device_peaks.items():
            if index is None or not 0 <= index < len(self.node.devices):
                continue
            total = sum(row["required_per_device_bytes"] for row in rows)
            device = self.node.devices[index]
            largest = max(
                (
                    row["required_per_device_bytes"]
                    for row in self.stages.values()
                    if row["operation"] == operation
                    and row["device_index"] == index
                    and not row["budget_only"]
                ),
                default=0,
            )
            status = "blocked"
            if largest > device.total_bytes:
                message = f"{operation}: a native participant requires {largest} known bytes on device {index}, exceeding its capacity {device.total_bytes}."
            elif largest > device.free_bytes:
                message = f"{operation}: a native participant requires {largest} known bytes on device {index}, but currently only {device.free_bytes} bytes are free."
            elif total > device.free_bytes:
                status = "unknown"
                message = f"Overlapping worker peaks or requested pool budgets could use {total} known bytes on device {index}, with {device.free_bytes} free; simultaneous peaks and auto-sized pool allocations are not established."
            else:
                continue
            self.findings.append(AssessmentFinding(operation, status, message))

        host_rows = []
        operations = {key[0] for key in self.host} | {
            key[0] for key in self.unknown_host
        }
        for operation in sorted(operations):
            total = sum(
                value for key, value in self.host.items() if key[0] == operation
            )
            incomplete = any(key[0] == operation for key in self.unknown_host)
            host_rows.append(
                dict(
                    operation=operation,
                    required_host_bytes=total,
                    incomplete=incomplete,
                )
            )
            if incomplete:
                self.findings.append(
                    AssessmentFinding(
                        operation,
                        "unknown",
                        "Private host loading/temporary allocations are not fully described.",
                    )
                )
            if (
                self.node.available_memory_bytes is not None
                and total > self.node.available_memory_bytes
            ):
                self.findings.append(
                    AssessmentFinding(
                        operation,
                        "blocked"
                        if max(
                            (
                                value
                                for key, value in self.required_host.items()
                                if key[0] == operation
                            ),
                            default=0,
                        )
                        > self.node.available_memory_bytes
                        else "unknown",
                        f"Concurrent participant peak budget is {total} known host bytes, with {self.node.available_memory_bytes} available; independent peaks need not coincide.",
                    )
                )
        return (
            tuple(self.stages.values()),
            tuple(host_rows),
            tuple(dict.fromkeys(self.findings)),
        )
