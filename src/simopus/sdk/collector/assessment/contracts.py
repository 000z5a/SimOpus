"""Observed resources and explicitly scoped collection requirements."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal


@dataclass(frozen=True, slots=True)
class NodeDevice:
    """One device in the collector process's actual visible-device order."""

    name: str
    total_bytes: int
    free_bytes: int


@dataclass(frozen=True, slots=True)
class NodeResources:
    """A resource snapshot, not a reservation or proof of exclusive use."""

    devices: tuple[NodeDevice, ...] = ()
    cpu_count: float | None = (
        None  # Effective CPU-equivalents, including fractional quotas.
    )
    available_memory_bytes: int | None = None
    framework_version: str | None = None
    hip_version: str | None = None
    error: str | None = None
    runtime_missing: bool = False


@dataclass(frozen=True, slots=True)
class MemoryRequirement:
    """A necessary allocation at one execution stage, not an OOM forecast.

    Native storage and extra collection storage coexist at this stage. Stages
    run sequentially: their requirements are compared separately, never summed.
    Missing workspace, padding and Graph allocations must remain in ``unknown``.
    ``host_bytes`` is known private host storage per participant at this stage;
    ``None`` means undescribed, not zero. ``rank`` selects a participant in the
    executor's device order; ``None`` applies the description to each participant.
    ``budget_only`` marks a requested pool/cap rather than a necessary physical
    allocation; exceeding available memory is advisory for those budgets.
    """

    stage: str
    native_bytes: int
    collector_bytes: int
    basis: str
    unknown: tuple[str, ...] = ()
    host_bytes: int | None = None
    rank: int | None = None
    budget_only: bool = False

    def __post_init__(self):
        if type(self.budget_only) is not bool:
            raise ValueError("budget_only must be a boolean")
        if any(
            type(v) is not int or v < 0
            for v in (self.native_bytes, self.collector_bytes)
        ):
            raise ValueError("memory requirements must be nonnegative integer bytes")
        for name in ("host_bytes", "rank"):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError(f"{name} must be a nonnegative integer or None")


@dataclass(frozen=True, slots=True)
class AssessmentFinding:
    """One assessed condition and its explanation or concrete next action."""

    area: str
    status: Literal["ok", "blocked", "unknown"]
    message: str


@dataclass(frozen=True, slots=True)
class CollectAssessment:
    """Static feasibility with independently visible blockers and unknowns.

    ``collections`` lists the Collections the work is routed to, in the order a
    collection runs them: each names how many run points it executes.
    """

    findings: tuple[AssessmentFinding, ...]
    node: NodeResources
    memory: tuple[dict, ...] = ()
    host_memory: tuple[dict, ...] = ()
    collections: tuple[dict, ...] = ()

    @property
    def status(self) -> str:
        if any(f.status == "blocked" for f in self.findings):
            return "blocked"
        if any(f.status == "unknown" for f in self.findings):
            return "incomplete"
        return "no_known_blocker"

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            **asdict(self),
            "scope": "static collection assessment; no weights loaded or measurements written",
            "limitations": [
                "Device availability is a snapshot, not a reservation or an idleness proof.",
                "Allocation lower bounds do not establish loading, Graph capture or timing correctness.",
            ],
        }
