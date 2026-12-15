"""Base model for LLM performance estimation."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from simopus.sdk.perfdb.database import PerfDB


class BaseModel:
    """
    Model-family pipeline bound to a :class:`~simopus.sdk.perfdb.database.PerfDB`.

    Subclasses compose :class:`~simopus.sdk.estimator.operations.base.Operation` queries
    and offer the estimates of their work.
    """

    def __init__(self, name: str, database: PerfDB):
        self.name = name
        self.database = database
