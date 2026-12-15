"""Base backend for agg/disagg scheduling."""

from __future__ import annotations

from typing import TYPE_CHECKING

from simopus.sdk.perfdb.database import PerfDB

if TYPE_CHECKING:
    from simopus.sdk.estimator.backend.runtime_config import StaticRuntimeConfig
    from simopus.sdk.estimator.disagg.runtime_config import DisaggRuntimeConfig
    from simopus.sdk.estimator.disagg.summary import DisaggStaticRunSummary
    from simopus.sdk.estimator.disagg.transient import (
        DisaggTransientRuntimeConfig,
        DisaggTransientTTFTSummary,
    )
    from simopus.sdk.estimator.backend.summary import StaticRunSummary
    from simopus.sdk.estimator.models.base import BaseModel


class BaseBackend:
    """
    Framework-specific binding from a :class:`~simopus.sdk.estimator.models.base.BaseModel`
    to a :class:`~simopus.sdk.perfdb.database.PerfDB`.

    Subclasses implement :meth:`run_static` for colocated static modes and may implement
    :meth:`run_static_disagg` for prefill/decode-separated static prediction with rate matching.
    """

    name: str = "base"

    def __init__(self, database: PerfDB) -> None:
        self.database = database

    def run_static(
        self,
        model: BaseModel,
        *,
        mode: str,
        runtime: StaticRuntimeConfig,
    ) -> StaticRunSummary:
        raise NotImplementedError

    def run_agg(self, model: BaseModel, **kwargs) -> dict:
        raise NotImplementedError

    def run_static_disagg(
        self,
        prefill_model: BaseModel,
        decode_model: BaseModel,
        *,
        runtime: DisaggRuntimeConfig,
    ) -> DisaggStaticRunSummary:
        """
        Static disaggregated prediction: independent prefill vs decode workers, then merge.

        Typical implementations run phase-specific latency estimates (e.g. prefill wall and
        full decode-sequence wall) and compose an :class:`~simopus.sdk.estimator.disagg.summary.DisaggStaticRunSummary`
        via rate matching. Unsupported backends should keep the default ``NotImplementedError``.
        """
        raise NotImplementedError

    def run_transient_disagg_ttft(
        self,
        prefill_model: BaseModel,
        decode_model: BaseModel,
        *,
        runtime: DisaggRuntimeConfig,
        transient: DisaggTransientRuntimeConfig,
    ) -> DisaggTransientTTFTSummary:
        """Transient request-timeline prediction; unsupported backends may omit it."""
        raise NotImplementedError
