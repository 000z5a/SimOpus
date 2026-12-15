"""Typed source/capture assets bound to the native segment operation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from simopus.schema import SimOpusError
from simopus.sdk.contracts.database import DatabaseMode
from simopus.sdk.contracts.runtime.decode import DecodeExecutionProfile

if TYPE_CHECKING:
    from simopus.sdk.estimator.operations.compute.segment.analytic import (
        NativeSegmentAnalyticModel,
    )


class NativeSegmentAssetsError(SimOpusError, ValueError):
    """Stable source/data error usable without a Simulator dependency."""

    code = "invalid_execution_profile"

    def __init__(self, code, message, **details):
        super().__init__(message, details=details)
        self.code = code


def require_native_assets(
    condition, message, *, code="provider_initialization_failed", **details
):
    if not condition:
        raise NativeSegmentAssetsError(code, message, **details)


@dataclass(frozen=True, slots=True)
class NativeSegmentSourcePolicy:
    """The TP size, the GPU, the acceptance law and the CPU-mirror fact of the rows a projection is priced on.

    Example:
        ``NativeSegmentSourcePolicy(tp_size=2, gpu_sku="mi355x",
        golden_law="dspark_match_expected_351_v1", reference_needs_cpu_seq_lens=False)``
    """

    tp_size: int
    gpu_sku: str
    golden_law: str | None
    reference_needs_cpu_seq_lens: bool | None


@dataclass(frozen=True, init=False)
class NativeSegmentAssets:
    """The facts of the stored runs, the capture profile and opted-in cost assets.

    Construct with load_native_segment_assets. This is a narrow initialization
    input to the existing UMD facade, never an operation-options container.
    """

    source_policy: NativeSegmentSourcePolicy
    capture_profile: DecodeExecutionProfile
    analytic_model: NativeSegmentAnalyticModel | None = None
    source_work_policy: str | None = None
    # How the process selected a point several runs measured to be answered.
    _repeated_points: str
    _database_key: tuple

    def __init__(self):
        raise TypeError("Use load_native_segment_assets to load native segment assets")

    def validate_database(self, database):
        if self._database_key != database.cache_key() or (
            self.source_policy.gpu_sku
            != (database.system_spec.gpu_sku or database.system)
            or self.analytic_model is not None
            and database.default_mode == DatabaseMode.SILICON
        ):
            raise NativeSegmentAssetsError(
                "incompatible_runtime",
                "native segment assets differ from the initialized database",
            )

    def to_dict(self):
        return dict(
            capture_profile=self.capture_profile.to_dict(),
            source_work_policy=self.source_work_policy,
            analytic_model=None
            if self.analytic_model is None
            else self.analytic_model.to_dict(),
        )

    def bind_description(self, description):
        from dataclasses import replace
        from simopus.sdk.perfdb.dspark_segment import ARCHITECTURE, MODEL

        if (description.model, description.architecture, description.backend) != (
            MODEL,
            ARCHITECTURE,
            "sglang",
        ):
            raise NativeSegmentAssetsError(
                "unsupported_model",
                "native segment assets require the exact V4.1 SGLang family",
            )
        return replace(
            description, extra={**description.extra, "_native_segment_assets": self}
        )

    def _operation_kwargs(self):
        from simopus.sdk.perfdb.dspark_segment import OP

        return {
            OP: dict(
                analytic_model=self.analytic_model,
                repeated_points=self._repeated_points,
            )
        }
