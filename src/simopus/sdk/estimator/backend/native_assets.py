"""The assets of the native segment operation, not progress.

They hold the facts of the stored runs, the capture profile of the server and the
optional analytic model. Cost formulas remain owned by the existing SDK readers.
"""

from __future__ import annotations

from simopus.sdk.contracts.runtime.decode import DecodeExecutionProfile
from simopus.sdk.estimator.operations.compute.segment.analytic import (
    NativeSegmentAnalyticModel,
)
from simopus.sdk.contracts.database import DatabaseMode


from simopus.sdk.estimator.operations.compute.segment.assets import (
    NativeSegmentAssets,
    NativeSegmentAssetsError,
    NativeSegmentSourcePolicy,
    require_native_assets,
)
from simopus.sdk.perfdb.dspark import GOLDEN_LAW, source_facts


def load_native_segment_assets(
    database,
    *,
    execution_profile,
    tp_size,
    analytic_model=None,
    source_work_policy=None,
    repeated_points="latest",
):
    """Load what prices the worker segments of ``tp_size`` on ``database``, and optional FIT.

    execution_profile is the capture profile of the server: its captured graph sizes
    and whether a batch pads to one choose the graph a decode batch replays. The
    acceptance law and the CPU-mirror fact are those of the runs of ``tp_size`` that
    hold rows.
    HYBRID or SOL and the matching source model are required to opt into the analytic
    model; ``analytic_model`` is the parameter document of that model, which takes its
    hardware rates from the description of the GPU of ``database``. In SOL no row is
    read: the model prices every segment and the source policy holds what it prices.
    ``repeated_points`` says how a point several runs measured is answered: by the
    run that ended last (``"latest"``) or by the mean of the runs (``"mean"``).

    Example:
        ``load_native_segment_assets(database, execution_profile=profile, tp_size=2,
        repeated_points="mean")``

    Raises:
        PerfDataNotAvailableError: no row of ``tp_size`` is read, and the mode is not
            SOL with an analytic model.
        NativeSegmentAssetsError: any other input the assets cannot be loaded from.
    """
    from simopus.sdk.perfdb.dspark_segment import SOURCE_WORK_POLICY

    require_native_assets(
        type(execution_profile) is DecodeExecutionProfile and type(tp_size) is int,
        "native segments require a typed capture profile and an integer TP size",
        code="invalid_execution_profile",
    )
    require_native_assets(
        repeated_points in ("latest", "mean"),
        "repeated_points is latest or mean",
        code="invalid_execution_profile",
    )
    try:
        if analytic_model is not None and database.default_mode == DatabaseMode.SOL:
            # The model prices the forwards of the golden law and needs no sequence
            # lengths on the CPU.
            facts = dict(golden_law=GOLDEN_LAW, reference_needs_cpu_seq_lens=False)
        else:
            facts = source_facts(database, tp_size)
        policy = NativeSegmentSourcePolicy(
            tp_size=tp_size, gpu_sku=database.system, **facts
        )
        require_native_assets(
            source_work_policy is None
            or type(source_work_policy) is str
            and source_work_policy == SOURCE_WORK_POLICY
            and policy.golden_law == GOLDEN_LAW
            and policy.tp_size in (2, 4),
            "native source work requires its versioned policy and runs of the golden law",
            code="invalid_execution_profile",
        )
        model = None
        if analytic_model is not None:
            model = NativeSegmentAnalyticModel.from_dict(
                analytic_model, database.system_spec
            )
            require_native_assets(
                database.default_mode != DatabaseMode.SILICON
                and model.tp_size == policy.tp_size,
                "analytic costs require explicit HYBRID or SOL and matching native source topology",
                code="incompatible_runtime",
            )
        result = object.__new__(NativeSegmentAssets)
        for key, value in dict(
            source_policy=policy,
            capture_profile=execution_profile,
            analytic_model=model,
            source_work_policy=source_work_policy,
            _repeated_points=repeated_points,
            _database_key=database.cache_key(),
        ).items():
            object.__setattr__(result, key, value)
        result.validate_database(database)
        return result
    except NativeSegmentAssetsError:
        raise
    except (ValueError, KeyError, TypeError) as error:
        raise NativeSegmentAssetsError(
            "invalid_execution_profile", str(error)
        ) from error
