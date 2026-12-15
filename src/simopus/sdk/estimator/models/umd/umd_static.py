"""UMD-driven static latency estimator.

Stage (D) of the UMD flow (``docs/developer/architecture/umd.md`` sections 5.3 and 9): bind the
:class:`ModelDescription` op graph at one runtime point, query the PerfDB with the existing
op classes, and compose prefill / decode latency.

The composition engine is the sole static prediction path: it preserves the declared op set,
concrete shapes, and deterministic floating-point accumulation order.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Mapping, Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any

from simopus.sdk.contracts.runtime.parallelism import resolve_sglang_parallel_layout
from simopus.schema import SchemaValidationError
from simopus.sdk.contracts.runtime.decode import (
    DecodeBatchShape,
    DecodeExecutionProfile,
    InvalidDecodeExecutionProfileError,
)
from simopus.sdk.contracts.runtime.contract import (
    require_optional_string,
    require_positive_int,
)
from simopus.sdk.estimator.models.umd.context_range import warn_context_range
from simopus.sdk.estimator.operations.compute.fused_moe import FusedMoe
from simopus.sdk.estimator.operations.compute.gemm import GEMM
from simopus.sdk.estimator.operations.execution import (
    phase_query_active,
    recorded_execution_modes,
)
from simopus.sdk.estimator.operations.fallback_summary import summarize_query_fallbacks
from simopus.sdk.perfdb.dispatch import prediction_dispatch_scope
from simopus.sdk.estimator.models.umd.expr import NonIntegralShapeError
from simopus.sdk.estimator.results.recorder import (
    PredictionEvidenceRecorder,
    capture_prediction_evidence,
    prediction_step,
)
from simopus.sdk.contracts.runtime.extend import (
    _require_int,
    ExtendBatchShape,
    ExtendExecutionProfile,
    ExtendRequestShape,
    InvalidExecutionProfileError,
    PrefixPredictionNotSupportedError,
    RaggedExtendReduction,
    bind_extend_runtime,
    calibration_for_profile,
    reduce_extend_batch,
    require_positive_scale,
    require_prefix_prediction_supported,
)
from simopus.sdk.estimator.models.base import BaseModel
from simopus.sdk.estimator.models.model_config import resolve_model_config_path
from simopus.sdk.estimator.models.umd.composition import resolve_composition
from simopus.sdk.estimator.models.umd.description import (
    ModelDescription,
    bind_runtime_point,
    build_model_description,
    family_spec,
)
from simopus.sdk.estimator.models.umd.executor import evaluate_phase_composition
from simopus.sdk.estimator.results.prediction import (
    CalibrationProvenance,
    DatabaseProvenance,
    NodeEvidence,
    PredictionResult,
    SamplingInfo,
    annotate_composition,
)
from simopus.sdk.perfdb.database import PerfDB
from simopus.sdk.perfdb.files import PerfTableReadError
from simopus.sdk.contracts.runtime.defaults import (
    DEFAULT_DECODE_EXEC_MODE,
    DEFAULT_DECODE_MOE_DISTRIBUTION,
    DEFAULT_EXEC_MODE,
    DEFAULT_PREFILL_EXEC_MODE,
)

logger = logging.getLogger(__name__)


def _coerce_execution_profile(
    value: ExtendExecutionProfile | Mapping[str, Any] | None,
    *,
    exec_mode: str,
) -> ExtendExecutionProfile | None:
    if value is None:
        return None
    profile = (
        value
        if isinstance(value, ExtendExecutionProfile)
        else _parse_execution_profile(value)
    )
    try:
        profile.validate_for_exec_mode(exec_mode)
    except ValueError as exc:
        raise InvalidExecutionProfileError(
            str(exc),
            details={
                "exec_mode": exec_mode,
                "execution_profile": profile.to_dict(),
            },
        ) from exc
    return profile


def _parse_execution_profile(value: Mapping[str, Any]) -> ExtendExecutionProfile:
    try:
        return ExtendExecutionProfile.from_dict(value)
    except ValueError as exc:
        raise InvalidExecutionProfileError(str(exc)) from exc


def _layout_point(work: Mapping[str, Any]) -> dict[str, Any]:
    """Name the placement and precision of one call as runtime variables."""
    return {
        "tp": int(work["tp_size"]),
        "ep": int(work["moe_ep_size"]),
        "moe_tp_size": work["moe_tp_size"],
        "pp": int(work["pp_size"]),
        "attention_dp_size": int(work["attention_dp_size"]),
        "exec_mode": work["exec_mode"],
        "attn_dtype": work["attn_dtype"],
        "kv_cache_dtype": work["kv_cache_dtype"],
        "moe_distribution": work["moe_distribution"],
    }


def _prefill_point(work: Mapping[str, Any]) -> dict[str, Any]:
    """Name one extend forward as runtime variables.

    A call that describes a uniform batch leaves out the ragged and profile values; they
    take the values of a uniform batch without an execution profile.
    """
    batch_size = work["batch_size"]
    extend_len = work["extend_len"]
    prefix_len = work["prefix_len"]
    total_extend_tokens = work["total_extend_tokens"]
    max_extend_len = work.get("max_extend_len")
    max_prefix_len = work.get("max_prefix_len")
    return {
        "B": int(batch_size),
        "E": extend_len,
        "P": prefix_len,
        "T": (
            batch_size * extend_len
            if total_extend_tokens is None
            else total_extend_tokens
        ),
        "seq_imbalance_correction_scale": work["seq_imbalance_correction_scale"],
        "use_ragged_mla": work.get("use_ragged_mla", False),
        "use_prefix_extend_calibration": work.get(
            "use_prefix_extend_calibration", False
        ),
        "ragged_forward_mode": work.get("ragged_forward_mode", "EXTEND"),
        "ragged_request_shape_json": work.get("ragged_request_shape_json", "{}"),
        "prefix_total_tokens": int(work.get("prefix_total_tokens", 0)),
        "max_extend_len": extend_len if max_extend_len is None else int(max_extend_len),
        "max_prefix_len": prefix_len if max_prefix_len is None else int(max_prefix_len),
        "execution_profile_json": work.get("execution_profile_json", ""),
        **_layout_point(work),
    }


def _decode_prefix_lens(isl: int, osl: int, mean_acceptance: float | None) -> list[int]:
    """Return the tokens of a request before each decode step of its sequence.

    The prefill gives the first output token. A step then accepts one token, or
    ``mean_acceptance`` tokens on average: the whole number below the mean or the one
    above it, the upper one in the share of the steps that gives the mean. The last step
    may accept more than the sequence still needs.

    Example:
        ``_decode_prefix_lens(100, 9, 2.5)`` -> ``[100, 102, 105, 107]``
    """
    mean = Fraction(str(1 if mean_acceptance is None else mean_acceptance))
    steps = math.ceil(max(osl - 1, 0) / mean)
    return [int(isl + math.floor(step * mean)) for step in range(steps)]


class _CompositionOpGraphEngine:
    """Family-neutral executor for an op graph's declarative compositions."""

    def __init__(
        self, database: PerfDB, model_desc: ModelDescription, native_segment_assets
    ) -> None:
        self.database = database
        self.desc = model_desc
        self.native_segment_assets = native_segment_assets

    def phase_ms(self, phase: str, point: Mapping[str, Any]) -> float:
        """Bind one runtime point and evaluate the composition of ``phase``."""
        graph = self.desc.op_graph
        nodes = graph.prefill if phase == "prefill" else graph.decode
        composition = (
            graph.prefill_composition
            if phase == "prefill"
            else graph.decode_composition
        )
        options = {}
        assets = self.native_segment_assets
        if assets is not None:
            # The family names the work of the point from the assets, and the cost
            # of a segment takes their options, as for a prepared forward.
            point = {**point, "native_segment_assets": assets}
            options["operation_kwargs"] = assets._operation_kwargs()
        env = bind_runtime_point(self.desc, point)
        return float(
            evaluate_phase_composition(
                self.database,
                nodes,
                composition,
                phase=phase,
                env=env,
                layer_repeat=graph.layer_repeat,
                **options,
            )
        )


class UMDStaticModel(BaseModel):
    """UMD-driven static latency model (family template + HF geometry).

    Facade that dispatches to the family engine resolved from the
    :class:`ModelDescription`: a generic op-graph engine or a family phase engine that binds
    additional runtime axes and evaluates the graph's declared composition. The facade owns
    the family-neutral ``estimate_*`` signatures and names each call as one runtime point;
    an engine evaluates a phase at that point.
    """

    def __init__(
        self,
        database: PerfDB,
        model_desc: ModelDescription,
        *,
        calibration: CalibrationProvenance | None = None,
        native_segment_assets=None,
        model_config_path: Path | None = None,
    ) -> None:
        if model_desc.extra.get("modeled_scope") in {"module", "module_composition"}:
            raise ValueError(
                "a module-only graph cannot represent complete model-forward cost"
            )
        super().__init__(
            str(model_desc.geometry.get("name", model_desc.model)), database
        )
        self.desc = model_desc
        self.calibration = calibration
        self.model_config_path = model_config_path
        self._native_segment_assets = native_segment_assets
        if native_segment_assets is not None:
            from simopus.sdk.estimator.operations.compute.segment.assets import (
                NativeSegmentAssets,
            )

            if type(native_segment_assets) is not NativeSegmentAssets:
                raise TypeError(
                    "native_segment_assets must come from the SDK asset loader"
                )
            native_segment_assets.bind_description(model_desc)
            native_segment_assets.validate_database(database)
        phase_model_builder = family_spec(model_desc.family).build_phase_model
        if phase_model_builder is not None:
            self._engine: Any = phase_model_builder(
                database, model_desc.geometry, model_desc.op_graph
            )
        elif model_desc.op_graph is not None:
            self._engine = _CompositionOpGraphEngine(
                database, model_desc, native_segment_assets
            )
        else:  # guarded by build_model_description / register_family
            raise ValueError(
                f"ModelDescription for {model_desc.model!r} has no op_graph and family "
                f"{model_desc.family!r} has no phase model builder"
            )

    @property
    def native_segment_assets(self):
        """Return this model's verified assets, or None for an ordinary model.

        Adapters can reuse the exact initialized pair without inspecting its
        storage or constructing a second set of assets.
        """
        return self._native_segment_assets

    def _phase_ms(self, work: str, kwargs: Mapping[str, Any]) -> float:
        """Evaluate one extend forward, one decode forward or a decode sequence."""
        if work == "extend_forward":
            return self._engine.phase_ms("prefill", _prefill_point(kwargs))
        batch_size = int(kwargs["batch_size"])
        layout = _layout_point(kwargs)
        if work == "decode_forward":
            return self._engine.phase_ms(
                "decode",
                {"B": batch_size, "G": int(kwargs["prefix_len"]), **layout},
            )
        total = 0.0
        for step, prefix_len in enumerate(
            _decode_prefix_lens(kwargs["isl"], kwargs["osl"], kwargs["mean_acceptance"])
        ):
            with prediction_step(step):
                total += self._engine.phase_ms(
                    "decode", {"B": batch_size, "G": prefix_len, **layout}
                )
        return total

    def _unnamed_exec_mode(self, phase: str) -> str | None:
        """Return the execution mode of a forward of ``phase`` that names none.

        ``None`` leaves the mode to the binding, which takes the one of the model: the
        default of its family, or the ``simopus.exec_mode`` of its configuration in a
        family that reads that key. A collection made before execution modes were
        recorded stored the GEMM and fused-MoE rows of both phases without a mode, and
        that one mode prices both phases from them. Runs whose rows of these two kinds
        all record their mode measured each phase in its own mode: there a forward of a
        model whose graph prices such a node takes the mode that a static estimation
        uses for its phase by default. The phase query of an estimation keeps the mode
        of the model: its runtime record names the modes.

        Example:
            a DeepSeek-R1 model on runs of ``gemm`` rows of ``eager`` and ``cuda_graph``:
            ``"prefill"`` -> ``"eager"``, ``"decode"`` -> ``"cuda_graph"``; with one row
            without a recorded mode among them: ``None``
        """
        if (
            phase_query_active()
            or not self._prices_nodes_without_a_mode()
            or not self._rows_record_their_mode()
        ):
            return None
        return (
            DEFAULT_PREFILL_EXEC_MODE
            if phase == "prefill"
            else DEFAULT_DECODE_EXEC_MODE
        )

    def _prices_nodes_without_a_mode(self) -> bool:
        """Whether the graph holds a GEMM or fused-MoE node that names no execution mode.

        A node names its mode by holding ``exec_mode`` in its shape.
        """
        graph = self.desc.op_graph
        return graph is not None and any(
            node.op in {"gemm", "fused_moe"} and "exec_mode" not in node.shape
            for node in (*graph.prefill, *graph.decode)
        )

    def _rows_record_their_mode(self) -> bool:
        """Whether the runs hold GEMM or fused-MoE rows and each records its mode.

        The rows are those the handle reads now: none while its mode is ``SOL``, when
        the two tables are empty. A table that cannot be loaded says nothing of its
        rows, in every database mode, so the answer is no. The operations keep their
        tables per set of runs, so the look costs two lookups.
        """
        modes: set[str | None] = set()
        for operation in (GEMM, FusedMoe):
            try:
                table = operation._loaded_table(self.database)
            except Exception:
                # The look must not fail a forward that priced before: the lookup that
                # needs the table reports what is wrong with it. A model on no PerfDB
                # has no table.
                return False
            if isinstance(table, PerfTableReadError):
                # ``HYBRID`` estimates the lookups of such a table: its rows are not
                # known to record their mode.
                return False
            modes |= recorded_execution_modes(table)
        return bool(modes) and None not in modes

    def _ragged_exec_mode(
        self, exec_mode: str | None, profile: ExtendExecutionProfile | None
    ) -> str | None:
        """Return the execution mode a ragged prefill with a profile is checked and run in.

        It is the mode the call names. Where a forward that names none takes the mode of
        its phase, a call with an execution profile takes the mode the profile describes,
        so that the profile, the calibration and the forward are of one mode. ``None``
        leaves the mode to the forward: the call gives no profile, or the runs keep the
        mode of the model.

        Example:
            no mode named, runs whose rows all record their mode, the profile of a graph
            prefill -> ``"cuda_graph"``; the same on runs with a row without a mode ->
            ``None``
        """
        if exec_mode is not None or profile is None:
            return exec_mode
        if self._unnamed_exec_mode("prefill") is None:
            return None
        return "eager" if profile.prefill_graph_backend == "disabled" else "cuda_graph"

    def _call_engine(self, work: str, **kwargs: Any) -> float:
        if kwargs.get("exec_mode") is None:
            kwargs["exec_mode"] = self._unnamed_exec_mode(
                "prefill" if work == "extend_forward" else "decode"
            )
        kwargs = self._normalize_engine_kwargs(kwargs)
        if work == "decode_sequence":
            parts = (kwargs["isl"], kwargs["osl"])
        elif work == "decode_forward":
            parts = (kwargs["prefix_len"], 1)
        else:
            parts = (kwargs["prefix_len"], kwargs["extend_len"])
        if all(type(value) is int for value in parts):
            warn_context_range(self.desc, sum(parts))
        with summarize_query_fallbacks(), prediction_dispatch_scope():
            try:
                return float(self._phase_ms(work, kwargs))
            except NonIntegralShapeError as exc:
                tp = kwargs.get("tp_size", 1)
                heads = next(
                    (
                        self.desc.geometry[name]
                        for name in ("num_mla_heads", "n_heads", "num_attention_heads")
                        if name in self.desc.geometry
                    ),
                    None,
                )
                if type(heads) is int and type(tp) is int and tp > 0 and heads % tp:
                    raise NonIntegralShapeError(
                        f"{self.desc.model}: TP={tp} cannot evenly shard {heads} attention "
                        "heads (not integer-divisible). Choose a TP size that divides "
                        "the attention-head count; rounding the head count changes the model.",
                        details={
                            **exc.details,
                            "model": self.desc.model,
                            "attention_heads": heads,
                            "tp_size": tp,
                        },
                    ) from None
                raise

    def _prepare_forward_work(
        self,
        *,
        forward_mode: str,
        requests: Sequence[ExtendRequestShape],
        execution_profile: ExtendExecutionProfile | DecodeExecutionProfile,
        runtime: Mapping[str, Any],
    ):
        """Execute one family-qualified prepared graph, in milliseconds.

        This optional path neither widens legacy forward APIs nor establishes
        measured support. Exact source/profile artifacts and rows remain mandatory.
        """
        prepare = family_spec(self.desc.family).prepare_forward
        if prepare is None:
            raise NotImplementedError(
                f"prepared-forward prediction is not implemented for family {self.desc.family!r}"
            )
        if forward_mode not in {"EXTEND", "DECODE"}:
            raise ValueError("prepared forward initially requires EXTEND or DECODE")
        if (
            not isinstance(requests, Sequence)
            or not requests
            or any(type(request) is not ExtendRequestShape for request in requests)
        ):
            raise TypeError(
                "prepared forward requires ordered ExtendRequestShape objects"
            )
        if not isinstance(
            execution_profile, (ExtendExecutionProfile, DecodeExecutionProfile)
        ):
            raise TypeError("prepared forward requires a typed execution profile")
        if not isinstance(runtime, Mapping) or any(
            type(key) is not str for key in runtime
        ):
            raise TypeError("prepared runtime must be a mapping with string keys")
        description = self.desc
        assets = getattr(self, "_native_segment_assets", None)
        if assets is not None:
            if "native_segment_stage" not in runtime:
                raise ValueError(
                    "native segment assets require an explicit native_segment_stage"
                )
            description = assets.bind_description(description)
        prepared, point = prepare(
            description, forward_mode, tuple(requests), execution_profile, dict(runtime)
        )
        if (
            prepared.model,
            prepared.family,
            prepared.architecture,
            prepared.backend,
        ) != (
            self.desc.model,
            self.desc.family,
            self.desc.architecture,
            self.desc.backend,
        ) or prepared.op_graph is None:
            raise ValueError(
                "prepared callback must preserve the bound model identity and declare a graph"
            )
        env = bind_runtime_point(prepared, point)
        graph = prepared.op_graph
        prefill = forward_mode == "EXTEND"
        nodes = graph.prefill if prefill else graph.decode
        if not nodes:
            raise ValueError(
                "prepared forward has no model work in the requested phase"
            )
        return (
            prepared,
            env,
            nodes,
            (graph.prefill_composition if prefill else graph.decode_composition),
            ("prefill" if prefill else "decode"),
        )

    def estimate_prepared_forward_ms(
        self,
        *,
        forward_mode: str,
        requests: Sequence[ExtendRequestShape],
        execution_profile: ExtendExecutionProfile | DecodeExecutionProfile,
        runtime: Mapping[str, Any],
    ) -> float:
        """Estimate the same family-prepared graph used by structured prediction."""
        prepared, env, nodes, composition, phase = self._prepare_forward_work(
            forward_mode=forward_mode,
            requests=requests,
            execution_profile=execution_profile,
            runtime=runtime,
        )
        with summarize_query_fallbacks():
            return float(
                evaluate_phase_composition(
                    self.database,
                    nodes,
                    composition,
                    phase=phase,
                    env=env,
                    layer_repeat=prepared.op_graph.layer_repeat,
                    **self._prepared_cost_options(prepared),
                )
            )

    def estimate_prepared_forward_result(
        self,
        *,
        forward_mode: str,
        requests: Sequence[ExtendRequestShape],
        execution_profile: ExtendExecutionProfile | DecodeExecutionProfile,
        runtime: Mapping[str, Any],
    ) -> PredictionResult:
        """Return evaluated work/query evidence without committing Simulator events.

        Preparation, shapes, source checks and arithmetic are identical to the
        numeric path. No scheduler state, clock or progress law is accepted.
        """
        prepared, env, nodes, composition, phase = self._prepare_forward_work(
            forward_mode=forward_mode,
            requests=requests,
            execution_profile=execution_profile,
            runtime=runtime,
        )
        runtime_input = dict(
            forward_mode=forward_mode,
            requests=[request.to_dict() for request in requests],
            execution_profile=execution_profile.to_dict(),
            runtime=dict(runtime),
        )
        assets = getattr(self, "_native_segment_assets", None)
        if assets is not None and "complete_dspark_worker_phase" in prepared.extra:
            runtime_input["native_segment_assets"] = assets.to_dict()
        with (
            summarize_query_fallbacks(),
            capture_prediction_evidence() as recorder,
            prediction_step(0),
        ):
            result = evaluate_phase_composition(
                self.database,
                nodes,
                composition,
                phase=phase,
                env=env,
                layer_repeat=prepared.op_graph.layer_repeat,
                **self._prepared_cost_options(prepared),
            )
        if recorder.dropped_queries:
            raise SchemaValidationError("prepared query escaped its UMD node context")
        evidence = tuple(NodeEvidence.from_dict(row) for row in recorder.nodes)
        resolved = resolve_composition(
            composition,
            env=env,
            layer_repeat=prepared.op_graph.layer_repeat,
        )
        annotated, _ = annotate_composition(resolved, evidence)
        work_scope = {}
        for key in (
            "modeled_scope",
            "complete_worker_partition",
            "unmodeled_worker_segments",
            "complete_dspark_worker_phase",
            "native_worker_phase",
            "token_progress_modeled",
        ):
            if key in prepared.extra:
                work_scope[key] = prepared.extra[key]
        return PredictionResult(
            operation="prefill" if phase == "prefill" else "decode_forward",
            model=prepared.model,
            architecture=prepared.architecture,
            family=prepared.family,
            backend=prepared.backend,
            runtime_input=runtime_input,
            runtime_resolved={
                **({"work_scope": work_scope} if work_scope else {}),
                **{
                    key: value
                    for key, value in env.items()
                    if key not in prepared.geometry or key in prepared.runtime_vars
                },
            },
            database=DatabaseProvenance.from_database(self.database),
            latency_ms=float(result),
            energy_mj=result.energy_mj,
            source=result.source,
            composition=annotated,
            nodes=evidence,
            sampling=SamplingInfo("single", 1, (0,)),
            calibration=None,
        )

    def _prepared_cost_options(self, prepared):
        assets = getattr(self, "_native_segment_assets", None)
        if assets is None or "complete_dspark_worker_phase" not in prepared.extra:
            return {}
        assets.validate_database(self.database)
        return {"operation_kwargs": assets._operation_kwargs()}

    def _normalize_engine_kwargs(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        """Resolve family defaults once for numeric and structured entry points."""
        kwargs = dict(kwargs)
        _require_int("batch_size", kwargs.get("batch_size", 1), minimum=1)
        if "prefix_len" in kwargs:
            _require_int("prefix_len", kwargs["prefix_len"], minimum=0)
        for name in ("tp_size", "pp_size", "moe_ep_size", "attention_dp_size"):
            require_positive_int(name, kwargs.get(name, 1))
        if kwargs.get("moe_tp_size") is not None:
            require_positive_int("moe_tp_size", kwargs["moe_tp_size"])
        for name in (
            "exec_mode",
            "attn_dtype",
            "kv_cache_dtype",
            "moe_distribution",
        ):
            require_optional_string(name, kwargs.get(name))
        layout = resolve_sglang_parallel_layout(
            attention_tp=kwargs.get("tp_size", 1),
            attention_dp_size=kwargs.get("attention_dp_size", 1),
            ep_size=kwargs.get("moe_ep_size", 1),
            moe_tp_override=kwargs.get("moe_tp_size"),
            pp_size=kwargs.get("pp_size", 1),
        )
        kwargs.update(
            moe_tp_size=layout.moe_tp_size, attention_dp_size=layout.attention_dp
        )
        runtime_point = {
            "exec_mode": kwargs.pop("exec_mode", None),
            "attn_dtype": kwargs.pop("attn_dtype", None),
            "kv_cache_dtype": kwargs.pop("kv_cache_dtype", None),
            "moe_distribution": kwargs.pop("moe_distribution", None),
            # Family runtime binding may select defaults by parallel slice
            # (DeepSeek decode routing does). Bind with the actual phase
            # parallelism instead of the binder's implicit tp=ep=1.
            "tp": kwargs.get("tp_size", 1),
            "ep": kwargs.get("moe_ep_size", 1),
            "moe_tp_size": kwargs.get("moe_tp_size"),
            "B": kwargs.get("batch_size", 1),
        }
        env = bind_runtime_point(self.desc, runtime_point)
        kwargs.update(
            exec_mode=str(env["exec_mode"]),
            attn_dtype=str(env["attn_dtype"]),
            kv_cache_dtype=str(env["kv_cache_dtype"]),
            moe_distribution=str(
                env.get("moe_distribution") or DEFAULT_DECODE_MOE_DISTRIBUTION
            ),
        )
        return kwargs

    def _uses_profiled_prefix_calibration(
        self,
        *,
        profile: ExtendExecutionProfile | None,
        total_prefix_tokens: int,
    ) -> bool:
        if profile is None or total_prefix_tokens <= 0:
            return False
        return (
            self.desc.geometry.get("prefix_extend_profile_policy", "calibrated")
            != "exact_rows"
        )

    def estimate_extend_forward_ms(
        self,
        *,
        batch_size: int,
        extend_len: int,
        prefix_len: int,
        total_extend_tokens: int | None = None,
        seq_imbalance_correction_scale: float = 1.0,
        use_ragged_mla: bool = False,
        use_prefix_extend_calibration: bool = False,
        ragged_forward_mode: str = "EXTEND",
        ragged_request_shape_json: str = "{}",
        prefix_total_tokens: int = 0,
        max_extend_len: int | None = None,
        max_prefix_len: int | None = None,
        execution_profile_json: str = "",
        tp_size: int = 1,
        pp_size: int = 1,
        moe_tp_size: int | None = None,
        moe_ep_size: int = 1,
        attention_dp_size: int = 1,
        exec_mode: str | None = None,
        attn_dtype: str | None = None,
        kv_cache_dtype: str | None = None,
        moe_distribution: str | None = None,
    ) -> float:
        """Estimate one prefix-aware prefill forward through the UMD interface."""
        extend_runtime = self._prepare_extend_runtime(
            batch_size=batch_size,
            extend_len=extend_len,
            prefix_len=prefix_len,
            total_extend_tokens=total_extend_tokens,
            seq_imbalance_correction_scale=seq_imbalance_correction_scale,
        )
        return self._call_engine(
            "extend_forward",
            batch_size=batch_size,
            extend_len=extend_runtime["E"],
            prefix_len=extend_runtime["P"],
            total_extend_tokens=extend_runtime["T"],
            seq_imbalance_correction_scale=extend_runtime[
                "seq_imbalance_correction_scale"
            ],
            use_ragged_mla=use_ragged_mla,
            use_prefix_extend_calibration=use_prefix_extend_calibration,
            ragged_forward_mode=ragged_forward_mode,
            ragged_request_shape_json=ragged_request_shape_json,
            prefix_total_tokens=prefix_total_tokens,
            max_extend_len=max_extend_len,
            max_prefix_len=max_prefix_len,
            execution_profile_json=execution_profile_json,
            tp_size=tp_size,
            pp_size=pp_size,
            moe_tp_size=moe_tp_size,
            moe_ep_size=moe_ep_size,
            attention_dp_size=attention_dp_size,
            exec_mode=exec_mode,
            attn_dtype=attn_dtype,
            kv_cache_dtype=kv_cache_dtype,
            moe_distribution=moe_distribution,
        )

    def _prepare_extend_runtime(
        self,
        *,
        batch_size: int,
        extend_len: int,
        prefix_len: int,
        total_extend_tokens: int | None = None,
        seq_imbalance_correction_scale: float = 1.0,
        seq_imbalance_correction_raw_scale: float | None = None,
        structured: bool = False,
    ) -> dict[str, Any]:
        extend_runtime = bind_extend_runtime(
            {
                "E": extend_len,
                "P": prefix_len,
                "T": (
                    (extend_len if structured else batch_size * extend_len)
                    if total_extend_tokens is None
                    else total_extend_tokens
                ),
                "seq_imbalance_correction_scale": (seq_imbalance_correction_scale),
            }
        )
        require_prefix_prediction_supported(
            extend_runtime["P"],
            supported=(
                self.desc.model in family_spec(self.desc.family).prefix_extend_models
            ),
            family=self.desc.family,
        )
        if structured:
            extend_runtime["seq_imbalance_correction_raw_scale"] = (
                require_positive_scale(
                    "seq_imbalance_correction_raw_scale",
                    extend_runtime["seq_imbalance_correction_scale"]
                    if seq_imbalance_correction_raw_scale is None
                    else seq_imbalance_correction_raw_scale,
                )
            )
            tokens = batch_size * extend_runtime["E"]
            if type(tokens) is not int or tokens < 1:
                raise ValueError("total_extend_tokens must be an integer >= 1")
            extend_runtime["T"] = tokens
        return extend_runtime

    def estimate_ragged_extend_forward_ms(
        self,
        *,
        forward_mode: str,
        requests: Sequence[ExtendRequestShape],
        execution_metadata: dict[str, Any] | None = None,
        execution_profile: ExtendExecutionProfile | Mapping[str, Any] | None = None,
        tp_size: int = 1,
        pp_size: int = 1,
        moe_tp_size: int | None = None,
        moe_ep_size: int = 1,
        attention_dp_size: int = 1,
        exec_mode: str | None = None,
        attn_dtype: str | None = None,
        kv_cache_dtype: str | None = None,
        moe_distribution: str | None = None,
    ) -> float:
        """Estimate one ordered ragged EXTEND/MIXED batch."""
        reduction, profile, resolved_mode = self._prepare_ragged_extend(
            forward_mode=forward_mode,
            requests=requests,
            execution_metadata=execution_metadata,
            execution_profile=execution_profile,
            exec_mode=exec_mode,
        )
        return self._execute_ragged_extend(
            reduction=reduction,
            profile=profile,
            tp_size=tp_size,
            pp_size=pp_size,
            moe_tp_size=moe_tp_size,
            moe_ep_size=moe_ep_size,
            attention_dp_size=attention_dp_size,
            exec_mode=resolved_mode,
            attn_dtype=attn_dtype,
            kv_cache_dtype=kv_cache_dtype,
            moe_distribution=moe_distribution,
        )

    def _prepare_ragged_extend(
        self,
        *,
        forward_mode: str,
        requests: Sequence[ExtendRequestShape],
        execution_metadata: dict[str, Any] | None,
        execution_profile: ExtendExecutionProfile | Mapping[str, Any] | None,
        exec_mode: str | None,
    ) -> tuple[RaggedExtendReduction, ExtendExecutionProfile | None, str | None]:
        """Reduce the batch, check the profile and name the mode the forward runs in."""
        if self.desc.model not in family_spec(self.desc.family).prefix_extend_models:
            raise PrefixPredictionNotSupportedError(
                "ragged extend prediction is not implemented for model "
                f"{self.desc.model}",
                details={"model": self.desc.model, "family": self.desc.family},
            )
        reduction = reduce_extend_batch(
            ExtendBatchShape(
                forward_mode=forward_mode,
                requests=tuple(requests),
                execution_metadata=execution_metadata,
            ),
        )
        profile = (
            execution_profile
            if execution_profile is None
            or isinstance(execution_profile, ExtendExecutionProfile)
            else _parse_execution_profile(execution_profile)
        )
        exec_mode = self._ragged_exec_mode(exec_mode, profile)
        profile = _coerce_execution_profile(
            profile, exec_mode=str(exec_mode or DEFAULT_EXEC_MODE)
        )
        return reduction, profile, exec_mode

    def _execute_ragged_extend(
        self,
        *,
        reduction: RaggedExtendReduction,
        profile: ExtendExecutionProfile | None,
        tp_size: int,
        pp_size: int,
        moe_tp_size: int | None,
        moe_ep_size: int,
        attention_dp_size: int,
        exec_mode: str | None,
        attn_dtype: str | None,
        kv_cache_dtype: str | None,
        moe_distribution: str | None,
    ) -> float:
        summary = reduction.summary
        use_exact_ragged = not reduction.homogeneous
        use_prefix_extend_calibration = self._uses_profiled_prefix_calibration(
            profile=profile,
            total_prefix_tokens=summary.total_prefix_tokens,
        )
        if (
            profile is not None
            and summary.total_prefix_tokens == 0
            and self.desc.geometry.get("prefix_extend_profile_policy", "calibrated")
            != "exact_rows"
        ):
            # Cold forwards opt in only through an exact realization profile
            # whose measured domain explicitly includes zero prefix tokens.
            key = (
                f"tp={tp_size},ep={moe_ep_size},pp={pp_size},"
                f"exec_mode={exec_mode or DEFAULT_EXEC_MODE}"
            )
            calibration = calibration_for_profile(
                self.desc.geometry.get("prefix_extend_runtime_calibrations", {}),
                key,
                profile,
            )
            domain = None if calibration is None else calibration.get("domain")
            use_prefix_extend_calibration = (
                calibration is not None
                and isinstance(domain, Mapping)
                and domain.get("min_total_prefix_tokens") == 0
                and calibration.get("component_model")
                in {
                    "whole_forward_anchor_plus_exact_mla_delta_v1",
                    "whole_forward_residual_axis_plus_mla_range_v1",
                }
            )
        request_shape_json = json.dumps(
            reduction.batch.to_dict(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        extend_runtime = self._prepare_extend_runtime(
            batch_size=summary.batch_size,
            extend_len=summary.representative_extend_len,
            prefix_len=summary.representative_prefix_len,
            total_extend_tokens=reduction.token_count,
            seq_imbalance_correction_scale=(
                1.0 if use_exact_ragged else reduction.mla_correction_scale
            ),
        )
        return self._call_engine(
            "extend_forward",
            batch_size=summary.batch_size,
            extend_len=extend_runtime["E"],
            prefix_len=extend_runtime["P"],
            total_extend_tokens=extend_runtime["T"],
            seq_imbalance_correction_scale=extend_runtime[
                "seq_imbalance_correction_scale"
            ],
            use_ragged_mla=use_exact_ragged,
            use_prefix_extend_calibration=use_prefix_extend_calibration,
            ragged_forward_mode=reduction.batch.forward_mode,
            ragged_request_shape_json=request_shape_json,
            prefix_total_tokens=summary.total_prefix_tokens,
            max_extend_len=summary.max_extend_len,
            max_prefix_len=summary.max_prefix_len,
            execution_profile_json=(
                ""
                if profile is None
                else json.dumps(
                    profile.to_dict(),
                    sort_keys=True,
                    separators=(",", ":"),
                    ensure_ascii=False,
                )
            ),
            tp_size=tp_size,
            pp_size=pp_size,
            moe_tp_size=moe_tp_size,
            moe_ep_size=moe_ep_size,
            attention_dp_size=attention_dp_size,
            exec_mode=exec_mode,
            attn_dtype=attn_dtype,
            kv_cache_dtype=kv_cache_dtype,
            moe_distribution=moe_distribution,
        )

    def estimate_prefill_ms(
        self,
        *,
        batch_size: int,
        isl: int,
        tp_size: int = 1,
        pp_size: int = 1,
        moe_tp_size: int | None = None,
        moe_ep_size: int = 1,
        attention_dp_size: int = 1,
        exec_mode: str | None = None,
        attn_dtype: str | None = None,
        kv_cache_dtype: str | None = None,
        moe_distribution: str | None = None,
    ) -> float:
        """Compatibility facade for ``extend_len=isl, prefix_len=0``."""
        return self.estimate_extend_forward_ms(
            batch_size=batch_size,
            extend_len=isl,
            prefix_len=0,
            seq_imbalance_correction_scale=1.0,
            tp_size=tp_size,
            pp_size=pp_size,
            moe_tp_size=moe_tp_size,
            moe_ep_size=moe_ep_size,
            attention_dp_size=attention_dp_size,
            exec_mode=exec_mode,
            attn_dtype=attn_dtype,
            kv_cache_dtype=kv_cache_dtype,
            moe_distribution=moe_distribution,
        )

    def _prediction_result(
        self,
        *,
        operation: str,
        runtime_input: dict[str, Any],
        latency_ms: float,
        recorder: PredictionEvidenceRecorder,
        sampling: SamplingInfo,
    ) -> PredictionResult:
        graph = self.desc.op_graph
        if graph is None:
            raise ValueError(f"{self.desc.model}: no op graph for prediction evidence")
        if recorder.dropped_queries:
            raise SchemaValidationError(
                f"{recorder.dropped_queries} prediction queries were recorded "
                "outside a UMD node context"
            )
        nodes = tuple(NodeEvidence.from_dict(node) for node in recorder.nodes)
        phase = "prefill" if operation == "prefill" else "decode"
        composition_expr = (
            graph.prefill_composition
            if phase == "prefill"
            else graph.decode_composition
        )
        if composition_expr is None:
            raise ValueError(f"{self.desc.model}: {phase} composition is missing")
        base_env = recorder.runtime_by_step.get(0)
        if base_env is None:
            base_env = recorder.runtime_by_step.get(None)
        if base_env is None:
            if operation == "decode_sequence" and sampling.total_steps == 0:
                # No step bound a runtime: bind the mode the call would have priced in.
                base_env = bind_runtime_point(
                    self.desc,
                    {
                        **runtime_input,
                        "exec_mode": runtime_input.get("exec_mode")
                        or self._unnamed_exec_mode("decode"),
                    },
                )
            else:
                raise SchemaValidationError(
                    "prediction execution did not capture its resolved runtime"
                )
        runtime_keys = set(self.desc.runtime_vars) | (
            set(base_env) - set(self.desc.geometry)
        )
        runtime_resolved = {
            key: base_env[key] for key in sorted(runtime_keys) if key in base_env
        }
        runtime_resolved.update(
            {
                key: value
                for key, value in runtime_input.items()
                if value is not None and key not in runtime_resolved
            }
        )
        calibration = self._active_calibration(
            operation=operation,
            runtime_resolved=runtime_resolved,
            latency_ms=latency_ms,
        )

        if operation != "decode_sequence":
            resolved = resolve_composition(
                composition_expr,
                env=base_env,
                layer_repeat=graph.layer_repeat,
            )
            composition, composed = annotate_composition(resolved, nodes)
            energy_mj = composed.energy_mj
            source = composed.source
        else:
            sampled: list[dict[str, Any]] = []
            for step in sampling.recorded_steps:
                step_nodes = tuple(node for node in nodes if node.step == step)
                step_env = recorder.runtime_by_step.get(step)
                if step_env is None:
                    raise SchemaValidationError(
                        f"missing captured runtime for recorded decode step {step}"
                    )
                resolved = resolve_composition(
                    composition_expr,
                    env=step_env,
                    layer_repeat=graph.layer_repeat,
                )
                annotated, _ = annotate_composition(resolved, step_nodes)
                sampled.append({"step": step, "composition": annotated})
            source = recorder.phase_result.source
            energy_mj = recorder.phase_result.energy_mj
            composition = {
                "kind": "decode_sequence",
                "sampled_steps": sampled,
                "latency_ms": latency_ms,
                "energy_mj": energy_mj,
                "source": source,
            }

        if calibration is not None:
            source = "empirical" if source == "empirical" else "mixed"
            composition["source"] = source

        return PredictionResult(
            operation=operation,
            model=self.desc.model,
            architecture=self.desc.architecture,
            family=self.desc.family,
            backend=self.desc.backend,
            runtime_input=runtime_input,
            runtime_resolved=runtime_resolved,
            database=DatabaseProvenance.from_database(self.database),
            latency_ms=float(latency_ms),
            energy_mj=energy_mj,
            source=source,
            composition=composition,
            nodes=nodes,
            sampling=sampling,
            calibration=calibration,
        )

    def _active_calibration(
        self,
        *,
        operation: str,
        runtime_resolved: dict[str, Any],
        latency_ms: float,
    ) -> CalibrationProvenance | None:
        """Return only calibration values capable of affecting this prediction."""
        if self.calibration is None or (
            operation == "decode_sequence" and latency_ms == 0.0
        ):
            return None
        values = self.calibration.values
        active_keys = {
            "micro_overhead_ms_per_layer",
            "batch_size",
            "seq_len",
        }
        if int(runtime_resolved.get("pp", 1)) > 1:
            active_keys.add("pp_bubble_per_extra_rank")
        active_prefixes: set[str] = set()
        if operation == "prefill":
            if bool(runtime_resolved.get("use_prefix_extend_calibration", False)):
                runtime_key = runtime_resolved.get(
                    "prefix_extend_runtime_calibration_key"
                )
                if runtime_key:
                    active_prefixes.add(
                        f"prefix_extend_runtime_calibrations.{runtime_key}."
                    )
            elif bool(runtime_resolved.get("use_ragged_mla", False)):
                runtime_key = runtime_resolved.get("ragged_runtime_calibration_key")
                if runtime_key:
                    active_prefixes.add(f"ragged_runtime_calibrations.{runtime_key}.")
            elif int(runtime_resolved.get("P", 0)) == 0:
                runtime_key = runtime_resolved.get("prefill_runtime_calibration_key")
                if runtime_key:
                    active_prefixes.add(f"prefill_runtime_calibrations.{runtime_key}.")
        else:
            cuda_graph = runtime_resolved.get("exec_mode") == "cuda_graph"
            active_keys.add(
                "decode_latency_correction_cuda_graph"
                if cuda_graph
                else "decode_latency_correction"
            )
            if int(runtime_resolved.get("tp", 1)) > 1:
                ar_key = (
                    "decode_tp_ar_ms_per_step_cuda_graph"
                    if cuda_graph
                    else "decode_tp_ar_ms_per_step"
                )
                if ar_key in values:
                    # Zero is meaningful: it explicitly selects the all-reduce fallback
                    # instead of a calibrated constant.
                    active_keys.add(ar_key)
                else:
                    active_keys.add("tp_decode_collectives_per_step")
        active_values = {
            key: value
            for key, value in values.items()
            if key in active_keys
            or any(key.startswith(prefix) for prefix in active_prefixes)
        }
        return (
            CalibrationProvenance.from_values(active_values) if active_values else None
        )

    @staticmethod
    def _runtime_input(
        *,
        batch_size: int,
        tp_size: int,
        pp_size: int,
        moe_tp_size: int | None,
        moe_ep_size: int,
        attention_dp_size: int,
        exec_mode: str | None,
        attn_dtype: str | None,
        kv_cache_dtype: str | None,
        moe_distribution: str | None,
        **phase_values: Any,
    ) -> dict[str, Any]:
        return {
            "B": batch_size,
            **phase_values,
            "tp": tp_size,
            "ep": moe_ep_size,
            "moe_tp_size": moe_tp_size,
            "pp": pp_size,
            "attention_dp_size": attention_dp_size,
            "exec_mode": exec_mode,
            "attn_dtype": attn_dtype,
            "kv_cache_dtype": kv_cache_dtype,
            "moe_distribution": moe_distribution,
        }

    def estimate_extend_forward_result(
        self,
        *,
        batch_size: int,
        extend_len: int,
        prefix_len: int,
        seq_imbalance_correction_scale: float = 1.0,
        seq_imbalance_correction_raw_scale: float | None = None,
        tp_size: int = 1,
        pp_size: int = 1,
        moe_tp_size: int | None = None,
        moe_ep_size: int = 1,
        attention_dp_size: int = 1,
        exec_mode: str | None = None,
        attn_dtype: str | None = None,
        kv_cache_dtype: str | None = None,
        moe_distribution: str | None = None,
    ) -> PredictionResult:
        extend_runtime = self._prepare_extend_runtime(
            batch_size=batch_size,
            extend_len=extend_len,
            prefix_len=prefix_len,
            seq_imbalance_correction_scale=seq_imbalance_correction_scale,
            seq_imbalance_correction_raw_scale=seq_imbalance_correction_raw_scale,
            structured=True,
        )
        applied_scale = extend_runtime["seq_imbalance_correction_scale"]
        raw_scale = extend_runtime["seq_imbalance_correction_raw_scale"]
        runtime_input = self._runtime_input(
            batch_size=batch_size,
            E=extend_runtime["E"],
            P=extend_runtime["P"],
            S=extend_runtime["S"],
            seq_imbalance_correction_raw_scale=raw_scale,
            seq_imbalance_correction_scale=applied_scale,
            tp_size=tp_size,
            pp_size=pp_size,
            moe_tp_size=moe_tp_size,
            moe_ep_size=moe_ep_size,
            attention_dp_size=attention_dp_size,
            exec_mode=exec_mode,
            attn_dtype=attn_dtype,
            kv_cache_dtype=kv_cache_dtype,
            moe_distribution=moe_distribution,
        )
        with capture_prediction_evidence() as recorder, prediction_step(0):
            latency_ms = self._call_engine(
                "extend_forward",
                batch_size=batch_size,
                extend_len=extend_runtime["E"],
                prefix_len=extend_runtime["P"],
                total_extend_tokens=extend_runtime["T"],
                seq_imbalance_correction_scale=applied_scale,
                tp_size=tp_size,
                pp_size=pp_size,
                moe_tp_size=moe_tp_size,
                moe_ep_size=moe_ep_size,
                attention_dp_size=attention_dp_size,
                exec_mode=exec_mode,
                attn_dtype=attn_dtype,
                kv_cache_dtype=kv_cache_dtype,
                moe_distribution=moe_distribution,
            )
        return self._prediction_result(
            operation="prefill",
            runtime_input=runtime_input,
            latency_ms=latency_ms,
            recorder=recorder,
            sampling=SamplingInfo(policy="single", total_steps=1, recorded_steps=(0,)),
        )

    def estimate_ragged_extend_forward_result(
        self,
        *,
        forward_mode: str,
        requests: Sequence[ExtendRequestShape],
        execution_metadata: dict[str, Any] | None = None,
        execution_profile: ExtendExecutionProfile | Mapping[str, Any] | None = None,
        tp_size: int = 1,
        pp_size: int = 1,
        moe_tp_size: int | None = None,
        moe_ep_size: int = 1,
        attention_dp_size: int = 1,
        exec_mode: str | None = None,
        attn_dtype: str | None = None,
        kv_cache_dtype: str | None = None,
        moe_distribution: str | None = None,
    ) -> PredictionResult:
        """Return one ragged prediction with complete reduction provenance."""
        reduction, profile, resolved_mode = self._prepare_ragged_extend(
            forward_mode=forward_mode,
            requests=requests,
            execution_metadata=execution_metadata,
            execution_profile=execution_profile,
            exec_mode=exec_mode,
        )
        summary = reduction.summary
        use_exact_ragged = not reduction.homogeneous
        runtime_input = self._runtime_input(
            batch_size=summary.batch_size,
            E=summary.representative_extend_len,
            P=summary.representative_prefix_len,
            S=summary.representative_seq_len,
            T=reduction.token_count,
            forward_mode=forward_mode,
            ragged_batch=reduction.batch.to_dict(),
            ragged_summary=summary.to_dict(),
            seq_imbalance_correction_raw_scale=(reduction.mla_correction_raw_scale),
            seq_imbalance_correction_scale=(
                1.0 if use_exact_ragged else reduction.mla_correction_scale
            ),
            tp_size=tp_size,
            pp_size=pp_size,
            moe_tp_size=moe_tp_size,
            moe_ep_size=moe_ep_size,
            attention_dp_size=attention_dp_size,
            exec_mode=exec_mode,
            attn_dtype=attn_dtype,
            kv_cache_dtype=kv_cache_dtype,
            moe_distribution=moe_distribution,
        )
        if profile is not None:
            runtime_input["execution_profile"] = profile.to_dict()
        with capture_prediction_evidence() as recorder, prediction_step(0):
            latency_ms = self._execute_ragged_extend(
                reduction=reduction,
                profile=profile,
                tp_size=tp_size,
                pp_size=pp_size,
                moe_tp_size=moe_tp_size,
                moe_ep_size=moe_ep_size,
                attention_dp_size=attention_dp_size,
                exec_mode=resolved_mode,
                attn_dtype=attn_dtype,
                kv_cache_dtype=kv_cache_dtype,
                moe_distribution=moe_distribution,
            )
        return self._prediction_result(
            operation="prefill",
            runtime_input=runtime_input,
            latency_ms=latency_ms,
            recorder=recorder,
            sampling=SamplingInfo(policy="single", total_steps=1, recorded_steps=(0,)),
        )

    def estimate_prefill_result(
        self,
        *,
        batch_size: int,
        isl: int,
        tp_size: int = 1,
        pp_size: int = 1,
        moe_tp_size: int | None = None,
        moe_ep_size: int = 1,
        attention_dp_size: int = 1,
        exec_mode: str | None = None,
        attn_dtype: str | None = None,
        kv_cache_dtype: str | None = None,
        moe_distribution: str | None = None,
    ) -> PredictionResult:
        return self.estimate_extend_forward_result(
            batch_size=batch_size,
            extend_len=isl,
            prefix_len=0,
            seq_imbalance_correction_scale=1.0,
            seq_imbalance_correction_raw_scale=1.0,
            tp_size=tp_size,
            pp_size=pp_size,
            moe_tp_size=moe_tp_size,
            moe_ep_size=moe_ep_size,
            attention_dp_size=attention_dp_size,
            exec_mode=exec_mode,
            attn_dtype=attn_dtype,
            kv_cache_dtype=kv_cache_dtype,
            moe_distribution=moe_distribution,
        )

    def estimate_decode_forward_result(
        self,
        *,
        batch_size: int,
        prefix_len: int,
        tp_size: int = 1,
        pp_size: int = 1,
        moe_tp_size: int | None = None,
        moe_ep_size: int = 1,
        attention_dp_size: int = 1,
        exec_mode: str | None = None,
        attn_dtype: str | None = None,
        kv_cache_dtype: str | None = None,
        moe_distribution: str | None = None,
    ) -> PredictionResult:
        runtime_input = self._runtime_input(
            batch_size=batch_size,
            G=prefix_len,
            tp_size=tp_size,
            pp_size=pp_size,
            moe_tp_size=moe_tp_size,
            moe_ep_size=moe_ep_size,
            attention_dp_size=attention_dp_size,
            exec_mode=exec_mode,
            attn_dtype=attn_dtype,
            kv_cache_dtype=kv_cache_dtype,
            moe_distribution=moe_distribution,
        )
        with capture_prediction_evidence() as recorder, prediction_step(0):
            latency_ms = self._call_engine(
                "decode_forward",
                batch_size=batch_size,
                prefix_len=prefix_len,
                tp_size=tp_size,
                pp_size=pp_size,
                moe_tp_size=moe_tp_size,
                moe_ep_size=moe_ep_size,
                attention_dp_size=attention_dp_size,
                exec_mode=exec_mode,
                attn_dtype=attn_dtype,
                kv_cache_dtype=kv_cache_dtype,
                moe_distribution=moe_distribution,
            )
        return self._prediction_result(
            operation="decode_forward",
            runtime_input=runtime_input,
            latency_ms=latency_ms,
            recorder=recorder,
            sampling=SamplingInfo(policy="single", total_steps=1, recorded_steps=(0,)),
        )

    @staticmethod
    def _coerce_decode_execution_profile(
        value: DecodeExecutionProfile | Mapping[str, Any],
    ) -> DecodeExecutionProfile:
        if isinstance(value, DecodeExecutionProfile):
            return value
        try:
            return DecodeExecutionProfile.from_dict(value)
        except (TypeError, ValueError) as exc:
            raise InvalidDecodeExecutionProfileError(str(exc)) from exc

    def _resolve_profiled_decode_forward(
        self,
        *,
        seq_lens: Sequence[int],
        execution_profile: DecodeExecutionProfile | Mapping[str, Any],
        tp_size: int,
        pp_size: int,
        moe_tp_size: int | None,
        moe_ep_size: int,
        attention_dp_size: int,
        attn_dtype: str | None,
        kv_cache_dtype: str | None,
        moe_distribution: str | None,
    ) -> tuple[DecodeBatchShape, DecodeExecutionProfile, Any]:
        if not hasattr(self._engine, "resolve_profiled_decode_forward"):
            raise NotImplementedError(
                "realization-aware decode prediction is not implemented for "
                f"model family {self.desc.family!r}"
            )
        batch = DecodeBatchShape.from_seq_lens(seq_lens)
        profile = self._coerce_decode_execution_profile(execution_profile)
        kwargs = self._normalize_engine_kwargs(
            {
                "batch_size": batch.batch_size,
                "batch": batch,
                "execution_profile": profile,
                "tp_size": tp_size,
                "pp_size": pp_size,
                "moe_tp_size": moe_tp_size,
                "moe_ep_size": moe_ep_size,
                "attention_dp_size": attention_dp_size,
                "exec_mode": profile.exec_mode,
                "attn_dtype": attn_dtype,
                "kv_cache_dtype": kv_cache_dtype,
                "moe_distribution": moe_distribution,
            }
        )
        # The profile, not an execution mode of the request, is authoritative.
        kwargs.pop("exec_mode", None)
        resolution = self._engine.resolve_profiled_decode_forward(**kwargs)
        return batch, profile, resolution

    def estimate_profiled_decode_forward_ms(
        self,
        *,
        seq_lens: Sequence[int],
        execution_profile: DecodeExecutionProfile | Mapping[str, Any],
        tp_size: int = 1,
        pp_size: int = 1,
        moe_tp_size: int | None = None,
        moe_ep_size: int = 1,
        attention_dp_size: int = 1,
        attn_dtype: str | None = None,
        kv_cache_dtype: str | None = None,
        moe_distribution: str | None = None,
    ) -> float:
        """Estimate one ordered decode batch from an exact execution profile.

        ``seq_lens`` holds, for every request, its tokens after the forward.
        """
        _, _, resolution = self._resolve_profiled_decode_forward(
            seq_lens=seq_lens,
            execution_profile=execution_profile,
            tp_size=tp_size,
            pp_size=pp_size,
            moe_tp_size=moe_tp_size,
            moe_ep_size=moe_ep_size,
            attention_dp_size=attention_dp_size,
            attn_dtype=attn_dtype,
            kv_cache_dtype=kv_cache_dtype,
            moe_distribution=moe_distribution,
        )
        return float(resolution.latency_ms)

    def estimate_profiled_decode_forward_result(
        self,
        *,
        seq_lens: Sequence[int],
        execution_profile: DecodeExecutionProfile | Mapping[str, Any],
        tp_size: int = 1,
        pp_size: int = 1,
        moe_tp_size: int | None = None,
        moe_ep_size: int = 1,
        attention_dp_size: int = 1,
        attn_dtype: str | None = None,
        kv_cache_dtype: str | None = None,
        moe_distribution: str | None = None,
    ) -> PredictionResult:
        """Return the strict decode prediction with workload/profile provenance."""
        batch, profile, resolution = self._resolve_profiled_decode_forward(
            seq_lens=seq_lens,
            execution_profile=execution_profile,
            tp_size=tp_size,
            pp_size=pp_size,
            moe_tp_size=moe_tp_size,
            moe_ep_size=moe_ep_size,
            attention_dp_size=attention_dp_size,
            attn_dtype=attn_dtype,
            kv_cache_dtype=kv_cache_dtype,
            moe_distribution=moe_distribution,
        )
        latency = float(resolution.latency_ms)
        anchor = float(resolution.anchor_latency_ms)
        delta = float(resolution.component_delta_ms)
        calibration = CalibrationProvenance.from_values(
            {
                f"{resolution.calibration_key}.anchor_latency_ms": anchor,
                f"{resolution.calibration_key}.reference_seq_len": (
                    resolution.reference_seq_len
                ),
            }
        )
        # Keep the recorded model's arithmetic order in the structured tree too.
        terms = (
            (anchor, delta)
            if resolution.component_prefix_offset
            else (
                anchor,
                resolution.requested_component_ms,
                -resolution.reference_component_ms,
            )
        )
        composition = {
            "kind": "sum",
            "children": [
                {
                    "kind": "const",
                    "latency_ms": value,
                    "energy_mj": 0.0,
                    "source": "silicon",
                }
                for value in terms
            ],
            "latency_ms": latency,
            "energy_mj": 0.0,
            "source": "mixed",
        }
        runtime_input = {
            "decode_batch": batch.to_dict(),
            "execution_profile": profile.to_dict(),
            "tp": tp_size,
            "ep": moe_ep_size,
            "moe_tp_size": moe_tp_size,
            "pp": pp_size,
            "attention_dp_size": attention_dp_size,
            "attn_dtype": attn_dtype,
            "kv_cache_dtype": kv_cache_dtype,
            "moe_distribution": moe_distribution,
        }
        runtime_resolved = {
            **runtime_input,
            "B": batch.batch_size,
            "G": resolution.representative_component_prefix_len,
            "exec_mode": profile.exec_mode,
            "decode_calibration_key": resolution.calibration_key,
            "reference_seq_len": resolution.reference_seq_len,
        }
        return PredictionResult(
            operation="decode_forward",
            model=self.desc.model,
            architecture=self.desc.architecture,
            family=self.desc.family,
            backend=self.desc.backend,
            runtime_input=runtime_input,
            runtime_resolved=runtime_resolved,
            database=DatabaseProvenance.from_database(self.database),
            latency_ms=latency,
            energy_mj=0.0,
            source="mixed",
            composition=composition,
            nodes=(),
            sampling=SamplingInfo(policy="single", total_steps=1, recorded_steps=(0,)),
            calibration=calibration,
        )

    def estimate_decode_sequence_result(
        self,
        *,
        batch_size: int,
        isl: int,
        osl: int,
        tp_size: int = 1,
        pp_size: int = 1,
        moe_tp_size: int | None = None,
        moe_ep_size: int = 1,
        attention_dp_size: int = 1,
        exec_mode: str | None = None,
        attn_dtype: str | None = None,
        kv_cache_dtype: str | None = None,
        moe_distribution: str | None = None,
        evidence_policy: str = "first_last",
        mean_acceptance: float | None = None,
    ) -> PredictionResult:
        if evidence_policy not in {"first_last", "all"}:
            raise ValueError("evidence_policy must be 'first_last' or 'all'")
        total_steps = len(_decode_prefix_lens(isl, osl, mean_acceptance))
        if evidence_policy == "all":
            recorded_steps = tuple(range(total_steps))
        elif total_steps == 0:
            recorded_steps = ()
        elif total_steps == 1:
            recorded_steps = (0,)
        else:
            recorded_steps = (0, total_steps - 1)
        runtime_input = self._runtime_input(
            batch_size=batch_size,
            S=isl,
            osl=osl,
            tp_size=tp_size,
            pp_size=pp_size,
            moe_tp_size=moe_tp_size,
            moe_ep_size=moe_ep_size,
            attention_dp_size=attention_dp_size,
            exec_mode=exec_mode,
            attn_dtype=attn_dtype,
            kv_cache_dtype=kv_cache_dtype,
            moe_distribution=moe_distribution,
        )
        if mean_acceptance is not None:
            runtime_input["mean_acceptance"] = mean_acceptance
        with capture_prediction_evidence(
            record_steps=frozenset(recorded_steps)
        ) as recorder:
            latency_ms = self._call_engine(
                "decode_sequence",
                batch_size=batch_size,
                isl=isl,
                osl=osl,
                mean_acceptance=mean_acceptance,
                tp_size=tp_size,
                pp_size=pp_size,
                moe_tp_size=moe_tp_size,
                moe_ep_size=moe_ep_size,
                attention_dp_size=attention_dp_size,
                exec_mode=exec_mode,
                attn_dtype=attn_dtype,
                kv_cache_dtype=kv_cache_dtype,
                moe_distribution=moe_distribution,
            )
        return self._prediction_result(
            operation="decode_sequence",
            runtime_input=runtime_input,
            latency_ms=latency_ms,
            recorder=recorder,
            sampling=SamplingInfo(
                policy=evidence_policy,
                total_steps=total_steps,
                recorded_steps=recorded_steps,
            ),
        )

    def estimate_decode_forward_ms(
        self,
        *,
        batch_size: int,
        prefix_len: int,
        tp_size: int = 1,
        pp_size: int = 1,
        moe_tp_size: int | None = None,
        moe_ep_size: int = 1,
        attention_dp_size: int = 1,
        exec_mode: str | None = None,
        attn_dtype: str | None = None,
        kv_cache_dtype: str | None = None,
        moe_distribution: str | None = None,
    ) -> float:
        """Estimate one decode forward through the family-neutral UMD interface."""
        return self._call_engine(
            "decode_forward",
            batch_size=batch_size,
            prefix_len=prefix_len,
            tp_size=tp_size,
            pp_size=pp_size,
            moe_tp_size=moe_tp_size,
            moe_ep_size=moe_ep_size,
            attention_dp_size=attention_dp_size,
            exec_mode=exec_mode,
            attn_dtype=attn_dtype,
            kv_cache_dtype=kv_cache_dtype,
            moe_distribution=moe_distribution,
        )

    def estimate_decode_sequence_ms(
        self,
        *,
        batch_size: int,
        isl: int,
        osl: int,
        tp_size: int = 1,
        pp_size: int = 1,
        moe_tp_size: int | None = None,
        moe_ep_size: int = 1,
        attention_dp_size: int = 1,
        exec_mode: str | None = None,
        attn_dtype: str | None = None,
        kv_cache_dtype: str | None = None,
        moe_distribution: str | None = None,
        mean_acceptance: float | None = None,
    ) -> float:
        """Estimate the full decode sequence through the family-neutral UMD interface.

        ``mean_acceptance`` is the tokens a request accepts per decode step, on
        average; a step accepts one token when it is not given.
        """
        return self._call_engine(
            "decode_sequence",
            batch_size=batch_size,
            isl=isl,
            osl=osl,
            mean_acceptance=mean_acceptance,
            tp_size=tp_size,
            pp_size=pp_size,
            moe_tp_size=moe_tp_size,
            moe_ep_size=moe_ep_size,
            attention_dp_size=attention_dp_size,
            exec_mode=exec_mode,
            attn_dtype=attn_dtype,
            kv_cache_dtype=kv_cache_dtype,
            moe_distribution=moe_distribution,
        )


# Calibration key -> canonical UMD geometry field (+ converter).
# Calibration applies directly to the sole model geometry; no parallel arch object exists.
_CALIBRATION_TO_GEOMETRY: dict[str, tuple[str, Any]] = {
    "micro_overhead_ms_per_layer": ("micro_overhead_ms_per_layer", float),
    "batch_size": ("micro_calib_batch", lambda v: max(1, int(v))),
    "seq_len": ("micro_calib_seq", lambda v: max(1, int(v))),
    "pp_bubble_per_extra_rank": ("pp_bubble_per_extra_rank", float),
    "decode_latency_correction": ("decode_latency_correction", float),
    "tp_decode_collectives_per_step": ("tp_decode_collectives_per_step", float),
    "decode_tp_ar_ms_per_step": ("decode_tp_ar_ms_per_step", float),
    "decode_latency_correction_cuda_graph": (
        "decode_latency_correction_cuda_graph",
        float,
    ),
    "decode_tp_ar_ms_per_step_cuda_graph": (
        "decode_tp_ar_ms_per_step_cuda_graph",
        float,
    ),
    "decode_runtime_calibrations": ("decode_runtime_calibrations", dict),
    "decode_forward_runtime_calibrations": (
        "decode_forward_runtime_calibrations",
        dict,
    ),
    "prefill_runtime_calibrations": ("prefill_runtime_calibrations", dict),
    "ragged_runtime_calibrations": ("ragged_runtime_calibrations", dict),
    "prefix_extend_runtime_calibrations": (
        "prefix_extend_runtime_calibrations",
        dict,
    ),
    "linear_attention_ms_per_token": ("linear_attention_ms_per_token", float),
    "linear_attention_ms_per_step": ("linear_attention_ms_per_step", float),
}


def _apply_calibration_to_geometry(
    geometry: dict[str, Any], calibration: dict[str, Any]
) -> frozenset[str]:
    """Override geometry fields from the calibration of a model (in place).

    Returns the calibration keys that actually bound. A key is skipped when the family
    geometry does not carry the target field--legitimate for fields a family does not
    model, but a naming drift between the family geometry and ``_CALIBRATION_TO_GEOMETRY``
    also lands here and would silently drop calibration.
    """
    applied: set[str] = set()
    for cal_key, (geom_key, conv) in _CALIBRATION_TO_GEOMETRY.items():
        if geom_key not in geometry:
            continue
        val = calibration.get(cal_key)
        if (
            cal_key
            in {
                "decode_runtime_calibrations",
                "decode_forward_runtime_calibrations",
                "prefill_runtime_calibrations",
                "ragged_runtime_calibrations",
                "prefix_extend_runtime_calibrations",
            }
            and isinstance(val, dict)
            or isinstance(val, (int, float))
            and not isinstance(val, bool)
        ):
            geometry[geom_key] = conv(val)
            applied.add(cal_key)
    skipped = sorted(set(calibration) & set(_CALIBRATION_TO_GEOMETRY) - applied)
    logger.debug("umd calibration: applied=%s skipped=%s", sorted(applied), skipped)
    return frozenset(applied)


def build_umd_static_model(
    database: PerfDB,
    hf_id: str,
    *,
    backend: str = "sglang",
    family: str | None = None,
    path: str | Path | None = None,
    config_dir: str | Path | None = None,
    allow_download: bool = False,
    revision: str = "main",
    cache_dir: str | Path | None = None,
    calibration_database: PerfDB | None = None,
    serving_calibration_overlay: str | Path | bool | None = None,
    native_segment_assets=None,
) -> UMDStaticModel:
    """Build the UMD-driven static estimator for ``hf_id`` (the production predict path).

    Self-calibrates from the calibration document ``database`` serves (C15 micro overhead,
    and topology-scoped runtime profiles that are not serving regressions).
    Kimi Axis A fits stored in the same document are omitted here. Optional pdbench
    serving tables live in the serving calibration overlay and load only when
    ``serving_calibration_overlay`` is set (``True`` for the stored overlay, or the path
    of a caller-owned overlay file). ``calibration_database`` is another
    :class:`PerfDB` of the same GPU to take both documents from instead.
    """
    config_path = (
        Path(path).expanduser().resolve()
        if path is not None
        else resolve_model_config_path(
            hf_id,
            config_dir=config_dir,
            allow_download=allow_download,
            revision=revision,
            cache_dir=cache_dir,
        )
    )
    desc = build_model_description(
        hf_id,
        backend,
        family=family,
        path=config_path,
        config_dir=config_dir,
        allow_download=allow_download,
        revision=revision,
        cache_dir=cache_dir,
    )
    calibration_source = (
        calibration_database if calibration_database is not None else database
    )
    calibration_provenance = None
    if hasattr(calibration_source, "calibration") and desc.geometry:
        from simopus.sdk.estimator.models.estimator_calibration import (
            validate_decode_forward_calibration_target,
            validate_prefix_calibration_target,
            without_kimi_serving_runtime_fits,
        )

        from simopus.sdk.perfdb.calibration import (
            load_estimator_calibration_meta,
        )

        calibration = load_estimator_calibration_meta(
            calibration_source,
            model_id=hf_id,
            hidden_size=desc.geometry.get("hidden_size"),
            # A minimal system spec may omit the GPU name; the PerfDB system key
            # is then the canonical GPU identity.
            expected_gpu_sku=database.system_spec.gpu_sku or database.system,
        )
        if calibration:
            validate_prefix_calibration_target(
                calibration,
                model_id=hf_id,
                model_revision=revision,
                system=database.system,
                backend=getattr(database, "stack", {}).get("framework"),
                framework_version=getattr(database, "framework_version", None),
            )
            validate_decode_forward_calibration_target(
                calibration,
                model_id=hf_id,
                model_revision=revision,
                system=database.system,
                backend=getattr(database, "stack", {}).get("framework"),
                framework_version=getattr(database, "framework_version", None),
            )
            calibration = without_kimi_serving_runtime_fits(calibration, model_id=hf_id)
            before = dict(desc.geometry)
            applied = _apply_calibration_to_geometry(desc.geometry, calibration)
            changed: dict[str, int | float] = {}
            for cal_key in applied:
                geom_key = _CALIBRATION_TO_GEOMETRY[cal_key][0]
                value = desc.geometry[geom_key]
                if before[geom_key] == value:
                    continue
                if cal_key in {
                    "decode_runtime_calibrations",
                    "decode_forward_runtime_calibrations",
                    "prefill_runtime_calibrations",
                    "ragged_runtime_calibrations",
                    "prefix_extend_runtime_calibrations",
                }:

                    def add_numeric(prefix: str, item: Any) -> None:
                        if isinstance(item, dict):
                            for key, child in item.items():
                                add_numeric(f"{prefix}.{key}", child)
                        elif isinstance(item, (list, tuple)):
                            for index, child in enumerate(item):
                                add_numeric(f"{prefix}.{index}", child)
                        elif isinstance(item, (int, float)) and not isinstance(
                            item, bool
                        ):
                            changed[prefix] = item

                    add_numeric(cal_key, value)
                    continue
                changed[cal_key] = value
            if changed:
                calibration_provenance = CalibrationProvenance.from_values(changed)
        overlay_request = serving_calibration_overlay
        if overlay_request is not None and overlay_request is not False:
            from simopus.sdk.estimator.models.estimator_calibration import (
                load_serving_calibration_overlay,
            )

            overlay = load_serving_calibration_overlay(
                calibration_source,
                model_id=hf_id,
                hidden_size=desc.geometry.get("hidden_size"),
                expected_gpu_sku=database.system_spec.gpu_sku or database.system,
                overlay_path=None if overlay_request is True else overlay_request,
            )
            if overlay:
                _apply_calibration_to_geometry(desc.geometry, overlay)
    return UMDStaticModel(
        database,
        desc,
        calibration=calibration_provenance,
        native_segment_assets=native_segment_assets,
        model_config_path=config_path,
    )
