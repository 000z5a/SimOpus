"""Read the calibration entries a prediction uses.

The ``calibration`` table is key + JSON. The key scheme is a convention of the code that
writes and reads the entries, one kind per producer. An entry belongs to a run::

    <kind>/<run_id>[/<model>]

===================  ==========================================  ===========================
kind                 written by                                  content
===================  ==========================================  ===========================
``layer_overhead``   Collection ``generic/calibration``          micro overhead probe of a model
``pipeline_bubble``  Collection ``generic/calibration``          bubble per extra pipeline rank
``runtime_fit``      offline fit                                 decode / prefill / ragged fits
``decode_forward``   offline fit of whole-forward measurements   decode-forward anchors
``serving_overlay``  offline fit, experimental, opt-in           serving-level corrections
``pd_ttft``          offline fit of PD serving measurements      fixed PD TTFT parameters
===================  ==========================================  ===========================

A prediction reads the entries of the runs it names, the run that ended last first
(:meth:`simopus.sdk.perfdb.database.PerfDB.calibration`).
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

from simopus.sdk.perfdb.database import database_name

if TYPE_CHECKING:
    from simopus.sdk.perfdb.database import PerfDB

LAYER_OVERHEAD = "layer_overhead"
PIPELINE_BUBBLE = "pipeline_bubble"
RUNTIME_FIT = "runtime_fit"
DECODE_FORWARD = "decode_forward"
SERVING_OVERLAY = "serving_overlay"


def calibration_name(kind: str, run_id: int, *, model: str | None = None) -> str:
    """Return the name of a calibration entry of one run.

    Example:
        ``calibration_name("layer_overhead", 72, model="amd/GLM-5.2-MXFP4")`` ->
        ``"layer_overhead/72/amd/GLM-5.2-MXFP4"``
    """
    name = f"{kind}/{run_id}"
    return name if model is None else f"{name}/{model}"


def calibrated_models_by_run() -> dict[int, list[str]]:
    """Return the models that have a layer-overhead entry, by the run of the entry.

    Example:
        ``{85: ["Qwen/Qwen3.5-397B-A17B"]}``
    """
    from simopus.sdk.perfdb import store

    prefix = LAYER_OVERHEAD + "/"
    models: dict[int, list[str]] = {}
    for name in store.calibration_names(prefix):
        run_id, _, model = name[len(prefix) :].partition("/")
        if model:
            models.setdefault(int(run_id), []).append(model)
    return models


def calibrated_models(run_ids: Iterable[int]) -> list[str]:
    """Return the models that have a layer-overhead entry of one of the runs, sorted.

    Example:
        ``calibrated_models([85])`` -> ``["Qwen/Qwen3.5-397B-A17B"]``
    """
    by_run = calibrated_models_by_run()
    return sorted({model for run_id in run_ids for model in by_run.get(run_id, ())})


def load_estimator_calibration_meta(
    database: PerfDB,
    *,
    model_id: str | None = None,
    hidden_size: int | None = None,
    expected_gpu_sku: str | None = None,
) -> dict[str, Any] | None:
    """Return the calibration of one model in the runs ``database`` reads, or ``None``.

    The result joins the model's entries (layer overhead, runtime fits, decode-forward
    anchors) with the pipeline bubble of the runs. A model without a layer-overhead entry
    is not calibrated. The probed ``hidden_size`` must equal the model's.
    """
    if model_id is None:
        return None
    if expected_gpu_sku is not None and expected_gpu_sku != database.system:
        raise ValueError(
            f"{database_name(database)}: calibration of GPU {database.system!r} does not "
            f"match expected GPU {expected_gpu_sku!r}"
        )
    profile = database.calibration(LAYER_OVERHEAD, model=model_id)
    if not isinstance(profile, dict):
        return None
    measured_hidden = profile.get("hidden_size")
    if hidden_size is not None and measured_hidden != hidden_size:
        raise ValueError(
            f"{database_name(database)}: calibration profile {model_id!r} hidden_size "
            f"{measured_hidden!r} does not match model geometry {hidden_size}"
        )
    result: dict[str, Any] = dict(database.calibration(PIPELINE_BUBBLE) or {})
    result.update(profile)
    result.update(database.calibration(RUNTIME_FIT, model=model_id) or {})
    anchors = database.calibration(DECODE_FORWARD, model=model_id)
    if anchors is not None:
        result["decode_forward_runtime_calibrations"] = anchors
    result.update(schema_version=2, model_id=model_id, gpu_sku=database.system)
    return result


def stored_serving_calibration_overlay(
    database: PerfDB, model_id: str
) -> dict[str, Any] | None:
    """Return the serving overlay of one model in the runs ``database`` reads, or ``None``.

    The overlay is experimental and is not loaded by default prediction.
    """
    return database.calibration(SERVING_OVERLAY, model=model_id)
