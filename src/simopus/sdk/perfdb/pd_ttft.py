"""Fixed PD TTFT parameters stored by model and run."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class PDTTFTFit:
    """One immutable set of parameters; their application belongs to Estimator.

    ``run_id`` is the run whose measurements the parameters go with: a prediction that
    reads the run reads them. ``provenance`` may carry a short source description or fit
    domain, rather than raw observations.
    """

    model_path: str
    run_id: int
    offset_ms: float
    scale_ms: float
    exponent: float
    created_at: str = ""
    provenance: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.model_path, str) or not self.model_path.strip():
            raise ValueError("model_path must be non-empty text")
        if isinstance(self.run_id, bool) or not isinstance(self.run_id, int):
            raise ValueError("run_id must be the id of a run")
        for name in ("offset_ms", "scale_ms", "exponent"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
                or (name == "exponent" and value == 0)
            ):
                condition = "positive" if name == "exponent" else "non-negative"
                raise ValueError(f"{name} must be finite and {condition}")
        if not isinstance(self.created_at, str):
            raise ValueError("created_at must be text")
        if self.provenance is not None:
            if not isinstance(self.provenance, Mapping):
                raise ValueError("provenance must be a JSON mapping")
            try:
                json.dumps(dict(self.provenance), allow_nan=False)
            except (TypeError, ValueError) as exc:
                raise ValueError("provenance must be a JSON mapping") from exc


# The kind of the calibration entries that hold fixed PD TTFT parameters
# (``pd_ttft/<run_id>/<model>``).
PD_TTFT = "pd_ttft"
_VALUE_FIELDS = ("offset_ms", "scale_ms", "exponent", "created_at", "provenance")


def pd_ttft_key(model_path: str, run_id: int) -> str:
    """Return the calibration name of one parameter set.

    Example:
        ``pd_ttft_key("deepseek-ai/DeepSeek-R1", 85)`` ->
        ``"pd_ttft/85/deepseek-ai/DeepSeek-R1"``
    """
    from simopus.sdk.perfdb.calibration import calibration_name

    return calibration_name(PD_TTFT, run_id, model=model_path)


def put_pd_ttft_fit(fit: PDTTFTFit) -> None:
    """Store one parameter set in the active PerfDB; a set is never replaced.

    A set without ``created_at`` gets the current time.

    Raises:
        PerfDBWriteError: the run is not registered in the PerfDB, or the model has a
            set of the run already.
    """
    from simopus.sdk.perfdb import store

    if store.run(fit.run_id) is None:
        raise store.PerfDBWriteError(
            f"cannot store PD TTFT fit: run {fit.run_id} is not registered in the PerfDB"
        )
    key = pd_ttft_key(fit.model_path, fit.run_id)
    if store.calibration_text(key) is not None:
        raise store.PerfDBWriteError(
            f"cannot store PD TTFT fit: {key} is stored already and is never replaced"
        )
    store.put_calibration(
        key,
        {
            "offset_ms": fit.offset_ms,
            "scale_ms": fit.scale_ms,
            "exponent": fit.exponent,
            "created_at": store.utc_text(fit.created_at)
            if fit.created_at
            else store.utc_now(),
            "provenance": None if fit.provenance is None else dict(fit.provenance),
        },
    )


def stored_pd_ttft_fit(model_path: str, run_id: int) -> PDTTFTFit | None:
    """Return the parameter set the active PerfDB holds for a model and a run, or ``None``."""
    from simopus.sdk.perfdb import store

    value = store.calibration(pd_ttft_key(model_path, run_id))
    if value is None:
        return None
    return PDTTFTFit(
        model_path=model_path,
        run_id=run_id,
        **{name: value[name] for name in _VALUE_FIELDS},
    )
