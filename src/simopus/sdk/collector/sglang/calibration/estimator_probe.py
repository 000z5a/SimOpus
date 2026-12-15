"""The estimator calibration probe: one fused add + RMSNorm on a model-sized tensor.

The probe times the serving implementation (AITER's 2-D fused add + RMSNorm kernel on
``[batch * seq, hidden]``) for every model of a plan. What the estimator derives from the
samples (per-layer micro overhead, pipeline bubble ratios) is computed when the data is
processed, not here.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any

from simopus.sdk.collector.execution.errors import UnsupportedSiliconCase
from simopus.sdk.collector.tasks.simple import Prepared

# Shape of the probe: one request of this many tokens.
PROBE_BATCH_SIZE = 1
PROBE_SEQUENCE_LENGTH = 128


def calibration_points(plan: Any) -> list[dict[str, Any]]:
    """Return the probe inputs for every model of ``plan``.

    Example:
        A plan for ``Qwen/Qwen3-32B-FP8`` (hidden size 5120) ->
        ``[{"model_path": "Qwen/Qwen3-32B-FP8", "hidden_size": 5120, "batch_size": 1,
        "isl": 128}]``

    Raises:
        ValueError: a model's configuration has no positive integer hidden size.
    """
    from simopus.sdk.estimator.models.model_config import (
        load_language_backbone_config,
    )

    points = []
    for model in plan.models:
        hidden = load_language_backbone_config(model).get("hidden_size")
        if not isinstance(hidden, int) or isinstance(hidden, bool) or hidden < 1:
            raise ValueError(
                f"{model}: calibration requires a positive integer hidden size"
            )
        points.append(
            {
                "model_path": model,
                "hidden_size": hidden,
                "batch_size": PROBE_BATCH_SIZE,
                "isl": PROBE_SEQUENCE_LENGTH,
            }
        )
    return points


def prepare_add_rmsnorm(inputs: Mapping[str, Any], fixture: Any = None) -> Prepared:
    """Prepare the fused add + RMSNorm probe for one model.

    Raises:
        UnsupportedSiliconCase: the stack has no CUDA device or no AITER.
    """
    try:
        import aiter
        import torch
    except ImportError as exc:
        raise UnsupportedSiliconCase(
            "the calibration probe requires torch and AITER"
        ) from exc
    if not torch.cuda.is_available():
        raise UnsupportedSiliconCase("the calibration probe requires a CUDA device")

    device = torch.device(f"cuda:{int(os.environ.get('LOCAL_RANK', '0'))}")
    hidden = int(inputs["hidden_size"])
    # Serving flattens tokens before the 2-D kernel; a 3-D tensor is not a supported layout.
    x = torch.randn(
        int(inputs["batch_size"]) * int(inputs["isl"]),
        hidden,
        device=device,
        dtype=torch.bfloat16,
    )
    residual = torch.randn_like(x)
    out = torch.empty_like(x)
    residual_out = torch.empty_like(x)
    weight = torch.ones(hidden, device=device, dtype=torch.bfloat16)

    def add_rmsnorm() -> None:
        aiter.add_rmsnorm(out, x, residual, residual_out, weight, 1e-6)

    return Prepared(calls={"kernel": add_rmsnorm}, sync=torch.cuda.synchronize)
