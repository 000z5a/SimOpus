"""Project Estimator results into AIPerf summary JSON.

This is a format adapter, not an AIPerf benchmark or a latency estimator.
"""

from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path

from simopus.sdk.estimator.batch import load_prediction_release
from simopus.sdk.estimator.recipes import ExpandedCase


def aiperf_case_directory(case: ExpandedCase) -> str:
    """Show workload geometry first, then the case number that tells variants apart.

    Example:
        static ISL 1024, OSL 512, batch 8, TP 8, EP 1, ``case-000003``
        -> ``"isl1024-osl512-bs8-tp8-ep1--000003"``
    """
    runtime = case.runtime
    parts = [f"isl{runtime.isl}", f"osl{runtime.osl}"]
    if case.deployment == "static":
        parts.extend(
            (
                f"bs{runtime.batch_size}",
                f"tp{runtime.tp_size}",
                f"ep{runtime.moe_ep_size}",
            )
        )
        if runtime.pp_size != 1:
            parts.append(f"pp{runtime.pp_size}")
        if runtime.prefix_len:
            parts.append(f"prefix{runtime.prefix_len}")
        if runtime.chunked_prefill_size is not None:
            parts.append(f"chunk{runtime.chunked_prefill_size}")
    else:
        for label, field in (
            ("pbs", "prefill_batch_size"),
            ("dbs", "decode_batch_size"),
            ("ptp", "prefill_tp_size"),
            ("dtp", "decode_tp_size"),
            ("pep", "prefill_moe_ep_size"),
            ("dep", "decode_moe_ep_size"),
        ):
            parts.append(f"{label}{getattr(runtime, field)}")
    return "-".join(parts) + "--" + case.case_id.removeprefix("case-")


def export_aiperf(release_dir: str | Path, output_dir: str | Path) -> Path:
    """Atomically export a release; refuse to overwrite existing results."""
    root, target = Path(release_dir), Path(output_dir)
    manifest, recipe, expanded, points = load_prediction_release(root)
    if target.resolve().is_relative_to(root.resolve()):
        raise ValueError(
            "output directory must be outside the source prediction release"
        )
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = target.parent / f".{target.name}.{uuid.uuid4().hex}.tmp"
    staging.mkdir()
    cases = {case.case_id: case for case in expanded.cases}
    entries = []
    try:
        for point in points:
            case = cases[point.case_id]
            metrics = point.metrics
            evidence = json.loads(
                (root / point.evidence_path).read_text(encoding="utf-8")
            )
            ttft_fit = evidence.get("backend_summary", {}).get("ttft_fit")
            relative = Path(aiperf_case_directory(case)) / "profile_export_aiperf.json"
            payload = {
                "schema_version": "1.4",
                "aiperf_version": None,
                "benchmark_id": f"{manifest.release_id}:{case.case_id}",
                "request_throughput": {
                    "unit": "requests/sec",
                    "avg": metrics.request_throughput_per_second,
                },
                "time_to_first_token": {"unit": "ms", "avg": metrics.ttft_ms},
                "inter_token_latency": {"unit": "ms", "avg": metrics.tpot_ms},
                "output_token_throughput": {
                    "unit": "tokens/sec",
                    "avg": metrics.request_throughput_per_second * case.runtime.osl,
                },
                "input_sequence_length": {"unit": "tokens", "avg": case.runtime.isl},
                "output_sequence_length": {"unit": "tokens", "avg": case.runtime.osl},
                "request_latency": None,
                "request_count": None,
                "output_token_throughput_per_user": None,
                "input_config": None,
                "metadata": {
                    "producer": "simopus",
                    "measurement_type": point.measurement_type,
                    "source": point.source,
                    "resolutions": list(point.resolutions),
                    "case": case.to_dict(),
                    "simopus_commit": manifest.simopus_commit,
                    "perfdb_release_id": manifest.perfdb_release_id,
                    **(
                        {"perfdb_collected_at": list(recipe.perfdb_collected_at)}
                        if recipe.perfdb_collected_at is not None
                        else {
                            "perfdb_slice_version": recipe.archived_slice_version
                            or recipe.framework.version
                        }
                    ),
                    "input_binding": (
                        json.loads(
                            (root / "input-binding.json").read_text(encoding="utf-8")
                        )
                        if (root / "input-binding.json").is_file()
                        else None
                    ),
                    "prediction_metrics": metrics.to_dict(),
                    "metric_scope": "model_forward_representative; no serving queue or observed request distribution",
                    "output_token_numerator": "all output tokens including first token",
                    "unavailable": "request latency, per-user full-response throughput, request counts and distributions are not observed",
                },
            }
            if ttft_fit is not None:
                payload["metadata"]["pd_ttft_fit"] = ttft_fit
                payload["metadata"]["metric_scope"] = (
                    "PD mean TTFT is empirical; phase costs remain model-forward; "
                    "no observed request distribution"
                )
            path = staging / relative
            path.parent.mkdir()
            _write(path, payload)
            entries.append(
                {
                    "case_id": case.case_id,
                    "path": relative.as_posix(),
                }
            )
        _write(
            staging / "index.json",
            {
                "schema_version": 1,
                "release_id": manifest.release_id,
                "recipe_id": recipe.recipe_id,
                "status": manifest.status,
                "case_count": len(entries),
                "cases": entries,
            },
        )
        staging.replace(target)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return target


def _write(path: Path, payload: dict) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
