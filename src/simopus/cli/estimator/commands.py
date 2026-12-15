"""CPU recipe prediction through the existing immutable-release executor."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import uuid
from time import perf_counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from simopus.cli.common import UsageError, print_summary
from simopus.sdk import (
    PREDICTION_SUMMARY_FILENAME,
    BenchmarkRecipe,
    ExpandedCase,
    PerfDBValidator,
    build_prediction_release,
    load_benchmark_recipe,
    perfdb_release_id,
    resolve_data_revision,
    resolve_perfdb_database,
    resolve_sdk_revision,
)

_SUMMARY_NAME = PREDICTION_SUMMARY_FILENAME


def _prepare_inputs(
    args: argparse.Namespace, authored: BenchmarkRecipe
) -> tuple[BenchmarkRecipe, dict[str, Any]]:
    database = resolve_perfdb_database(args.perfdb_dir)
    args.perfdb_dir = database
    data_revision, data_source = resolve_data_revision(args.perfdb_commit)
    args.perfdb_commit = data_revision
    binding: dict[str, Any] = {
        "schema_version": 1,
        "authored_perfdb_release_id": authored.perfdb_release_id,
        "perfdb_revision": {"revision": data_revision, "source": data_source},
    }
    print(f"PerfDB revision: {data_revision or data_source}", file=sys.stderr)
    sdk_revision, sdk_source = resolve_sdk_revision(args.simopus_commit)
    args.simopus_commit = sdk_revision
    binding["simopus_revision"] = {"revision": sdk_revision, "source": sdk_source}
    recorded = "unknown" if sdk_revision is None else f"{sdk_revision} ({sdk_source})"
    print(f"SimOpus revision: {recorded}", file=sys.stderr)
    now = datetime.now(timezone.utc)
    args.created_at = args.created_at or now.isoformat()
    args.release_id = args.release_id or (
        f"prediction-{now:%Y%m%dt%H%M%S%fz}-{uuid.uuid4().hex[:8]}"
    )
    return replace(
        authored, perfdb_release_id=perfdb_release_id(data_revision)
    ), binding


def progress(number: int, total: int, case: ExpandedCase) -> None:
    print(
        f"case {number}/{total}: {case.recipe_id} {case.case_id}",
        file=sys.stderr,
        flush=True,
    )


def _print_substitution_warning(summary_path: Path) -> None:
    if not summary_path.is_file():
        return
    with summary_path.open(encoding="utf-8", newline="") as stream:
        affected = [
            row
            for row in csv.DictReader(stream)
            if row.get("has_substitutions") == "True"
        ]
    if affected:
        print(
            f"Warning: recorded queries used configuration substitutions in {len(affected)} case(s). "
            f"See has_substitutions and substitutions in {summary_path.resolve()}; "
            "prediction-results/ contains requested_key, resolved_key, and the reasons. "
            "An exact lookup does not rule out configuration substitutions.",
            file=sys.stderr,
        )


def extrapolated_cases(rows: Iterable[Mapping[str, str]]) -> int:
    """Count the rows of a ``summary.csv`` that hold a lookup outside the measured range."""
    return sum("extrapolated" in row["resolutions"].split(";") for row in rows)


def _print_run_summary(target: Path, elapsed: float) -> None:
    path = target / _SUMMARY_NAME
    rows = []
    if path.is_file():
        with path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
    first = rows[0] if rows else {}
    details: list[tuple[str, object]] = [
        ("Scope", "analytical estimate; not a serving run or GPU accuracy check"),
        ("Model", first.get("model")),
        ("Target GPU", first.get("gpu")),
        (
            "Framework",
            " ".join(
                first.get(k, "") for k in ("framework", "framework_version")
            ).strip()
            or None,
        ),
        ("Completed cases", len(rows) if path.is_file() else None),
        (
            "Cases with a lookup outside the measured range",
            extrapolated_cases(rows) if path.is_file() else None,
        ),
        ("Prediction and packaging wall time", f"{elapsed:.2f} s"),
        ("Result", target.resolve()),
        ("CSV", path.resolve()),
    ]
    if len(rows) == 1:
        details.extend(
            [
                (
                    "TTFT (ms)",
                    "N/A (decode-only)"
                    if first.get("mode") == "static_decode"
                    else first.get("ttft_ms"),
                ),
                ("Mean decode time per token (ms)", first.get("tpot_ms")),
            ]
        )
    print_summary("Estimator completed", details)


def execute(
    args: argparse.Namespace,
    *,
    perfdb_validator: PerfDBValidator | None = None,
    prepare_inputs: Callable[
        [argparse.Namespace, BenchmarkRecipe], tuple[BenchmarkRecipe, Mapping[str, Any]]
    ]
    | None = None,
    progress: Callable[[int, int, ExpandedCase], None] | None = None,
) -> int:
    """Execute parsed prediction arguments."""
    authored = None
    effective = None
    binding = None
    if prepare_inputs is not None:
        try:
            authored = load_benchmark_recipe(args.recipe)
        except (OSError, json.JSONDecodeError, yaml.YAMLError) as error:
            raise UsageError(
                f"Cannot read recipe {args.recipe}: {error}. "
                "Check --recipe, the file permissions and the YAML/JSON syntax."
            ) from error
        effective, binding = prepare_inputs(args, authored)
    started = perf_counter()
    target = build_prediction_release(
        effective or args.recipe,
        args.perfdb_dir,
        args.output_root,
        release_id=args.release_id,
        created_at=args.created_at,
        simopus_commit=args.simopus_commit,
        perfdb_commit=args.perfdb_commit,
        max_cases=args.max_cases,
        case_ids=args.case_id,
        perfdb_validator=perfdb_validator,
        authored_recipe=authored,
        input_binding=binding,
        summary_csv=prepare_inputs is not None,
        progress=progress,
    )
    if prepare_inputs is None:
        print(target)
    else:
        print(f"Prediction release: {target.resolve()}")
        print(f"CSV: {(target / _SUMMARY_NAME).resolve()}")
        _print_substitution_warning(target / _SUMMARY_NAME)
        _print_run_summary(target, perf_counter() - started)
    return 0


def run(args: argparse.Namespace) -> int:
    """Execute ``simopus estimator --run`` behind the production PerfDB gate."""
    from simopus.sdk import validate_perfdb_directory

    return int(
        execute(
            args,
            perfdb_validator=validate_perfdb_directory,
            prepare_inputs=_prepare_inputs,
            progress=progress,
        )
    )


def export(args: argparse.Namespace) -> None:
    """Execute ``simopus estimator --export-aiperf``."""
    from simopus.sdk import export_aiperf

    print(export_aiperf(args.release_dir, args.output_dir))


__all__ = ["export", "run"]
