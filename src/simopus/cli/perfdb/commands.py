"""PerfDB commands and terminal output."""

from __future__ import annotations
import argparse
from datetime import datetime
from typing import Any

from simopus.cli.common import UsageError


def init(args: argparse.Namespace) -> int:
    """Initialize a PerfDB: the schema and the metadata a collection needs."""
    from simopus.sdk import init_perfdb

    print(init_perfdb(args.perfdb_dir, force=args.force))
    return 0


def list_runs(args: argparse.Namespace) -> int:
    """Show the selected runs as a summary table or individual records."""
    from simopus import sdk

    try:
        runs = sdk.list_runs(args.perfdb_dir, tail=args.tail)
    except ValueError as error:
        raise UsageError(str(error)) from error
    if not runs:
        print("No collection runs found. Check --perfdb-dir and --tail.")
        return 0
    if args.detail:
        for run in runs:
            _print_detail(run)
    else:
        _print_table(runs)
    return 0


def _field_text(value: object, missing: str) -> str:
    if value is None:
        return missing
    if isinstance(value, list):
        return ", ".join(value) or missing
    return str(value)


def _print_table(runs: list[dict[str, Any]]) -> None:
    fields = (
        "run_id",
        "status",
        "models",
        "gpu",
        "framework",
        "framework_build",
        "rocm",
        "started_at",
    )
    rows = [[*fields, "duration_s", "ops"]]
    for run in runs:
        duration = "-"
        if run["ended_at"] is not None:
            start = datetime.fromisoformat(run["started_at"].replace("Z", "+00:00"))
            end = datetime.fromisoformat(run["ended_at"].replace("Z", "+00:00"))
            duration = f"{(end - start).total_seconds():.1f}"
        cells = [_field_text(run[key], "-") for key in fields]
        rows.append([*cells, duration, _field_text(run["ops"], "-")])

    widths = [max(map(len, column)) for column in zip(*rows)]
    for row in rows:
        print("  ".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip())


def _print_detail(run: dict[str, Any]) -> None:
    labels = {
        "gpu": "GPU",
        "status": "Status",
        "started_at": "Started",
        "ended_at": "Ended",
        "framework": "Framework",
        "framework_build": "Framework build",
        "rocm": "ROCm",
    }
    print(f"Run {run['run_id']}")
    for name, value in run.items():
        if name != "run_id":
            label = labels.get(name, name) + ":"
            print(f"  {label:<16} {_field_text(value, 'not recorded')}".rstrip())
