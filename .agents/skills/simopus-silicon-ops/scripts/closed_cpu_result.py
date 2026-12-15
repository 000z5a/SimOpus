"""Bind closed CPU workflow results to unchanged exported originals.

The caller still owns process/container identity, phase/source qualification and
full data readback. This helper never writes receipts or repairs a producer.
"""

from __future__ import annotations

import json
import os
from pathlib import Path, PurePosixPath
import re
import stat


def _pairs(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError("duplicate completion field")
        result[key] = value
    return result


def _constant(_):
    raise ValueError("nonfinite completion value")


def _signature(value):
    return (
        value.st_dev,
        value.st_ino,
        value.st_size,
        value.st_mtime_ns,
        value.st_ctime_ns,
    )


def _read(path, limit):
    path = Path(path)
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    with os.fdopen(os.open(path, flags), "rb") as f:
        before = os.fstat(f.fileno())
        current = path.lstat()
        if (
            not stat.S_ISREG(before.st_mode)
            or not stat.S_ISREG(current.st_mode)
            or (before.st_dev, before.st_ino) != (current.st_dev, current.st_ino)
            or before.st_size > limit
        ):
            raise ValueError("completion original must be a bounded regular file")
        raw = f.read(before.st_size + 1)
        after = os.fstat(f.fileno())
        final = path.lstat()
    if (
        _signature(before) != _signature(after)
        # Windows fstat/lstat timestamp precision can differ. Both channels
        # must remain independently stable and retain the same file identity.
        or _signature(current) != _signature(final)
        or (before.st_dev, before.st_ino) != (final.st_dev, final.st_ino)
        or len(raw) != before.st_size
    ):
        raise ValueError("completion original changed during read")
    try:
        value = json.loads(raw, object_pairs_hook=_pairs, parse_constant=_constant)
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("completion original must be JSON") from exc
    return value, dict(path=str(path), bytes=len(raw))


def _relative(value):
    if type(value) is not str:
        raise ValueError("export path must be relative")
    path = PurePosixPath(value)
    if (
        not value
        or path.is_absolute()
        or ".." in path.parts
        or "\\" in value
        or ":" in value
    ):
        raise ValueError("export path must be relative")
    return path


def read_closed_cpu_result(
    closed_path,
    retained_root,
    *,
    case_id,
    horizon_seconds,
    sdk_revision,
    run_prefix,
):
    """Verify source completion even when its outer optional result is null.

    A null outer result alone cannot pass. The unchanged export inventory must
    bind a complete original result and its separate original raw outcome. Exact
    nonzero exits/guard failures still reject. This is CPU workflow completion,
    never measurement, observer/isolation or native numerical qualification.
    """
    if (
        type(case_id) is not str
        or not case_id
        or type(horizon_seconds) is not int
        or horizon_seconds <= 0
    ):
        raise ValueError("completion requires an explicit case and horizon")
    if type(sdk_revision) is not str or not re.fullmatch("[0-9a-f]{40}", sdk_revision):
        raise ValueError("completion SDK revision is invalid")
    _relative(run_prefix)
    if not run_prefix.endswith("/"):
        raise ValueError("run prefix requires its directory separator")
    root = Path(retained_root)
    closed, closed_ref = _read(closed_path, 2 * 1024**2)
    if (
        type(closed) is not dict
        or type(closed.get("returncode")) is not int
        or closed["returncode"] != 0
        or closed.get("failure", "missing") is not None
    ):
        raise ValueError("original controller did not close successfully")
    inventory, inventory_ref = _read(root / "EXPORT-INVENTORY.json", 8 * 1024**2)
    if type(inventory) is not dict or type(inventory.get("files")) is not list:
        raise ValueError("original export inventory is missing")
    entries = {}
    for ref in inventory["files"]:
        if (
            type(ref) is not dict
            or not {
                "original",
                "original_bytes",
                "retained",
                "compressed",
            }
            <= ref.keys()
        ):
            raise ValueError("export reference fields differ")
        _relative(ref["original"])
        _relative(ref["retained"])
        if ref["original"] in entries:
            raise ValueError("duplicate export original")
        entries[ref["original"]] = ref

    def exported(name):
        if name not in entries:
            raise ValueError("completion export is missing: " + name)
        ref = entries[name]
        if ref["compressed"] is not False:
            raise ValueError(
                "completion JSON must retain its original uncompressed bytes"
            )
        path = root / _relative(ref["retained"])
        if not path.resolve().is_relative_to(root.resolve()):
            raise ValueError("completion export escapes retained root")
        value, observed = _read(path, 2 * 1024**2)
        if (
            type(ref["original_bytes"]) is not int
            or observed["bytes"] != ref["original_bytes"]
        ):
            raise ValueError("completion export bytes differ")
        return value, observed

    producer, result_ref = exported("RESULT.json")
    outcome, outcome_ref = exported(run_prefix + "outcome.json")
    if type(producer) is not dict or producer.get("SDK_revision") != sdk_revision:
        raise ValueError("completion SDK revision differs")
    if producer.get("outcome") != outcome or type(outcome) is not dict:
        raise ValueError("original result and raw outcome differ")
    for key in [
        "completed_workflow",
        "completed_measurement",
        "official_phase_validation_passed",
    ]:
        if outcome.get(key) is not True:
            raise ValueError("original workflow/phase is incomplete")
    if (
        outcome.get("case_id") != case_id
        or type(outcome.get("measurement_horizon_seconds")) is not int
        or outcome["measurement_horizon_seconds"] != horizon_seconds
        or type(outcome.get("client_returncode")) is not int
        or outcome["client_returncode"] != 0
    ):
        raise ValueError("original case/horizon/client completion differs")
    if (
        type(outcome.get("wall_end_ns")) is not int
        or type(closed.get("time_ns")) is not int
        or outcome["wall_end_ns"] > closed["time_ns"]
    ):
        raise ValueError("source completion does not precede controller closure")
    if "result" not in closed or (
        closed["result"] is not None and closed["result"] != producer
    ):
        raise ValueError("original embedded result conflicts with retained result")
    return producer, dict(
        original_closed=closed_ref,
        export_inventory=inventory_ref,
        original_result=result_ref,
        original_raw_outcome=outcome_ref,
        original_closed_result_was_null=closed["result"] is None,
        scope="original CPU workflow completion only; caller still verifies actors, source, full phase/query/token/clock and qualification",
        originals_changed=False,
        new_benchmark=False,
    )
