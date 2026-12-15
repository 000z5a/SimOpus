"""Convert version 1 run provenance files to the current contracts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from simopus.schema import (
    DASHBOARD_PREDICTION_RUN_SCHEMA_VERSION,
    DASHBOARD_REAL_RUN_SCHEMA_VERSION,
    RUN_IDENTITY_SCHEMA_VERSION,
)
from simopus.sdk import PredictionRunManifest, RealRunManifest, RunIdentity


def _unique_fields(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("JSON objects must have unique fields")
    return fields


def _convert_record(record, contract, current_version):
    version = record["schema_version"]
    if type(version) is int and version == 1:
        commit_fields = [field for field in record if field.endswith("_commit")]
        if len(commit_fields) != 1 or commit_fields[0] == "simopus_commit":
            raise ValueError("Version 1 provenance must have one source commit field")
        record["simopus_commit"] = record.pop(commit_fields[0])
        record["schema_version"] = current_version
    contract.from_dict(record)


def _convert_document(document):
    if not isinstance(document, dict):
        raise ValueError("Expected a JSON object")
    measurement_type = document.get("measurement_type")
    if measurement_type == "model_forward":
        _convert_record(
            document, PredictionRunManifest, DASHBOARD_PREDICTION_RUN_SCHEMA_VERSION
        )
    elif measurement_type == "real_serving":
        _convert_record(document, RealRunManifest, DASHBOARD_REAL_RUN_SCHEMA_VERSION)
    elif "profiles" in document:
        for profile in document["profiles"]:
            _convert_record(
                profile["source_run"], RunIdentity, RUN_IDENTITY_SCHEMA_VERSION
            )
    elif "parameter_sets" in document:
        for parameters in document["parameter_sets"]:
            for run in parameters["evidence"]["source_runs"]:
                _convert_record(run, RunIdentity, RUN_IDENTITY_SCHEMA_VERSION)
    else:
        _convert_record(document, RunIdentity, RUN_IDENTITY_SCHEMA_VERSION)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Original JSON document")
    parser.add_argument(
        "output", type=Path, help="Path for the converted JSON document"
    )
    args = parser.parse_args()
    try:
        document = json.loads(
            args.source.read_text(encoding="utf-8"), object_pairs_hook=_unique_fields
        )
        _convert_document(document)
        encoded = (json.dumps(document, indent=2, allow_nan=False) + "\n").encode(
            "utf-8"
        )
        output = args.output.open("xb")
        try:
            with output:
                output.write(encoded)
        except OSError:
            args.output.unlink(missing_ok=True)
            raise
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
