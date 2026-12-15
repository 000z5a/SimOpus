"""Model-forward prediction actions and their options."""

from __future__ import annotations
from pathlib import Path
from simopus.cli.common import Command
from simopus.sdk import DEFAULT_MAX_CASES


def configure(parser: Command) -> None:
    module = "simopus.cli.estimator.commands"
    run = parser.add_action("run", "Run a recipe.", module)
    run.add_argument(
        "--recipe",
        type=Path,
        required=True,
        help="Recipe to run, a YAML file (.yaml or .yml) or a JSON file.",
    )
    run.add_argument(
        "--perfdb-dir",
        type=Path,
        help="Directory that holds perfdb.sqlite (default: SIMOPUS_PERFDB_DIR).",
    )
    run.add_argument(
        "--output",
        dest="output_root",
        type=Path,
        default=Path("results/predictions"),
        help="Parent directory of the result (default: %(default)s).",
    )
    run.add_argument(
        "--release-id",
        help="Release ID, the name of the result directory (default: "
        "prediction-<UTC time>-<random hex>).",
    )
    run.add_argument(
        "--created-at",
        help="Creation time recorded in the result, an ISO 8601 UTC timestamp such as "
        "2026-11-12T00:00:00Z (default: the current time).",
    )
    run.add_argument(
        "--simopus-commit",
        metavar="COMMIT",
        help="Full lowercase Git commit of the loaded SimOpus source, recorded when "
        "the source has no revision of its own (default: the revision of the source; "
        "no revision when it has none).",
    )
    run.add_argument(
        "--perfdb-commit",
        help="Full lowercase Git commit to record as the data revision (default: "
        "unknown for local data).",
    )
    run.add_argument(
        "--max-cases",
        type=int,
        default=DEFAULT_MAX_CASES,
        help="Largest number of cases the recipe may expand to (default: %(default)s).",
    )
    run.add_argument(
        "--case-id",
        action="append",
        default=[],
        help="ID of a case to run, such as case-000003; repeat the option for more "
        "cases (default: every case of the recipe).",
    )
    export = parser.add_action(
        "export-aiperf", "Export predictions to AIPerf.", module, "export"
    )
    export.add_argument(
        "--result",
        dest="release_dir",
        required=True,
        type=Path,
        help="Directory that holds prediction-run-manifest.json: the result of a "
        "recipe run.",
    )
    export.add_argument(
        "--out",
        dest="output_dir",
        required=True,
        type=Path,
        help="Directory to create for the AIPerf summaries; it must not exist and "
        "must lie outside --result.",
    )
