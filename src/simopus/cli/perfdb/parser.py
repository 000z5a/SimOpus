"""PerfDB actions and their options."""

from __future__ import annotations
from pathlib import Path
from simopus.cli.common import Command


def configure(parser: Command) -> None:
    init = parser.add_action(
        "init",
        "Initialize a PerfDB with the schema and the metadata a collection needs.",
        "simopus.cli.perfdb.commands",
        function="init",
    )
    init.add_argument(
        "--perfdb-dir",
        type=Path,
        required=True,
        help="directory that holds, or will hold, perfdb.sqlite",
    )
    init.add_argument(
        "--force",
        action="store_true",
        help="replace a perfdb.sqlite that is already there, discarding everything it holds",
    )
    list_ = parser.add_action(
        "list",
        "List the runs stored in a PerfDB.",
        "simopus.cli.perfdb.commands",
        function="list_runs",
    )
    list_.add_argument(
        "--perfdb-dir",
        type=Path,
        help="directory holding perfdb.sqlite (defaults to SIMOPUS_PERFDB_DIR)",
    )
    list_.add_argument(
        "--tail",
        type=int,
        nargs="?",
        const=10,
        metavar="N",
        help="list the most recent N runs (10 when N is omitted)",
    )
    list_.add_argument(
        "--detail",
        action="store_true",
        help="print one record per run, a field per line, with the end time and every software stack field",
    )
