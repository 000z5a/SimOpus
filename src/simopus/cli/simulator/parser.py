"""Serving simulation inputs, above SDK and workload implementations."""

from __future__ import annotations

from pathlib import Path
import sys

from simopus.cli.common import Command
from simopus.utils.directories import work_dir


def configure(parser: Command) -> None:
    parser.description = "Run a simulated SGLang server with a workload."
    run = parser.add_action(
        "run",
        "Run a server configuration with a workload configuration.",
        "simopus.cli.simulator.runtime.session",
        "command",
    )
    run.add_argument(
        "--server-config",
        type=Path,
        required=True,
        help="Server configuration, a YAML or JSON file: SGLang server arguments "
        "(server_args), SGLang Simulator settings (simulation) and, optionally, "
        "environment variables of the server (env).",
    )
    run.add_argument(
        "--workload-config",
        type=Path,
        required=True,
        help="Workload configuration, a YAML or JSON file: a fixed_length workload or "
        "a native AgentX Harness configuration.",
    )
    run.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output directory, which the command creates; it must not exist.",
    )
    run.add_argument(
        "--perfdb-dir",
        type=Path,
        help="Directory that holds perfdb.sqlite (default: SIMOPUS_PERFDB_DIR).",
    )
    client = work_dir() / "agentx/venv/bin/python"
    run.add_argument(
        "--client-python",
        type=Path,
        default=client if client.exists() else Path(sys.executable),
        help="Python interpreter of the AgentX Harness, for a Harness workload: "
        "agentx/venv/bin/python in the work directory (SIMOPUS_WORK_DIR), when that file "
        "exists; otherwise the one running simopus (default: %(default)s).",
    )
