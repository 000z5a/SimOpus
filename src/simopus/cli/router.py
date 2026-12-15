"""Register the four commands and ``--version``; dispatch the action the command line names."""

from __future__ import annotations
import argparse
import logging
import sys
from simopus import SimOpusError, __version__
from simopus.schema import UnsupportedWorkPointError
from simopus.cli.common import Command, UsageError


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="simopus",
        description="Model-forward prediction, GPU collection, serving simulation and SQLite performance data.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
        help="Print the version of SimOpus, then exit.",
    )
    commands = parser.add_subparsers(
        metavar="<command>", required=True, parser_class=Command
    )
    from simopus.cli.collector.parser import configure as collector
    from simopus.cli.estimator.parser import configure as estimator
    from simopus.cli.simulator.parser import configure as simulator
    from simopus.cli.perfdb.parser import configure as perfdb

    collector(
        commands.add_parser("collector", help="Plan, run and inspect GPU collection.")
    )
    estimator(
        commands.add_parser("estimator", help="Estimate model-forward performance.")
    )
    simulator(commands.add_parser("simulator", help="Run serving simulations on CPU."))
    perfdb(
        commands.add_parser(
            "perfdb", help="List collection runs or initialize a PerfDB."
        )
    )
    return parser


def command_names() -> tuple[str, ...]:
    (commands,) = (
        a for a in build_parser()._actions if isinstance(a, argparse._SubParsersAction)
    )
    return tuple(commands.choices)


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    if not argv:
        parser.print_help()
        return 0
    args = parser.parse_args(argv)
    args._argv = ["simopus", *argv]
    try:
        return int(args._handler(args) or 0)
    except UsageError as error:
        args._parser.error(str(error))
    except SimOpusError as error:
        logging.getLogger(__name__).debug("Command failed", exc_info=True)
        print(f"simopus: {error.code}: {error}", file=sys.stderr)
        if isinstance(error, UnsupportedWorkPointError):
            print(
                "Check the model, precision and parallel layout in your inputs "
                "against the model's supported configurations.",
                file=sys.stderr,
            )
        return 1


__all__ = ["build_parser", "command_names", "main"]
