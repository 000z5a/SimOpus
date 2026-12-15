"""Commands and their actions, usage errors and summaries shared by the four commands."""

from __future__ import annotations
import argparse
from typing import Any
import importlib
import sys
from collections.abc import Iterable
from functools import partial


class UsageError(Exception):
    """Arguments that parse but cannot be used together.

    ``simopus.cli.router`` reports the message through the action's ``argparse`` parser,
    which prints the usage line and exits with status 2.
    """


def print_summary(title: str, rows: Iterable[tuple[str, object]]) -> None:
    """Write a human-readable footer without changing machine-readable stdout."""
    print(f"\n{title}", file=sys.stderr)
    for label, value in rows:
        print(
            f"  {label}: {value if value is not None else 'not recorded'}",
            file=sys.stderr,
        )


def _call(module: str, function: str, args: argparse.Namespace) -> int | None:
    """Import ``module`` when its action runs and execute ``function(args)``."""
    return getattr(importlib.import_module(module), function)(args)


class Command(argparse.ArgumentParser):
    """A command of ``simopus``; one of its options names the action it executes.

    Each action has a parser of its own for the arguments that go with it. The first
    action option on the command line selects that parser, wherever it stands
    (``simopus perfdb --tail 3 --list``); every other argument goes to the parser as it
    stands.
    """

    def __init__(self, **options: Any) -> None:
        # An abbreviated action option would be accepted here and select no parser.
        super().__init__(allow_abbrev=False, **options)
        self.epilog = f"`{self.prog} --<action> --help` lists the options of an action."
        self.action_parsers: dict[str, argparse.ArgumentParser] = {}
        self._action_options = self.add_argument_group(
            "actions"
        ).add_mutually_exclusive_group(required=True)

    def add_action(
        self,
        name: str,
        summary: str,
        module: str,
        function: str = "run",
        **parser_options: Any,
    ) -> argparse.ArgumentParser:
        """Add the action ``--name`` and return the parser of the arguments that go with it.

        ``function`` of ``module`` executes the action; the module is imported when the
        action runs. ``parser_options`` are further arguments of that ``ArgumentParser``.
        """
        option = f"--{name}"
        self._action_options.add_argument(option, action="store_true", help=summary)
        parser = argparse.ArgumentParser(prog=f"{self.prog} {option}", **parser_options)
        parser.set_defaults(_parser=parser, _handler=partial(_call, module, function))
        self.action_parsers[option] = parser
        return parser

    def parse_known_args(self, args=None, namespace=None):
        """Parse the arguments of the command with the parser of the action they name."""
        for position, argument in enumerate(args):
            if argument in self.action_parsers:
                rest = [*args[:position], *args[position + 1 :]]
                return self.action_parsers[argument].parse_known_args(rest, namespace)
        # No action option: print the help of the command, or report that it needs one.
        return super().parse_known_args(args, namespace)
