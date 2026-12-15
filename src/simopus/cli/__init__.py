"""Lightweight command-line entry point for SimOpus."""

from __future__ import annotations


def main(argv: list[str] | None = None) -> int:
    from simopus.cli.router import main as dispatch

    return dispatch(argv)


__all__ = ["main"]
