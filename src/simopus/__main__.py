"""Allow ``python -m simopus`` (same router as the ``simopus`` console script)."""

from __future__ import annotations


from simopus.cli.router import main

if __name__ == "__main__":
    raise SystemExit(main())
