"""Observe whether the framework logged a message while a target ran."""

from __future__ import annotations

import logging
import re
from types import TracebackType


class LogWatch(logging.Handler):
    """Context manager that notes whether a warning matching ``pattern`` was logged.

    Example::

        with LogWatch(r"sub-optimal") as watch:
            run()
        watch.hit        # True when a warning containing "sub-optimal" was logged
    """

    def __init__(self, pattern: str) -> None:
        super().__init__(level=logging.WARNING)
        self._pattern = re.compile(pattern, re.IGNORECASE)
        self.hit = False

    def emit(self, record: logging.LogRecord) -> None:
        try:
            message = record.getMessage()
        except Exception:  # defensive
            return
        if self._pattern.search(message):
            self.hit = True

    def __enter__(self) -> LogWatch:
        logging.getLogger().addHandler(self)
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        logging.getLogger().removeHandler(self)


__all__ = ["LogWatch"]
