"""Advisory context checks against the selected model configuration."""

from __future__ import annotations

import logging
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from simopus.sdk.estimator.models.umd.description import ModelDescription

logger = logging.getLogger(__name__)
_CHECKED: ContextVar[frozenset[int]] = ContextVar(
    "simopus_context_checked", default=frozenset()
)


def warn_context_range(description: ModelDescription | None, tokens: int) -> None:
    if description is None or id(description) in _CHECKED.get():
        return
    limit = description.geometry.get("max_position_embeddings")
    if type(limit) is int and limit > 0 and tokens > limit:
        logger.warning(
            "Requested context budget %d tokens exceeds max_position_embeddings=%d "
            "in the loaded configuration for %s; continuing the cost estimate. "
            "This does not establish serving support for this context.",
            tokens,
            limit,
            description.model,
        )


@contextmanager
def context_range_warning_scope(*requests: tuple[ModelDescription | None, int]):
    """Check a whole request once, without repeating warnings for its forwards."""
    checked = _CHECKED.get()
    for description, tokens in requests:
        if description is not None and id(description) not in checked:
            warn_context_range(description, tokens)
            checked = checked | {id(description)}
    token = _CHECKED.set(checked)
    try:
        yield
    finally:
        _CHECKED.reset(token)
