"""Process-start injection of the server task.

The server's ``sitecustomize.py`` calls :func:`install` with the adapter and Collection
from its probe specification. The timer registers patches that run when this Python
process imports the framework modules it extends.
"""

from __future__ import annotations


def install(collection_adapter: str, collection: str) -> None:
    """Deliver the server's Collection into this process.

    The process writes a line when the line is complete: the processes of a server
    write to the same two streams.
    """
    from simopus.sdk.collector.adapters.catalog import get_collection_adapter
    from simopus.utils.streams import write_whole_lines

    write_whole_lines()
    target = get_collection_adapter(collection_adapter).collection(collection)
    target.timer.install_in_process(target)


__all__ = ["install"]
