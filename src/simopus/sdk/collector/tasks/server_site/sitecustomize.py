"""Process-start delivery of the server task.

The server task copies this module beside its probe specification and puts their
directory first on the server's ``PYTHONPATH``. Every Python process loads it at startup.
"""

import json
from pathlib import Path

try:
    from simopus.sdk.collector.tasks.server_entry import install

    specification = Path(__file__).with_name("probe.json")
    install(**json.loads(specification.read_text(encoding="utf-8")))
except Exception as error:
    # Python's site module reports ordinary exceptions and continues into the server.
    raise SystemExit(
        f"Cannot install the SimOpus server probe at {__file__}: {error}"
    ) from error
