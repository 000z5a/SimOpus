"""Rank process entry of the torchrun task.

``torchrun`` starts this module in every rank with the specification the task wrote. The
rank selects its device, builds the fixture, executes the passes of its launch over every
run point with their markers and observations delivered in this process, writes its raw
records to ``<work_dir>/rank-<rank>.jsonl`` and closes the fixture. ``rank-<rank>.done``
holds the rank's process identity and tells the task that the rank finished all of its work.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--spec", type=Path, required=True)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    from simopus.sdk.collector.adapters.catalog import get_collection_adapter
    from simopus.sdk.collector.records import RunPoint, dump_records
    from simopus.sdk.collector.tasks.base import CollectionContext
    from simopus.sdk.collector.tasks.simple import PointRunner
    from simopus.sdk.collector.tasks.torchrun import rank_identity
    from simopus.utils.streams import flush_standard_streams, write_whole_lines

    # The ranks of a group write to the same two streams.
    write_whole_lines()

    spec = json.loads(args.spec.read_text(encoding="utf-8"))
    rank, local_rank = rank_identity()
    work_dir = Path(spec["work_dir"])
    collection_adapter = get_collection_adapter(spec["collection_adapter"])
    # The Collection as this launch holds it: its passes, their timer and regions.
    collection = collection_adapter.collection(spec["collection"]).for_passes(
        spec["passes"]
    )
    task = collection.task
    points = [
        RunPoint(int(point["index"]), point.get("op"), dict(point["inputs"]))
        for point in spec["points"]
    ]

    import torch

    torch.cuda.set_device(local_rank)
    # Every rank draws the same synthetic inputs.
    torch.manual_seed(0)
    try:
        import numpy

        numpy.random.seed(0)
    except ImportError:
        pass

    context = CollectionContext(
        collection_adapter=collection_adapter(),
        collection=collection,
        gpu=spec["gpu"],
        device=local_rank,
        backend=spec["backend"],
        work_dir=work_dir,
        options=spec["options"],
        logger=logging.getLogger(f"simopus.collector.rank{rank}"),
    )
    records = work_dir / f"rank-{rank}.jsonl"
    runner = PointRunner(context, task.builder, task.fixture, rank=rank)
    for pass_ in collection.passes:
        for point in points:
            dump_records(records, runner.execute(point, pass_))
    done = work_dir / f"rank-{rank}.done"
    identity = json.dumps({"rank": rank, "local_rank": local_rank, "pid": os.getpid()})
    hard = getattr(task, "exit", "clean") == "hard"
    if hard:
        torch.cuda.synchronize()
    # However the rank leaves, it closes its fixture first: nothing else releases what
    # only this process can release, such as shared memory that it created.
    runner.close()
    dump_records(records, runner.recorder.drain())
    done.write_text(identity + "\n", encoding="utf-8")
    if hard:
        # The teardown of the interpreter can hang in the process groups of this target;
        # the records are on disk.
        flush_standard_streams()
        os._exit(0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
