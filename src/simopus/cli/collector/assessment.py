"""Report the assessment of a collection: before its run, or as a dry run's result."""

from __future__ import annotations

import json
import sys

from simopus.utils.streams import write_text

# Exit status of a dry run, by the status of its assessment.
EXIT_STATUS = {"no_known_blocker": 0, "blocked": 1, "incomplete": 2}


def report_before_collection(report):
    """Stop proven blockers before GPU work; keep unknown requirements visible."""
    write_text(sys.stderr, f"Collection assessment: {report.status}\n")
    for finding in report.findings:
        if finding.status != "ok":
            write_text(
                sys.stderr,
                f"[{finding.status}] {finding.area}: {finding.message}\n",
            )
    if report.status == "blocked":
        reasons = "; ".join(f.message for f in report.findings if f.status == "blocked")
        raise RuntimeError(f"Collection cannot start: {reasons}")
    if report.status == "incomplete":
        write_text(
            sys.stderr,
            "Continuing with unassessed requirements; this is not a feasibility pass. Use a small trial before a long scan.\n",
        )


def print_assessment(report, output_format=None):
    """Print the assessment a dry run ends with and return the exit status of the run.

    The status is 0 without a known blocker, 1 for a blocker and 2 for an incomplete
    assessment. ``output_format`` is ``"text"`` (the default) or ``"json"``.
    """
    if output_format == "json":
        print(json.dumps(report.to_dict(), indent=2))
        return EXIT_STATUS[report.status]
    print(f"Collection assessment: {report.status}")
    print("Dry run: nothing collected, nothing stored, no weights loaded.")
    for collection in report.collections:
        print(
            f"[collection] {collection['collection_adapter']}/{collection['collection']}: "
            f"{collection['run_points']} run point(s)"
        )
    for finding in report.findings:
        print(f"[{finding.status}] {finding.area}: {finding.message}")
    for memory in report.memory:
        allocation = (
            "requested budget" if memory.get("budget_only") else "known allocation"
        )
        placement = memory.get("device_index")
        device = "unobserved device" if placement is None else f"cuda:{placement}"
        print(
            f"[{allocation}] {memory['operation']} / {memory['stage']} / {device}: native={memory['native_bytes']} B, collection extra={memory['collector_bytes']} B"
        )
        if memory["unknown"]:
            print("  Not included: " + ", ".join(memory["unknown"]))
    for memory in report.host_memory:
        print(
            f"[host] {memory['operation']}: concurrent known peak={memory['required_host_bytes']} B"
            + (
                "; additional allocations remain unknown"
                if memory["incomplete"]
                else ""
            )
        )
    print("Run a small, explicit job to confirm native loading and execution.")
    return EXIT_STATUS[report.status]
