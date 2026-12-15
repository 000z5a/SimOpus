"""Read selected KFD queue/VRAM owners without importing or initializing ROCm.

Contract and removal conditions: .agents/skills/simopus-silicon-ops/scripts/README.md.
Callers own reservation checks and process control; this helper never starts or stops work.
Incomplete process sysfs samples are retried finitely, never replaced by zero.
Already observed foreign selected-device activity cannot disappear in a retry.
"""

from pathlib import Path
import argparse
import json
import math
import re
import sys
from time import sleep, time_ns

_PCI = re.compile(r"^[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]$")
_CID = re.compile(r"^[0-9a-f]{64}$")


class KfdSnapshotUnavailable(RuntimeError):
    """No complete ownership snapshot was obtained; callers must fail closed."""

    def __init__(self, attempts, partial_foreign):
        super().__init__(
            f"KFD ownership unavailable after {len(attempts)} incomplete sample(s); "
            f"foreign selected activity retained: {len(partial_foreign)}"
        )
        self.attempts = attempts
        self.partial_foreign = partial_foreign


class KfdContextSnapshotUnavailable(RuntimeError):
    """A global identity read is unresolved; retain evidence for its caller."""

    def __init__(self, gaps, observed):
        super().__init__("Global KFD context identities are incomplete or changed")
        self.attempts = gaps
        self.partial_observed = observed
        self.partial_foreign = [row for row in observed if row["owned"] is False]


class _IncompleteProcess(Exception):
    def __init__(self, error, row):
        self.error = error
        self.row = row
        self.partial_foreign = (
            [row.copy()] if not row["owned"] and (row["queues"] or row["vram"]) else []
        )


def _birth(proc):
    value = (proc / "stat").read_text().rsplit(")", 1)[1].split()[19]
    if not value.isdigit():
        raise ValueError("Malformed process birth")
    return value


def _owns(cgroup, owned_cid):
    if owned_cid is None:
        return False
    return bool(
        re.search(r"/docker-" + owned_cid + r"\.scope(?:/|$)", cgroup, re.M)
        or re.search(r"/docker/" + owned_cid + r"(?:/|$)", cgroup, re.M)
    )


def _mapping(sys_root):
    result = {}
    for node in (sys_root / "class/kfd/kfd/topology/nodes").iterdir():
        gpuid = int((node / "gpu_id").read_text().strip())
        if gpuid == 0:
            continue
        properties = dict(
            line.split(maxsplit=1)
            for line in (node / "properties").read_text().splitlines()
        )
        render = "renderD" + properties["drm_render_minor"]
        device = (sys_root / "class/drm" / render / "device").resolve(strict=True)
        pci = device.name.lower()
        if not _PCI.fullmatch(pci) or gpuid <= 0 or gpuid in result:
            raise ValueError("Ambiguous or malformed KFD topology")
        result[gpuid] = dict(gpuid=gpuid, pci=pci, render=render, device=str(device))
    return result


def _context_pids(root):
    names = [path.name for path in root.iterdir()]
    if any(
        not name.isdigit() or int(name) <= 0 or str(int(name)) != name for name in names
    ):
        raise ValueError("Malformed global KFD PID inventory")
    return sorted(names, key=int)


def _context_names(process):
    names = sorted(
        path.name for path in process.iterdir() if path.name.startswith("context_")
    )
    if any(not re.fullmatch(r"context_[0-9]+", name) for name in names):
        raise ValueError("Unknown KFD process-context layout")
    return names


def _context_queues(process, mapping, rows):
    contexts = _context_names(process)
    for context in ["", *contexts]:
        queue_root = process / context / "queues"
        names = sorted(path.name for path in queue_root.iterdir())
        for name in names:
            gpuid = int((queue_root / name / "gpuid").read_text().strip())
            row = dict(context=context or "primary", queue=name, gpuid=gpuid)
            rows.append(row)
            if gpuid not in mapping:
                raise ValueError("Queue has unknown KFD gpuid")
            row.update(mapping[gpuid])
        if sorted(path.name for path in queue_root.iterdir()) != names:
            raise ValueError("KFD queue inventory changed during observation")
    if _context_names(process) != contexts:
        raise ValueError("KFD process-context inventory changed during observation")


def observe_contexts(owned_cid=None, *, sys_root=Path("/sys"), proc_root=Path("/proc")):
    """Observe all host KFD identities and queue bindings, without VRAM reads.

    Unlike selected activity, ``foreign`` includes an idle process with no
    queues or allocation. Admission belongs to the caller. Bracket selected
    counter sampling with this read when global identity coverage is required;
    this function neither fills missing counters nor changes ``observe``.
    """
    if owned_cid is not None and (
        not isinstance(owned_cid, str) or not _CID.fullmatch(owned_cid)
    ):
        raise ValueError("A complete lowercase Docker container ID is required")
    sys_root, proc_root = Path(sys_root), Path(proc_root)
    started, observed = time_ns(), []
    stage, current_pid = "mapping", None
    try:
        mapping = _mapping(sys_root)
        process_root = sys_root / "class/kfd/kfd/proc"
        stage = "initial_pid_inventory"
        pids = _context_pids(process_root)
        for name in pids:
            stage, current_pid = "process_identity_and_queues", int(name)
            proc = proc_root / name
            row = dict(pid=current_pid, birth=None, cgroup=None, owned=None, queues=[])
            observed.append(row)
            row["birth"] = _birth(proc)
            row["cgroup"] = (proc / "cgroup").read_text()
            row["owned"] = _owns(row["cgroup"], owned_cid)
            _context_queues(process_root / name, mapping, row["queues"])
            if (_birth(proc), (proc / "cgroup").read_text()) != (
                row["birth"],
                row["cgroup"],
            ):
                raise ValueError("PID birth or cgroup changed during observation")
        stage, current_pid = "final_pid_inventory", None
        if _context_pids(process_root) != pids:
            raise ValueError("Global KFD PID inventory changed during observation")
        for row in observed:
            stage, current_pid = "final_process_identity", row["pid"]
            proc = proc_root / str(row["pid"])
            if (_birth(proc), (proc / "cgroup").read_text()) != (
                row["birth"],
                row["cgroup"],
            ):
                raise ValueError("PID birth or cgroup changed during observation")
        stage, current_pid = "closing_pid_inventory", None
        if _context_pids(process_root) != pids:
            raise ValueError("Global KFD PID inventory changed during observation")
    except (OSError, ValueError, KeyError, IndexError) as error:
        gap = dict(stage=stage, pid=current_pid, error=repr(error), time_ns=time_ns())
        raise KfdContextSnapshotUnavailable([gap], observed) from error
    return dict(
        schema="kfd-context-identities-v1",
        identity_scope="host_global_kfd_processes",
        owned_cid=owned_cid,
        mapping=list(mapping.values()),
        observed=observed,
        foreign=[row for row in observed if not row["owned"]],
        pid_inventory_before=[int(name) for name in pids],
        pid_inventory_after=[int(name) for name in pids],
        vram_counters=dict(status="NOT_REQUESTED", values="UNKNOWN"),
        node_counter_complete=False,
        continuous_isolation_proven=False,
        observer_initialized_ROCm=False,
        query_started_ns=started,
        time_ns=time_ns(),
        sys_root=str(sys_root),
        proc_root=str(proc_root),
    )


def _process(process, proc_root, mapping, selected, owned_cid):
    pid = int(process.name)
    if pid <= 0:
        raise ValueError("Invalid KFD process identity")
    proc = proc_root / process.name
    row = dict(pid=pid, birth=None, cgroup=None, queues=[], vram=[], owned=False)
    try:
        identity_error = None
        try:
            row["birth"] = _birth(proc)
            row["cgroup"] = (proc / "cgroup").read_text()
            row["owned"] = _owns(row["cgroup"], owned_cid)
        except FileNotFoundError as error:
            # KFD removal can lag /proc removal. Defer only the missing identity,
            # then require a complete selected-queue/VRAM read. Never interpret
            # missing queue/VRAM attributes as zero selected activity.
            identity_error = error
        for queue in (process / "queues").iterdir():
            gpuid = int((queue / "gpuid").read_text().strip())
            if gpuid not in mapping:
                raise ValueError("Queue has unknown KFD gpuid")
            if mapping[gpuid]["pci"] in selected:
                row["queues"].append(dict(queue=queue.name, **mapping[gpuid]))
        for gpuid, device in mapping.items():
            if device["pci"] not in selected:
                continue
            value = int((process / f"vram_{gpuid}").read_text().strip())
            if value < 0:
                raise ValueError("Negative KFD VRAM")
            if value:
                row["vram"].append(dict(bytes=value, **device))
        if identity_error is None:
            try:
                if _birth(proc) != row["birth"]:
                    raise ValueError("PID birth changed during KFD observation")
            except FileNotFoundError as error:
                identity_error = error
        if identity_error is not None:
            if row["queues"] or row["vram"]:
                raise identity_error
            row["inactive_identity_gap"] = dict(
                missing_path=str(identity_error.filename),
                error=str(identity_error),
                selected_queue_scan_complete=True,
                selected_vram_explicitly_zero=True,
            )
        return row
    except FileNotFoundError as error:
        # Creation/removal of per-process attributes is not atomic. Do not use
        # exists() or an absent individual attribute as proof of zero ownership.
        raise _IncompleteProcess(error, row) from error


def _snapshot(selected, owned_cid, sys_root, proc_root):
    mapping = _mapping(sys_root)
    if not selected <= {row["pci"] for row in mapping.values()}:
        raise ValueError("Selected PCI missing from live KFD topology")
    observations, foreign, inactive_identity_gaps = [], [], []
    processes = sorted(
        (sys_root / "class/kfd/kfd/proc").iterdir(), key=lambda path: int(path.name)
    )
    for process in processes:
        try:
            row = _process(process, proc_root, mapping, selected, owned_cid)
        except _IncompleteProcess as error:
            # Retain earlier complete foreign evidence as well as this process's
            # selected activity. Resampling must not wash an isolation failure out.
            error.partial_foreign = foreign + error.partial_foreign
            raise
        if row["queues"] or row["vram"]:
            observations.append(row)
            if not row["owned"]:
                foreign.append(row)
        if "inactive_identity_gap" in row:
            inactive_identity_gaps.append(
                dict(pid=row["pid"], birth=row["birth"], **row["inactive_identity_gap"])
            )
    memory = []
    for device in mapping.values():
        if device["pci"] in selected:
            root = Path(device["device"])
            used = int((root / "mem_info_vram_used").read_text())
            total = int((root / "mem_info_vram_total").read_text())
            if not 0 <= used <= total:
                raise ValueError("Invalid device VRAM counters")
            memory.append(dict(**device, used_vram_bytes=used, total_vram_bytes=total))
    return dict(
        schema="selected-kfd-owners-v1",
        mapping=list(mapping.values()),
        selected_pcis=sorted(selected),
        owned_cid=owned_cid,
        observed=observations,
        foreign=foreign,
        inactive_identity_gaps=inactive_identity_gaps,
        memory=memory,
        observer_initialized_ROCm=False,
        sys_root=str(sys_root),
        proc_root=str(proc_root),
    )


def observe(
    selected_pcis,
    owned_cid=None,
    *,
    sys_root=Path("/sys"),
    proc_root=Path("/proc"),
    max_attempts=3,
    retry_delay_seconds=0.01,
):
    """Return a complete snapshot or fail closed with retained incomplete evidence.

    A missing process attribute may trigger a bounded full resample. Permission,
    malformed-state and PID-reuse errors propagate immediately. Any already seen
    foreign selected activity also prevents a retry from producing a free result.
    This is a sampled observation, not a reservation or continuous-isolation proof.
    """
    if isinstance(selected_pcis, str) or not selected_pcis:
        raise ValueError("An explicit nonempty PCI sequence is required")
    selected = {p.lower() for p in selected_pcis}
    if not all(_PCI.fullmatch(p) for p in selected):
        raise ValueError("Malformed selected PCI")
    if owned_cid is not None and not _CID.fullmatch(owned_cid):
        raise ValueError("A complete lowercase Docker container ID is required")
    if (
        type(max_attempts) is not int
        or not 1 <= max_attempts <= 10
        or not math.isfinite(retry_delay_seconds)
        or not 0 <= retry_delay_seconds <= 0.1
    ):
        raise ValueError("Invalid bounded snapshot retry policy")
    start = time_ns()
    attempts = []
    for attempt in range(1, max_attempts + 1):
        try:
            result = _snapshot(selected, owned_cid, Path(sys_root), Path(proc_root))
        except _IncompleteProcess as error:
            attempts.append(
                dict(
                    attempt=attempt,
                    pid=error.row["pid"],
                    birth=error.row["birth"],
                    missing_path=str(error.error.filename),
                    error=str(error.error),
                    time_ns=time_ns(),
                )
            )
            if error.partial_foreign or attempt == max_attempts:
                raise KfdSnapshotUnavailable(attempts, error.partial_foreign) from error
            sleep(retry_delay_seconds)
        else:
            result.update(
                query_started_ns=start,
                time_ns=time_ns(),
                observation_attempts=attempt,
                incomplete_attempts=attempts,
            )
            return result
    raise AssertionError("Finite observation loop exhausted without an outcome")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pci", action="append", required=True)
    parser.add_argument("--owned-cid")
    args = parser.parse_args()
    try:
        result = observe(args.pci, args.owned_cid)
    except KfdSnapshotUnavailable as error:
        print(
            json.dumps(
                dict(
                    status="unavailable",
                    incomplete_attempts=error.attempts,
                    partial_foreign=error.partial_foreign,
                )
            ),
            file=sys.stderr,
        )
        raise SystemExit(2) from error
    print(json.dumps(result))


if __name__ == "__main__":
    main()
