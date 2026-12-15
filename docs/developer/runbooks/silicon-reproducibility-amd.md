# AMD silicon reproducibility

Apply this policy before production PerfDB captures. It owns host contention, GPU performance
policy, provenance, and restoration; collection commands live in
[Run a collection](standard-collection.md).

## Safety rules

1. Use reserved GPUs and stop only processes you own.
2. Record the exact image, driver, ROCm, framework, operator-library, firmware, power, and clock
   state of every collection run.
3. Change host GPU policy only when authorized.
4. Verify every requested policy change; a successful command is not proof that firmware applied it.
5. Restore the site's default policy when the run ends.

SimOpus collectors intentionally do not change global GPU policy.

## 1. Preflight

On the host:

```bash
rocm-smi --showpids
rocm-smi --showproductname
rocm-smi --showperflevel
rocm-smi --showclocks
```

`rocm-smi` and the runtime do not always give a GPU the same number: pair them before selecting
the target GPUs ([GPU numbers](standard-collection.md#gpu-numbers)). Read
`/proc/sys/kernel/numa_balancing` as well: with 1, start an Engine collection with
[a memory policy, on CPUs of its own](standard-collection.md#a-host-with-automatic-numa-balancing).
Read the frequency a busy core of each socket runs at, too:
`/sys/devices/system/cpu/cpu<n>/cpufreq/scaling_cur_freq` while a loop pinned to core `n` runs
(`taskset -c <n>`). On one host a socket ran its busy cores at 0.6 GHz and the other at 3.7 GHz,
and a pinned loop was six times slower on the first. Give the collection the CPUs of the faster
socket. On the slow one, a DeepSeek V4.1 Flash Engine at TP2 needed 35 minutes to its first run
point instead of 14 and lost run points to their checks, and the 21 run points of an MLA module
Collection took 255 s instead of 57 s.

`rocm-smi --showpids` must show no process on the target GPUs. A process reporting zero VRAM can
still retain a runtime context; identify its owner before stopping it. `simopus collector --run`
[records a `rocm-smi` check](standard-collection.md#gpu-check) before the first Collection of a run
and after every Collection (after each start of a Collection that starts its target more than
once), but a busy GPU does not stop it. Enforcing an idle node is the operator's step.

A host warning that idle devices are in a low-power state is expected before workload launch
and is not itself a failed preflight.

## 2. Set high performance level

If site policy permits, set the performance level of the target GPUs to high with `rocm-smi` or
`amd-smi`. Limit the change to allocated devices when necessary. Changing policy usually requires
root. Read the level back afterward:

```bash
rocm-smi --showperflevel
```

Many containers can read SMI state but cannot write sysfs. Change the policy on the host, or use an
explicitly privileged maintenance container approved by the site. Do not broaden privileges merely
to make a benchmark script convenient.

## 3. Optional deterministic clock

Some MI300-class firmware supports a soft GFXCLK cap. This is not a portable default. MI350
firmware may expose different controls or none. Select a value from SKU/site guidance and verify
the resulting clocks and performance level. Record the requested and observed values.

References:

- [MI300X deterministic clock guidance](https://instinct.docs.amd.com/projects/amdgpu-docs/en/docs-30.30.1/system-optimization/mi300x.html#deterministic-clock)
- [AMD SMI performance determinism](https://rocm.docs.amd.com/projects/amdsmi/en/latest/conceptual/perf-determinism.html)

## 4. During collection

- Prefer a node without unrelated GPU, CPU, storage, or network work.
- Avoid thermal transients immediately after a different high-power workload.
- Use one exact software stack and framework version for the entire run.
- Keep raw logs: the PerfDB holds the output of the workers of a run, with that of the rank
  groups and servers they start ([logs and run files](standard-collection.md#logs-and-run-files)),
  and the output of every `rocm-smi` check of the run.
- Repeat a small fixed sentinel shape before and after a long run; investigate material drift.

When the task authorizes a shared node, measurements may instead declare
a selected-device observation protocol before measurement starts. Bind the devices,
source/runtime and available capacity; retain sampled client/queue ownership,
process/container identity, clock/load observations, read intervals and gaps, and
positive block boundaries. Keep those conditions and their limitations in the
evidence retained with the run.
Unknown ownership or incomplete reads exclude affected blocks; independently closed
valid blocks may survive a later failure.

`simopus collector --run` performs no selected-device observation of its own: it
measures on the GPUs its container sees (`HIP_VISIBLE_DEVICES`) and records the
node-wide `rocm-smi` check. Make these observations yourself, for example with the
[helpers below](#process-runtime-and-completion-evidence).
Keep source/runtime/plan identity, the run's rows and output, errors and owned cleanup;
a shared-node run does not qualify timing or establish continuous isolation.

Sampled selected-context evidence does not establish total retained-VRAM ownership,
absence between samples, or node-wide exclusivity. Preserve these limits explicitly;
never infer zero allocation from a missing counter. Shared-node authorization does
not waive source, observer, stream, correctness, coverage or accuracy checks, or
make a component-cost segment a qualified end-to-end benchmark point.

## 5. Restore and release

Restore the site's default policy, then read the state of the GPUs:

```bash
rocm-smi --showperflevel
rocm-smi --showclocks
rocm-smi --showpids
```

Confirm that policy is back to the site default and no owned process remains before releasing the
reservation.

## Required provenance

Capture effective settings at the process that executes the work. A container's initial
`Config.Env` does not include overrides supplied by an inner launcher to a server or worker.
Retain the launcher's exact source and command, the parent/child process identities, and the
allowlisted runtime settings observed by the worker. Keep credentials and unrelated environment
values out of evidence. When direct observation is unavailable, preserve that gap and distinguish
source-derived settings from observed process state. A CPU replay must select its tokenizer and
other runtime branches from that same effective configuration, rather than container defaults.

At minimum retain:

- host/reservation and GPU SKU/count;
- container image digest or immutable tag;
- SimOpus commit;
- model ID and revision;
- driver, ROCm, PyTorch, SGLang, Aiter, RCCL, CK, and kernel source revisions;
- requested and observed power/performance/clock state;
- ambient/site notes relevant to throttling;
- collection start/end time and raw logs.

A collection run records its GPU, its model, the probed software stack, its start and end
time and what its workers wrote in the PerfDB. `simopus collector --run` stores its command
line, its complete plan and, when they are known, its image and the SimOpus commit in the
table `invocation`, every `rocm-smi` check of a run in the table `run_gpu_check` and what
every worker process of a run was given to execute in the table `run_worker`
([what a run records](standard-collection.md#what-a-run-records)). Retain the
other items yourself.

## Process, runtime and completion evidence

The [silicon-ops helper registry](../../../.agents/skills/simopus-silicon-ops/scripts/README.md) owns the
six small workflow tools of this section. `owned_process_wait.py` keeps exit status
separate from an ownership error racing with exit. `selected_kfd_owners.py`
reads the queue and VRAM owners of explicitly selected devices only, using exact
PID births and Docker cgroups; its `observe_contexts` reads the identities and
queue bindings of every KFD process of the host, without VRAM. Incomplete or
foreign evidence stays visible. `native_hip_identity.py`
checks the actual already-loaded HIP library and ordered hardware identity in
a separate authorized probe. It loads no weights and establishes no timing.

For native HTTP readiness, `native_http_readiness.py` retains a bounded deferred
idle/cache-reset response before clients. Bind the actual source API and use an
HTTP deadline longer than the native idle deadline. `native_rpc_receipts.py`
retains named status fields and rejects false or unknown success; a queued or
void return still needs its own completion observation.

For relocated CPU exports, `closed_cpu_result.py` binds a zero-exit original
controller, the export inventory and result/outcome originals of the recorded sizes.
A null optional outer result can coexist with a complete original export; do
not repair the old receipt or repeat a completed benchmark to change bookkeeping.
This verifies workflow completion only. The caller still owns actors, source,
phase, requests, costs, numerical equivalence and measurement qualification.
