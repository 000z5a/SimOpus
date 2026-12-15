---
name: simopus-silicon-ops
description: Run safely on remote hosts, shared containers and shared GPU systems. Covers safety rules, preflight, staging code without touching a shared checkout, PowerShell to remote Bash, observation, handoff and cleanup. Use alongside the operate or develop skill for any remote or GPU execution.
---

# Skill: SimOpus silicon-ops lens

Use this alongside [Operate](../simopus-operate/SKILL.md) or [Develop](../simopus-develop/SKILL.md)
for remote and shared-host work. The goal is reproducible execution without
changing another user's checkout, processes, container, GPU allocation or
persistent environment. The [silicon runbook](../../../docs/developer/runbooks/silicon-reproducibility-amd.md)
owns the full measurement procedure; the
[helper manifest](scripts/README.md) owns helper interfaces and verification scope.

## Safety rules

1. Identify the host, container, ports and runtime. Use the site's assigned GPUs
   where allocated; on a shared host permitting unreserved use, select idle
   devices and observe their utilization, VRAM, processes and runtime contexts.
   Zero VRAM alone does not establish idleness.
2. Never checkout, reset, pull or install into another user's shared repository
   or container environment. Stage code in a fresh directory owned by this run.
3. Record created processes with their births, containers, ports, scratch and JIT
   directories. Stop or remove only those resources. Never use broad `pkill`,
   `killall`, `fuser -k`, global lock deletion or cleanup of an unvalidated path.
4. Keep model, source, framework, image, GPU, topology, work and actual settings
   attributable. Do not substitute a plausible identity or copy another run's facts.
5. Preserve original failures and the records needed to diagnose them. Complete
   the external GPU-idle check after failure too, from a process that initialized
   no ROCm context. Unknown ownership is not permission to terminate a process.

A separate Docker data root/socket does not isolate host networking or containerd.
Never start an additional daemon in the shared host network namespace, including
with `--bridge=none`. Any isolated build store needs verified private network and
recursively private mount namespaces, owned containerd state and explicit egress.
Apply the same boundary to privileged helpers: root `slirp4netns --enable-sandbox`
can detach inherited shared mounts. Bind namespace observations to process births
and retained descriptors; unequal namespace inode numbers alone prove no isolation.
Do not repair or restart host services to work around a task failure. Offline
inspection of cached images needs no extra daemon or egress helper.

## Preflight

1. Test a small container on a newly selected host using the site's required
   arguments. If container startup is broken, choose another host rather than
   repairing the shared Docker service.
2. Inspect the actual environment: selected container, available device mappings,
   installed framework help, host capacity and the measurement policy:

   ```bash
   docker ps
   docker inspect <container>
   rocm-smi --showpids
   rocm-smi --showperflevel
   rocm-smi --showclocks
   ```

   Runtime and SMI GPU numbers may differ; use the
   [mapping procedure](../../../docs/developer/runbooks/standard-collection.md#gpu-numbers).
   Keep credentials and unrelated environment values out of shared output.
3. Use the standard SimOpus image for collection, with selected devices visible
   and the existing PerfDB directory writable on a local disk of the GPU host. In
   the image the cache directory is in that directory and holds the device code
   and the SGLang kernels that the processes of a collection load. A worker keeps its temporary
   files in the scratch directory, which the image has in the container; a host
   directory mounted there must be on a local disk too, with a short path: with
   its temporary files on a network file system, a worker can end with a
   segmentation fault at its first kernel launch (seen for `generic/ffn_block`;
   the same job completed on a local disk). The
   [runbook](../../../docs/developer/runbooks/standard-collection.md#scratch-and-cache-directories)
   owns both directories. Copy the database to shared storage after the
   collection. Mount required weights read-only.
   Run the job's `--dry-run` there; a CPU-only format check says less than an
   assessment in the actual GPU/framework environment.
4. Before timing, record NUMA balancing, CPU placement and operating frequency.
   Follow [NUMA guidance](../../../docs/developer/runbooks/standard-collection.md#a-host-with-automatic-numa-balancing)
   for an explicit container memory policy; do not change the host's balancing
   setting. Use an appropriate socket rather than retuning another tenant's host.
5. Follow the selected runbook's clock/power policy only where authorized and
   restore changes. Keep startup, preparation, warmup and timing separate.
   A changed topology needs producer-specific readiness records, not another
   topology's literal rank counts or a restart of a healthy service.

Ordinary collection uses only the selected visible devices. Its node-wide GPU
checks are records; a busy observation does not stop the job and does not prove
selected-card interference. Follow the
[selected-device conditions](../../../docs/developer/runbooks/silicon-reproducibility-amd.md#4-during-collection)
for shared-host measurements. Do not require unrelated cards to be idle or claim
node-wide exclusivity from selected-device observations.

## Stage exact code without touching the shared checkout

For committed code, archive only the source needed by the task, transfer it to
an authorized destination and extract into a fresh run-owned directory:

```bash
git -c core.autocrlf=false archive --format=tar.gz -o <archive> HEAD src pyproject.toml
scp <archive> <user>@<gpu-host>:<remote-archive>
```

`git archive HEAD` excludes uncommitted and untracked files. For an active change,
stage the explicit working files with their repository-relative paths. Use the
staged CLI's `--help` and inspect where the SDK imports from before running it.
Where a workflow requires byte-exact source evidence, retain the original Git
blobs and account for checkout line endings; never repair an old receipt or
change shared/global Git settings.

A Git archive of the checkout holds no performance data: the released PerfDB
(`perfdb.sqlite`, published with a SimOpus release) is not part of the checkout. Transfer
the PerfDB directory that the task reads separately. Code injection establishes neither GPU
availability nor measurement validity.

The [container helper](scripts/README.md) stages a bounded regular-file archive
into a unique container directory and records member sizes. It leaves the
container checkout intact and creates no PerfDB or hardware facts.
Pass data explicitly and keep destinations separate across concurrent runs.

## PowerShell to remote Bash

Use a local Bash file and the existing helper to avoid CRLF/BOM and nested-shell
quoting problems:

```powershell
pwsh .agents/skills/simopus-silicon-ops/scripts/remote_run.ps1 `
  -RemoteHost <gpu-host> -User <user> -Script .\run.sh
```

The helper sends script and arguments as one encoded payload over SSH stdin;
arguments remain data. PowerShell 5.1 supports neither Bash heredocs nor `&&`.
Do not place secrets in scripts, command lines, job options or added environment
mappings that the collector persists. Use the native runtime's inherited secret
environment where needed; keep credentials out of transferred source archives.

## Execute and observe

- Keep warmup, timed execution, client readiness and post-run cleanup distinct.
  Use source-supported native readiness/reset APIs before clients; retain their
  status/body. A truthy object or void wrapper return is not proof of completion.
- Use observation intervals that can establish the claim. Freeze their scope
  before measurement. A sampling failure or missing selected-device counter
  remains unknown/failed; a later success does not qualify the earlier interval.
  Partial foreign activity remains diagnostic evidence, not a complete observation.
- Keep requested and observed work separate: ordered request vectors before
  native mutation, logical/padded lengths, prefix hits, phase and actual global
  rank. Do not read GPU tensors solely to recover CPU metadata.
- Prefer native bounded distributed profiling with rank coordination. Prove a
  small case and required rank/phase traces before a long run; independent
  profilers inside a worker can strand peers during teardown.
- Investigate failures at their owner. Preserve original errors when summarizing
  logs. Unknown metrics, stale outputs or missing records do not become successful
  zeros, retries or hand-edited results.
- For repeatability or accuracy, follow the runbook's repeated measurements and
  matched comparison. A small collection, source injection or successful CPU run
  establishes only its actual execution scope.

Use the [registered helpers](scripts/README.md) when their contract matches the
task: owned-child waits, selected-device observations, loaded HIP identity, native
readiness/RPC status and closed CPU results. They are not interchangeable proofs.
An identity probe does initialize a small GPU workload; it neither authorizes a
device nor qualifies timing. A result receipt does not replace source, numerical,
observer or process-closure evidence. Keep existing failure controls intact.

## Handoff and cleanup

Retain source/model/runtime inputs, actual commands, device/placement observations,
the PerfDB with its runs and failures, result exports and comparison scope outside
Git. Collection stores invocation, worker specifications/output and GPU checks
inside PerfDB; it creates no separate evidence manifest. Keep completed run IDs
and their `collected_at` minutes so consumers can select them explicitly.

Scratch traces and working files are in the scratch directory, which the image
has in the container: they are gone with a container started with `--rm`. To
keep them while diagnosing a run, mount a host directory at `/work/scratch`;
remove only the ended run's exact directory when no longer
needed. The cache directory, `cache/` in a PerfDB directory mounted at
`/perfdb`, holds compiled kernels and is not data to hand off. A PerfDB travels as its
file: no command merges two PerfDB files, so collect into a copy of the PerfDB that is to
hold the runs and bring the whole `perfdb.sqlite` back with a binary-safe copy (`scp`,
`rsync -a`).

Stop only processes/containers with verified task ownership. Preserve failed or
unknown state until attributable; report any remaining resource rather than
deleting broadly. Finish with output locations, checks performed, observation
gaps, restored settings and cleanup outcome. Shared-node execution is not a claim
of continuous isolation, new hardware accuracy or node-exclusive timing.
