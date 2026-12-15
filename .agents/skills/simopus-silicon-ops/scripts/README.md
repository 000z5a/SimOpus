# Silicon-ops helper scripts — manifest

Reusable helpers backing [`../SKILL.md`](../SKILL.md). They are
**git-tracked**, so removal is a clean `git rm`. Each entry records its contract and removal
condition. Remove a helper and its documentation when the supported workflow changes.

| Script | Purpose | Deps | Provenance / last verified | Remove when |
|--------|---------|------|----------------------------|-------------|
| `remote_run.ps1` | Run a local Bash script over SSH without passing script arguments through shell interpolation | PowerShell 5+, `ssh` locally, Python 3 and Bash remotely | Script and arguments travel in one base64-encoded JSON payload | Remote execution is owned by a first-class orchestration interface |
| `container_verify.sh` | Inject a source archive into a unique container `/tmp/simopus-verify.*` directory and run an argument-vector command without touching the container checkout | Bash, Docker and Python in the container | Verifies bounded regular-file source members and records their sizes; refuses unsafe or existing destinations; creates no data and leaves cleanup explicit | Serving no longer uses Docker, or a first-class verification entrypoint replaces source injection |
| `owned_process_wait.py` | Wait on an already-owned child with a bounded ownership guard; preserve actual exit status and any guard error that races with exit | Python 3 standard library | Never spawns or signals a process | A first-class controller owns guarded waits and separate observation/measurement closure |
| `native_http_readiness.py` | Reset an owned native HTTP service before clients through its source-supported deferred idle/flush protocol; retain status/body and reject reused evidence | Python 3 standard library | Adapted from source-executed native deferred-flush controls; caller must bind the API/source and unmeasured phase | A first-class native harness owns readiness/reset and its evidence |
| `selected_kfd_owners.py` | Read selected KFD queue/VRAM owners; separately observe all host KFD PID/birth/cgroup identities and raw queue bindings with `observe_contexts`, without VRAM reads; callers own admission | Python 3 standard library, Linux KFD sysfs | Actual owned/foreign GPU controls remain required before adoption | A first-class GPU ownership interface replaces sampled host observation |
| `native_hip_identity.py` | In a separate probe process, initialize Torch and bind actual ordered PCI/model/architecture to its uniquely mapped HIP library (path and inode) using `RTLD_NOLOAD`; never open a second generic SDK library | Python standard library, installed Torch, Linux `/proc` and selected authorized GPU devices | A real MI355X identity/copy control; initializes ROCm and a tiny tensor, loads no weights and supplies no timing qualification | A first-class native launcher owns an equivalent loaded-library identity probe |
| `native_rpc_receipts.py` | Copy named CPU-native status fields and reject false or unknown success after retaining the receipt; keep void wrapper returns explicit | Python standard library; optional native `msgspec` for Struct values | Callers still bind the actual API/source and deferred-completion evidence | A first-class native API adapter owns equivalent status export and completion contracts |
| `closed_cpu_result.py` | Bind a closed CPU workflow to unchanged inventory-verified result/outcome originals, keeping a null outer result explicit | Python standard library | Actual-image readback of two original completed workflows; checks completion only, not source/numeric/timing admission or actor closure | A first-class CPU harness owns equivalent completion bindings and output relocation |

## Conventions

`remote_run.ps1` accepts scripts without arguments; the payload carries an empty argument array.
The UTF-8 script and argument payload travels on SSH standard input. Only the small Python
bootstrap belongs in the command line, avoiding operating-system argument-length limits.

- **No secrets or site identities.** Documentation and examples use only placeholders such as
  `<user>`, `<host>`, and `<container>`; all values are supplied at call time.
- **Non-destructive by default.** Scripts that touch a remote/container must not mutate its repo or
  persistent state; they stage into a unique `/tmp` directory and print an exact cleanup command.
- **Arguments remain data.** Do not rebuild caller-controlled arguments as shell source. Encode or
  pass an argument vector end to end.
- **Provenance in the file header too**, so a script found in isolation still points back here.

`container_verify.sh` takes a source-only `git archive HEAD src pyproject.toml`, validates
its paths before extraction and retains `.simopus-source-injection.json` in the fresh destination.
To name the directory yourself, pass `--dest /tmp/simopus-verify.<run-id>` before the container name.
It never synthesizes hardware descriptors or a PerfDB; source injection establishes no hardware
admission. The helper propagates the supplied command's exit status; printing a boolean does not
make a failed check fail the command. Its example asserts that `ffn_block` is a key of
`simopus.sdk.supplied_operations()`, the mapping from each operation to the Collections
that supply it. This proves that the injected source has a Collection for the operation, not
collector execution, GPU availability or collected coverage.
