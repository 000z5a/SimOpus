---
name: Bug report
about: Wrong prediction, failing collection, or a tool behaving incorrectly
title: "[bug] "
labels: bug
---

## What happened

<!-- Observed behavior first, then what you expected. -->

## Exact command

<!--
Copy the command and relevant output, including the exit code. Redact credentials and replace
host, server, user, and internal-domain names with role placeholders such as `<gpu-worker>`,
`<serving-container>`, and `<perfdb-dir>`.
-->

## Where it ran

<!--
SimOpus behavior depends heavily on the environment, and several past bugs were visible in one
environment and invisible in another. Please fill this in even if it feels redundant.

- Execution role (`<local-worker>`, `<gpu-worker>`, or `<serving-container>`); container image if any:
- GPU SKU and count (`rocm-smi --showproductname`):
- ROCm / PyTorch (`python3 -c "import torch; print(torch.__version__, torch.version.hip)"`):
- SGLang present? version or "not installed":
- aiter present?:
- SimOpus version (`simopus --version`), revision (`git rev-parse --short HEAD`) and whether the tree was dirty or injected:
-->

## Perf data involved

<!--
If this concerns collection or prediction:

- PerfDB directory and read scope (GPU, backend, version label):
- collection run (`run_id`) and its status, when a collection is involved:
- the software stack the run recorded (paste it; it names the framework build and the operator
  libraries, and is empty for a run that failed before its worker recorded one), for example
  `sqlite3 -readonly <perfdb-dir>/perfdb.sqlite "SELECT k.* FROM run r JOIN stack k USING (stack_id) WHERE r.run_id = <run_id>"`:
- the runs of the PerfDB
  (`sqlite3 -readonly <perfdb-dir>/perfdb.sqlite "SELECT run_id, gpu, status, started_at FROM run"`);
  for a collection, also what the workers of the run wrote to standard error, as a file
  (`sqlite3 -readonly <perfdb-dir>/perfdb.sqlite "SELECT stderr FROM run WHERE run_id = <run_id>" > run-<run_id>.stderr`):
-->

## Scope

<!--
Does it reproduce elsewhere? Specifically: does it behave differently in an environment without SGLang?
Environment-dependent failures have a different root cause than logic bugs.
-->
