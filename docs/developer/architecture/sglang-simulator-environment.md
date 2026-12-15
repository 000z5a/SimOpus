# SGLang Simulator environment

A simulation runs through the installed `simopus simulator` command, in the SimOpus image
built from the checkout or in the same environment installed on a host. The command
verifies no source, revision or checksum.

## Pieces

| Piece | Role |
| --- | --- |
| [`docker/Dockerfile`](../../../docker/Dockerfile) | Builds the image on the pinned SGLang ROCm image: the SimOpus wheel from the checkout, a PerfDB without runs at `/perfdb`, the SGLang Simulator and the AgentX Harness at the commits `docker/environment.py` names, the Rust extensions of the runtime, which it compiles, and the model tokenizer |
| [`docker/environment.py`](../../../docker/environment.py), [`docker/environment.json`](../../../docker/environment.json) | The environment of the image: what it holds, recorded from an image, and the same environment installed on a host without Docker ([below](#the-environment-of-the-image-on-a-host)) |
| [`simopus simulator --run`](../../user/sglang-simulator-cli.md) | Runs one case end to end inside the image or the environment |

## The environment of the image on a host

`docker/environment.py install` builds on a host the
environment that the image gives `simopus simulator`; the
[image reference](../../../docker/README.md#the-same-environment-on-a-host) lists how it
is made. Its Python, its SGLang source and every distribution the simulation imports have
the versions of the image, with two kinds of exception, neither of which runs in a
simulation:

- PyTorch and Triton are the CPU builds of the releases the image holds as ROCm builds,
  and `sglang-kernel` is the Python of the SGLang checkout. The CPU bootstrap of the
  simulator hides the HIP build of PyTorch and never loads compiled kernels.
- The image's own GPU builds, which no index holds, are missing. A simulation imports none
  of them, except two that third-party code probes with an import that may fail: `timm`
  probes `apex` for its fused normalization, and SGLang defines the routing of the
  `triton_kernels` MoE backend when it can import `triton_kernels`. Neither runs.

The environment reproduced the image's results exactly: AgentX `C01` over 360 simulated
seconds gave the same values in both, to the last digit. Two things keep the two equal:

- The image and the environment get what SimOpus adds to the runtime from one step,
  `docker/environment.py add`.
- The environment is installed from `docker/environment.json`, the record of what the
  image holds; `python docker/environment.py lock --image simopus --check` shows how an
  image differs from that record.

## Run a local comparison

After changing Simulator code, run a case with `simopus simulator --run` on a Linux host,
in the image (with Docker) or in the environment of the image that
[`docker/environment.py install`](../../../docker/README.md#the-same-environment-on-a-host)
installed on the host (without Docker), and compare its virtual metrics with those of the
same case before the change. Choose how many cases run at once from available RAM.
The [user guide](../../user/sglang-simulator-guide.md) explains ordinary
case execution. Such a comparison checks software behavior; it does not establish
new real-GPU accuracy.

## AgentX data

AgentX needs a Hugging Face cache with the trace dataset and the tokenizer, and
a client cache, about 10 GB together, as `huggingface/` and `aiperf/` under one root.

The root is the [cache directory](../../../docker/README.md#directories) of the AgentX
cases. In a container it is `/perfdb/cache`: mount the root there. In an environment of
the host it is `work/cache` of the environment, and `--env SIMOPUS_CACHE_DIR=DIR` of
`docker/environment.py run` names another root. `simopus simulator` places the two caches
in the cache directory unless the environment already names one (`HF_HOME`,
`HF_HUB_CACHE`, `HF_DATASETS_CACHE`, `AIPERF_DATASET_MMAP_CACHE_DIR`): give such a
variable of the host its path in the root with `--env` as well. The caches hold no path of
their own, so the same root serves both. The run state of the client, its memory-mapped
dataset files, stays in the output of each case, so the root holds only the fetched data.

## Disk

The image sets `SGLANG_SIMULATOR_EVIDENCE_LEVEL=metrics` and
`SGLANG_SIMULATOR_METRICS_CPU_DETAIL=off`. Without them the simulator writes a
per-iteration evidence spool of several GB per case under `/tmp` inside the
container, which fills a disk quickly when cases run in parallel.

The environment of the image takes about 5 GB, with about 2 GB more in the temporary
directory of the host while it is installed, and the AgentX data about 10 GB. Docker
holds one copy of the roughly 75 GB image, and a build needs about 100 GB of free disk
while the base layers download.

## Limits

- The AgentX client resolves the dataset's current Hugging Face revision when it
  fetches; a cached root keeps the revision it was filled with.
