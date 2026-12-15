# Built-in Estimator setup

Estimation and model inspection run on CPU in the SimOpus image. Build it once
from a checkout and mount your PerfDB when estimating performance. No
GPU, host ROCm installation, model weights or host Python environment is
required. After setup,
[estimate one Kimi-K3 workload](../examples/estimator/first-prediction/README.md).
[Concepts and terms](concepts.md) defines the abbreviations used below.

Built-in Estimator RAM use depends on workload and data; a common minimum has not been
established. The same image runs the SGLang Simulator, whose
[setup page](sglang-simulator-setup.md) lists the resources a serving
simulation needs.

Developers who change SimOpus install it from the checkout instead; see
[contributing](../../CONTRIBUTING.md).

## 1. Prerequisites

Use a Linux x86-64 environment with Bash. Install Git and Docker with
BuildKit. Check that they are available:

```bash
git --version
docker version --format '{{.Server.Version}}'
docker buildx version
```

Prediction reads the PerfDB, the database of measured operation costs:
the SQLite file `perfdb.sqlite` of a [PerfDB directory](#perfdb-directory). You
need a PerfDB directory that holds the collection runs your predictions read.
The released PerfDB (`perfdb.sqlite`, published with a SimOpus release and not
part of the checkout) holds the runs that the first estimation and the
[Official recipes](built-in-estimator-support.md#official) read: keep the file
in a directory of your own, which is then your PerfDB directory. The release
holds the file in the archive `simopus-perfdb-<release>.tar.gz`, beside
`SHA256SUMS` with the checksum of the archive:

```bash
sha256sum -c SHA256SUMS
mkdir -p perfdb && tar -xzf simopus-perfdb-<release>.tar.gz -C perfdb
```

A [collection](collector-guide.md#from-collection-to-prediction) on the target
GPU stores its run in a PerfDB directory.

## 2. Get the code

Replace `<repository-url>` with the clone URL from the repository's **Code**
menu. Skip cloning if you already have a checkout and enter its root instead.
The repository root contains `pyproject.toml`.

```bash
git clone <repository-url> SimOpus
cd SimOpus
```

Prediction reads measured operation costs from a separately prepared PerfDB.
The checkout and image do not include a ready-to-use measured database.
SimOpus provides PerfDB as a separate download through
[data releases](https://github.com/ROCm/SimOpus/releases). You can also
[collect your own measurements](collector-guide.md).

Replace the placeholder with an absolute host directory containing `perfdb.sqlite`:

```bash
PERFDB_DIR="<path of perfDB>"
```

Use data for the model, GPU, framework release and execution configuration you
want to estimate. [PerfDB directory](#perfdb-directory) explains collection selection.

## 3. Build the image

From the repository root:

```bash
docker build -f docker/Dockerfile -t simopus \
  --build-arg SIMOPUS_IMAGE_SOURCE_COMMIT=$(git rev-parse HEAD) .
```

The build needs network access and about 100 GB of disk; the image takes about
75 GB. The [image reference](sglang-simulator-cli.md#build-the-image) describes what
it fetches. The image holds the SimOpus runtime; performance measurements come
from your mounted PerfDB. `SIMOPUS_IMAGE_SOURCE_COMMIT` is the commit every result records.

## 4. Enter the image and check SimOpus

Start a container as your user, with the checkout mounted as the working
directory and your PerfDB mounted, so examples and results are accessible on the host:

```bash
docker run --rm -it --user "$(id -u):$(id -g)" \
  -v "$PWD":/workspace -w /workspace -v "$PERFDB_DIR":/perfdb simopus bash
```

Inside the container:

```bash
python -c "import sys, simopus; print('Python:', sys.executable); print('SimOpus:', simopus.__file__); print('Version:', simopus.__version__)"
simopus --help
simopus collector --list
simopus perfdb --list --perfdb-dir /perfdb
```

Check that:

- SimOpus resolves to the image's `site-packages/simopus/` directory, not to
  the mounted checkout.
- The CLI prints its help and the registered models.
- The PerfDB listing shows the completed collections you intend to use.

`simopus collector --list` lists the models that collection planning accepts.
Select measured model/runtime combinations from the
[Built-in Estimator support matrix](built-in-estimator-support.md);
[registration, data and support are separate](README.md#select-a-supported-configuration).

Run the remaining commands, and the example pages, in this container from
`/workspace`, the repository root. The examples that plot run only their
plotting step in a Python environment on the host, which the example creates
with the `analysis` extra.

## 5. Run the first estimation

Continue with the
[first Kimi-K3 estimation](../examples/estimator/first-prediction/README.md): it runs
one workload on CPU and explains the fields of its result.

## PerfDB directory

A PerfDB directory holds the SQLite PerfDB under the fixed name `perfdb.sqlite`.
SimOpus finds it in this order:

1. an explicit path: the `--perfdb-dir DIR` option of a command or the SDK's
   `perfdb_dir=DIR` argument;
2. the `SIMOPUS_PERFDB_DIR` environment variable.

The setup above mounts your host directory at `/perfdb`; the image sets
`SIMOPUS_PERFDB_DIR=/perfdb`. In a command run inside that container, replace
`<path of perfDB>` with `/perfdb`. Outside the container, use the actual local path.
Installing SimOpus or building the image does not supply completed measurement runs.

List the data before selecting it:

```bash
simopus perfdb --list --perfdb-dir "<path of perfDB>"
```

Recipes select completed collections by the UTC start minutes in
`perfdb.collected_at`; Python `open_runs` selects their `run_id` values.
Set these to the matching collections in your database. The checked-in examples
record reference selections, not run IDs or timestamps that every database shares.
Keep the recipe's model, GPU and framework release consistent with the measurements;
see [recipe selection](reference/cli.md#recipe-prediction).

Model inspection and analytical memory budgets read no measured costs.
`SOL` queries need hardware descriptions, not measured rows; see
[database modes](reference/api.md#database-modes-and-fallback-diagnostics).

The command option and the environment variable must name the directory, not
the `perfdb.sqlite` file; the `perfdb_dir=` argument of `open_runs` accepts either. Prediction fails when the
selected directory holds no `perfdb.sqlite`. Collection appends its run and the rows of the run to the
`perfdb.sqlite` of the selected directory and does not create the PerfDB.

## Update the image

In a clean checkout on `main`:

```bash
git pull --ff-only
docker build -f docker/Dockerfile -t simopus \
  --build-arg SIMOPUS_IMAGE_SOURCE_COMMIT=$(git rev-parse HEAD) .
```

A container started afterwards holds the updated code. Keep mounting your PerfDB;
updating its measurements does not require rebuilding the image.

## Common setup problems

| Symptom | Action |
| --- | --- |
| A command reports `file is not a database` | Select a real SQLite PerfDB, not a Git LFS pointer or a downloaded HTML page |
| A command reports that `/perfdb` does not hold `perfdb.sqlite` | Mount the host directory that contains your prepared `perfdb.sqlite` at `/perfdb` |
| The PerfDB has no completed collection run | Supply measured data or complete collection; an initialized database alone contains no performance measurements |
| Results cannot be written | Start the container with `--user "$(id -u):$(id -g)"` and write under the mounted checkout |
| Another model or profile reports missing data | First complete the [first estimation](../examples/estimator/first-prediction/README.md), then select matching model/runtime data |

See [troubleshooting](troubleshooting.md) for other errors.
