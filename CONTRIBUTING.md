# Contributing to SimOpus

The [project purpose and direction](docs/roadmap/product-direction.md) guides
planning, design, implementation and validation. Use it to frame the user value
and technical tradeoffs of a proposal; support matrices describe current capability.

For a first contribution, the
[developer entrance](docs/developer/README.md#make-a-first-contribution) lists the steps
and the page that owns each kind of change. The
[design rules](docs/developer/design-rules.md) apply when a change touches shared costs,
moves behavior between components or integrates a model.

## Set up

SimOpus supports Python 3.12, and the commands below use it and Bash. SimOpus also installs
on Python 3.10 and 3.11. From a source checkout:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
simopus --help
```

The `simopus` wheel holds no PerfDB, so a development checkout names one. The collection
runs are in the released PerfDB: `perfdb.sqlite`, published with a SimOpus release and not
part of the checkout. Keep the file in a directory of your own and set the variable in
every shell:

```bash
export SIMOPUS_PERFDB_DIR=/path/to/perfdb-dir
```

Documentation-only work needs no PerfDB. See the [repository map](docs/developer/repository-layout.md)
and [SDK guide](docs/developer/sdk.md) to find the code for a change.

## Rules of every change

These rules apply to every change, in code, schemas, automation and documentation,
and to every contributor and assistant session.

### Additions

- Fix a defect in the code that owns it. Do not add a fallback, a retry, a special case,
  a wrapper or a switch around it.
- Keep one implementation of a behavior. A change that replaces something deletes what it
  replaces: no alias, no compatibility branch, no second reader of a former format.
- Add nothing for a use this change does not have: no parameter, option, hook, registry,
  base class or configuration key.
- Check a value where it enters SimOpus: user input, and files and services outside the
  repository. Code does not check again what SimOpus code produced.
- An environment variable that SimOpus defines is named `SIMOPUS_<MODULE>_<NAME>`, after the
  module it belongs to; a variable that a script takes an input from is one too. The
  [directories](docs/developer/reference/environment-variables.md#directories) that every
  module shares are named `SIMOPUS_<NAME>_DIR`. List each variable in the
  [environment variable reference](docs/developer/reference/environment-variables.md), and
  list there too a variable of other software that a program reads. Product code reads its
  variables through `simopus.utils.environment.getenv`.
- Turn a lesson from a session into a linter rule when one can express it. Write the
  others in the owning document, and extend a sentence that already covers the subject
  before adding a paragraph.

## Choose checks for your change

| Change | Local checks |
| --- | --- |
| Documentation only | Follow [Documentation](#documentation); no PerfDB or prediction run |
| Python code | Run the [code checks](#before-you-push) |

When changing public behavior, run the affected caller examples and update the owning
API/CLI page.

## Documentation

Start with the [documentation map](docs/README.md) and edit the existing owner.
A documentation-only change uses this path instead of the code checks below.
Inspect the rendered page, navigation and diagrams.

Follow the [writing and publication guide](docs/developer/documentation.md): it owns how pages are written, what they
may hold, where run output and evidence are kept, and what is removed before
publication. Write in English and update the existing design, reference or
procedure instead of adding another account of the same behavior.

## Before you push

Before you open or update a pull request with code changes, run the linters: Ruff, Ruff's
formatter on every tracked Python file, and Mypy.

```bash
ruff check
ruff format --check $(git ls-files '*.py')
mypy
```

For a packaging change, also build the distributions with the `build` and `hatchling` of
the `dev` extra, and install the wheel in a new environment outside the checkout.
`simopus --version` there names the commit of the build
([version](docs/user/reference/cli.md#version)).

```bash
python -m build --no-isolation --outdir <directory>
```

## Measurements

An intentional estimate change must explain the changed inputs/formulas and before/after
values in the PR.

Never fabricate timings, stack metadata or qualification decisions. Collection,
prediction and comparison use the same GPU, framework and framework release: the
measurements of a similar GPU or a nearby release are not reused.
See [PerfDB](docs/developer/architecture/perfdb.md) and
[dispatch](docs/developer/reference/coverage.md).

## Working on silicon

Read the [safety rules](docs/developer/runbooks/silicon-reproducibility-amd.md#safety-rules)
of the silicon runbook before using a remote GPU host. Check that the selected GPUs are
idle, use an isolated checkout/container, and remove only resources created by your run.
The [collection guide](docs/user/collector-guide.md) covers the container workflow.
Record GPU, framework, source, image, model and workload identities with results.

## Pull requests

Use an issue for work that needs design, coordination or follow-up. State the
change, affected interfaces, acceptance checks and dependencies. Keep each PR
independently reviewable and fill in the [PR template](.github/PULL_REQUEST_TEMPLATE.md).
A change to an API, a schema, dispatch or a boundary between layers needs design review
before it merges and before dependent work starts: list it under **Contracts touched** in
the template.

Merge only when GitHub can merge the PR into `main` without conflicts. Updating a
conflict-free PR branch after `main` advances is optional.

Report commands and actual results, including checks not run. Keep assignments,
blockers and delivery progress in issues/PRs. Update the
[support matrices](docs/user/README.md#select-a-supported-configuration)
only when implementation or measured results change.

Contributions use the [Apache License 2.0](LICENSE). Submit only code and data
you are authorized to distribute. See [SUPPORT.md](SUPPORT.md),
[SECURITY.md](SECURITY.md) and the [code of conduct](CODE_OF_CONDUCT.md) for
questions, private vulnerability reports and community expectations.
