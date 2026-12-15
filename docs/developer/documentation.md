# Writing and publication

Write for the person carrying out the task. Start with the command, result or
decision they need. Explain unfamiliar terms, use concrete nouns and remove
sentences that only announce what the document will define.

## Design each page for its reader

Choose structure from the page's purpose. A task guide should support a complete
operation; an API page should make signatures, inputs and results easy to find;
a design page should explain ownership, data flow and extension points. Omit
sections that do not help that reader.

Public pages describe capabilities, prerequisites, usage and limits. Keep dated
execution logs, source-commit check tables, Pass/Blocked counts, delivery batches
and pending qualification work in PRs or retained local records.
Keep user-relevant support limits and attributable accuracy results visible;
removing maintenance history must not turn an experimental path into a support claim.

Use short tables for choices or fields, numbered steps for an actual sequence,
and diagrams for relationships. Label schematic fragments and state the inputs
needed by runnable examples.

API references group calls by user task and show inputs and return values together.
Keep short call examples there. Avoid mixing ordinary use with migration history
or implementation maintenance rules.

## Keep one useful explanation

- Put installation, public API usage and operating procedures under `docs/user/`.
- Put architecture, extension guides and internal contracts under `docs/developer/`.
- Keep intended work in `docs/roadmap/` and contributor articles in `docs/blog/`.
- Keep maintained technical explanations under `docs/developer/notes/` when needed;
  link validation scope from its owner.
- Use the `docs/user/` support matrices for current support.

Link to an existing explanation instead of copying it: walkthroughs, metric
definitions, schemas and integration contracts stay with their owner, and other
pages give a short explanation and a direct link. Use Git history for completed
plans and migrations; keep assignments and progress in issues and PRs.
Articles by different contributors remain separate works. An unpublished label
or a similar topic is not enough reason to delete one as a duplicate.

[Concepts and terms](../user/concepts.md) gives each shared term one sentence
and a link to its owner. On a page that starts a reader's path (the home page,
the workflow chooser, a setup page or a first example), expand an abbreviation
or SimOpus name where it first appears and link to that page. Add a term there
when a guide or example introduces it; keep the full explanation with its owner.

Write documentation in English and preserve literal API, schema and error names.
Write PerfDB as one word, with no space, hyphen or underscore inside it and without
spelling out "database": `PerfDB` in prose, `perfdb` and `PERFDB` in lowercase and
uppercase names.

Use **collection adapter** in explanations of how a model is collected. When a
reader needs the SDK type, write **collection adapter (`CollectionAdapter`)** and explain its
role. Preserve literal class names, configuration fields and error messages in
code examples and references; do not use the type name alone as prose shorthand.

Name each product the same way everywhere. Write **Built-in Estimator** for the
product that estimates model-forward performance, **Framework Simulator** for
the kind of product that runs a serving framework's native logic with SimOpus
costs, and **SGLang Simulator** for the one that does this for SGLang.
Architecture and contribution pages may write **Estimator** alone for the SDK
component (`simopus.sdk.estimator`). Support pages name their tiers
**Official** and **Experimental**. Command names, file names
and other literals keep their own spelling.

Name page files in lowercase with hyphens. A product's guide pages start with
its name, followed by the page's role: `built-in-estimator-setup.md`,
`sglang-simulator-guide.md`, `sglang-simulator-support.md`.

`simopus perfdb --init` has one description,
[`perfdb --init`](../user/reference/cli.md#perfdb---init) in the CLI reference.
Procedures, examples and troubleshooting entries do not mention the command.
The one exception is a procedure that cannot work without a new PerfDB: the
SimOpus image page, which creates the PerfDB of a new host directory before the
first collection into it, and the Qwen3.8 tutorial, whose patches change the
schema. Such a step names the command, runs it without `--force` and warns that
`--force` destroys data and must not be used on a production PerfDB or on one
that holds performance data. A page that needs a new PerfDB for a collection
links to that section of the SimOpus image page instead of repeating the
command.

## State each limit once

Start a page with what the reader can do. Collect the page's general limits in
one section named **Scope and limits**; a support matrix puts it before its
tables. Keep a condition that belongs to one table row, field or command with
that row, field or command.

Each shared limit has one owner. Other pages state it in one sentence and link
to the owner instead of repeating the explanation:

| Limit | Owner |
| --- | --- |
| A Built-in Estimator result is model-forward and holds no queueing or scheduling | [Comparison scope and accuracy](../user/results.md#comparison-scope-and-accuracy) |
| Registration, data and support are separate | [Select a supported configuration](../user/README.md#select-a-supported-configuration) |
| A result used measurements of another configuration, or answered outside the measured range | [Which configuration supplied the costs](../user/results.md#check-which-configuration-supplied-the-costs) |
| Fixed results are conditional on supplied acceptance | [Simulator support](../user/sglang-simulator-support.md#scope-and-limits) |
| Storage and KV budgets are analytical | [Model storage and KV budgets](../user/reference/api.md#model-storage-and-kv-budgets) |
| Simulator metrics use the virtual clock, not host wall time | [Choose the time boundary](reference/simulation-metrics.md#choose-the-time-boundary-first) |

Consolidating limits must not remove one: each stays one link away from every
page that stated it.

## Put code with its users

Documentation explains tasks and links to executable files. Keep short API
snippets beside the explanation. Put complete teaching programs and small
authored configurations in the directory of their example under `docs/examples/`,
product task workflows under
`src/simopus/cli/`, reusable domain behavior under `src/simopus/sdk/`,
and the build hook of the package under `scripts/packaging/`. Reuse the public CLI for ordinary operations.
Do not paste complete scripts, generated plans or raw output into a guide.

Keep raw measurements, run output, logs, traces, receipts, investigation output,
completed migration reports and historical evidence packages outside the source
repository by default, including data behind current claims. A PerfDB file holds what the
workers of its runs were given to execute and the output of the workers and of the GPU
checks. Public pages retain the result scope,
limitations and compact source or retrieval references. Before removing
existing data, verify complete retained copies and migrate the
tools that read it; until then existing retained packages keep their bytes and
identities. A Git LFS pointer is not a retained copy; classification alone must
not rewrite inputs or manifests. Product-runtime data needs an explicit
versioned acquisition path; small source configurations
are judged by their function.

## Keep rules with their owner

| Rule | Owner |
| --- | --- |
| Project purpose, intended users and long-term direction | [Project purpose and direction](../roadmap/product-direction.md) |
| Development setup, the rules of every change, checks and PR review | [CONTRIBUTING](../../CONTRIBUTING.md) |
| Layer boundaries and extension responsibilities | [Architecture](architecture/overview.md) |
| Accuracy changes, cohesion and model integration | [Design rules](design-rules.md) |
| API, CLI and persisted data contracts | The matching public or developer reference |
| Names of PerfDB tables and columns | [PerfDB architecture](architecture/perfdb.md#names-of-tables-and-columns) |
| Names of environment variables | [Environment variables](reference/environment-variables.md#names) |
| Measurement lifecycle and source constraints | [Collector development constraints](native-implementation-details.md) |
| Task-specific operating steps | [Maintainer workflows](runbooks/README.md) |
| Writing, publication and data placement | This document |

`AGENTS.md` and the agent skills route automation to these same owners. A rule that binds
people and assistants alike is written by its owner in this table: no document outside the
agent guidance links to a skill or to a section of `AGENTS.md` as the source of a rule.

## Keep documentation aligned with source

Check commands against the current CLI and its actual `--help`, and Python
calls against the public SDK. Run the examples whose instructions you change,
and report actual execution separately from parser, planning, install,
container and GPU checks. After changing documentation, check that the relative links
and heading anchors of the changed pages resolve, and review external URLs, rendered
pages, diagrams and navigation. Registered model/runtime combinations are not copied into
documentation; `simopus collector --list` prints them from the
current source.

Current commands use `simopus`. Pinned historical recipes keep the command names
and filesystem paths that exist in their original environment. See
[repository layout](repository-layout.md#data-and-versions).

## Documentation site

The documentation site is a [Mintlify](https://mintlify.com) site whose pages come
from `docs/`; this repository holds no program that builds it. Pages stay plain GitHub
Markdown. Published pages follow the release tree, with repository links pointing
to `ROCm/SimOpus`. The site configuration sits beside the pages:

| File | Role |
| --- | --- |
| `docs/docs.json` | Tabs, groups and page order |
| `docs/index.mdx` | Home page |
| `docs/blog/index.mdx` | Article list, one card per article |
| `docs/style.css`, `docs/site-footer.css`, `docs/top-bar.js`, `docs/site-footer.js` | Style sheets and scripts applied to every page |
| `docs/assets/` | Logo, favicon, architecture figures, the walkthrough, its cover and captions |
| `docs/package.json` | Pins the Mintlify CLI |

### What is published

`docs/user/`, `docs/roadmap/`, the home page and the documentation map are
published in full. The `navigation` in `docs/docs.json` lists the
architecture, reference, contributor, article and example pages that are published from
the other sections. Exact internal contracts, the runbooks and historical evidence
are reached through repository links.
The package holds no page of the documentation: a Markdown file of the package
is a README.

When you add, rename or remove a published page, update the
`navigation` in `docs/docs.json`. Write each entry as the page path without `.md`; a `README.md` is
listed as `index`, and `docs/README.md` as `overview`.

The site shows five main tabs: Overview, Guides, Architecture, Examples and Contribute.

- **Overview** publishes the home page, project purpose and direction, and Roadmap.
  Keep the project purpose page as the shared guidance for project work. README,
  the home page and blog adapt its introduction to their readers and
  link to it; they do not maintain separate statements of project policy.
  Current support and measured claims remain with their capability and
  validation owners.
- **Guides** groups setup, usage and support by component. Setup pages finish
  environment preparation, including the image build, before sending
  readers to a runnable example.
- **Architecture** publishes the overview, the UMD, Collector and PerfDB component
  designs, Simulator integration and the resource model.
- **Examples** has two sidebar sections: First steps for the landing page and
  two first exercises, and Continue for grouped usage tasks. The Qwen3.8
  model-integration walkthrough stays in the repository, outside site navigation
  and exports.
- **Contribute** holds the SDK developer guide and the design rules.
- **Blog** and the **documentation map** are hidden tabs: their pages keep
  their URLs (`/blog`, `/overview`) without a sidebar entry. The SimOpus
  introduction is the first entry of the article list. Blog articles
  link to the maintained setup and task guides for next steps.

### Page content

The home page presents a brief project introduction and walkthrough cover, three
reading cards, a short Quick start using Steps, and the shared architecture
preview. Preserve this visual structure, and keep the first-run choices visible
before long media or feature catalogs.

Keep the architecture overview focused on component ownership and data flow.
Component pages introduce the flow before source maps and implementation detail.
Serialized records, expression grammar and detailed row, source and algorithm
contracts belong in their reference pages, with a short explanation and a
direct link from the component page.
Unimplemented field proposals and migration logs do not describe current usage.
Keep user actions together: a CLI component's options and advanced examples
belong beside that component rather than in an unrelated section at the end.

Examples progress through Beginner setup/first runs, Intermediate input and
result exercises, and Advanced collection/model-extension tasks. State the level
briefly on each task page and link its prerequisite where needed; levels stay on
the landing page and individual exercises, not in the navigation. Describe GPU,
download and long-run requirements separately; time or hardware alone does not
set the level.

Keep the steps needed to complete an example within its published task page,
the `README.md` of the example's directory. The programs and inputs it runs sit
beside that page; link their source as optional detail. A file that several
examples use belongs to the first of them, and the others link to it. Use compact
output excerpts to teach fields and comparisons,
with explicit units, populations and assumptions. The Examples landing page owns
the complete exercise catalog; workflow guides explain how to select and
combine operations.

### Figures and video

Architecture Markdown uses a standard `picture` pair (dark `source`, light `img`)
for GitHub reading. In MDX, use Mintlify's theme classes
(`block dark:hidden` on the light image, `hidden dark:block` on the dark one), so the
website toggle selects the image even when it differs from the OS theme;
do not add a separate theme script.

The architecture overview links to the interactive walkthrough of its diagram.
Maintain the scene in
`docs/assets/simopus-architecture.html`; it runs without external services.
README and the overview
reuse the system images; UMD, Collector, PerfDB and Simulator integration use
their corresponding component figures.

The line art, document and hardware icons, typography and tinted surfaces of the
two blog scenes follow
the overview. Each scene has static and animated SVGs in `docs/blog/figures/`;
the animations add flow highlights, moving markers and captions to the same geometry.
Publish the animated SVGs in both themes
so labels and lines remain sharp at any zoom. Export static PNGs from the same
vectors; do not recolor rasterized text or GIF palettes.

The Examples landing page owns the walkthrough and its chapter links. They open
the same recording; the two Pareto task pages link back with their starting
time. The Simulator walkthrough presents all five configurations together and
draws one final serving Pareto plot. Keep written Linux commands alongside the
video. When a command or image changes, label the recording and its saved
results beside the player and link to the current written steps. Record both
workflows in the tutorial image, preserve terminal history within each session,
and update subtitles and chapter links when replacing the recording.

Keep video files in external media storage, outside Git, Git LFS, GitHub Releases
and site build artifacts. Use the recording as the inline video source. Wire chapter
links to seek in the player and retain the SharePoint link for viewers who need to
sign in. Keep both subtitle tracks with the player. Before public distribution,
verify anonymous access and embedding for the intended audience. Never publish
credentials or temporary authenticated download URLs.

## Publish results carefully

State the model revision, GPU, runtime, topology, workload, metric and result
source for a performance claim. Preserve failures and unmeasured cases. A model
registration or a successful parser test does not establish accuracy.

Before publishing, remove credentials, signed URLs, personal paths, private
repository links, hostnames, private network addresses and infrastructure
identifiers. Use placeholders such as `<gpu-host>` and `<workspace>` in reusable
commands. The security contact in [SECURITY.md](../../SECURITY.md) is intentional.

Do not sanitize retained evidence in place. Exclude a restricted original
from an export and obtain an approved public version with an
explicit visibility declaration. The private V4.1
MI355X SGLang 0.5.22 measurements and their runtime/original archives must stay out of
public exports.

Deleting a current file does not erase Git history. Scan all reachable commits
and tags before publication; use a clean export or reviewed history rewrite
when restricted material exists in older revisions.
