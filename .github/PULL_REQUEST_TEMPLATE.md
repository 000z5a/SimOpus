<!--
Keep this PR scoped to one task or one ordered slice of one. Fill the sections in rather than
deleting them; write "none" where a section does not apply. See CONTRIBUTING.md.
-->

## What changed and why

<!-- The outcome first. What was wrong or missing, and what is now true. -->

## Task

<!-- Link the tracking issue. If there is none, say why this change does not need one. -->

## Contracts touched

<!--
List any public API, schema, operation registry or dispatch row, perf-table column, UMD spec,
packaging, repository storage/LFS rule, or CLI change, and link the authoritative document you
updated. Contract changes need design review before merge. For a change to the registry or the
dispatch rows of a PerfDB, state what changed in the result of
`simopus.sdk.describe_registry("<perfdb-dir>")`. Write "none"
if this change is contained.
-->

## Size

<!--
What this change deletes. See CONTRIBUTING.md, Additions.
-->

## Verification

<!--
State what you ran and the environment role, not just that checks pass. Use placeholders such as
`<gpu-worker>` and `<serving-container>`; do not include host, server, or user names or internal
domains. A reviewer should be able to repeat the procedure from the role and version metadata.

- [ ] `ruff check`, `ruff format --check $(git ls-files '*.py')` and `mypy`
- [ ] Silicon / GPU evidence (worker role, container image, GPU SKU, framework version) — or N/A
-->

## Documentation and skills

<!--
Which authoritative document, runbook, or .agents/skills/*/SKILL.md did you update? If a contract-sensitive
path changed without a doc update, record the exemption and why.
-->

## Risk and follow-up

<!--
What could this break, what did you deliberately leave out, and what remains open? Name known
limitations explicitly — a reviewer discovering them later costs far more than you stating them now.
-->
