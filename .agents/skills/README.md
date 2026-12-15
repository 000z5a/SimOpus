# Skills

Each directory here is one skill in the [Agent Skills](https://agentskills.io/specification)
format: `<name>/SKILL.md`, with its helpers under `<name>/scripts/`. The frontmatter of
`SKILL.md` holds the `name`, equal to the directory name, and the `description` that tools
match against a task. Tools discover the skills from this directory; no other file registers
them.

`.claude/skills` is a symbolic link to this directory, for the tools that read that path.
A tool that reads another directory gets such a link, never a copy of the instructions.
Skills stored outside this checkout are configuration of that environment, not part of
SimOpus.

## Authoring rules

1. Give each skill one audience and one operational responsibility. Use lowercase, hyphenated
   directory names and repository-relative links.
2. Keep decision points, the safety constraints on what an assistant does, and verification
   commands in the skill. A rule that binds people and assistants alike belongs to its human
   owner, `CONTRIBUTING.md` or a page under `docs/`: link to it, as to the authoritative human
   document for schemas, current support, detailed procedures, and design rationale. No
   document outside this directory cites a skill as the source of a rule.
3. Do not copy status tables, quarterly priorities, model-specific evidence, or long runbooks into a
   skill. Those facts change on a different cadence.
4. State prerequisites, prohibited actions, expected evidence, and the condition for completion.
   Prefer short task tables and checklists over narrative history.
5. Say in the `description` what the skill covers and when to use it. The frontmatter holds
   `name` and `description` only, so the skills stay portable across tools.
6. Put reusable helpers under the `scripts/` directory of the skill that uses them. Document their
   interface, safety boundary, dependencies, verification status, and removal condition in its
   `scripts/README.md`, as
   [`simopus-silicon-ops/scripts/README.md`](simopus-silicon-ops/scripts/README.md) does.
7. Use placeholders such as `<gpu-host>`, `<container>`, and `<perfdb-dir>`. Never commit host or
   user names, private addresses, credentials, internal domains, or environment-specific absolute
   paths.
8. Keep documentation in English and its Markdown links valid.
9. Turn a session lesson into a check when one can express it, and the others
   into decision rules in the existing owning skill. Preserve
   the triggering conditions and verification scope; keep dates, result tables,
   chat identifiers and one-off fixes in operational records. Check that a rule
   helps a representative change without adding unrelated work or approval gates.
   Recreate examples with the example files of the repository or synthetic values.
   Review commands, sample output and link destinations for identifying details as
   well as the prose.
