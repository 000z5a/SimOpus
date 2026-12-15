---
name: simopus-perfdb
description: Where the rules of the SimOpus PerfDB live and when to read them. Covers the names of its tables, views, indexes and columns, the words column names are built from, changes to its schema, and simopus perfdb --init. Use when adding or renaming a table, row class or column, changing the PerfDB schema, or writing a procedure that needs a new PerfDB.
---

# Skill: SimOpus PerfDB rules

Use this skill when naming what the PerfDB stores, when changing its schema and when
writing about its initialization. Each rule lives with its owner; read the owner before
the change.

| Before you | Read |
| --- | --- |
| Name a table, view, index, row class or column, or a CollectPlan field or registry attribute that carries the name of a column | [Names of tables and columns](../../../docs/developer/architecture/perfdb.md#names-of-tables-and-columns). Take a word from its table, or add it there first |
| Add a row class, or change the registry or the dispatch rows | [Add a row class](../../../docs/developer/architecture/perfdb.md#add-a-row-class) and [Change the registry or the dispatch rows](../../../docs/developer/architecture/perfdb.md#change-the-registry-or-the-dispatch-rows); [Develop](../simopus-develop/SKILL.md#perfdb) lists the boundaries a change preserves |
| Write a procedure, example or troubleshooting entry that needs a new PerfDB | The rule on `perfdb --init` in the [writing guide](../../../docs/developer/documentation.md#keep-one-useful-explanation); [`perfdb --init`](../../../docs/user/reference/cli.md#perfdb---init) in the CLI reference is its one description |
| Run `simopus perfdb --init` | [AGENTS.md](../../../AGENTS.md#perfdb-initialization) |
