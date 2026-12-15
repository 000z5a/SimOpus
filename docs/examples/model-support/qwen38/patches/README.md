# Qwen3.8 source patches

See the [tutorial](../README.md) for setup and explanations.
The patch order is:

1. `0001-model-description.patch`: model config, family mapping and dense UMD.
2. `0002-operation-costs.patch`: operation lookup and local schema. The operation
   contracts and their dispatch rows are not source: `../register_operations.py` stores
   them in your own PerfDB.
3. `0003-collector.patch`: the collection adapter, native module preparation and memory description.
4. `0004-resources-and-pd.patch`: dense storage/state handoff.

Read `git apply --stat <file>` and open the patch in an editor. Apply each with
`git apply <file>`, as shown in its chapter, or implement the same changes yourself.
Do not apply a patch after already implementing its changes. Developers who want
the reference commits can instead use `git am` on the four files in this order.

These adaptations are teaching source files, not active modules of the
starting SDK. The patch
schema is for a new user-owned database: do not migrate or rewrite another
PerfDB as part of the exercise. Only initialize your tutorial database after
applying the schema patch and installing the adapted package, and register the
operations in it.
