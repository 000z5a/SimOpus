# 4. Implement collection and model state


## Build the collection adapter through the standard Collector

Open [patch 3](patches/0003-collector.patch).
The model's collection adapter (`CollectionAdapter` in the SDK) is
`src/simopus/sdk/collector/adapters/qwen38.py`, registered in
`adapters/catalog.py`. It declares five Collections, each supplying one operation.
The shared native callable preparation is `sglang/attention/hybrid_module.py`;
known allocation arithmetic is in `sglang/requirements.py`.

Read these parts of the collection adapter in order:

1. `collections`: supplied operation, task, timer, measured region and reduction.
2. `inputs`: map the operation to the native callable and its explicit inputs.
3. `build_config`: truncate dummy layers and derive rank-local heads/MLP widths.
4. `server_args`: select AITER attention, Triton GDN, BF16 and page size 64.
5. `reduce_modules`: turn each measured call window into its operation row.

GDN uses `model.layers.0.linear_attn`; gated GQA uses
`model.layers.1.self_attention`; the dense FFN module uses `model.layers.0.mlp`.
The dummy runner physically uses one GPU at the logical rank's local geometry.
Communication is collected separately through the existing generic Collection.

Decode first fills KV/recurrent history through untimed native prefills. That
preparation respects the token budget, then combines the requests before timing
the requested decode module. Warmup and compilation stay outside measurement.
The Graph call times replay; capture failure is not replaced by eager timing.

For example, each module Collection uses this declaration inside the collection adapter
(`op` is one of its five operation names):

```python
Collection(
    name=op,
    ops=(op,),
    summary="Native one-rank module at the target's sharded geometry.",
    task=SimpleTask(
        builder="simopus.sdk.collector.sglang.attention.hybrid_module:prepare",
        fixture="simopus.sdk.collector.sglang.attention.mla_module_bench:module_runner",
        requirements="simopus.sdk.collector.sglang.requirements:hybrid_module_memory",
        isolate_sources=True,
    ),
    timer=SimpleTimer("cuda_event"),
    regions=(Region.around("module", Call("module")),),
    passes=(Pass("main", warmups=10, repetitions=5, window=10),),
    reduce=reduce_modules,
)
```

The task finds `Prepared.calls["module"]`; the region names that same callable.
The reduction receives the samples and constructs the row defined in step 3.
Thus the timer and storage code stay shared. The collection adapter owns the model choices;
adding this model does not require a new task type or a second collection command.

```bash
git apply docs/examples/model-support/qwen38/patches/0003-collector.patch
python -m pip install --no-deps .
python - <<'PY'
from simopus.sdk import get_collection_adapter

for collection in get_collection_adapter("qwen3.8-27b").collections:
    print(collection.name)
PY
```

The output should list the five Collections declared by `qwen3.8-27b`.
If planning finds an operation but cannot route it, inspect the catalog entry,
the collection adapter model ID and each Collection's `ops` declaration.

## Account for storage and PD state

Open [patch 4](patches/0004-resources-and-pd.patch).
It extends `sdk/estimator/resources/layouts/hybrid.py` for dense MLP storage and
`sdk/estimator/disagg/kv_transfer.py` for GQA KV plus convolution and FP32 GDN state.
P/D TP sizes must match in this example. Distinguish total transfer bytes from
per-link bytes so parallel links are counted once.

Check a simple part independently before trusting the full inventory: one BF16
dense MLP has three weight matrices, so its weight bytes are
`3 * 5120 * 17408 * 2 = 534773760` at TP1. At TP2 each rank owns half its
intermediate width and half those bytes. The layer repeats 64 times. Attention
weights, embeddings, caches and temporary tensors are separate inventory entries.
For PD, follow the patch's GQA-KV, convolution-history and recurrent-state terms;
copying a plain GQA transfer formula would omit the GDN state.

```bash
git apply docs/examples/model-support/qwen38/patches/0004-resources-and-pd.patch
python -m pip install --no-deps .
python - <<'PY'
from math import prod

from simopus.sdk import ResourceBuildOptions, ResourceTopology, build_model_resources

for tp in (1, 2):
    resources = build_model_resources(
        "Qwen/Qwen3.8-27B",
        topology=ResourceTopology(tp_size=tp, ep_size=1, pp_size=1),
        kv_cache_dtype="bfloat16",
        options=ResourceBuildOptions(state_slots=64),
    )
    mlp = [t for t in resources.tensors if t.name.startswith("model.layers.0.mlp.")]
    print(tp, sum(2 * prod(t.placements[0].local_shape) for t in mlp))
PY
git add src
git commit -m "Add local Qwen3.8 integration"
python -m pip install --no-deps .
```

The Python lines print the BF16 weight bytes that one rank holds of the MLP of layer 0:
534773760 at TP1 and 267386880 at TP2.

The patches do not establish hardware accuracy. Memory descriptions
are known storage bounds, not guarantees against runtime OOM. At this point the
implementation is ready for a real small collection trial.


[Previous: Connect operations to costs and storage](03-costs.md) · [Next: Collect into your own SQLite](05-collect.md)
