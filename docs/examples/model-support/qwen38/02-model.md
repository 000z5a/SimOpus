# 2. Describe the computation


## Add the model and dense graph

Open [patch 1](patches/0001-model-description.patch).
It changes the following owners:

| File under `src/simopus/sdk/estimator/` | Edit |
| --- | --- |
| `models/configs/Qwen--Qwen3.8-27B_config.json` and `manifest.json` | Bundle the pinned source config and record its upstream revision |
| `models/families.py` | Map the dense native architecture to QWEN35 |
| `models/umd/templates/qwen35.py` | Dispatch dense configuration to its graph, retaining the existing MoE path |
| `models/umd/templates/qwen35_dense.py` | Extract geometry and compose both phases |

The graph must count **48 GDN modules + 16 gated-GQA modules + 64 dense MLPs**.
Each native module already includes its projections. Add normalization, TP
collectives and last-token logits separately, without counting those projections twice.
At TP1 there is no TP reduction. For TP2, the dense intermediate width becomes
8,704; the full-attention query/KV heads become 12/2. TP8 keeps one KV head per rank,
because four KV heads are replicated across eight ranks.

The reference branch is selected from configuration, not from a workload label.
This excerpt of `build_qwen35_geometry` omits the import:

```python
if cfg.get("model_type") == "qwen3_5_text":
    return build_dense_geometry(hf_id, cfg)
```

Read `build_dense_graph` and its `layer_repeat` in the patch to connect each node
to the native work you inspected in step 1.

Apply the reference, or implement its changes yourself:

```bash
git apply docs/examples/model-support/qwen38/patches/0001-model-description.patch
python -m pip install --no-deps .
python docs/examples/model-support/qwen38/prepare_model.py --out "$WORK" --describe
```

Inspect `$WORK/description.json`: `geometry` and, under `op_graph`, the phase
nodes and `layer_repeat`. The description holds no performance costs; the next
step connects the operations. An architecture-resolution failure means the
mapping or selected config is missing; do not rename a model to bypass it.


[Previous: Prepare and inspect the target](01-target.md) · [Next: Connect operations to costs and storage](03-costs.md)
