# 1. Prepare and inspect the target


## Get the teaching source

Use the repository URL from the project home page. On Linux, install Git,
Python 3.12, Docker and the `sqlite3` command-line shell. The host Python environment
does not need Torch, SGLang or ROCm user-space packages; GPU execution uses the
SimOpus image. Use a working ROCm host driver and allocated MI355X devices for step 5.

```bash
git clone <repository-url> simopus-course
cd simopus-course
git switch -c learn-qwen38
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install '.[analysis]' sqlalchemy==2.1.9
export WORK="$PWD/results/qwen38"
mkdir -p "$WORK"
```

Keep this checkout for your edits. Rebuild the installed package after source
patches and build the SimOpus image after applying all four. Your tutorial database
is filled from the initialization data of the patched package.
Set your organization's CA bundle if its
HTTPS proxy requires one; model config download needs access to Hugging Face.

## Inspect, before registering

Read `docs/examples/model-support/qwen38/inputs.yaml`. It selects model revision,
GPU/runtime, precision, execution modes, lengths and deployment. Keep the first
single-point exercise unchanged until it succeeds.

```bash
python docs/examples/model-support/qwen38/prepare_model.py --out "$WORK"
```

This fetches only the pinned config, producing
`$WORK/models/Qwen--Qwen3.8-27B_config.json` and download metadata. It does not
load weights or require the model's SDK adaptation.

Read `text_config` in the downloaded JSON. You should find 64 layers: 48
`linear_attention` and 16 `full_attention`; hidden width 5,120, dense intermediate
width 17,408, 24 attention heads and four KV heads. The layer's MLP is dense, not MoE.

The native owner is SGLang's `srt/models/qwen3_5.py` in the pinned Collector
runtime. Inspect `Qwen3_5GatedDeltaNet`, `Qwen3_5AttentionDecoderLayer` and the dense
MLP. Their call boundaries include projections and gates; the surrounding layer
also has normalization and communication. These determine what costs to count.

| Observation | Decision for this checkpoint |
| --- | --- |
| Existing QWEN35 describes the hybrid family but its current graph composes MoE | Reuse the family entry; add a dense graph rather than copying an Estimator |
| 48 GDN + 16 gated-GQA layers, with 64 dense MLPs | Express those modules and repetition counts in UMD |
| Existing core-only costs do not measure these complete module calls | Add faithful module operations and collect their costs |
| Model uses ordinary dense TP | EP1; derive each rank's dimensions from TP, including replicated KV at TP8 |
| Collection uses truncated dummy-weight modules | No full checkpoint download; serving is not part of this course |

For another model, make this same table from its config and native implementation.
A different model ID alone is not a reason to add operations; a different measured
boundary is. Continue when you can explain which computation is missing.


[Course overview](README.md) · [Next: Describe the computation](02-model.md)
