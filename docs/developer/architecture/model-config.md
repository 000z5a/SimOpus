# Model configuration (HF JSON)

The UMD geometry of a supported model comes from one version-controlled
HuggingFace-style `config.json`. Every UMD family template builds its geometry
mapping from that file through `load_model_config`, so collection, calibration
and prediction read the same object and it can be tested without network
access. The [DeepSeek MLA kernel fallback](#deepseek-mla-kernel-fallback-constants)
is the one exception.

## File layout and naming

| Location | Contents |
| --- | --- |
| `src/simopus/sdk/estimator/models/configs/<stem>_config.json` | The configuration of every supported model; ships in the wheel |
| `src/simopus/sdk/estimator/models/configs/manifest.json` | `resource_version` and, per model, `filename`, `architecture`, `family`, `source_url`, `source_revision` and optional `variants` |
| `~/.cache/simopus/model_configs`, or the directory `--cache-dir` (`cache_dir=`) names | Explicit HF downloads, each with a `.metadata.json` sidecar |

The filename replaces `/` in the HF model ID with `--` and appends `_config.json`:

```text
deepseek-ai/DeepSeek-R1  →  deepseek-ai--DeepSeek-R1_config.json
moonshotai/Kimi-K3       →  moonshotai--Kimi-K3_config.json
```

## Load a configuration

`simopus.sdk.estimator.models.model_config` owns loading and the selection of
the language backbone of a composite configuration. Collector and UMD templates
use the same reader. Family-specific geometry extraction lives under
`simopus.sdk.estimator.models.umd.templates`.

```python
from simopus.sdk import load_model_config
from simopus.sdk import build_model_description

cfg = load_model_config("deepseek-ai/DeepSeek-R1")
desc = build_model_description("deepseek-ai/DeepSeek-R1")
geometry = desc.geometry
```

`load_model_config` reads one file:

1. the file named by `path=`; otherwise
2. `<stem>_config.json` in one directory: `config_dir=` when given, else
   `SIMOPUS_ESTIMATOR_MODEL_CONFIGS_DIR`, else the configurations bundled in the
   installed package. A repository `model_configs/` directory is used only
   when the package has no bundled directory.

A file missing from that directory raises `FileNotFoundError`; the loader does
not try the next directory. Network access is never implicit: only
`allow_download=True` downloads a missing file. Pin a commit or tag for
reproducible work:

```python
from simopus.sdk import build_umd_static_model, download_model_config

path = download_model_config("org/model", revision="<hf-commit>")
model = build_umd_static_model(
    database,
    "org/model",
    path=path,
    revision="<hf-commit>",
)
```

CLI equivalent:

```bash
simopus collector --list --model org/model --fetch --revision <hf-commit> \
  --cache-dir results/model-configs
SIMOPUS_ESTIMATOR_MODEL_CONFIGS_DIR="$PWD/results/model-configs" \
  simopus collector --list --model org/model
```

The sidecar records the model ID, revision, source URL and download time. A
fetch reuses a cached file only when its recorded model and revision match;
`--force` downloads again. Pass the returned `path` to a builder when it must
use that exact file.

### Optional `simopus` extension object

Standard HF fields are authoritative for layers, hidden size, and attention heads. When
SimOpus-specific estimator or collector parameters differ, add a `simopus`
object beside those fields. For a composite model, use its language-backbone
section (`text_config`); for a plain decoder, use the top level:

```json
"simopus": {
  "preset_name": "qwen3-32b-fp8",
  "ffn_intermediate_size": 27648
}
```

Qwen3-32B-FP8 has HF `intermediate_size` 25600, but its MI350X fused
`ffn_block` shapes use 27648 for SwiGLU gate/up/down. `ffn_intermediate_size` keeps the
UMD plan and estimator queries aligned with collected silicon.

The extension stores model-description parameters. Measured overheads, fitted corrections, and other
calibration values belong to versioned perf/evidence contracts, not model configuration.
The templates still read `micro_overhead_ms_per_layer` and
`pp_bubble_per_extra_rank` from the extension when present; the bundled
Qwen3-32B-FP8 file sets both.

### Precision overrides

Families that read `simopus.moe_quant` can select routed-expert precision
independently of dense projections and attention. For a BF16 configuration,
copy the model JSON to an owned directory with the same filename and add:

```json
"simopus": {
  "gemm_quant": "bfloat16",
  "ffn_quant": "bfloat16",
  "moe_quant": "bfloat16"
}
```

Keep the original checkpoint geometry. Set
`SIMOPUS_ESTIMATOR_MODEL_CONFIGS_DIR` to this directory for both planning and prediction,
or pass `path=` to the SDK builder. Retain the override JSON
with the run. This configures modeling and collection requirements; it does
not quantize or rewrite the serving checkpoint. Confirm the generated plan's
operation precisions and use the same precision in the native reference run.

## How each layer uses the JSON

| Layer | Usage |
| --- | --- |
| Collector | Receives graph-derived shapes as work items of the UMD CollectPlan; the attention-module Collections build their dummy-weight model runner from the bundled configuration |
| UMD family template | Builds canonical geometry directly from `load_model_config(hf_id)` |
| UMD estimator | Applies versioned perf inputs to that geometry; no second architecture object |
| PerfDB | Holds no model configuration. A run that holds rows of a model-specific collection adapter names their model by the HuggingFace repository id in `run_model` ([PerfDB metadata](perfdb.md#metadata)) |

### DeepSeek MLA kernel-fallback constants

`src/simopus/sdk/estimator/models/deepseek_mla.py` contains DeepSeek-V3/R1 constants:
`hidden_size=7168`, Q/KV LoRA ranks `1536/512`, projection widths `2112/24576/32768`, and
`128` heads of dimension `128`. They are used only to construct the decomposed GEMM/MLA fallback
when a primary `mla_*_module` row is unavailable; the UMD DeepSeek template reads its
geometry from the bundled HF config. A change to the bundled DeepSeek config
must revalidate these constants.

## Checklist for a new model

1. Add `src/simopus/sdk/estimator/models/configs/<stem>_config.json` and its manifest entry (HF source and
   revision).
2. Add or extend the UMD family template and support registration.
3. Generate and validate the UMD collect plan.
4. Add only platform exceptions that the shared plan contract cannot represent.
5. Check model-config loading, UMD geometry, plan generation, and prediction.

[Model development](../sdk.md#adding-a-new-static-model) gives the full
sequence. `simopus collector --list` lists the registered models with the GPUs
and SGLang releases collection planning accepts for them; the
[support matrix](../../user/built-in-estimator-support.md) lists maintained
workloads.
