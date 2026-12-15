# MLA dual-path prediction (DeepSeek-V3 / R1)

A DeepSeek MLA attention block is predicted from a measured whole-module row
when one exists, and from a kernel-level decomposition otherwise.

## Paths

| Path | Collected operations | SDK ops | When used |
|------|---------------|---------|-----------|
| **Module (primary)** | `mla_prefill_module`, `mla_decode_module` | `MLAModule` inside `FallbackOp` | P=0 prefill and decode when the model's `MlaModule` rows hold a compatible point |
| **Prefix-aware extend (exact)** | `mla_extend_module` | `MLAExtendModule` | DeepSeek P>0 only, with an exact model/B/E/P/runtime identity; no fallback |
| **Ragged/MIXED extend (exact)** | `mla_ragged_extend_module` | `MLARaggedExtendModule` | Non-homogeneous DeepSeek request vectors with exact target-bound PerfDB rows; ordered identity, no cross-mode or cross-platform fallback |
| **Kernel (fallback)** | `gemm` (fp8_block MLA projections) | `GEMM` ×4 + `MlaPrefill` / `MlaDecode` + `MLABmm` ×2 on decode | When the module row is missing |

## SDK wiring

- `simopus.sdk.estimator.operations.composite.FallbackOp` queries the primary
  in SILICON mode when the database mode is HYBRID, so a missing module row
  never returns a silent SOL value. On a miss it sums the fallback operations
  and records the substitution; a prefix-extend miss is raised instead.
- `simopus.sdk.estimator.operations.compute.mla.MLAModule` reads the `mla_prefill_module` /
  `mla_decode_module` rows (row class `MlaModule`). It states neither work nor steps, so
  a missing row is missing data in every mode, and in SOL, which reads no row, the kernel
  path answers.
- `MLAExtendModule` reads the `mla_extend_module` rows (`MlaExtend`)
  and requires an exact row across model, B/E/P, layout, dtypes, and execution identity.
- `MLARaggedExtendModule` reads the `mla_ragged_extend_module` rows
  (`MlaRaggedExtend`) and requires an exact canonical ordered
  request identity; it never interpolates or substitutes an execution mode.
- The module operations read the rows of their own model: `db.model_rows(model_path, fill)`
  restricts the runs a prediction reads to the rows whose `model_path` is that model and
  fills the fields the model determines (`attention_type`, `attn_dtype`,
  `quant`, ...), which a row does not store. See
  [how a prediction reads](perfdb.md#how-a-prediction-reads).
- `simopus.sdk.estimator.models.deepseek_mla.build_deepseek_mla_prefill_block` /
  `build_deepseek_mla_decode_block` are the `FallbackOp` factories the UMD
  DeepSeek family template uses.

A missing component row or an incompatible calibration is an error.

## Collector coverage

| Component | Module path | Kernel fallback | Collected by |
|-----------|-------------|-----------------|--------------|
| Linear projections | inside the module region | `GEMM` | `gemm` Collection of the `generic` collection adapter (`gemm_kernels.py`; `fp8_block` through the AITER block-FP8 kernel) |
| MLA attention core | inside the module region | [Estimate](perfdb.md#the-estimate-of-an-operation) of `MlaPrefill` / `MlaDecode` | `mla_prefill` and `mla_decode` Collections (`mla_module_silicon.py`) |
| Decode BMM | inside the module region | Estimate of `MLABmm` | same Collections |
| MoE fused op | `fused_moe` Collection of the `generic` collection adapter | — | `fused_moe_bench.py` → AITER fused MoE |

The module Collections belong to the model's collection adapter (`deepseek-r1`,
`deepseek-r1-0528-mxfp4`); the two extend Collections belong to `deepseek-r1` alone.
They use the simple task with a dummy-weight SGLang
`ModelRunner` fixture and the `cuda_event` clock, and time one region, `module`:
the forward of the first layer's attention module on a synthetic forward batch.

| Collection | What the region holds | Row |
| --- | --- | --- |
| `mla_prefill`, `mla_decode` | The module forward; the QKV latent is a prefilled buffer, so the QKV-A projection is outside | `MlaModule`. A prefill row: mean of the last eight of ten forwards. A decode row: time per forward of the second of two windows of ten |
| `mla_extend` | The E-token continuation, including the model's own QKV-A projection, after a real prefix forward wrote the prefix KV | `MlaExtend`: median of thirty forwards |
| `mla_ragged_extend` | The same for ordered per-request `E_i/P_i` vectors, which a plan work item carries as `request_shape_json` | `MlaRaggedExtend`: median of thirty forwards |

`eager` and `cuda_graph` are separate exact execution identities, and a
`cuda_graph` run point never falls back to eager timing. The default
prefix-extend scan holds 94 B/E/P points per mode. Default plans
contain model-derived work only and append no separate ragged matrix. The
[measurement reference](../reference/collector-measurements.md#mla-and-dsa-attention-modules)
owns the remaining detail of each Collection.

## Query kwargs (static model)

Module and kernel ops share runtime kwargs from the static estimator:

- **P=0 prefill:** `batch_size`, `s` (new-token extent), `prefix=0`
- **P>0 extend:** `batch_size`, `extend_len`, `prefix_len`
- **Decode:** `batch_size`, `s` (KV history length), `beam_width=1`

**Collector:** the `mla_*` Collections run on one GPU. A run point's **`num_heads`** is the
per-rank head count of its plan work item, and the dummy-weight `ModelRunner` is built with
that head count. A run point that asks the AITER kernel for a head count other than 4, 8, 16,
32, 64 or 128 is recorded as unsupported.

**Estimator:** `tp_size=1` queries `num_heads=128`. `tp>1` queries `num_heads=128//tp`
(module primary when a matching row exists; else kernel fallback + all-reduce).

## References

- SimOpus estimator: `src/simopus/sdk/estimator/models/deepseek_mla.py`
- SimOpus collector: `src/simopus/sdk/collector/adapters/mla_family.py`,
  `src/simopus/sdk/collector/sglang/attention/mla_module_silicon.py`
- [Collection guide](../../user/collector-guide.md) and [SDK guide](../sdk.md)
