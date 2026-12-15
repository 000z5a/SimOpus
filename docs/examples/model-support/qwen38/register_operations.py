"""Register the dense-hybrid operations and their dispatch rows in a PerfDB of your own.

An operation and the kernel source dispatch selects for it are metadata of a PerfDB, not
source code. A local model integration adds its operations to its own PerfDB and plans,
collects and predicts against it; other PerfDB files are not changed.

    python docs/examples/model-support/qwen38/register_operations.py --perfdb-dir "$WORK/perfdb"
"""

import argparse
from pathlib import Path

from simopus.sdk import OpSpec, PlanField, put_dispatch, put_operation, use_database

# The native hybrid modules are measured in BF16, eagerly and under CUDA Graph.
QUANT = "bfloat16"
EXEC_MODES = ("eager", "cuda_graph")


def hybrid_attention(kind: str, phase: str) -> OpSpec:
    """Return one native dense-hybrid module, including its projections and gating."""
    name = f"{kind}_{phase}_module"
    fields = [
        PlanField("model_path", "str"),
        PlanField("architecture", "str"),
        PlanField("hidden_size", "int"),
        PlanField("num_heads", "int"),
        PlanField("head_dim", "int"),
        PlanField("batch_size", "int"),
        PlanField("extend_len" if phase == "prefill" else "prefix_len", "int"),
        PlanField("tp_size", "int"),
        PlanField("attn_dtype", "str"),
        PlanField("exec_mode", "str"),
    ]
    if kind == "gdn":
        fields.extend(
            (
                PlanField("num_value_heads", "int"),
                PlanField("value_head_dim", "int"),
                PlanField("conv_kernel_size", "int"),
                PlanField("conv_state_dtype", "str"),
                PlanField("temporal_state_dtype", "str"),
            )
        )
        dtypes = (("conv_state_dtype", "bfloat16"), ("temporal_state_dtype", "float32"))
    else:
        fields.append(PlanField("num_kv_heads", "int"))
        fields.append(PlanField("kv_cache_dtype", "str"))
        dtypes = (("kv_cache_dtype", "bfloat16"),)
    return OpSpec(
        name,
        graph_op=name,
        plan_op=name,
        collected=True,
        row_name=f"{kind}_module",
        # A prefill row has no cached tokens; a decode row adds one token to a request.
        row_filter=(
            ("phase", phase),
            ("prefix_len", 0) if phase == "prefill" else ("extend_len", 1),
        ),
        # The module is measured in BF16 with these state dtypes and no others.
        row_constants=(
            ("kernel_source", "sglang"),
            ("attn_dtype", "bfloat16"),
            *dtypes,
        ),
        plan_fields=fields,
        token_fields=("batch_size", "extend_len")
        if phase == "prefill"
        else ("batch_size",),
        dispatch_quant=QUANT,
        plan_exec_modes=EXEC_MODES,
        kernel_source_kind="framework_module",
    )


def operations() -> list[OpSpec]:
    """Return the five operations of the exercise: four attention modules and the dense FFN."""
    return [
        *(
            hybrid_attention(kind, phase)
            for kind in ("gdn", "gated_gqa")
            for phase in ("prefill", "decode")
        ),
        OpSpec(
            "ffn_module",
            graph_op="ffn_module",
            plan_op="ffn_module",
            collected=True,
            # The module has the key columns of an ffn_block row, so it is stored as that
            # row: the operation names the row and selects the rows of the SGLang module.
            row_name="ffn_block",
            row_filter=(("kernel_source", "sglang"),),
            plan_fields=(
                PlanField("num_tokens", "int"),
                PlanField("hidden_size", "int"),
                PlanField("intermediate_size", "int"),
                PlanField("tp_size", "int"),
                PlanField("quant", "str"),
                PlanField("exec_mode", "str"),
            ),
            token_fields=("num_tokens",),
            dispatch_quant=QUANT,
            plan_exec_modes=EXEC_MODES,
            kernel_source_kind="framework_module",
        ),
    ]


def register(perfdb_dir: str | Path) -> list[str]:
    """Store the operations and their dispatch rows in the PerfDB of ``perfdb_dir``.

    Each operation gets one dispatch row per execution mode: the native SGLang module is
    the only source a collection sweeps and the one a prediction reads. Registering again
    replaces the same rows. Returns the plan names of the operations.
    """
    registered = []
    with use_database(perfdb_dir, writable=True):
        for spec in operations():
            put_operation(spec)
            for mode in EXEC_MODES:
                put_dispatch(
                    op=spec.plan_op,
                    quant=QUANT,
                    exec_mode=mode,
                    collect_kernel_sources=["sglang"],
                )
            registered.append(spec.plan_op)
    return registered


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--perfdb-dir",
        type=Path,
        required=True,
        help="Directory of your own PerfDB",
    )
    args = parser.parse_args()
    for name in register(args.perfdb_dir):
        print(f"registered {name}")


if __name__ == "__main__":
    main()
