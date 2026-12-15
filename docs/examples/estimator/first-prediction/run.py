"""Estimate one fully specified Kimi-K3 workload through the public SDK.

Run from the repository root. Edit the explicit inputs below to study another
configuration with matching data. This program does not resolve a case name.
"""

import argparse

from simopus.sdk import (
    DatabaseMode,
    SglangRocmBackend,
    StaticRuntimeConfig,
    build_umd_static_model,
    open_runs,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--perfdb-dir", required=True, help="Directory containing perfdb.sqlite."
    )
    parser.add_argument(
        "--run-id",
        dest="run_ids",
        action="append",
        type=int,
        required=True,
        help="Completed Kimi-K3 / MI355X / SGLang 0.5.19 run; repeat for multiple runs.",
    )
    args = parser.parse_args()
    database = open_runs(
        args.run_ids, perfdb_dir=args.perfdb_dir, database_mode=DatabaseMode.SILICON
    )
    model = build_umd_static_model(
        database,
        "moonshotai/Kimi-K3",
        revision="a590ce090cb049c93a33dfe8c208ec652aa20503",
    )
    workload = StaticRuntimeConfig(
        isl=512,
        osl=512,
        batch_size=1,
        tp_size=8,
        pp_size=1,
        attention_dp_size=1,
        moe_tp_size=8,
        moe_ep_size=1,
        attn_dtype="bfloat16",
        kv_cache_dtype="fp8",
        prefill_exec_mode="eager",
        decode_exec_mode="cuda_graph",
        moe_distribution="auto",
        chunked_prefill_size=16384,
    )
    result = SglangRocmBackend(database).run_static(
        model, mode="static_e2e", runtime=workload
    )
    print(f"TTFT (ms): {result.ttft_ms}")
    print(f"Mean TPOT (ms): {result.tpot_ms}")
    print(f"Output tokens/s/GPU: {result.tokens_per_s_per_gpu}")


if __name__ == "__main__":
    main()
