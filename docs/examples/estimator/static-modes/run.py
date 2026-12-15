"""Compare one fixed-history forward with three static workload scopes on CPU."""

import argparse
import csv
import sys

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
    one_forward_ms = model.estimate_decode_forward_ms(
        batch_size=1,
        prefix_len=512,
        tp_size=8,
        pp_size=1,
        attention_dp_size=1,
        moe_tp_size=8,
        moe_ep_size=1,
        attn_dtype="bfloat16",
        kv_cache_dtype="fp8",
        exec_mode="cuda_graph",
        moe_distribution="auto",
    )
    print(f"One decode forward at history 512 (ms): {one_forward_ms:.4f}")

    runtime = StaticRuntimeConfig(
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
    backend = SglangRocmBackend(database)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "mode",
            "ttft_ms",
            "mean_tpot_ms",
            "decode_forwards",
            "throughput_per_gpu",
            "unit",
        ]
    )
    for mode in ("static_prefill", "static_decode", "static_e2e"):
        result = backend.run_static(model, mode=mode, runtime=runtime)
        writer.writerow(
            [
                mode,
                "n/a" if mode == "static_decode" else result.ttft_ms,
                "n/a" if mode == "static_prefill" else result.tpot_ms,
                0 if mode == "static_prefill" else result.decode_tokens,
                result.tokens_per_s_per_gpu,
                "requests/s/GPU" if mode == "static_prefill" else "decode tokens/s/GPU",
            ]
        )


if __name__ == "__main__":
    main()
