"""Estimate explicit single-node Aggregate/PD inputs using a user-created PerfDB."""

import argparse
import json
from pathlib import Path

from simopus.sdk import (
    DatabaseMode,
    DisaggRuntimeConfig,
    SglangRocmBackend,
    StaticRuntimeConfig,
    build_umd_static_model,
    capture_prediction_evidence,
    open_runs,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--perfdb-dir", type=Path, required=True)
    parser.add_argument(
        "--run-id",
        dest="run_ids",
        type=int,
        action="append",
        required=True,
        help="Collection run to read; repeat the option to read several runs",
    )
    parser.add_argument("--model", default="Qwen/Qwen3.8-27B")
    parser.add_argument("--model-config", type=Path, required=True)
    parser.add_argument("--mode", choices=("aggregate", "disaggregate"), required=True)
    parser.add_argument("--tp", type=int, choices=(1, 2, 4, 8), required=True)
    parser.add_argument("--isl", type=int, required=True)
    parser.add_argument("--osl", type=int, required=True)
    parser.add_argument(
        "--batch",
        type=int,
        required=True,
        help="Execution-batch approximation; not a measured scheduler batch",
    )
    parser.add_argument("--prefill-token-budget", type=int, default=16384)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "disaggregate" and args.tp == 8:
        parser.error("Two TP8 pools need more than the single-node eight-GPU scope")
    database = open_runs(
        args.run_ids, perfdb_dir=args.perfdb_dir, database_mode=DatabaseMode.SILICON
    )
    model = build_umd_static_model(database, args.model, path=args.model_config)
    backend = SglangRocmBackend(database)
    common = dict(
        isl=args.isl,
        osl=args.osl,
        attn_dtype="bfloat16",
        kv_cache_dtype="bfloat16",
        prefill_exec_mode="eager",
        decode_exec_mode="cuda_graph",
        chunked_prefill_size=args.prefill_token_budget,
    )
    if args.mode == "aggregate":
        runtime = StaticRuntimeConfig(
            **common,
            batch_size=args.batch,
            tp_size=args.tp,
            pp_size=1,
            moe_ep_size=1,
            attention_dp_size=1,
            max_prefill_tokens=args.prefill_token_budget,
        )
        with capture_prediction_evidence(
            record_steps=frozenset({0, args.osl - 2})
        ) as evidence:
            result = backend.run_static(model, mode="static_e2e", runtime=runtime)
        ttft = result.ttft_ms
        request_ms = ttft + max(args.osl - 1, 0) * result.tpot_ms
        gpu_count = args.tp
    else:
        runtime = DisaggRuntimeConfig(
            **common,
            prefill_tp_size=args.tp,
            decode_tp_size=args.tp,
            prefill_pp_size=1,
            decode_pp_size=1,
            prefill_attention_dp_size=1,
            decode_attention_dp_size=1,
            prefill_moe_ep_size=1,
            decode_moe_ep_size=1,
            prefill_batch_size=min(args.batch, args.prefill_token_budget // args.isl),
            decode_batch_size=args.batch,
            prefill_num_workers=1,
            decode_num_workers=1,
            kv_transfer_backend="mori",
        )
        with capture_prediction_evidence(
            record_steps=frozenset({0, args.osl - 2})
        ) as evidence:
            result = backend.run_static_disagg(model, model, runtime=runtime)
        ttft, request_ms = result.ttft_merged_ms, result.request_latency_ms
        gpu_count = result.num_total_gpus
    # Preserve the native SDK summary. Explicit derived fields use all OSL output tokens;
    # the SDK's historical throughput numerator counts OSL-1 post-first-token intervals.
    all_output_tps = result.tokens_per_s * args.osl / max(args.osl - 1, 1)
    payload = dict(
        model=args.model,
        mode=args.mode,
        tp=args.tp,
        isl=args.isl,
        osl=args.osl,
        batch_approximation=args.batch,
        gpu_count=gpu_count,
        summary=result.to_dict(),
        query_evidence=evidence.nodes,
        metrics=dict(
            output_tokens_per_s=all_output_tps,
            output_tokens_per_s_per_gpu=all_output_tps / gpu_count,
            interactivity=1000.0 / result.tpot_ms,
            ttft_ms=ttft,
            tpot_ms=result.tpot_ms,
            request_latency_ms=request_ms,
            e2e_interactivity=1000.0 * args.osl / request_ms,
        ),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload["metrics"], indent=2))


if __name__ == "__main__":
    main()
