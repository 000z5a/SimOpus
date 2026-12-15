"""Show the native errors for missing model inputs, invalid TP and absent data."""

import argparse

from simopus.sdk import build_model_description, build_umd_static_model, open_runs

# Run ids start at 1, so no PerfDB holds this run.
ABSENT_RUN = 0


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

    print("1. An unknown model configuration")
    try:
        build_model_description("tutorial/unregistered-model")
    except FileNotFoundError as exc:
        print(f"{type(exc).__name__}: {exc}")

    print("\n2. An invalid Kimi attention-head partition: TP5")
    database = open_runs(args.run_ids, perfdb_dir=args.perfdb_dir)
    model = build_umd_static_model(
        database,
        "moonshotai/Kimi-K3",
        revision="a590ce090cb049c93a33dfe8c208ec652aa20503",
    )
    try:
        model.estimate_decode_forward_ms(
            batch_size=1,
            prefix_len=512,
            tp_size=5,
            pp_size=1,
            attention_dp_size=1,
            moe_tp_size=5,
            moe_ep_size=1,
            attn_dtype="bfloat16",
            kv_cache_dtype="fp8",
            exec_mode="cuda_graph",
            moe_distribution="auto",
        )
    except ValueError as exc:
        print(f"{type(exc).__name__}: {exc}")

    print("\n3. A collection run that the PerfDB does not hold")
    try:
        open_runs([ABSENT_RUN], perfdb_dir=args.perfdb_dir)
    except FileNotFoundError as exc:
        print(f"{type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()
