"""Compare explicit Kimi-K3 storage/KV budgets without PerfDB or model weights."""

import csv
import sys

from simopus.sdk import (
    MemoryBudgetPolicy,
    ResourceBuildOptions,
    ResourceTopology,
    RuntimeMemoryPolicy,
    build_model_resources,
    estimate_memory_budget,
)


def main() -> None:
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "kv_dtype",
            "capacity_gib_per_rank",
            "status",
            "max_cache_tokens",
            "limiting_ranks",
            "rank0_resident_data_bytes",
            "rank0_resident_metadata_bytes",
            "rank0_fixed_cache_bytes",
            "rank0_runtime_reserve_bytes",
        ]
    )
    for kv_dtype in ("bfloat16", "fp8"):
        resources = build_model_resources(
            "moonshotai/Kimi-K3",
            revision="a590ce090cb049c93a33dfe8c208ec652aa20503",
            topology=ResourceTopology(tp_size=8, ep_size=1, pp_size=1),
            kv_cache_dtype=kv_dtype,
            kv_page_size=16,
            options=ResourceBuildOptions(state_slots=64),
        )
        for capacity_gib in (288, 80):
            budget = estimate_memory_budget(
                resources,
                device_capacity_bytes=capacity_gib * (1 << 30),
                policy=MemoryBudgetPolicy(
                    mem_fraction_static=0.8,
                    runtime=RuntimeMemoryPolicy(
                        max_num_tokens=8192, max_logit_tokens=256
                    ),
                ),
            )
            rank = budget.ranks[0]
            writer.writerow(
                [
                    kv_dtype,
                    capacity_gib,
                    budget.status,
                    budget.max_cache_tokens,
                    " ".join(map(str, budget.limiting_ranks)),
                    rank.resident_data_bytes,
                    rank.resident_metadata_bytes,
                    rank.fixed_cache_bytes,
                    rank.runtime_reserve_bytes,
                ]
            )


if __name__ == "__main__":
    main()
