"""Derive phase CollectPlans from explicit deployment and workload inputs on CPU."""

import argparse
import json
import os
from pathlib import Path

import yaml

from simopus.sdk import (
    DEFAULT_REGISTRY,
    SupportEntry,
    SupportRegistry,
    generate_collect_plan,
    write_collect_plan,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path(__file__).with_name("inputs.yaml")
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--model-config-dir",
        type=Path,
        required=True,
        help="Directory of the explicitly downloaded source config",
    )
    args = parser.parse_args()
    os.environ["SIMOPUS_ESTIMATOR_MODEL_CONFIGS_DIR"] = str(
        args.model_config_dir.resolve()
    )
    inputs = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    workload = inputs["workload"]
    # A local registry permits planning without adding this exercise to default support.
    registry = SupportRegistry(
        capabilities=DEFAULT_REGISTRY.capabilities,
        models=(
            SupportEntry(
                model=inputs["model"],
                family="QWEN35",
                capabilities=(inputs["capability"],),
                supported_versions=(inputs["framework_version"],),
                scan_grid_override={"ep": [1]},
            ),
        ),
    )
    common = {"tp": sorted({d["tp"] for d in inputs["deployments"]}), "ep": [1]}
    grids = []
    for isl in workload["input_lengths"]:
        # Match the estimator's declared packing approximation under the native token budget.
        batches = sorted(
            {
                min(c, inputs["prefill_token_budget"] // isl)
                for c in workload["concurrency"]
            }
        )
        grids.append(
            (
                f"prefill-{isl}",
                "prefill",
                {
                    **common,
                    "B": batches,
                    "S": [isl],
                    "G": [isl],
                    "exec_mode": [inputs["execution"]["prefill"]],
                },
            )
        )
    # Measured endpoints and midpoints bound interpolation across each decode sequence.
    prefix_lens = sorted(
        {
            isl + offset
            for isl in workload["input_lengths"]
            for osl in workload["output_lengths"]
            for offset in (0, osl // 2, osl - 1)
        }
    )
    grids.append(
        (
            "decode",
            "decode",
            {
                **common,
                "B": workload["concurrency"],
                "S": [workload["input_lengths"][0]],
                "G": prefix_lens,
                "exec_mode": [inputs["execution"]["decode"]],
            },
        )
    )
    for name, phase, grid in grids:
        plan = generate_collect_plan(
            inputs["capability"],
            version=inputs["framework_version"],
            registry=registry,
            models=[inputs["model"]],
            scan_grid=grid,
            phases=(phase,),
        )
        paths = write_collect_plan(plan, args.out / name)
        # The complete plan of the phase: `simopus collector --run --plan` collects it.
        complete = {
            "schema_version": 4,
            "platform": {
                "gpu": inputs["gpu"],
                "framework": inputs["framework"],
                "framework_build": str(inputs["framework_version"]),
            },
            "runs": [{"model": inputs["model"], "plan": plan.to_dict()}],
            "launch": {
                "checkpoint": {},
                "parallel_workers": 1,
                "timeout": None,
                "server_arguments": "",
                "engine_arguments": {},
                "acceptance_law": None,
            },
            "source": {"description": f"Qwen3.8-27B tutorial, {name}"},
        }
        (args.out / name / "plan.json").write_text(
            json.dumps(complete, indent=2) + "\n", encoding="utf-8"
        )
        print(
            f"{name}: {sum(len(t.shapes) * len(t.kernel_sources) for t in plan.tasks)} work items; {paths}"
        )


if __name__ == "__main__":
    main()
