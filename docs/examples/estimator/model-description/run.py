"""Describe a local Kimi-K3 configuration alias through its existing UMD family.

The process-local registry is for this tutorial only. No installed registry,
performance data, weights or support-matrix entry is changed.
"""

import argparse
import os
from pathlib import Path
import shutil

from simopus.sdk import (
    DEFAULT_REGISTRY,
    SupportEntry,
    SupportRegistry,
    build_model_description,
    generate_collect_plan,
    hf_id_to_config_filename,
    resolve_model_config_path,
    resolve_op_trace,
    write_collect_plan,
    write_model_description,
    write_op_trace,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("results/examples/model-description")
    )
    args = parser.parse_args()

    source_model = "moonshotai/Kimi-K3"
    tutorial_model = "tutorial/Kimi-K3-copy"
    capability = "mi350x_sglang_framework"
    output = args.output_dir.resolve()
    configs = output / "model-configs"
    configs.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(
        resolve_model_config_path(source_model),
        configs / hf_id_to_config_filename(tutorial_model),
    )
    os.environ["SIMOPUS_ESTIMATOR_MODEL_CONFIGS_DIR"] = str(configs)

    description = build_model_description(tutorial_model)
    write_model_description(description, output / "model-description.json")
    trace = resolve_op_trace(
        description, {"B": 1, "S": 4096, "G": 4096, "tp": 8, "ep": 1}
    )
    write_op_trace(trace, output / "op-trace.json")

    registry = SupportRegistry(
        capabilities={capability: DEFAULT_REGISTRY.capability(capability)},
        models=(
            SupportEntry(
                tutorial_model, description.family, (capability,), ("0.5.19",)
            ),
        ),
    )
    plan = generate_collect_plan(
        capability,
        version="0.5.19",
        registry=registry,
        models=[tutorial_model],
        scan_grid={"B": [1], "S": [4096], "G": [4096], "tp": [8], "ep": [1]},
    )
    write_collect_plan(plan, output / "collect-plan")
    print(f"model={description.model} family={description.family}")
    print(
        f"layers={description.geometry['num_layers']} "
        f"hidden_size={description.geometry['hidden_size']}"
    )
    print(f"Description, operation trace and collection plan: {output}")
    print("No weights executed, measurements produced or installed support added.")


if __name__ == "__main__":
    main()
