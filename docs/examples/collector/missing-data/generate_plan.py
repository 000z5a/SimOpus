"""Generate the CollectPlan of one Kimi-K3 workload from a collection grid."""

import argparse
from pathlib import Path

import yaml

from simopus.sdk import generate_collect_plan, write_collect_plan


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--capability",
        default="mi350x_sglang_framework",
        help="Collection capability: GPU, backend and profile.",
    )
    parser.add_argument("--version", default="0.5.22", help="Framework version.")
    parser.add_argument("--model", default="moonshotai/Kimi-K3")
    parser.add_argument(
        "--grid-config",
        type=Path,
        default=Path(__file__).with_name("grid.yaml"),
        help="YAML file whose `grid` mapping holds the collection axes.",
    )
    parser.add_argument("--out", type=Path, required=True, help="Output directory.")
    args = parser.parse_args()
    grid = yaml.safe_load(args.grid_config.read_text(encoding="utf-8"))["grid"]
    print(f"{args.model}; {args.capability}; version {args.version}; grid {grid}")
    plan = generate_collect_plan(
        args.capability,
        version=args.version,
        models=[args.model],
        scan_grid=grid,
    )
    for path in write_collect_plan(plan, args.out).values():
        print(path)


if __name__ == "__main__":
    main()
