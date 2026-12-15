"""Repeat the explicit SDK example over the axes in a tutorial input YAML."""

import argparse
import itertools
from pathlib import Path
import subprocess
import sys
import yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path(__file__).with_name("inputs.yaml")
    )
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument(
        "--run-id",
        dest="run_ids",
        type=int,
        action="append",
        required=True,
        help="Collection run to read; repeat the option to read several runs",
    )
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    w = cfg["workload"]
    for deployment, isl, osl, batch in itertools.product(
        cfg["deployments"], w["input_lengths"], w["output_lengths"], w["concurrency"]
    ):
        mode, tp = deployment["mode"], deployment["tp"]
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).with_name("estimate.py")),
                "--perfdb-dir",
                str(args.work / "perfdb"),
                *(f"--run-id={run_id}" for run_id in args.run_ids),
                "--model",
                cfg["model"],
                "--model-config",
                str(
                    args.work
                    / "models"
                    / f"{cfg['model'].replace('/', '--')}_config.json"
                ),
                "--mode",
                mode,
                "--tp",
                str(tp),
                "--isl",
                str(isl),
                "--osl",
                str(osl),
                "--batch",
                str(batch),
                "--prefill-token-budget",
                str(cfg["prefill_token_budget"]),
                "--out",
                str(
                    args.work
                    / "estimates"
                    / f"{mode}-tp{tp}"
                    / f"isl{isl}-osl{osl}-c{batch}.json"
                ),
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
