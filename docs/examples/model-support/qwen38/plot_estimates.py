"""Plot local estimates; this program reads no native serving measurements."""

import argparse
import collections
import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    groups = collections.defaultdict(list)
    for path in sorted(args.results.glob("*/*.json")):
        value = json.loads(path.read_text())
        groups[value["mode"], value["tp"], value["isl"], value["osl"]].append(value)
    if not groups:
        parser.error("No estimates found; run estimate_matrix.py first")
    args.out.mkdir(parents=True, exist_ok=True)
    for (mode, tp, isl, osl), values in groups.items():
        values.sort(key=lambda p: p["batch_approximation"])
        fig, ax = plt.subplots(layout="constrained")
        ax.plot(
            [v["metrics"]["interactivity"] for v in values],
            [v["metrics"]["output_tokens_per_s_per_gpu"] for v in values],
            "o-",
            color="#e44d56",
        )
        for v in values:
            ax.annotate(
                f"B{v['batch_approximation']}",
                (
                    v["metrics"]["interactivity"],
                    v["metrics"]["output_tokens_per_s_per_gpu"],
                ),
                xytext=(5, 5),
                textcoords="offset points",
            )
        ax.set(
            xlabel="Estimated interactivity (tokens/s/user)",
            ylabel="Estimated output throughput (tokens/s/deployed GPU)",
            title=f"Qwen3.8-27B BF16 · {mode} TP{tp} · {isl}/{osl}",
        )
        ax.grid(alpha=0.2)
        fig.savefig(args.out / f"{mode}-tp{tp}-isl{isl}-osl{osl}.png", dpi=160)
        plt.close(fig)


if __name__ == "__main__":
    main()
