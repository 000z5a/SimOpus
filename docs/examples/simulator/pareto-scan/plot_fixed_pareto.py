"""Plot output throughput and mean-based interactivity of fixed-length runs."""

import argparse
import json
from pathlib import Path

import yaml

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "runs",
        type=Path,
        nargs="+",
        help="Output directories of simopus simulator --run with a fixed_length workload",
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="PNG, SVG or PDF destination"
    )
    args = parser.parse_args()
    points = []
    workloads = set()
    for run in args.runs:
        result = json.loads((run / "result/result.json").read_text(encoding="utf-8"))
        metrics = result["formal"]
        (copy,) = run.glob("workload-config.*")
        workload = yaml.safe_load(copy.read_text(encoding="utf-8"))["fixed_length"]
        simulation = json.loads((run / "simulation.json").read_text(encoding="utf-8"))
        if metrics["failed_requests"] or not metrics["completed_requests"]:
            parser.error(f"{run}: choose a completed run with no failed requests")
        if workload.get("waves", 10) != 10:
            parser.error(f"{run}: expected a complete ten-wave run")
        workloads.add((workload["isl"], workload["osl"], workload.get("prefix_len", 0)))
        points.append(
            {
                "label": f"TP{simulation['scheduler']['tp_size']}, "
                f"C={workload['concurrency']}",
                "x": metrics["mean_interactivity_tokens_per_second_per_user"],
                "y": metrics["output_throughput_tokens_per_second"]
                / metrics["gpu_count"],
                "ttft_ms": 1000 * metrics["mean_ttft_seconds"],
                "tpot_ms": 1000 * metrics["mean_tpot_seconds"],
                "requests": metrics["completed_requests"],
            }
        )
    if len(workloads) != 1:
        parser.error(
            "Choose results with the same input, output and cached-prefix lengths"
        )
    # Maximize both coordinates. Equal points do not dominate one another.
    frontier = [
        p
        for p in points
        if not any(
            q["x"] >= p["x"]
            and q["y"] >= p["y"]
            and (q["x"] > p["x"] or q["y"] > p["y"])
            for q in points
        )
    ]
    frontier.sort(key=lambda p: p["x"])
    isl, osl, prefix = next(iter(workloads))
    with plt.rc_context(
        {
            "figure.facecolor": "#0c0d0f",
            "axes.facecolor": "#0c0d0f",
            "axes.edgecolor": "#42413f",
            "text.color": "#ece8e1",
            "axes.labelcolor": "#ece8e1",
            "xtick.color": "#a8a49d",
            "ytick.color": "#a8a49d",
            "font.size": 12,
        }
    ):
        fig, ax = plt.subplots(figsize=(12.8, 7.2), layout="constrained")
        ax.grid(color="#42413f", alpha=0.45)
        ax.scatter(
            [p["x"] for p in points], [p["y"] for p in points], color="#a8a49d", s=80
        )
        ax.plot(
            [p["x"] for p in frontier],
            [p["y"] for p in frontier],
            "o-",
            color="#ff4b4f",
            linewidth=2.5,
            markersize=9,
            label="Pareto set among supplied configurations",
        )
        print(
            "Configuration       Requests  TTFT (ms)  Mean TPOT (ms)  output/s/GPU  output/s/user"
        )
        for point in points:
            ax.annotate(
                point["label"],
                (point["x"], point["y"]),
                xytext=(8, 10),
                textcoords="offset points",
            )
            print(
                f"{point['label']:<20} {point['requests']:>7} {point['ttft_ms']:>10.2f} "
                f"{point['tpot_ms']:>15.3f} {point['y']:>13.2f} {point['x']:>14.2f}"
            )
        ax.set_xlabel(
            "Mean-based interactivity (output tokens/s/user; reciprocal mean TPOT)"
        )
        ax.set_ylabel("Output throughput (tokens/s/modeled GPU)")
        ax.set_title(
            "DeepSeek-V4.1-Flash · conditional fixed-length serving simulation",
            loc="left",
            pad=20,
        )
        ax.legend(loc="best", frameon=False)
        ax.margins(x=0.25, y=0.25)
        fig.supxlabel(
            f"ISL {isl:,} · OSL {osl:,} · cached prefix {prefix:,} · ten formal waves\n"
            "Virtual serving time. Each point keeps its given acceptance and calibration inputs.",
            fontsize=10,
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.out, dpi=160)
        plt.close(fig)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
