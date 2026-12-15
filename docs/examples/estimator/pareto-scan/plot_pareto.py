"""Plot a comparable group from a saved Estimator release using its original metrics."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from simopus.sdk import load_prediction_release, pareto_frontier


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path, help="Complete Estimator result directory")
    parser.add_argument(
        "--out", type=Path, required=True, help="PNG, SVG or PDF destination"
    )
    parser.add_argument(
        "--scenario", help="Scenario ID when the release contains several"
    )
    parser.add_argument(
        "--precision", help="Precision ID when the release contains several"
    )
    args = parser.parse_args()
    _, recipe, expanded, points = load_prediction_release(args.result)
    cases = {
        case.case_id: case
        for case in expanded.cases
        if (args.scenario is None or case.scenario_id == args.scenario)
        and (args.precision is None or case.precision_id == args.precision)
    }
    selected = [point for point in points if point.case_id in cases]
    if not selected:
        parser.error("No points match the selected scenario and precision")
    groups = {
        (case.scenario_id, case.precision_id, case.deployment)
        for case in cases.values()
    }
    if len(groups) != 1:
        parser.error(
            "Choose one scenario, precision and deployment for a comparable plot"
        )

    frontier_ids = set(pareto_frontier(selected))
    frontier = sorted(
        (point for point in selected if point.case_id in frontier_ids),
        key=lambda point: point.metrics.tokens_per_second_per_gpu,
    )
    ordered = sorted(
        selected, key=lambda point: point.metrics.tokens_per_second_per_gpu
    )
    example = next(iter(cases.values()))
    batches = {
        case_id: (
            case.runtime.decode_batch_size
            if case.deployment == "disagg"
            else case.runtime.batch_size
        )
        for case_id, case in cases.items()
    }
    substitutions = 0
    summary = args.result / "summary.csv"
    if summary.is_file():
        with summary.open(newline="", encoding="utf-8") as stream:
            substitutions = sum(
                row.get("has_substitutions", "").lower() == "true"
                for row in csv.DictReader(stream)
                if row["case_id"] in cases
            )

    with plt.style.context("dark_background"):
        fig, ax = plt.subplots(figsize=(12.8, 7.2), layout="constrained")
        fig.set_facecolor("#10141c")
        ax.set_facecolor("#10141c")
        for spine in ax.spines.values():
            spine.set_color("#465269")
        ax.grid(color="#465269", alpha=0.35)
        ax.scatter(
            [point.metrics.tokens_per_second_per_user for point in ordered],
            [point.metrics.tokens_per_second_per_gpu for point in ordered],
            s=72,
            color="#8d9bb3",
            label="Scanned configuration",
            zorder=3,
        )
        ax.plot(
            [point.metrics.tokens_per_second_per_user for point in frontier],
            [point.metrics.tokens_per_second_per_gpu for point in frontier],
            color="#58d8bc",
            marker="o",
            markersize=8,
            linewidth=2.5,
            label="Pareto set among these points",
            zorder=4,
        )
        print("Batch   TTFT (ms)   Mean TPOT (ms)   tokens/s/GPU   tokens/s/user")
        for point in sorted(selected, key=lambda point: batches[point.case_id]):
            batch = batches[point.case_id]
            metrics = point.metrics
            print(
                f"{batch:>5} {metrics.ttft_ms:>11.2f} {metrics.tpot_ms:>16.2f} "
                f"{metrics.tokens_per_second_per_gpu:>14.2f} "
                f"{metrics.tokens_per_second_per_user:>15.2f}"
            )
            ax.annotate(
                f"batch {batch}",
                (metrics.tokens_per_second_per_user, metrics.tokens_per_second_per_gpu),
                xytext=(9, 10),
                textcoords="offset points",
                fontsize=11,
                color="#e3e9f2",
            )
        ax.margins(x=0.16, y=0.18)
        ax.set_xlabel(
            "Modeled output tokens / second / user  (higher is better)", labelpad=14
        )
        ax.set_ylabel(
            "Modeled output tokens / second / GPU  (higher is better)", labelpad=14
        )
        ax.set_title(
            f"{recipe.model.model_id}  |  {recipe.platform.gpu.upper()}  |  "
            f"{recipe.framework.name} {recipe.framework.version}\n"
            f"ISL {example.runtime.isl}  /  OSL {example.runtime.osl}  |  "
            f"{example.deployment}  |  {example.precision_id}",
            loc="left",
            fontsize=16,
            pad=22,
        )
        ax.legend(frameon=False, loc="upper right", fontsize=10)
        note = (
            "CPU model-forward estimates; not a serving benchmark. "
            "Throughput counts tokens after the first.\n"
            f"{substitutions}/{len(selected)} points record substitutions; "
            "inspect summary.csv before comparing precision or execution paths."
        )
        fig.supxlabel(note, fontsize=10, color="#b7c4d8")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.out, dpi=150, facecolor=fig.get_facecolor())
        plt.close(fig)
    print(f"Pareto points: {len(frontier)} / {len(selected)}")
    print(f"Points recording substitutions: {substitutions} / {len(selected)}")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
