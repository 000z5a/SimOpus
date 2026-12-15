"""Read a release and explain one point through the public SDK."""

import argparse
import json
from pathlib import Path

from simopus.sdk import PredictionPointEvidence, load_prediction_release


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "result", type=Path, help="Complete prediction release directory."
    )
    args = parser.parse_args()
    manifest, recipe, expanded, points = load_prediction_release(args.result)
    print(f"Model: {recipe.model.model_id}")
    print(f"Release: {manifest.release_id}; status={manifest.status}")
    print(f"Cases: {len(expanded.cases)}")
    for point in points:
        print(
            f"{point.case_id}: TTFT={point.metrics.ttft_ms} ms; "
            f"mean TPOT={point.metrics.tpot_ms} ms; "
            f"tokens/s/GPU={point.metrics.tokens_per_second_per_gpu}; "
            f"source={point.source}; resolutions={point.resolutions}"
        )

    # Inspect one point of the release.
    point = points[0]
    evidence = PredictionPointEvidence.from_dict(
        json.loads((args.result / point.evidence_path).read_text(encoding="utf-8"))
    )
    print(f"\nDetails for {point.case_id}: {point.evidence_path}")
    for phase in evidence.phase_results:
        print(
            f"\n{phase.operation}: {phase.latency_ms} ms; source={phase.source}; "
            f"sampling={json.dumps(phase.sampling.to_dict())}"
        )
        for node in phase.nodes[:5]:
            print(
                f"  node={node.node_id}; operation={node.op}; "
                f"latency={node.latency_ms} ms; repeat={node.repeat}; count={node.count}"
            )
        queries = [(node, query) for node in phase.nodes for query in node.queries]
        # Show both an ordinary query and a substitution when one was recorded.
        selected = queries[:1]
        substituted = next(
            ((node, query) for node, query in queries if query.substitutions), None
        )
        if substituted is not None and substituted not in selected:
            selected.append(substituted)
        for node, query in selected:
            print(
                json.dumps(
                    {
                        "node": node.node_id,
                        "query": query.to_dict(),
                    },
                    indent=2,
                    sort_keys=True,
                )
            )


if __name__ == "__main__":
    main()
