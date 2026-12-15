"""Fetch the pinned source config and inspect its text architecture on CPU."""

import argparse
import json
from pathlib import Path

from simopus.sdk import build_model_description, download_model_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3.8-27B")
    parser.add_argument(
        "--revision", default="1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--describe",
        action="store_true",
        help="Also build the SimOpus description after implementing its family",
    )
    args = parser.parse_args()
    source = download_model_config(
        args.model, revision=args.revision, cache_dir=args.out / "models"
    )
    upstream = json.loads(source.read_text(encoding="utf-8"))
    config = upstream.get("text_config", upstream)
    print(
        json.dumps(
            {
                "model": args.model,
                "revision": args.revision,
                "config": str(source),
                "architecture": upstream["architectures"],
                "model_type": config["model_type"],
                "layers": config["num_hidden_layers"],
                "hidden_size": config["hidden_size"],
                "intermediate_size": config["intermediate_size"],
                "layer_counts": {
                    kind: config["layer_types"].count(kind)
                    for kind in sorted(set(config["layer_types"]))
                },
            },
            indent=2,
        )
    )
    if not args.describe:
        return
    # This fails at the real family/graph boundary if the integration is missing.
    description = build_model_description(args.model, path=source)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "description.json").write_text(
        json.dumps(description.to_dict(), indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
