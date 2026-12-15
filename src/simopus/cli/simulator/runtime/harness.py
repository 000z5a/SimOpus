"""Run an unwrapped native Harness workload through its supported plan loader.

This module runs under the client interpreter. It does not import the SDK or
Simulator and owns no workload generation, phase scheduling or metric formulas.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workload-config", required=True, type=Path)
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    from aiperf.config.loader import load_benchmark_plan
    from aiperf.plugin.enums import TransportType

    plan = load_benchmark_plan(args.workload_config)
    # One server/cache lifetime per run. Native sweeps belong in separate
    # invocations until their server-reset policy is explicitly implemented.
    if not plan.is_single_run:
        raise ValueError("use one native workload variation/trial per Simulator run")
    config = plan.configs[0]
    if len(config.models.items) != 1:
        raise ValueError("use one request model per Simulator server")
    config.models.items[0].name = args.model
    config.endpoint.urls = [args.url]
    config.endpoint.transport = TransportType.SGLANG_SIMULATOR
    config.endpoint.wait_for_model_timeout = 0
    config.artifacts.dir = args.output
    args.output.mkdir(parents=True)
    resolved = config.model_dump(mode="json", exclude_none=True)
    (args.output / "resolved-workload.json").write_text(
        json.dumps(resolved, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    from aiperf.cli_runner import run_benchmark
    from aiperf.common.environment import Environment
    from aiperf.common.scenario import get_scenario

    scenario = config.scenario
    defaults = get_scenario(scenario).environment_defaults if scenario else {}
    with Environment.defaults(defaults):
        run_benchmark(plan)


if __name__ == "__main__":
    main()
