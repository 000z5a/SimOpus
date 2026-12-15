"""Translate server deployment inputs without interpreting Harness workloads."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

from simopus.utils.config_io import load_config_mapping


def server_configuration(path: Path) -> tuple[dict, dict, dict]:
    """Keep native SGLang arguments and Simulator cost configuration separate.

    Return ``server_args``, ``simulation`` and ``env``, the environment variables the
    server process starts with. Topology is authored once in ``simulation.scheduler``.
    SGLang's CPU bootstrap uses one physical worker; the Simulator models this topology.
    """
    path = path.resolve(strict=True)
    document = load_config_mapping(path, label="server configuration")
    required = {"server_args", "simulation"}
    if not required <= set(document) <= required | {"env"}:
        raise ValueError(
            "server configuration requires server_args and simulation, and may add env"
        )
    env = document.get("env", {})
    if not isinstance(env, dict) or not all(
        isinstance(name, str) and isinstance(value, str) for name, value in env.items()
    ):
        raise ValueError("env must map variable names to strings")
    server, simulation = (
        deepcopy(document["server_args"]),
        deepcopy(document["simulation"]),
    )
    if not isinstance(server, dict) or not isinstance(simulation, dict):
        raise ValueError("server_args and simulation must be mappings")
    if not server.get("model_path"):
        raise ValueError("server_args.model_path is required")
    topology = {"tp_size", "ep_size", "dp_size", "pp_size", "attn_cp_size", "dcp_size"}
    duplicate = sorted(server.keys() & topology)
    if duplicate:
        raise ValueError(
            "set modeled topology in simulation.scheduler: " + ", ".join(duplicate)
        )
    predictor = simulation.get("predictor", {})
    if predictor.get("name") != "simopus":
        raise ValueError("simulation.predictor.name must be simopus")
    # The file the Simulator reads, relative to this configuration.
    if predictor.get("native_cost_evidence_path"):
        predictor["native_cost_evidence_path"] = str(
            _path(path.parent, predictor["native_cost_evidence_path"])
        )
    for key in ("model_path", "tokenizer_path", "chat_template"):
        value = server.get(key)
        if isinstance(value, str) and (path.parent / value).exists():
            server[key] = str((path.parent / value).resolve())
    # Parse finite, JSON-compatible native inputs before launching children.
    json.dumps(simulation, allow_nan=False)
    return server, simulation, dict(env)


def _path(base: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return (base / path).resolve() if not path.is_absolute() else path
