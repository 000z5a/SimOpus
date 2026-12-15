"""Load HuggingFace-style model ``config.json`` files for SimOpus.

Convention: every model's geometry lives in a version-controlled JSON file
(see ``docs/developer/architecture/model-config.md``). Do not add new hardcoded architecture presets.
"""

from __future__ import annotations

from simopus.utils.environment import getenv

from collections.abc import Mapping

import json
from pathlib import Path
from datetime import datetime, timezone
from typing import Any
from urllib.parse import quote
from urllib.request import Request, urlopen

_CONFIG_SUFFIX = "_config.json"
_MAX_CONFIG_BYTES = 10 * 1024 * 1024


def hf_id_to_config_filename(hf_model_id: str) -> str:
    """Map ``deepseek-ai/DeepSeek-R1`` → ``deepseek-ai--DeepSeek-R1_config.json``."""
    stem = hf_model_id.strip().replace("/", "--")
    if not stem:
        raise ValueError("hf_model_id must be non-empty")
    return f"{stem}{_CONFIG_SUFFIX}"


def _infer_repo_root() -> Path | None:
    """Walk parents until ``pyproject.toml`` + ``src/simopus/`` (SimOpus checkout root)."""
    cur = Path(__file__).resolve().parent
    for _ in range(10):
        if (cur / "pyproject.toml").is_file() and (cur / "src" / "simopus").is_dir():
            return cur
        if cur.parent == cur:
            break
        cur = cur.parent
    return None


def bundled_model_config_dir() -> Path:
    """Return the installed, versioned model-config resource directory."""
    return Path(__file__).resolve().parent / "configs"


def default_model_config_cache_dir() -> Path:
    """Return the writable cache used for explicitly requested HF downloads."""
    return Path.home() / ".cache" / "simopus" / "model_configs"


def default_model_config_dir() -> Path:
    """
    Directory containing versioned ``*_config.json`` product resources.

    Override with ``SIMOPUS_ESTIMATOR_MODEL_CONFIGS_DIR``. Otherwise use resources bundled in
    the SimOpus package, with a repository ``model_configs/`` directory retained only
    as a development compatibility fallback.
    """
    env = getenv("SIMOPUS_ESTIMATOR_MODEL_CONFIGS_DIR", "").strip()
    if env:
        path = Path(env).expanduser().resolve()
        if not path.is_dir():
            raise FileNotFoundError(
                f"SIMOPUS_ESTIMATOR_MODEL_CONFIGS_DIR is not a directory: {path}"
            )
        return path

    bundled = bundled_model_config_dir()
    if bundled.is_dir():
        return bundled

    root = _infer_repo_root()
    if root is not None:
        candidate = root / "model_configs"
        if candidate.is_dir():
            return candidate

    raise FileNotFoundError(
        "Model config directory not found. Reinstall SimOpus or set "
        "SIMOPUS_ESTIMATOR_MODEL_CONFIGS_DIR."
    )


def download_model_config(
    hf_model_id: str,
    *,
    revision: str = "main",
    cache_dir: str | Path | None = None,
    force: bool = False,
    timeout_s: float = 30.0,
) -> Path:
    """Download and validate an HF ``config.json`` into the SimOpus cache.

    Network access is always explicit: callers must invoke this function or pass
    ``allow_download=True`` to a resolver/builder. The selected revision is stored
    next to the config for provenance; a cached config is reused for the same revision.
    """
    revision = revision.strip()
    if not revision:
        raise ValueError("revision must be non-empty")
    directory = (
        Path(cache_dir).expanduser().resolve()
        if cache_dir is not None
        else default_model_config_cache_dir()
    )
    target = directory / hf_id_to_config_filename(hf_model_id)
    if target.is_file() and not force:
        try:
            cached = json.loads(
                target.with_suffix(".metadata.json").read_text(encoding="utf-8")
            )
            if (
                cached.get("hf_model_id") == hf_model_id
                and cached.get("revision") == revision
            ):
                return target
        except (OSError, ValueError, AttributeError):
            pass

    model_part = quote(hf_model_id.strip(), safe="/")
    revision_part = quote(revision, safe="")
    url = f"https://huggingface.co/{model_part}/resolve/{revision_part}/config.json"
    request = Request(url, headers={"User-Agent": "SimOpus/0.1 model-config"})
    with urlopen(request, timeout=timeout_s) as response:  # noqa: S310 - explicit trusted HF URL
        payload = response.read(_MAX_CONFIG_BYTES + 1)
    if len(payload) > _MAX_CONFIG_BYTES:
        raise ValueError(f"HF config exceeds {_MAX_CONFIG_BYTES} bytes: {url}")
    try:
        data = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"HF config is not valid UTF-8 JSON: {url}") from exc
    if not isinstance(data, dict):
        raise TypeError(f"HF config top-level value must be an object: {url}")
    architectures = data.get("architectures")
    if not isinstance(architectures, list) or not architectures:
        raise ValueError(f"HF config has no non-empty 'architectures' list: {url}")

    directory.mkdir(parents=True, exist_ok=True)
    normalized = (json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_bytes(normalized)
    temporary.replace(target)
    metadata_path = target.with_suffix(".metadata.json")
    metadata_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "hf_model_id": hf_model_id,
                "revision": revision,
                "source_url": url,
                "downloaded_at": datetime.now(timezone.utc).isoformat(),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return target


def resolve_model_config_path(
    hf_model_id: str,
    *,
    config_dir: str | Path | None = None,
    allow_download: bool = False,
    revision: str = "main",
    cache_dir: str | Path | None = None,
) -> Path:
    """Return the local config path, optionally downloading a missing HF config."""
    directory = (
        Path(config_dir).expanduser().resolve()
        if config_dir
        else default_model_config_dir()
    )
    path = directory / hf_id_to_config_filename(hf_model_id)
    if path.is_file():
        return path
    if allow_download:
        destination = cache_dir if cache_dir is not None else config_dir
        return download_model_config(
            hf_model_id,
            revision=revision,
            cache_dir=destination,
        )
    raise FileNotFoundError(
        f"Model config not found for {hf_model_id!r}: expected {path}. "
        "Use allow_download=True for an explicit Hugging Face download, or see "
        "docs/developer/architecture/model-config.md."
    )


def load_model_config(
    hf_model_id: str,
    *,
    path: str | Path | None = None,
    config_dir: str | Path | None = None,
    allow_download: bool = False,
    revision: str = "main",
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Load and parse the HF ``config.json`` dict for ``hf_model_id``."""
    config_path = (
        Path(path).expanduser().resolve()
        if path
        else resolve_model_config_path(
            hf_model_id,
            config_dir=config_dir,
            allow_download=allow_download,
            revision=revision,
            cache_dir=cache_dir,
        )
    )
    with config_path.open(encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise TypeError(f"{config_path}: top-level JSON must be an object")
    return data


def load_attention_model_metadata(model_path: str) -> tuple[str, int]:
    """Read architecture and native heads from the same model resource as UMD."""
    config = load_model_config(model_path)
    text = config.get("text_config", config)
    architectures = config.get("architectures", text.get("architectures"))
    heads = text.get("num_attention_heads")
    if (
        not isinstance(architectures, list)
        or not architectures
        or not isinstance(architectures[0], str)
        or not architectures[0]
        or type(heads) is not int
        or heads < 1
    ):
        raise ValueError(f"Invalid MLA model-config metadata for {model_path!r}")
    return architectures[0], heads


def language_backbone_config(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Return the text/language section used for UMD geometry (Q3 language-backbone scope)."""
    text = cfg.get("text_config")
    if isinstance(text, dict):
        merged = dict(text)
        architectures = cfg.get("architectures")
        if architectures and not merged.get("architectures"):
            merged["architectures"] = architectures
        return merged
    return dict(cfg)


def load_language_backbone_config(
    hf_id: str,
    *,
    path: str | Path | None = None,
    config_dir: str | Path | None = None,
) -> dict[str, Any]:
    cfg = load_model_config(hf_id, path=path, config_dir=config_dir)
    return language_backbone_config(cfg)
