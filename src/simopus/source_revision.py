"""Resolve the SimOpus source revision: the Git commit the running code comes from.

``build_version`` returns the version a build gave the running package.
"""

from __future__ import annotations

import json
import re
import subprocess
from importlib import metadata
from pathlib import Path

_COMMIT = re.compile(r"[0-9a-f]{40}")


def _valid_revision(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    normalized = value.strip().lower()
    return normalized if _COMMIT.fullmatch(normalized) else None


def _build_record() -> dict[str, object]:
    """What the build of the running package recorded; nothing for code no build made."""
    path = Path(__file__).with_name("_build_metadata.json")
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return record if isinstance(record, dict) else {}


def _generated_revision() -> str | None:
    return _valid_revision(_build_record().get("source_revision"))


def build_version() -> str | None:
    """Return the version that the build of the running package gave it.

    ``None`` for code that no build made: a checkout that runs directly or through an
    editable install has the version written in ``simopus/__init__.py``.

    Example:
        an installed wheel built from commit ``4a7e0062...`` -> ``"0.1.0.dev+g4a7e0062"``
    """
    version = _build_record().get("version")
    return version if isinstance(version, str) else None


def _direct_url_revision() -> str | None:
    try:
        distribution = metadata.distribution("simopus")
    except (metadata.PackageNotFoundError, OSError):
        return None
    files = distribution.files
    if files is None:
        return None
    current_source = Path(__file__).resolve()
    try:
        owns_source = any(
            Path(distribution.locate_file(file)).resolve() == current_source
            for file in files
        )
    except OSError:
        return None
    if not owns_source:
        return None
    try:
        raw = distribution.read_text("direct_url.json")
    except OSError:
        return None
    if raw is None:
        return None
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None
    vcs_info = payload.get("vcs_info")
    if not isinstance(vcs_info, dict) or vcs_info.get("vcs") != "git":
        return None
    return _valid_revision(vcs_info.get("commit_id"))


def _run_git(*args: str) -> str | None:
    try:
        completed = subprocess.run(
            ["git", *args],
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout.strip()


def _git_revision() -> str | None:
    package_dir = Path(__file__).resolve().parent
    root_text = _run_git("-C", str(package_dir), "rev-parse", "--show-toplevel")
    if not root_text:
        return None
    root = Path(root_text).resolve()
    expected_source = root / "src" / "simopus" / "source_revision.py"
    if expected_source.resolve() != Path(__file__).resolve():
        return None
    # The revision names the commit the checkout is at. It is a record, not a proof that
    # the working tree has no local changes, so uncommitted files do not hide it.
    return _valid_revision(
        _run_git("-C", str(root), "rev-parse", "--verify", "HEAD^{commit}")
    )


def resolve_source_revision() -> str | None:
    """Return the full commit the running code comes from, or ``None`` when it is unknown.

    Built artifacts carry generated metadata.  VCS installs may expose PEP 610
    ``direct_url.json``; source checkouts report their ``HEAD`` commit, whether or not the
    working tree has local changes.  If multiple available sources disagree, no revision is
    claimed.
    """
    revisions = tuple(
        revision
        for revision in (
            _generated_revision(),
            _direct_url_revision(),
            _git_revision(),
        )
        if revision is not None
    )
    if not revisions or len(set(revisions)) != 1:
        return None
    return revisions[0]


__all__ = ["build_version", "resolve_source_revision"]
