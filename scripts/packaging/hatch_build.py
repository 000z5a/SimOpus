"""Hatch hook that gives a built SimOpus package its version and records its commit."""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface

_COMMIT = re.compile(r"[0-9a-f]{40}")
# Git gives these to the hooks, aliases and commands it starts. They name the repository
# of whoever started the build, and Git would answer for it instead of for the tree.
_OF_ANOTHER_REPOSITORY = ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE")


def _git(root: Path, *args: str) -> str | None:
    environment = {
        name: value
        for name, value in os.environ.items()
        if name not in _OF_ANOTHER_REPOSITORY
    }
    try:
        completed = subprocess.run(
            ["git", "-C", str(root), *args],
            check=False,
            capture_output=True,
            env=environment,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    # Git prints paths and file names, which need not be text in the locale's encoding.
    return os.fsdecode(completed.stdout).removesuffix("\n")


def _source_record(root: Path) -> dict[str, str]:
    """What the source tree at ``root`` declares of itself; nothing without a record.

    An sdist holds the record of the build that made it, and the tree of a release build
    that of the release: both name a version. An image build declares its commit alone.
    """
    path = root / "src" / "simopus" / "_build_metadata.json"
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(record, dict):
        return {}
    declared = {}
    revision = record.get("source_revision")
    # The commit of an image is a build argument.
    if isinstance(revision, str) and _COMMIT.fullmatch(revision.strip().lower()):
        declared["source_revision"] = revision.strip().lower()
    if isinstance(record.get("version"), str):
        declared["version"] = record["version"]
    return declared


def _checkout(root: Path) -> tuple[str, bool] | None:
    """The commit ``root`` is checked out at and whether it has uncommitted files.

    ``None`` when ``root`` is not the top of a Git checkout whose commit Git names.
    """
    # Git also answers for a repository that merely encloses a source tree.
    top = _git(root, "rev-parse", "--show-toplevel")
    if not top or Path(top).resolve() != root:
        return None
    commit = _git(root, "rev-parse", "--verify", "HEAD^{commit}")
    if commit is None or not _COMMIT.fullmatch(commit):
        return None
    # A status that Git cannot read does not show that everything is committed.
    status = _git(root, "status", "--porcelain=v1", "--untracked-files=all")
    return commit, status != ""


def _record(root: Path, release: str) -> dict[str, str]:
    """What a build of the source tree at ``root`` records in the package it makes.

    ``version`` is the version of the package: ``release``, the number of the next
    release, then ``.dev``, the commit of the build when one is known, and the time of
    the build when the commit does not name the files the package holds.
    ``source_revision`` is that commit when it does name them.

    Example:
        a checkout at commit ``4a7e0062...`` with a modified file, built on
        2026-11-29 at 15:30:12 UTC ->
        ``{"version": "0.1.0.dev+g4a7e0062.20261129t153012z"}``
    """
    record = _source_record(root)
    if "version" in record:
        return record
    built = datetime.now(timezone.utc).strftime("%Y%m%dt%H%M%Sz")
    if record:
        commit, uncommitted = record["source_revision"], False
    elif checkout := _checkout(root):
        commit, uncommitted = checkout
    else:
        return {"version": f"{release}.dev+{built}"}
    if uncommitted:
        return {"version": f"{release}.dev+g{commit[:8]}.{built}"}
    return {"source_revision": commit, "version": f"{release}.dev+g{commit[:8]}"}


def _metadata_destination(target_name: str) -> str:
    return (
        "src/simopus/_build_metadata.json"
        if target_name == "sdist"
        else "simopus/_build_metadata.json"
    )


class CustomBuildHook(BuildHookInterface):
    """Record the version of the built package and the commit it holds the files of.

    Every build this hook serves is a development build, except that of a source tree
    that names the version of a release.
    """

    PLUGIN_NAME = "custom"
    _directory: tempfile.TemporaryDirectory[str]

    def initialize(self, version: str, build_data: dict) -> None:
        # An editable install runs the source tree, which no build made.
        if version == "editable":
            return
        record = _record(Path(self.root).resolve(), self.metadata.version)
        # The record is written outside the source tree, so a build needs no permission
        # to write there.
        self._directory = tempfile.TemporaryDirectory(prefix="simopus-build-")
        source = Path(self._directory.name) / "_build_metadata.json"
        source.write_text(json.dumps(record, sort_keys=True) + "\n", encoding="utf-8")
        # It takes the place of the record that the source tree holds: hatchling leaves
        # out a packaged file whose place a forced file takes.
        build_data.setdefault("force_include", {})[str(source)] = _metadata_destination(
            self.target_name
        )

    def finalize(self, version: str, *_: object) -> None:
        if version != "editable":
            self._directory.cleanup()
