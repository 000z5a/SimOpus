#!/usr/bin/env bash
#
# Non-destructively run SimOpus code inside a running serving container, WITHOUT touching the
# container's own (often dirty / detached / offline) repo. Copies a `git archive` tarball into the
# container, extracts to /tmp, and runs a command with PYTHONPATH pointed at the extracted tree.
#
# Provenance: .agents/skills/simopus-silicon-ops/scripts/README.md.
# Remove when: the docker-based serving-container workflow is retired.
#
# Build the tarball locally first, e.g.:
#   git archive --format=tar.gz -o /tmp/ic.tgz HEAD src pyproject.toml
#   scp /tmp/ic.tgz <user>@<host>:/tmp/ic.tgz
#
# Usage:
#   container_verify.sh [--dest /tmp/simopus-verify.<run-id>] <container> <archive.tgz> <command...>
# Example:
#   container_verify.sh <serving-container> /tmp/ic.tgz \
#     python -c 'from simopus.sdk import supplied_operations; assert "ffn_block" in supplied_operations(), "ffn_block is not registered"; print("ffn_block registered")'
set -euo pipefail

DEST=""
if [[ "${1:-}" == "--dest" ]]; then
  DEST="${2:-}"
  if [[ ! "$DEST" =~ ^/tmp/simopus-verify\.[A-Za-z0-9._-]+$ ]]; then
    echo "--dest must match /tmp/simopus-verify.<run-id>" >&2
    exit 2
  fi
  shift 2
fi
CONTAINER="${1:?container name required}"
shift
ARCHIVE="${1:?archive .tgz path (on host) required}"
shift
if (($# == 0)); then
  echo "command to run required" >&2
  exit 2
fi
if [[ ! -f "$ARCHIVE" ]]; then
  echo "archive not found: $ARCHIVE" >&2
  exit 2
fi

if [[ -n "$DEST" ]]; then
  if ! docker exec "$CONTAINER" test ! -e "$DEST"; then
    echo "refusing to reuse existing container path: $DEST" >&2
    exit 2
  fi
  docker exec "$CONTAINER" mkdir -m 700 -- "$DEST"
else
  DEST="$(docker exec "$CONTAINER" mktemp -d /tmp/simopus-verify.XXXXXX)"
fi

echo "==> injecting $ARCHIVE into $CONTAINER:$DEST (non-destructive)" >&2
# Write as the actual container user: daemon-side cp cannot traverse a private
# non-root directory when the container drops all capabilities.
docker exec -i -w / "$CONTAINER" python -I -B -c '
import shutil, sys
from pathlib import Path
with (Path(sys.argv[1]) / "ic.tgz").open("xb") as output:
    shutil.copyfileobj(sys.stdin.buffer, output)
' "$DEST" < "$ARCHIVE"
# Inspect the complete archive before extracting any source. Only code/resources
# belong here; data and hardware admission remain explicit workflow inputs.
docker exec -i -w / "$CONTAINER" python -I -B - "$DEST" <<'PY'
import json
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import sys

root = Path(sys.argv[1])
archive = root / "ic.tgz"
with tarfile.open(archive, "r:gz") as source:
    members = source.getmembers()
    if len(members) > 20000:
        raise ValueError("source archive exceeds the member bound")
    names = {}
    total = 0
    for member in members:
        name = member.name.rstrip("/") if member.isdir() else member.name
        path = PurePosixPath(name)
        if (
            not name or path.is_absolute() or ".." in path.parts
            or path.as_posix() != name or "\\" in name or ":" in name
            or not (member.isfile() or member.isdir()) or name in names
            or path.parts[0] not in {"src", "docker", "scripts", "pyproject.toml", "README.md", "LICENSE"}
            or path.suffix in {".sqlite", ".parquet", ".safetensors"}
            or member.size > 32 * 1024**2
        ):
            raise ValueError("unsafe or non-source archive member: " + member.name)
        total += member.size
        names[name] = member
    if total > 256 * 1024**2:
        raise ValueError("source archive exceeds the byte bound")
    required = {"src/simopus/__init__.py", "pyproject.toml"}
    if not required <= names.keys() or not all(names[name].isfile() for name in required):
        raise ValueError("source archive must include src and pyproject.toml")
    for name in names:
        if any(str(parent) in names and not names[str(parent)].isdir() for parent in PurePosixPath(name).parents):
            raise ValueError("archive member has a non-directory parent")
    files = {}
    for name, member in names.items():
        target = root / name
        if member.isdir():
            target.mkdir(parents=True, exist_ok=True)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with source.extractfile(member) as original, target.open("xb") as output:
            shutil.copyfileobj(original, output)
        target.chmod(0o755 if member.mode & 0o111 else 0o644)
        raw = target.read_bytes()
        if len(raw) != member.size:
            raise ValueError("incomplete archive member: " + name)
        files[name] = dict(bytes=len(raw))
receipt = dict(schema_version=1, kind="simopus_source_injection", archive_bytes=archive.stat().st_size, files=files, hardware_admission_performed=False, GPU_validation_performed_by_helper=False)
(root / ".simopus-source-injection.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
archive.unlink()
print("source injection verified: " + str(len(files)) + " files")
PY

# Keep the injected source and its receipt reviewable even if the command fails.
finish() {
  status=$?
  printf '==> source receipt: %s:%s/.simopus-source-injection.json\n' "$CONTAINER" "$DEST" >&2
  printf '==> cleanup: docker exec %q rm -rf -- %q\n' "$CONTAINER" "$DEST" >&2
  exit "$status"
}
trap finish EXIT

printf '==> running:' >&2
printf ' %q' "$@" >&2
printf '\n' >&2
docker exec \
  -e PYTHONPATH="$DEST/src" \
  -e PYTHONDONTWRITEBYTECODE=1 \
  -w "$DEST" \
  "$CONTAINER" "$@"

echo "==> done; container's own repo untouched." >&2
