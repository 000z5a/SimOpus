"""Deterministic tar.gz creation and bounded, cross-platform-safe extraction."""

from __future__ import annotations

import gzip
import io
import os
import tarfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Callable, Sequence

_WINDOWS_RESERVED = {
    "con",
    "prn",
    "aux",
    "nul",
    *(f"com{index}" for index in range(1, 10)),
    *(f"lpt{index}" for index in range(1, 10)),
}


@dataclass(frozen=True, slots=True)
class ArchiveLimits:
    max_members: int = 10_000
    max_member_bytes: int = 16 * 1024**3
    max_total_bytes: int = 32 * 1024**3


@dataclass(frozen=True, slots=True)
class ArchiveMember:
    name: str
    size: int


def write_deterministic_tar_gz(
    root: str | Path,
    members: Sequence[str],
    prefix: PurePosixPath,
    destination: str | Path,
    *,
    read_missing: Callable[[str], bytes] | None = None,
) -> None:
    """Write normalized USTAR, or deterministic PAX for names USTAR cannot encode.

    ``read_missing`` supplies the bytes of a member absent from ``root``.
    """
    source_root = Path(root)
    prefix = _safe_posix(prefix, field="archive prefix")
    normalized = sorted({_safe_relative(item) for item in members}, key=str)
    folded = {str(item).casefold() for item in normalized}
    if len(normalized) != len(members) or len(folded) != len(normalized):
        raise ValueError("archive member list contains duplicates")
    archive_format = tarfile.USTAR_FORMAT
    for relative in normalized:
        try:
            tarfile.TarInfo(str(prefix / relative)).tobuf(format=tarfile.USTAR_FORMAT)
        except ValueError:
            archive_format = tarfile.PAX_FORMAT
            break
    destination_path = Path(destination)
    with destination_path.open("xb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as zipped:
            with tarfile.open(
                fileobj=zipped, mode="w", format=archive_format
            ) as archive:
                for relative in normalized:
                    source = source_root.joinpath(*relative.parts)
                    info = tarfile.TarInfo(str(prefix / relative))
                    info.mtime = 0
                    info.mode = 0o644
                    info.uid = info.gid = 0
                    info.uname = info.gname = ""
                    info.pax_headers = {}
                    if (
                        read_missing is not None
                        and not source.is_symlink()
                        and not source.exists()
                    ):
                        data = read_missing(relative.as_posix())
                        info.size = len(data)
                        archive.addfile(info, io.BytesIO(data))
                        continue
                    if source.is_symlink() or not source.is_file():
                        raise ValueError(
                            f"archive source is not a regular file: {relative}"
                        )
                    resolved = source.resolve()
                    try:
                        resolved.relative_to(source_root.resolve())
                    except ValueError as exc:
                        raise ValueError(
                            f"archive source escapes root: {relative}"
                        ) from exc
                    info.size = source.stat().st_size
                    with source.open("rb") as handle:
                        archive.addfile(info, handle)


def inspect_tar_gz(
    archive_path: str | Path,
    *,
    limits: ArchiveLimits = ArchiveLimits(),
    expected_prefix: PurePosixPath | None = None,
) -> tuple[ArchiveMember, ...]:
    """Validate structure and expansion bounds without extracting."""
    prefix = (
        _safe_posix(expected_prefix, field="expected prefix")
        if expected_prefix is not None
        else None
    )
    found: list[ArchiveMember] = []
    seen: set[str] = set()
    total = 0
    with tarfile.open(archive_path, "r:gz") as archive:
        for member in archive:
            if len(found) >= limits.max_members:
                raise ValueError(f"archive member count exceeds {limits.max_members}")
            pure = _safe_member(member)
            if prefix is not None and pure.parts[: len(prefix.parts)] != prefix.parts:
                raise ValueError(
                    f"archive member is outside expected prefix: {member.name!r}"
                )
            folded_name = member.name.casefold()
            if folded_name in seen:
                raise ValueError(f"archive contains duplicate member {member.name!r}")
            seen.add(folded_name)
            if member.size < 0 or member.size > limits.max_member_bytes:
                raise ValueError("archive member size exceeds limit")
            total += member.size
            if total > limits.max_total_bytes:
                raise ValueError("archive expansion exceeds limit")
            found.append(ArchiveMember(member.name, member.size))
    return tuple(found)


def extract_verified_tar_gz(
    archive_path: str | Path,
    destination_root: str | Path,
    *,
    limits: ArchiveLimits = ArchiveLimits(),
    expected_prefix: PurePosixPath | None = None,
) -> tuple[Path, ...]:
    """Extract only inspected regular files, refusing every existing destination."""
    inspected = inspect_tar_gz(
        archive_path, limits=limits, expected_prefix=expected_prefix
    )
    expected = {item.name: item.size for item in inspected}
    root = Path(destination_root)
    if root.is_symlink():
        raise ValueError(f"archive destination root is a symlink: {root}")
    root.mkdir(parents=True, exist_ok=True)
    resolved_root = root.resolve()
    written: list[Path] = []
    try:
        with tarfile.open(archive_path, "r:gz") as archive:
            for member in archive:
                pure = _safe_member(member)
                destination = root.joinpath(*pure.parts)
                _reject_symlink_ancestors(root, pure.parent)
                if destination.exists():
                    raise FileExistsError(
                        f"archive member destination already exists: {member.name}"
                    )
                destination.parent.mkdir(parents=True, exist_ok=True)
                try:
                    destination.parent.resolve().relative_to(resolved_root)
                except ValueError as exc:
                    raise ValueError(
                        f"archive member destination escapes root: {member.name!r}"
                    ) from exc
                source = archive.extractfile(member)
                if source is None:
                    raise ValueError(f"cannot read archive member {member.name!r}")
                copied_size = 0
                # Re-establish the write-path invariant immediately before opening the
                # exclusive destination. This matters on Windows where a temporary
                # extraction tree can be observed between validation and materialization.
                destination.parent.mkdir(parents=True, exist_ok=True)
                with source, destination.open("xb") as output:
                    for chunk in iter(lambda: source.read(1024 * 1024), b""):
                        copied_size += len(chunk)
                        if copied_size > expected[member.name]:
                            raise ValueError(
                                f"archive member expanded beyond declared size: {member.name}"
                            )
                        output.write(chunk)
                    output.flush()
                    os.fsync(output.fileno())
                if copied_size != expected[member.name]:
                    raise ValueError(
                        f"archive member size changed while extracting: {member.name}"
                    )
                written.append(destination)
    except BaseException:
        for path in reversed(written):
            path.unlink(missing_ok=True)
        raise
    return tuple(written)


def _safe_member(member: tarfile.TarInfo) -> PurePosixPath:
    if not member.isfile():
        raise ValueError(f"unsafe archive member {member.name!r}: regular files only")
    try:
        pure = _safe_posix(PurePosixPath(member.name), field="archive member")
    except ValueError as exc:
        raise ValueError(f"unsafe archive member {member.name!r}: {exc}") from exc
    if str(pure) != member.name:
        raise ValueError(f"unsafe archive member {member.name!r}")
    return pure


def _safe_relative(value: str) -> PurePosixPath:
    pure = PurePosixPath(value)
    if pure.is_absolute() or str(pure) != value:
        raise ValueError(f"unsafe relative archive path: {value!r}")
    return _safe_posix(pure, field="archive path")


def _safe_posix(value: PurePosixPath, *, field: str) -> PurePosixPath:
    if value.is_absolute() or not value.parts:
        raise ValueError(f"{field} must be relative")
    for part in value.parts:
        if (
            part in {"", ".", ".."}
            or "\\" in part
            or any(ord(character) < 32 or character in '<>:"|?*' for character in part)
            or part.endswith((" ", "."))
            or part.split(".", 1)[0].casefold() in _WINDOWS_RESERVED
        ):
            raise ValueError(f"{field} contains unsafe component {part!r}")
    return value


def _reject_symlink_ancestors(root: Path, relative_parent: PurePosixPath) -> None:
    current = root
    for part in relative_parent.parts:
        current = current / part
        if current.is_symlink():
            raise ValueError(f"archive destination contains symlink: {current}")
