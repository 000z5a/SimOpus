"""Detect the ROCm software stack of the environment a collection runs in.

A collection run records the operator-library versions it measured on: ROCm, the AMD
driver, PyTorch, AITER, hipBLASLt, RCCL and Composable Kernel. The process that executes
a Collection reads them through :func:`observed_operator_libs` and hands them to
:func:`simopus.sdk.collector.execution.stack.probe_stack`. An explicit library version
overrides detection for that component.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import os
import re
import shutil
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from simopus.sdk.collector.execution.version import declared_software_versions
from simopus.sdk.perfdb.stack_identity import OPERATOR_LIBRARIES


@dataclass(frozen=True, slots=True)
class DetectedValue:
    """One auto-detected setting."""

    library: str
    value: str


@dataclass
class HostProbeReport:
    """Library versions detected on the host and supplied by the caller."""

    detected: list[DetectedValue] = field(default_factory=list)
    declared: dict[str, str] = field(default_factory=dict)

    def operator_libs(self) -> dict[str, str]:
        """Return the library versions the run records."""
        return {**{item.library: item.value for item in self.detected}, **self.declared}


def detect_host_environment(
    operator_libs: Mapping[str, str] | None = None,
) -> HostProbeReport:
    """Probe the local ROCm host for each library whose version was not supplied."""
    _, declared = declared_software_versions(
        None, operator_libs if operator_libs is not None else {}
    )
    report = HostProbeReport(declared=declared)
    for library in OPERATOR_LIBRARIES:
        if library in report.declared:
            continue
        detected = _detect_library(library)
        if detected:
            report.detected.append(detected)

    additions = probe_runtime_stack_fallbacks(report.operator_libs(), report.declared)
    report.detected = [
        item for item in report.detected if item.library not in additions
    ]
    report.detected.extend(
        DetectedValue(name, value) for name, value in additions.items()
    )
    return report


def observed_operator_libs(
    gpu_sku: str, operator_libs: Mapping[str, str] | None = None
) -> dict[str, str]:
    """Return the GPU and versions of the operator libraries in the measurement process.

    A supplied library version overrides detection for that component. A library that
    cannot be identified is left out.

    Example: in the SimOpus image ``observed_operator_libs("mi350x")["pytorch"]`` ->
    ``"2.11.0+rocm7.2"``.
    """
    return {
        **detect_host_environment(operator_libs).operator_libs(),
        "gpu_sku": gpu_sku,
    }


def _detect_library(library: str) -> DetectedValue | None:
    if library == "rocm":
        return _detect_rocm()
    if library == "amd_driver":
        return _detect_amd_driver()
    if library == "pytorch":
        return _detect_pytorch()
    if library == "aiter":
        return _detect_python_package("aiter", "aiter", "amd-aiter")
    if library == "rccl":
        return _detect_rccl()
    if library == "hipblaslt":
        return _detect_hipblaslt()
    if library == "composable_kernel":
        return _detect_python_package("composable_kernel", "composable-kernel", "ck")
    return None


def _detect_rocm() -> DetectedValue | None:
    for path in (Path("/opt/rocm/.info/version"), Path("/opt/rocm/.info/version-dev")):
        if path.is_file():
            version = _normalize_version_text(path.read_text(encoding="utf-8"))
            if version:
                return DetectedValue("rocm", version)

    hip = _torch_hip_version()
    if hip:
        return DetectedValue("rocm", hip)

    driver = _rocm_smi_driver_version()
    if driver:
        return DetectedValue("rocm", driver)
    return None


def _detect_amd_driver() -> DetectedValue | None:
    driver = _rocm_smi_driver_version()
    if driver:
        return DetectedValue("amd_driver", driver)
    return None


def _detect_pytorch() -> DetectedValue | None:
    try:
        import torch
    except ImportError:
        return None
    return DetectedValue("pytorch", torch.__version__)


def _detect_rccl() -> DetectedValue | None:
    for env_name in ("RCCL_VERSION", "RCCL_LIBRARIES"):
        raw = os.environ.get(env_name)
        if raw and env_name == "RCCL_VERSION":
            return DetectedValue("rccl", raw.strip())

    for path in (
        Path("/opt/rocm/share/rccl/VERSION"),
        Path("/opt/rocm/include/rccl_version.h"),
    ):
        if path.is_file():
            text = path.read_text(encoding="utf-8", errors="ignore")
            match = re.search(r"(\d+\.\d+(?:\.\d+)?)", text)
            if match:
                return DetectedValue("rccl", match.group(1))
    return None


def _detect_hipblaslt() -> DetectedValue | None:
    for path in (
        Path("/opt/rocm/lib/libhipblaslt.so"),
        Path("/opt/rocm/lib64/libhipblaslt.so"),
    ):
        if path.exists():
            # Version file layout varies by ROCm packaging; mark presence only.
            return DetectedValue("hipblaslt", "bundled")
    pkg = _package_version("hipblaslt")
    if pkg:
        return DetectedValue("hipblaslt", pkg)
    return None


def _detect_python_package(
    library: str, *distribution_names: str
) -> DetectedValue | None:
    for name in distribution_names:
        version = _package_version(name)
        if version:
            return DetectedValue(library, version)
    module_name = distribution_names[0].replace("-", "_")
    try:
        spec = importlib.util.find_spec(module_name)
    except (ImportError, ValueError):
        spec = None
    if spec is not None and spec.origin:
        return DetectedValue(library, "editable")
    return None


def normalize_gpu_product_name(name: str) -> str | None:
    lowered = name.lower()
    match = re.search(r"mi\d+[a-z0-9-]*", lowered)
    if not match:
        return None
    sku = match.group(0).replace("-", "")
    # mi350x-ac -> mi350x
    sku = re.sub(r"(-ac|_ac)$", "", sku)
    return sku


def _normalize_version_text(raw: str) -> str | None:
    text = raw.strip().splitlines()[0].strip()
    if not text:
        return None
    # "7.2.0-123" -> "7.2.0"
    return text.split("-")[0]


def _torch_hip_version() -> str | None:
    try:
        import torch
    except ImportError:
        return None
    hip = getattr(torch.version, "hip", None)
    if not hip:
        return None
    return _normalize_version_text(str(hip))


def _package_version(distribution: str) -> str | None:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def _rocm_smi_driver_version() -> str | None:
    if shutil.which("rocm-smi") is None:
        return None
    try:
        completed = subprocess.run(
            ["rocm-smi", "--showdriverversion"],
            check=False,
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if completed.returncode != 0:
        return None
    for line in completed.stdout.splitlines():
        if ":" in line:
            value = line.split(":", 1)[1].strip()
            if value:
                return _normalize_version_text(value)
    text = completed.stdout.strip()
    return text or None


def probe_runtime_stack_fallbacks(environment, declared):
    """Read actual SDK headers or a physical CK checkout; never infer a pin."""
    additions = {}
    roots = [Path("/opt/rocm/include")]
    spec = importlib.util.find_spec("_rocm_sdk_devel")
    if spec is not None:
        roots.extend(
            Path(path) / "include" for path in spec.submodule_search_locations or ()
        )
    layouts = {
        "hipblaslt": (
            "hipblaslt/hipblaslt-version.h",
            "HIPBLASLT_VERSION_",
        ),
        "rccl": ("rccl/rccl.h", "NCCL_"),
    }
    for name, (relative, prefix) in layouts.items():
        if name in declared or environment.get(name) not in (
            None,
            "",
            "bundled",
            "editable",
        ):
            continue
        for root in roots:
            path = root / relative
            if not path.is_file() or path.stat().st_size > 1024**2:
                continue
            text = path.read_bytes().decode("utf-8")
            values = [
                re.search(
                    r"^\s*#define\s+" + prefix + suffix + r"\s+(\d+)\b", text, re.M
                )
                for suffix in ("MAJOR", "MINOR", "PATCH")
            ]
            if not all(values):
                continue
            version = ".".join(value[1] for value in values)
            tweak = re.search(
                r"^\s*#define\s+" + prefix + r"TWEAK\s+([a-zA-Z0-9]+)\b", text, re.M
            )
            if tweak:
                version += "+" + tweak[1]
            additions[name] = version
            break
    name = "composable_kernel"
    if name not in declared and environment.get(name) in (None, "", "editable"):
        spec = importlib.util.find_spec("aiter")
        if spec is not None and spec.origin:
            parent = Path(spec.origin).resolve().parent.parent
            ck = parent / "3rdparty/composable_kernel"
            if (ck / ".git").exists():

                def git(root, *args):
                    command = [
                        "git",
                        "-c",
                        f"safe.directory={root}",
                        "-c",
                        "core.fsmonitor=false",
                        "-c",
                        "core.hooksPath=/dev/null",
                        "-C",
                        str(root),
                        *args,
                    ]
                    result = subprocess.run(
                        command,
                        capture_output=True,
                        text=True,
                        timeout=30,
                        env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"},
                        check=False,
                    )
                    if (
                        len(result.stdout) + len(result.stderr) > 65536
                        or result.returncode
                    ):
                        raise ValueError("cannot prove the actual CK checkout identity")
                    return result.stdout.strip()

                if (
                    Path(git(ck, "rev-parse", "--show-toplevel")).resolve()
                    != ck.resolve()
                ):
                    raise ValueError("CK git command resolved the parent repository")
                head = git(ck, "rev-parse", "HEAD")
                if not re.fullmatch(r"[0-9a-f]{40}", head) or git(
                    ck, "status", "--porcelain=v1", "--untracked-files=no"
                ):
                    raise ValueError(
                        "CK checkout identity is unknown or has tracked changes"
                    )
                link = git(
                    parent, "ls-tree", "HEAD", "--", "3rdparty/composable_kernel"
                )
                if link.split()[:3] != ["160000", "commit", head]:
                    raise ValueError("physical CK HEAD differs from Aiter's gitlink")
                additions[name] = "git:" + head
    return additions
