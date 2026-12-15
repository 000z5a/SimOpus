"""Probe HIP identity through Torch's uniquely loaded library, in its own process.

Do not load a generic libamdhip64.so before Torch: a container may contain a
different SDK/LLVM library family. This helper never loads weights or SGLang.
"""

# Contract and removal conditions: .agents/skills/simopus-silicon-ops/scripts/README.md.
from __future__ import annotations

import argparse
import ctypes
import json
import os
from pathlib import Path
import re


def loaded_hip_library(maps: str) -> dict:
    """Name the one HIP library the process has mapped, without loading any library."""
    found = {}
    for line in maps.splitlines():
        parts = line.split(maxsplit=5)
        if len(parts) != 6 or "/libamdhip64.so" not in parts[5]:
            continue
        if parts[5].endswith(" (deleted)"):
            raise ValueError("loaded HIP library was deleted")
        path = Path(parts[5]).resolve(strict=True)
        major, minor = (int(v, 16) for v in parts[3].split(":"))
        inode = int(parts[4])
        current = path.stat()
        if (os.major(current.st_dev), os.minor(current.st_dev), current.st_ino) != (
            major,
            minor,
            inode,
        ):
            raise ValueError("mapped HIP inode differs from retained library")
        found[str(path)] = (path, current)
    if len(found) != 1:
        raise ValueError("require exactly one already loaded HIP library")
    path, current = next(iter(found.values()))
    return dict(
        path=str(path),
        bytes=current.st_size,
        dev=current.st_dev,
        ino=current.st_ino,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-pci", action="append", required=True)
    parser.add_argument("--expected-name", required=True)
    parser.add_argument("--expected-arch", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if any(
        not re.fullmatch(r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]", p)
        for p in args.expected_pci
    ) or len(set(args.expected_pci)) != len(args.expected_pci):
        raise ValueError("expected ordered PCI mapping must be unique and canonical")
    if (
        not args.output.is_absolute()
        or args.output.resolve() != args.output
        or args.output.exists()
    ):
        raise ValueError("HIP identity output must be fresh, absolute and resolved")
    if not hasattr(os, "RTLD_NOLOAD"):
        raise RuntimeError("this identity probe requires Linux RTLD_NOLOAD")
    import torch

    if torch.cuda.device_count() != len(args.expected_pci):
        raise ValueError("visible device count differs")
    torch.cuda.set_device(0)
    tensor = torch.zeros(16, device="cuda:0")
    torch.cuda.synchronize()
    library = loaded_hip_library(Path("/proc/self/maps").read_text())
    hip = ctypes.CDLL(library["path"], mode=os.RTLD_NOLOAD | os.RTLD_LOCAL)
    function = hip.hipDeviceGetPCIBusId
    function.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
    function.restype = ctypes.c_int
    rows = []
    for index, expected in enumerate(args.expected_pci):
        properties = torch.cuda.get_device_properties(index)
        buffer = ctypes.create_string_buffer(64)
        rc = function(buffer, 64, index)
        pci = buffer.value.decode().lower()
        if (
            rc != 0
            or pci != expected
            or properties.name != args.expected_name
            or not properties.gcnArchName.startswith(args.expected_arch)
        ):
            raise ValueError("actual HIP device mapping/model/architecture differs")
        rows.append(
            dict(
                logical=index,
                pci=pci,
                name=properties.name,
                arch=properties.gcnArchName,
                returncode=rc,
            )
        )
    result = dict(
        status="PASS_TORCH_LOADED_HIP_DEVICE_IDENTITY",
        devices=rows,
        loaded_library=library,
        torch_version=torch.__version__,
        HIP_build=torch.version.hip,
        probe_tensor_bytes=tensor.numel() * tensor.element_size(),
        GPU_initialized=True,
        weights_or_model_loaded=False,
        performance_qualified=False,
        pid=os.getpid(),
    )
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
