"""Read-only hardware observation; does not benchmark or start training."""
from __future__ import annotations

from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

import psutil


def observe(workspace: Path, timeout_seconds: int = 120) -> dict:
    # Keep torch/CUDA out of resolver and test imports, and bound the probe lifetime.
    script = (
        "import json,torch; "
        "print(json.dumps({'cuda_available':torch.cuda.is_available(),"
        "'torch_cuda':torch.version.cuda,'devices':[{'index':i,"
        "'name':torch.cuda.get_device_properties(i).name,"
        "'total_memory_bytes':torch.cuda.get_device_properties(i).total_memory}"
        " for i in range(torch.cuda.device_count())]}))"
    )
    try:
        completed = subprocess.run([sys.executable, "-c", script], capture_output=True,
                                   text=True, timeout=timeout_seconds, check=True)
    except (subprocess.SubprocessError, OSError) as error:
        raise ValueError("hardware/CUDA probe failed; devices unresolved, no implicit fallback") from error
    cuda = json.loads(completed.stdout)
    versions = {}
    for package in ("numpy", "pandas", "scipy", "torch", "pytest", "psutil"):
        versions[package] = importlib.metadata.version(package)
    usage = shutil.disk_usage(workspace)
    memory = psutil.virtual_memory()
    return {
        "observed_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_executable": str(Path(sys.executable).resolve()),
        "python_version": platform.python_version(), "platform": platform.platform(),
        "cpu": {"description": platform.processor(), "logical": os.cpu_count(),
                "physical": psutil.cpu_count(logical=False)},
        "ram": {"total_bytes": memory.total, "available_bytes": memory.available},
        "workspace_disk": {"path": str(workspace), "total_bytes": usage.total,
                           "free_bytes": usage.free},
        "package_versions": versions, "cuda": cuda,
        "probe": "read_only_observation_not_profiling",
    }


def select_devices(hardware: dict, requests: dict) -> dict:
    available = {f"cuda:{d['index']}" for d in hardware["cuda"]["devices"]}
    if hardware["cuda"]["cuda_available"] != bool(available):
        raise ValueError("inconsistent CUDA observation; cannot silently resolve devices")
    resolved = {}
    for role, request in requests.items():
        chosen = ("cuda:0" if "cuda:0" in available else "cpu") if request == "auto" else request
        if chosen != "cpu" and chosen not in available:
            raise ValueError(f"requested {role} device {chosen} is unavailable")
        resolved[role] = chosen
    if resolved.get("local") != "cpu":
        raise ValueError("local deployment proxy requires CPU")
    return resolved


def identity(hardware: dict) -> dict:
    """Exclude transient RAM/disk free and timestamp from experiment identity."""
    return {key: hardware[key] for key in (
        "python_executable", "python_version", "platform", "cpu", "package_versions", "cuda"
    )} | {"ram_total_bytes": hardware["ram"]["total_bytes"]}
