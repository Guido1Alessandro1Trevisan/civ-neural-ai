#!/usr/bin/env python3
"""Canonical zero-PyTorch Fleet & Engine Profile Catalog (`scripts/fc_fleet_catalog.py`).

Single source of truth for:
  - Provisioned GCP Spot CPU VM fleet (`CPU_FLEET`, 44 VMs / 4,212 vCPUs / 2,136 physical cores)
  - GPU learner VMs (`GPU_VMS`) and SKU specs (`MACHINE_TYPE_SPECS`)
  - Hourly cost estimation (`vm_hourly_rate_usd`)
  - Canonical project, storage, budget defaults, and engine profiles (`ENGINE_PROFILES`)

Strictly stdlib-only so control-plane modules import cleanly with `sys.modules['torch'] = None`.
"""
from __future__ import annotations

import dataclasses
import os
from pathlib import Path
from typing import Any, Dict, FrozenSet, Tuple

REPO_ROOT: Path = Path(__file__).resolve().parents[1]

GCP_PROJECT: str = os.environ.get("CIV5_GCP_PROJECT", "reinforcenow")
PERSISTENT_BIN_DIR: str = "/home/guido/civ5-work/bin"
DEFAULT_DB: str = "/home/guido/civ5-work/data/equal.db"
DEFAULT_LUA: str = "/home/guido/civ5-work/data/lua"
DEFAULT_TOTAL_BUDGET_USD: float = 1550.0
DEFAULT_BUDGET_RESERVE_USD: float = 20.0
DEFAULT_CPU_VM_HOURLY_USD: float = 0.58

# Canonical SKU specifications: machine_type -> (vcpus, threads_per_core, spot_hourly_usd)
MACHINE_TYPE_SPECS: Dict[str, Tuple[int, int, float]] = {
    "a2-highgpu-1g": (12, 2, 1.10),
    "g2-standard-16": (16, 2, 0.45),
    "g2-standard-12": (12, 2, 0.35),
    "n2d-highcpu-128": (128, 2, 0.58),
    "n2d-highcpu-96": (96, 2, 0.44),
    "n2d-highcpu-64": (64, 2, 0.29),
    "n2-highcpu-96": (96, 2, 0.44),
    "t2d-standard-60": (60, 1, 0.36),
    "c2-standard-60": (60, 2, 0.36),
    "c2d-highcpu-56": (56, 2, 0.34),
}


@dataclasses.dataclass(frozen=True)
class VMNode:
    """Provisioned GCP VM specification with physical-core zero-SMT cap."""

    name: str
    zone: str
    vcpus: int = 128
    threads_per_core: int = 2
    hourly_usd: float = DEFAULT_CPU_VM_HOURLY_USD
    kind: str = "cpu"  # "cpu" | "gpu"
    machine_type: str = ""
    is_burst: bool = False

    @property
    def physical_cores(self) -> int:
        return max(1, int(self.vcpus) // max(1, int(self.threads_per_core)))


def _node(name: str, zone: str, machine_type: str, *, kind: str = "cpu", is_burst: bool = False) -> VMNode:
    vcpus, threads_per_core, hourly_usd = MACHINE_TYPE_SPECS[machine_type]
    return VMNode(
        name=name,
        zone=zone,
        vcpus=vcpus,
        threads_per_core=threads_per_core,
        hourly_usd=hourly_usd,
        kind=kind,
        machine_type=machine_type,
        is_burst=is_burst,
    )


# All 44 provisioned Spot CPU VMs (4,212 vCPUs / 2,136 physical cores across 11 US+Canada regions)
CPU_FLEET: Tuple[VMNode, ...] = (
    _node("civ5-rl-train-1", "us-central1-a", "n2d-highcpu-128"),
    _node("civ5-rl-exp2", "us-east1-b", "n2d-highcpu-128"),
    _node("civ5-rl-exp4", "us-east4-a", "n2d-highcpu-128"),
    _node("civ5-rl-big-w2", "us-west2-a", "n2d-highcpu-128"),
    _node("civ5-rl-big-w4", "us-west4-a", "n2d-highcpu-128"),
    _node("civ5-rl-big-e5", "us-east5-a", "n2d-highcpu-128"),
    _node("civ5-rl-big-s1", "us-south1-a", "n2d-highcpu-128"),
    _node("civ5-rl-big-c3", "us-central1-f", "n2d-highcpu-128"),
    _node("civ5-rl-big-e2", "us-east1-d", "n2d-highcpu-128"),
    _node("civ5-rl-big-e4c", "us-east4-c", "n2d-highcpu-128"),
    _node("civ5-rl-big-w4c", "us-west4-c", "n2d-highcpu-128"),
    _node("civ5-rl-na1-n2d", "northamerica-northeast1-b", "n2d-highcpu-128"),
    _node("civ5-rl-exp3", "us-central1-b", "n2-highcpu-96"),
    _node("civ5-rl-big-c1", "us-central1-c", "n2-highcpu-96"),
    _node("civ5-rl-big-e1", "us-east1-c", "n2-highcpu-96"),
    _node("civ5-rl-big-e4", "us-east4-b", "n2-highcpu-96"),
    _node("civ5-rl-big-w4n", "us-west4-b", "n2-highcpu-96"),
    _node("civ5-rl-big-e5n", "us-east5-b", "n2-highcpu-96"),
    _node("civ5-rl-big-s1n", "us-south1-b", "n2-highcpu-96"),
    _node("civ5-rl-n2-c1a", "us-central1-a", "n2-highcpu-96"),
    _node("civ5-rl-n2-e1d", "us-east1-d", "n2-highcpu-96"),
    _node("civ5-rl-n2-e4a", "us-east4-a", "n2-highcpu-96"),
    _node("civ5-rl-n2-w1b", "us-west1-b", "n2-highcpu-96"),
    _node("civ5-rl-n2-w2b", "us-west2-b", "n2-highcpu-96"),
    _node("civ5-rl-n2-w3a", "us-west3-a", "n2-highcpu-96"),
    _node("civ5-rl-na1-n2a", "northamerica-northeast1-a", "n2-highcpu-96"),
    _node("civ5-rl-na1-n2b", "northamerica-northeast1-b", "n2-highcpu-96"),
    _node("civ5-rl-na2-n2", "northamerica-northeast2-c", "n2-highcpu-96"),
    _node("civ5-rl-n2-e5c", "us-east5-c", "n2-highcpu-96"),
    _node("civ5-rl-n2-s1c", "us-south1-a", "n2-highcpu-96"),
    _node("civ5-rl-n2-w4c", "us-west4-c", "n2-highcpu-96"),
    _node("civ5-rl-n2d-w1b", "us-west1-b", "n2d-highcpu-96"),
    _node("civ5-rl-n2d-w3a", "us-west3-a", "n2d-highcpu-96"),
    _node("civ5-rl-t2d-w1b", "us-west1-b", "t2d-standard-60"),
    _node("civ5-rl-n2d-e5a", "us-east5-a", "n2d-highcpu-64"),
    _node("civ5-rl-n2d-s1a", "us-south1-a", "n2d-highcpu-64"),
    _node("civ5-rl-c2-c1a", "us-central1-a", "c2-standard-60"),
    _node("civ5-rl-c2-e1b", "us-east1-b", "c2-standard-60"),
    _node("civ5-rl-c2-e4a", "us-east4-a", "c2-standard-60"),
    _node("civ5-rl-c2-e5a", "us-east5-b", "c2-standard-60"),
    _node("civ5-rl-c2-w2a", "us-west2-a", "c2-standard-60"),
    _node("civ5-rl-na1-c2", "northamerica-northeast1-a", "c2-standard-60"),
    _node("civ5-rl-c2d-c1a", "us-central1-a", "c2d-highcpu-56"),
    _node("civ5-rl-c2d-e4a", "us-east4-a", "c2d-highcpu-56"),
)

GPU_VMS: Dict[str, VMNode] = {
    "civ5-rl-learner": _node("civ5-rl-learner", "us-central1-a", "a2-highgpu-1g", kind="gpu"),
    "civ5-rl-learner-e1": _node("civ5-rl-learner-e1", "us-central1-b", "a2-highgpu-1g", kind="gpu"),
    "civ5-rl-learner-2": _node("civ5-rl-learner-2", "us-central1-b", "a2-highgpu-1g", kind="gpu"),
    "civ5-rl-learner-3": _node("civ5-rl-learner-3", "us-central1-c", "a2-highgpu-1g", kind="gpu"),
    "civ5-rl-learner-4": _node("civ5-rl-learner-4", "us-central1-b", "a2-highgpu-1g", kind="gpu"),
    "civ5-rl-gpu-v2": _node("civ5-rl-gpu-v2", "us-central1-b", "g2-standard-16", kind="gpu"),
}

CPU_FLEET_BY_NAME: Dict[str, VMNode] = {vm.name: vm for vm in CPU_FLEET}
CPU_FLEET_TUPLES: Tuple[Tuple[str, str], ...] = tuple((vm.name, vm.zone) for vm in CPU_FLEET)
VM_MACHINE_TYPES: Dict[str, str] = {vm.name: vm.machine_type for vm in CPU_FLEET}
MACHINE_TYPE_PHYSICAL_CORES: Dict[str, int] = {
    mt: max(1, vcpus // max(1, tpc)) for mt, (vcpus, tpc, _usd) in MACHINE_TYPE_SPECS.items()
}
CHRONIC_STOCKOUT_VMS: FrozenSet[str] = frozenset({"civ5-rl-big-w2"})
TOTAL_FLEET_VCPUS: int = sum(v.vcpus for v in CPU_FLEET)
TOTAL_FLEET_PHYSICAL_CORES: int = sum(v.physical_cores for v in CPU_FLEET)


def vm_hourly_rate_usd(
    name: str,
    machine_type: str = "",
    *,
    cpu_fallback: float = 0.52,
    gpu_fallback: float = 0.85,
) -> float:
    """Return estimated Spot hourly USD rate from machine type or catalog VM name."""
    nm = str(name or "").strip().lower()
    mt = str(machine_type or "").strip().lower().rsplit("/", 1)[-1]
    if mt in MACHINE_TYPE_SPECS:
        return MACHINE_TYPE_SPECS[mt][2]
    if name in CPU_FLEET_BY_NAME:
        return CPU_FLEET_BY_NAME[name].hourly_usd
    if name in GPU_VMS:
        return GPU_VMS[name].hourly_usd
    if "a2-highgpu-1g" in mt or "a100" in mt or "a100" in nm:
        return MACHINE_TYPE_SPECS["a2-highgpu-1g"][2]
    if mt.startswith("g2-standard-") or "l4" in mt or "l4" in nm or "gpu-v2" in nm:
        return MACHINE_TYPE_SPECS["g2-standard-16"][2]
    if "n2d-highcpu-128" in mt or "n2-highcpu-128" in mt:
        return MACHINE_TYPE_SPECS["n2d-highcpu-128"][2]
    if "n2-highcpu-96" in mt or "n2d-highcpu-96" in mt:
        return MACHINE_TYPE_SPECS["n2d-highcpu-96"][2]
    if mt.startswith(("a2-", "g2-")) or "learner" in nm or "gpu" in nm:
        return float(gpu_fallback)
    return float(cpu_fallback)


_BASE_V24_ENV: Dict[str, str] = {
    "CIV5_FC_V23_INTERFACE": "1",
    "CIV5_FC_V24_PLAN_PERSIST": "1",
    "CIV5_FC_V24_PLAN_EMA": "0.15",
    "CIV5_FC_V24_RIVAL_OBS": "1",
}
_BASE_V25_ENV: Dict[str, str] = {**_BASE_V24_ENV, "CIV5_FC_V25_NAVAL_ECON": "1"}


def _engine_profile(tag: str, env: Dict[str, str]) -> Dict[str, Any]:
    binary_name = f"civ5-headless-fc-pure-{tag}-avx2"
    return {
        "binary_name": binary_name,
        "remote_binary": f"{PERSISTENT_BIN_DIR}/{binary_name}",
        "local_binary": str(REPO_ROOT / "runs" / "bin" / binary_name),
        "env": dict(env),
    }


ENGINE_PROFILES: Dict[str, Dict[str, Any]] = {
    "v24": _engine_profile("v24", _BASE_V24_ENV),
    "v25": _engine_profile("v25", _BASE_V25_ENV),
    "v25_2": _engine_profile("v25_2", _BASE_V25_ENV),
    "v25_3": _engine_profile("v25_3", _BASE_V25_ENV),
    "v26_varlen": _engine_profile("v26_varlen", {**_BASE_V25_ENV, "CIV5_FC_VARLEN_WORLD": "1"}),
}
VALID_ENGINE_PROFILES: Tuple[str, ...] = tuple(ENGINE_PROFILES.keys())
DEFAULT_ENGINE_PROFILE: str = "v25"
