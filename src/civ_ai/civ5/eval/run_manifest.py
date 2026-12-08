"""Lightweight reproducible run-manifest and deterministic seeding utilities.

Strictly zero-PyTorch-required: detects PyTorch/CUDA lazily only if already
installed/requested so CPU actors, eval fleet drivers, and control-plane scripts
remain 100% free of mandatory PyTorch imports.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np

MANIFEST_SCHEMA_VERSION = 1


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: str | os.PathLike[str], chunk_size: int = 1 << 20) -> str:
    """Return hex SHA-256 of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def seed_everything(seed: int, *, deterministic_torch: bool = False) -> dict[str, Any]:
    """Seed Python, NumPy, and (if installed) PyTorch RNGs deterministically."""
    s = int(seed) & 0xFFFFFFFF
    os.environ["PYTHONHASHSEED"] = str(s)
    random.seed(s)
    np.random.seed(s)

    torch_seeded = False
    torch_mod = sys.modules.get("torch")
    if torch_mod is None and deterministic_torch:
        try:
            import torch as torch_mod  # type: ignore[no-redef]
        except Exception:
            torch_mod = None

    if torch_mod is not None:
        torch_mod.manual_seed(s)
        if hasattr(torch_mod, "cuda") and torch_mod.cuda.is_available():
            torch_mod.cuda.manual_seed_all(s)
        if deterministic_torch and hasattr(torch_mod, "use_deterministic_algorithms"):
            torch_mod.use_deterministic_algorithms(True, warn_only=True)
        torch_seeded = True

    return {
        "seed": s,
        "python_seeded": True,
        "numpy_seeded": True,
        "torch_seeded": torch_seeded,
        "deterministic_torch": bool(deterministic_torch and torch_seeded),
    }


def _run_git(args: list[str], cwd: Path) -> str | None:
    try:
        res = subprocess.run(
            ["git", *args],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode == 0:
            return res.stdout.strip()
    except Exception:
        return None
    return None


def collect_git_state(repo_dir: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """Capture current git commit, branch, and dirty flag without failing outside git."""
    cwd = Path(repo_dir) if repo_dir is not None else Path.cwd()
    sha = _run_git(["rev-parse", "HEAD"], cwd)
    branch = _run_git(["rev-parse", "--abbrev-ref", "HEAD"], cwd)
    status = _run_git(["status", "--porcelain"], cwd)
    return {
        "sha": sha,
        "branch": branch,
        "dirty": bool(status) if status is not None else None,
    }


def collect_runtime_env(*, inspect_torch: bool = False) -> dict[str, Any]:
    """Collect lightweight Python/OS/NumPy (and optional PyTorch) runtime versions."""
    env: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "numpy": np.__version__,
    }
    torch_mod = sys.modules.get("torch")
    if torch_mod is None and inspect_torch:
        try:
            import torch as torch_mod  # type: ignore[no-redef]
        except Exception:
            torch_mod = None
    if torch_mod is not None:
        cuda_avail = bool(hasattr(torch_mod, "cuda") and torch_mod.cuda.is_available())
        env["torch"] = getattr(torch_mod, "__version__", "unknown")
        env["cuda_available"] = cuda_avail
        env["cuda_version"] = getattr(getattr(torch_mod, "version", None), "cuda", None)
        if cuda_avail:
            try:
                env["gpu_name"] = torch_mod.cuda.get_device_name(0)
            except Exception:
                env["gpu_name"] = None
    return env


def _fingerprint_artifacts(artifacts: Mapping[str, str | os.PathLike[str] | None]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for key, raw in sorted(artifacts.items()):
        if not raw:
            continue
        p = Path(raw)
        entry: dict[str, Any] = {"path": str(p), "exists": p.exists()}
        if p.is_file():
            entry["bytes"] = p.stat().st_size
            entry["sha256"] = sha256_file(p)
        out[str(key)] = entry
    return out


def build_run_manifest(
    *,
    run_id: str,
    kind: str,
    config: Mapping[str, Any],
    seed: int | None = None,
    artifacts: Mapping[str, str | os.PathLike[str] | None] | None = None,
    tags: Mapping[str, Any] | None = None,
    repo_dir: str | os.PathLike[str] | None = None,
    inspect_torch: bool = False,
) -> dict[str, Any]:
    """Build a JSON-serializable run manifest for training, triage, or evaluation."""
    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "run_id": str(run_id),
        "kind": str(kind),
        "created_at_utc": utc_now_iso(),
        "seed": int(seed) if seed is not None else None,
        "git": collect_git_state(repo_dir=repo_dir),
        "environment": collect_runtime_env(inspect_torch=inspect_torch),
        "artifacts": _fingerprint_artifacts(artifacts or {}),
        "config": json.loads(json.dumps(dict(config), sort_keys=True, default=str)),
        "tags": json.loads(json.dumps(dict(tags or {}), sort_keys=True, default=str)),
    }


def write_run_manifest(path: str | os.PathLike[str], manifest: Mapping[str, Any]) -> Path:
    """Atomically write a run manifest JSON file."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(dict(manifest), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, dst)
    return dst


def load_run_manifest(path: str | os.PathLike[str]) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema_version") != MANIFEST_SCHEMA_VERSION:
        raise ValueError(f"Invalid or unsupported run manifest at {path}")
    return data
