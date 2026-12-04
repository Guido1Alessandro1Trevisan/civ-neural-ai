#!/usr/bin/env python3
"""Pure-NumPy Shared-Simulation Actor Fleet for 3-Role League Co-Evolution.

Zero PyTorch required on CPU actor VMs!
For each episode:
  1. Polls `GET <learner_url>/match_spec` to receive an immutable match assignment
     (`major_policy`, `cs_policy`, `barb_policy`, `map`, `handicap`, `turns`, `seed`).
  2. Downloads ONLY missing/changed `.cvnn` files via `GET /policy/<role>/<policy_id>`,
     verifying SHA256 and caching immutably in `/dev/shm/coev_actor/cache/<role>/`.
  3. Runs ONE shared `civ5-headless` game with all 3 independent policies loaded:
       - Major civs:  `CIV5_NN_WEIGHTS`, `CIV5_NN_MODE`, `CIV5_NN_MASK`, `CIV5_NN_LOG`
       - City-States: `CIV5_CS_NN_WEIGHTS`, `CIV5_CS_NN_MODE`, `CIV5_CS_NN_LOG`
       - Barbarians:  `CIV5_BARB_NN_WEIGHTS`, `CIV5_BARB_NN_MODE`, `CIV5_BARB_NN_LOG`
  4. Packs all 3 trajectory streams (`traj_v2.cvtraj`, `traj_cs.mtr1`, `traj_barb.mtr1`)
     + `summary.csv`, `wars.csv`, `events.csv`, `job.json`, `match_spec.json` into ONE
     gzipped tar archive and POSTs to `POST <learner_url>/submit_episode`.
  5. Deletes per-episode scratch dir in `finally:` and exits cleanly on `410 Gone` or
     `SIGTERM`/`SIGINT`.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import hashlib
import io
import json
import os
import random
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

_SRC_ROOT = Path(__file__).resolve().parents[3]
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

try:
    from civ_ai.civ5.training.coev_episode_parser import pack_episode_coev1 as _pack_episode_coev1
    _HAS_PREPARSER = True
except Exception:
    _pack_episode_coev1 = None
    _HAS_PREPARSER = False

# Pure-NumPy 10D UBCL personality sampler (no torch import!)
_D_Z = 10
ARCHETYPES_10D: Dict[str, np.ndarray] = {
    "Warmonger": np.array([0.36, 0.08, 0.08, 0.14, 0.05, 0.03, 0.12, 0.05, 0.05, 0.04], dtype=np.float32),
    "ScienceTurtle": np.array([0.04, 0.36, 0.05, 0.06, 0.10, 0.10, 0.03, 0.14, 0.06, 0.06], dtype=np.float32),
    "NavalRaider": np.array([0.16, 0.08, 0.36, 0.07, 0.10, 0.04, 0.07, 0.04, 0.04, 0.04], dtype=np.float32),
    "WideExpander": np.array([0.10, 0.10, 0.06, 0.36, 0.08, 0.05, 0.05, 0.06, 0.09, 0.05], dtype=np.float32),
    "DiploGold": np.array([0.04, 0.10, 0.08, 0.06, 0.34, 0.08, 0.04, 0.06, 0.04, 0.16], dtype=np.float32),
    "WonderCulture": np.array([0.04, 0.10, 0.04, 0.05, 0.08, 0.36, 0.03, 0.12, 0.10, 0.08], dtype=np.float32),
    "OpportunistBackstabber": np.array([0.16, 0.07, 0.06, 0.08, 0.10, 0.04, 0.34, 0.05, 0.04, 0.06], dtype=np.float32),
    "DefensiveFortress": np.array([0.05, 0.14, 0.05, 0.05, 0.08, 0.10, 0.03, 0.36, 0.08, 0.06], dtype=np.float32),
    "FaithZealot": np.array([0.08, 0.07, 0.04, 0.12, 0.06, 0.12, 0.04, 0.07, 0.35, 0.05], dtype=np.float32),
    "CityStatePatron": np.array([0.04, 0.09, 0.07, 0.05, 0.16, 0.10, 0.04, 0.06, 0.05, 0.34], dtype=np.float32),
}

# Corner-sharpened 10D archetypes for sharp-z opponent sparring (0.75-0.85 mass on 1-2 axes):
# Axes: [0] agg, [1] sci, [2] naval, [3] wide, [4] gold/diplo,
#       [5] wonder/cult, [6] backstab, [7] def_fort, [8] faith, [9] cs_patron
SHARP_ARCHETYPES_10D: Dict[str, Tuple[Tuple[int, ...], Tuple[float, ...]]] = {
    "Warmonger": ((0,), (1.0,)),
    "ScienceTurtle": ((1, 7), (0.68, 0.32)),
    "WonderCulture": ((5,), (1.0,)),
    "DiploPatron": ((4, 9), (0.50, 0.50)),
    "NavalRaider": ((2, 0), (0.70, 0.30)),
    "WideExpander": ((3,), (1.0,)),
    "OpportunistBackstabber": ((6, 0), (0.70, 0.30)),
    "DefensiveFortress": ((7, 1), (0.70, 0.30)),
    "FaithZealot": ((8, 5), (0.75, 0.25)),
}

DEFAULT_BIN = os.environ.get("CIV5_HEADLESS_BIN", os.path.expanduser("~/civ5-work/bin/civ5-headless-coev"))
DEFAULT_CWD = os.environ.get("CIV5_GAME_CWD", os.path.expanduser("~/civ5-work"))
DEFAULT_MIMALLOC = "/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"
EPISODE_FILES = (
    "match_spec.json",
    "job.json",
    "traj_v2.cvtraj",
    "traj_cs.mtr1",
    "traj_barb.mtr1",
    "traj_tact.ttraj",
    "traj_diplo.dtraj",
    "traj_civics.ctraj",
    "econ.cvtraj",
    "traj_econ.etraj",
    "summary.csv",
    "wars.csv",
    "events.csv",
    "stdout.txt",
)


def _log(*args: Any) -> None:
    print(time.strftime("[%H:%M:%S]"), "[coev-actor]", *args, file=sys.stderr, flush=True)


def sample_ubcl_z_np(
    archetype: Optional[str] = None,
    rng: Optional[np.random.Generator] = None,
    archetype_prob: float = 0.50,
    concentration: float = 24.0,
) -> np.ndarray:
    gen = rng if rng is not None else np.random.default_rng()
    if float(gen.random()) < float(archetype_prob):
        if archetype is None:
            names = list(ARCHETYPES_10D.keys())
            archetype = names[int(gen.integers(0, len(names)))]
        base = ARCHETYPES_10D[archetype].astype(np.float64)
        z = gen.dirichlet(np.maximum(base * float(concentration), 1e-3)).astype(np.float32)
        z /= max(float(z.sum()), 1e-8)
        return z
    z = gen.dirichlet(np.ones(_D_Z, dtype=np.float64)).astype(np.float32)
    z /= max(float(z.sum()), 1e-8)
    return z


def sample_sharp_z_np(
    archetype: Optional[str] = None,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Sample a corner-sharpened 10D z vector with 0.75-0.85 mass on 1-2 target axes."""
    gen = rng if rng is not None else np.random.default_rng()
    names = list(SHARP_ARCHETYPES_10D.keys())
    if archetype is None or archetype not in SHARP_ARCHETYPES_10D:
        archetype = names[int(gen.integers(0, len(names)))]
    axes, rel_weights = SHARP_ARCHETYPES_10D[archetype]
    focus_mass = float(gen.uniform(0.75, 0.85))
    rest_mass = 1.0 - focus_mass
    z = np.zeros(_D_Z, dtype=np.float64)
    if len(axes) == 1:
        z[axes[0]] = focus_mass
    else:
        alpha = np.maximum(np.asarray(rel_weights, dtype=np.float64) * 20.0, 1e-3)
        split = gen.dirichlet(alpha)
        for ax, frac in zip(axes, split):
            z[ax] = focus_mass * float(frac)
    other_axes = [i for i in range(_D_Z) if i not in axes]
    other_split = gen.dirichlet(np.ones(len(other_axes), dtype=np.float64))
    for ax, frac in zip(other_axes, other_split):
        z[ax] = rest_mass * float(frac)
    out = z.astype(np.float32)
    out /= max(float(out.sum()), 1e-8)
    return out


def format_z_env_np(z: np.ndarray) -> str:
    arr = np.asarray(z, dtype=np.float32).reshape(_D_Z)
    return ",".join(f"{float(v):.4f}" for v in arr)


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.{threading.get_ident()}.tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
    os.replace(tmp, path)


def _is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _cleanup_orphan_shm_dbs(shm_root: Path = Path("/dev/shm"), ep_shm_dir: Optional[Path] = None) -> int:
    """Remove orphaned `/dev/shm/civ5-run-<pid>.db*` files and `ep_*_<dead_pid>` dirs belonging to dead PIDs."""
    removed = 0
    if shm_root.exists():
        try:
            for p in shm_root.glob("civ5-run-*.db*"):
                rest = p.name[len("civ5-run-"):]
                pid_str = rest.split(".", 1)[0]
                if not pid_str.isdigit():
                    continue
                if not _is_pid_alive(int(pid_str)):
                    try:
                        p.unlink(missing_ok=True)
                        removed += 1
                    except OSError:
                        pass
        except OSError:
            pass
    if ep_shm_dir is not None and ep_shm_dir.exists():
        try:
            for d in ep_shm_dir.glob("ep_*_*"):
                if not d.is_dir():
                    continue
                pid_str = d.name.rsplit("_", 1)[-1]
                if not pid_str.isdigit():
                    continue
                if not _is_pid_alive(int(pid_str)):
                    try:
                        shutil.rmtree(d, ignore_errors=True)
                        removed += 1
                    except OSError:
                        pass
        except OSError:
            pass
    return removed


def build_episode_tar_bytes(gdir: Path, compress: str = "none") -> bytes:
    """Pack all 3 trajectory streams + CSVs + metadata into one tar archive (uncompressed by default for fast VPC upload)."""
    mode = "w:gz" if compress == "gzip" else "w"
    bio = io.BytesIO()
    with tarfile.open(fileobj=bio, mode=mode) as tf:
        for fname in EPISODE_FILES:
            fpath = gdir / fname
            if fpath.exists() and fpath.is_file():
                tf.add(fpath, arcname=fname)
    return bio.getvalue()


# ---------------------------------------------------------------------------
# Immutable SHA256-Keyed Policy Cache (in /dev/shm)
# ---------------------------------------------------------------------------
class PolicyCache:
    """Downloads only changed `.cvnn` files and caches them by (role, id, sha256) with per-role LRU cap."""

    def __init__(self, learner_url: str, cache_dir: Path, max_per_role: int = 30) -> None:
        self.learner_url = learner_url.rstrip("/")
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_per_role = max(4, int(max_per_role))
        self._lock = threading.Lock()
        self._verified: Dict[Tuple[str, str, str], Path] = {}
        self.hits = 0
        self.downloads = 0

    def _evict_role_lru(
        self,
        role: str,
        keep_path: Optional[Path] = None,
        protected_paths: Iterable[Path] = (),
    ) -> None:
        role_dir = self.cache_dir / role
        if not role_dir.exists():
            return
        protected_set: Set[Path] = {Path(p) for p in protected_paths if p is not None}
        if keep_path is not None:
            protected_set.add(Path(keep_path))
        try:
            files = [p for p in role_dir.glob("*.cvnn") if p.is_file()]
            if len(files) <= self.max_per_role:
                return
            files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
            for victim in files[self.max_per_role :]:
                if victim in protected_set:
                    continue
                try:
                    victim.unlink(missing_ok=True)
                except OSError:
                    pass
                with self._lock:
                    stale_keys = [k for k, v in self._verified.items() if v == victim]
                    for sk in stale_keys:
                        self._verified.pop(sk, None)
        except OSError:
            pass

    def ensure_policy(
        self,
        role: str,
        policy_spec: Dict[str, Any],
        timeout: float = 20.0,
        protected_paths: Iterable[Path] = (),
    ) -> Optional[Path]:
        if not policy_spec or policy_spec.get("is_baseline") or policy_spec.get("mode") == "off":
            return None
        pid = str(policy_spec["id"])
        sha = str(policy_spec.get("sha256", ""))
        cache_key = (role, pid, sha)
        with self._lock:
            memo_path = self._verified.get(cache_key)
            if memo_path is not None and memo_path.exists():
                self.hits += 1
            else:
                memo_path = None
        if memo_path is not None:
            try:
                os.utime(memo_path, None)
            except OSError:
                pass
            return memo_path

        short_sha = sha[:12] if sha else "nosha"
        dest = self.cache_dir / role / f"{pid}_{short_sha}.cvnn"

        if dest.exists():
            if not sha or hashlib.sha256(dest.read_bytes()).hexdigest() == sha:
                with self._lock:
                    self._verified[cache_key] = dest
                    self.hits += 1
                try:
                    os.utime(dest, None)
                except OSError:
                    pass
                return dest

        url_override = str(policy_spec.get("url") or "").strip()
        if url_override:
            if url_override.startswith("http://") or url_override.startswith("https://"):
                url = url_override
            else:
                url = f"{self.learner_url}/{url_override.lstrip('/')}"
        else:
            url = f"{self.learner_url}/policy/{role}/{pid}"
        headers = {"If-None-Match": f'"{sha}"'} if (dest.exists() and sha) else {}
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = resp.read()
                got_sha = hashlib.sha256(data).hexdigest()
                if sha and got_sha != sha:
                    raise ValueError(f"SHA mismatch for {role}/{pid}: got {got_sha} != {sha}")
                _atomic_write_bytes(dest, data)
                with self._lock:
                    self._verified[cache_key] = dest
                    self.downloads += 1
                self._evict_role_lru(role, keep_path=dest, protected_paths=protected_paths)
                return dest
        except urllib.error.HTTPError as exc:
            if exc.code == 304 and dest.exists():
                with self._lock:
                    self._verified[cache_key] = dest
                    self.hits += 1
                try:
                    os.utime(dest, None)
                except OSError:
                    pass
                return dest
            raise

    def ensure_adjudicator(
        self,
        adj_spec: Any,
        timeout: float = 20.0,
    ) -> Optional[Path]:
        """Download and cache the promoted `V_true` adjudicator `.npz` once in `/dev/shm/coev_actor/cache/` (zero Torch)."""
        if not adj_spec:
            return None
        if isinstance(adj_spec, (str, Path)):
            s_val = str(adj_spec).strip()
            if not s_val:
                return None
            if not s_val.startswith(("http://", "https://", "/adjudicator")):
                lp = Path(s_val)
                if lp.exists() and lp.is_file():
                    return lp
            url_override = s_val
            sha = ""
        elif isinstance(adj_spec, dict):
            url_override = str(adj_spec.get("url") or "/adjudicator").strip()
            sha = str(adj_spec.get("sha256") or "").strip()
            local_path = adj_spec.get("path")
            if local_path and Path(str(local_path)).exists():
                lp = Path(str(local_path))
                if not sha or hashlib.sha256(lp.read_bytes()).hexdigest() == sha:
                    return lp
        else:
            return None

        cache_key = ("adjudicator", "v_true", sha or url_override)
        with self._lock:
            memo_path = self._verified.get(cache_key)
            if memo_path is not None and memo_path.exists():
                self.hits += 1
                return memo_path

        short_sha = sha[:12] if sha else "latest"
        dest = self.cache_dir / f"v_true_adjudicator_{short_sha}.npz"
        if dest.exists():
            if not sha or hashlib.sha256(dest.read_bytes()).hexdigest() == sha:
                with self._lock:
                    self._verified[cache_key] = dest
                    self.hits += 1
                return dest

        if url_override.startswith(("http://", "https://")):
            url = url_override
        else:
            url = f"{self.learner_url}/{url_override.lstrip('/')}"
        headers = {"If-None-Match": f'"{sha}"'} if (dest.exists() and sha) else {}
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = resp.read()
                got_sha = hashlib.sha256(data).hexdigest()
                if sha and got_sha != sha:
                    raise ValueError(f"SHA mismatch for adjudicator: got {got_sha} != {sha}")
                _atomic_write_bytes(dest, data)
                with self._lock:
                    self._verified[cache_key] = dest
                    self.downloads += 1
                return dest
        except urllib.error.HTTPError as exc:
            if exc.code == 304 and dest.exists():
                with self._lock:
                    self._verified[cache_key] = dest
                    self.hits += 1
                return dest
            raise

    def ensure_save_snap(
        self,
        spec: Dict[str, Any],
        saves_dir: Optional[Path] = None,
        timeout: float = 30.0,
    ) -> Optional[Path]:
        """Resolve local or remote `.civ5snap` via `GET /save_snap/<root_id>` cached once in `/dev/shm/coev_actor/saves/`."""
        raw_load = spec.get("load_save")
        snap_url = str(spec.get("save_snap_url") or "").strip()
        root_id = str(spec.get("root_id") or "").strip()
        sha = str(spec.get("save_snap_sha256") or "").strip()

        if not raw_load and not snap_url:
            return None

        raw_str = str(raw_load).strip() if raw_load else ""
        if raw_str and not raw_str.startswith(("http://", "https://", "/save_snap/")):
            local_p = Path(raw_str)
            if local_p.exists() and local_p.is_file():
                return local_p

        if not root_id:
            if raw_str.startswith("/save_snap/"):
                root_id = raw_str[len("/save_snap/") :].strip("/")
            elif raw_str:
                root_id = Path(raw_str).stem
        if not snap_url:
            if raw_str.startswith(("http://", "https://", "/save_snap/")):
                snap_url = raw_str
            elif root_id:
                snap_url = f"/save_snap/{root_id}"
            else:
                return Path(raw_str) if raw_str else None

        cache_key = ("save_snap", root_id or snap_url, sha)
        with self._lock:
            memo_path = self._verified.get(cache_key)
            if memo_path is not None and memo_path.exists():
                self.hits += 1
                return memo_path

        out_dir = Path(saves_dir) if saves_dir is not None else (self.cache_dir.parent / "saves")
        out_dir.mkdir(parents=True, exist_ok=True)
        safe_id = "".join(ch if (ch.isalnum() or ch in ("_", "-", ".")) else "_" for ch in (root_id or "snap"))
        short_sha = f"_{sha[:12]}" if sha else ""
        dest = out_dir / f"{safe_id}{short_sha}.civ5snap"

        if dest.exists():
            if not sha or hashlib.sha256(dest.read_bytes()).hexdigest() == sha:
                with self._lock:
                    self._verified[cache_key] = dest
                    self.hits += 1
                return dest

        if snap_url.startswith(("http://", "https://")):
            url = snap_url
        else:
            url = f"{self.learner_url}/{snap_url.lstrip('/')}"
        headers = {"If-None-Match": f'"{sha}"'} if (dest.exists() and sha) else {}
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = resp.read()
                got_sha = hashlib.sha256(data).hexdigest()
                if sha and got_sha != sha:
                    raise ValueError(f"SHA mismatch for save_snap/{root_id}: got {got_sha} != {sha}")
                _atomic_write_bytes(dest, data)
                with self._lock:
                    self._verified[cache_key] = dest
                    self.downloads += 1
                return dest
        except urllib.error.HTTPError as exc:
            if exc.code == 304 and dest.exists():
                with self._lock:
                    self._verified[cache_key] = dest
                    self.hits += 1
                return dest
            raise


_UPLOAD_503_RETRY_DELAYS: Tuple[float, ...] = (0.25, 1.0, 3.0)


def fetch_match_spec(learner_url: str, timeout: float = 15.0) -> Tuple[int, Optional[Dict[str, Any]]]:
    url = learner_url.rstrip("/") + "/match_spec"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return int(resp.status), json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        try:
            exc.read()
        except Exception:
            pass
        return int(exc.code), None
    except Exception:
        return -1, None


def fetch_match_spec_batch(
    learner_url: str,
    n: int = 16,
    timeout: float = 15.0,
) -> Tuple[int, Optional[List[Dict[str, Any]]]]:
    """Fetch up to `n` match specs from `GET /match_spec_batch?n=<n>`."""
    req_n = max(1, int(n))
    url = f"{learner_url.rstrip('/')}/match_spec_batch?n={req_n}"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
            if isinstance(payload, dict) and isinstance(payload.get("specs"), list):
                return int(resp.status), list(payload["specs"])
            if isinstance(payload, list):
                return int(resp.status), list(payload)
            return int(resp.status), None
    except urllib.error.HTTPError as exc:
        try:
            exc.read()
        except Exception:
            pass
        return int(exc.code), None
    except Exception:
        return -1, None


def _post_octet_with_503_retry(
    url: str,
    payload: bytes,
    timeout: float = 30.0,
    retry_delays: Sequence[float] = _UPLOAD_503_RETRY_DELAYS,
) -> int:
    """POST binary payload with bounded retry on HTTP 503 backpressure."""
    status = -1
    for attempt in range(len(retry_delays) + 1):
        req = urllib.request.Request(
            url,
            data=payload,
            method="POST",
            headers={
                "Content-Type": "application/octet-stream",
                "Content-Length": str(len(payload)),
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                resp.read()
                return int(resp.status)
        except urllib.error.HTTPError as exc:
            try:
                exc.read()
            except Exception:
                pass
            status = int(exc.code)
            if status != 503 or attempt >= len(retry_delays):
                return status
        except Exception:
            return -1
        delay = float(retry_delays[attempt])
        if delay > 0.0:
            time.sleep(delay)
    return status


def post_episode_tar(
    learner_url: str,
    tar_bytes: bytes,
    timeout: float = 30.0,
    retry_delays: Sequence[float] = _UPLOAD_503_RETRY_DELAYS,
) -> int:
    """POST raw tar archive to /submit_episode with bounded retry on HTTP 503."""
    url = learner_url.rstrip("/") + "/submit_episode"
    return _post_octet_with_503_retry(url, tar_bytes, timeout=timeout, retry_delays=retry_delays)


def post_episode_parsed(
    learner_url: str,
    coev1_bytes: bytes,
    timeout: float = 30.0,
    retry_delays: Sequence[float] = _UPLOAD_503_RETRY_DELAYS,
) -> int:
    """POST pre-parsed COEV1BIN payload to /submit_parsed with bounded retry on HTTP 503."""
    url = learner_url.rstrip("/") + "/submit_parsed"
    return _post_octet_with_503_retry(url, coev1_bytes, timeout=timeout, retry_delays=retry_delays)


def upload_episode_dir(
    learner_url: str,
    gdir: Path,
    spec: Dict[str, Any],
    *,
    preparse: bool = True,
    compress: str = "none",
    timeout: float = 30.0,
    v_true_weights: Optional[Any] = None,
) -> Tuple[int, str]:
    """Upload finished episode directory via COEV1BIN `/submit_parsed` with auto-fallback to `/submit_episode`."""
    if preparse and _pack_episode_coev1 is not None:
        try:
            coev1_bytes = _pack_episode_coev1(
                gdir,
                spec,
                major_gamma=spec.get("major_gamma"),
                major_gamma_shape=spec.get("major_gamma_shape"),
                minor_gamma=spec.get("minor_gamma"),
                compute_aux=spec.get("compute_aux"),
                v_true_weights=v_true_weights,
            )
            if coev1_bytes is not None:
                status = post_episode_parsed(learner_url, coev1_bytes, timeout=timeout)
                if status != 404:
                    return status, "parsed"
        except Exception as exc:
            _log(f"preparse fallback for {spec.get('match_id', '?')}: {type(exc).__name__}: {exc}")
    tar_bytes = build_episode_tar_bytes(gdir, compress=compress)
    return post_episode_tar(learner_url, tar_bytes, timeout=timeout), "tar"


def _build_major_z_env(
    seed: int,
    num_civs: int,
    temp: float,
    archetype_prob: float,
    sharp_opp_z: bool = False,
    major_mask: int = -1,
    sharp_opp_archetype: Optional[str] = None,
) -> Dict[str, str]:
    rng = np.random.default_rng(seed)
    arch_names = list(ARCHETYPES_10D.keys())
    perm = rng.permutation(len(arch_names))
    sharp_names = list(SHARP_ARCHETYPES_10D.keys())
    sharp_perm = rng.permutation(len(sharp_names))
    env: Dict[str, str] = {"CIV5_NN_TEMP": f"{temp:.3f}"}
    z_parts: List[str] = []
    half = max(1, num_civs // 2)
    opp_seen = 0
    for p in range(num_civs):
        is_opp_seat = (p >= half) if major_mask < 0 else (((major_mask >> p) & 1) == 0)
        if sharp_opp_z and is_opp_seat:
            if opp_seen == 0 and sharp_opp_archetype in SHARP_ARCHETYPES_10D:
                s_arch = str(sharp_opp_archetype)
            else:
                s_arch = sharp_names[int(sharp_perm[p % len(sharp_names)])]
            opp_seen += 1
            zv = sample_sharp_z_np(s_arch, rng=rng)
        else:
            arch = arch_names[int(perm[p % len(arch_names)])]
            zv = sample_ubcl_z_np(arch, rng=rng, archetype_prob=archetype_prob)
        zs = format_z_env_np(zv)
        env[f"CIV5_NN_Z_{p}"] = zs
        z_parts.append(f"{p}:{zs}")
    env["CIV5_NN_Z"] = ";".join(z_parts)
    return env


def _resolve_episode_handicap_and_era(spec: Dict[str, Any]) -> Tuple[str, bool, str, Optional[int], str]:
    """Resolve (cli_handicap, is_hard_opp, opp_handicap, opp_handicap_pct, start_era) from a match_spec."""
    opp_handicap = str(spec.get("opponent_handicap") or spec.get("handicap") or "HANDICAP_PRINCE")
    opp_pct_raw = (
        spec.get("opponent_handicap_pct")
        if spec.get("opponent_handicap_pct") is not None
        else spec.get("handicap_pct")
    )
    opp_pct = int(opp_pct_raw) if opp_pct_raw is not None else None
    is_hard_opp = (
        spec.get("bucket") in ("hard_scenario", "boss_raid")
        or bool(spec.get("opponent_handicap"))
    ) and opp_handicap != "HANDICAP_PRINCE"
    cli_handicap = "HANDICAP_PRINCE" if is_hard_opp else opp_handicap
    start_era = str(spec.get("start_era") or spec.get("era") or "")
    return cli_handicap, is_hard_opp, opp_handicap, opp_pct, start_era


def _build_headless_cmd(
    task: Dict[str, Any],
    spec: Dict[str, Any],
    gdir: Path,
    cli_handicap: str,
    start_era: str,
) -> List[str]:
    """Build `civ5-headless` CLI command, including `--load-save <path> --reseed` for save-fork episodes."""
    seed = int(spec["seed"])
    cmd = [
        task["binary"],
        "--db", task["db_path"],
        "--text-db", "",
        "--size", str(spec.get("size", "WORLDSIZE_SMALL")),
        "--speed", str(spec.get("speed", "GAMESPEED_STANDARD")),
        "--handicap", cli_handicap,
        "--turns", str(spec["turns"]),
        "--seed", str(seed),
        "--summary", str(gdir / "summary.csv"),
        "--events", str(gdir / "events.csv"),
        "--wars", str(gdir / "wars.csv"),
        "--logs", "",
    ]
    if spec.get("map"):
        cmd += ["--map", str(spec["map"])]
    if start_era:
        cmd += ["--era", start_era]
    if spec.get("players") is not None:
        cmd += ["--players", str(int(spec["players"]))]
    if spec.get("minors") is not None:
        cmd += ["--minors", str(int(spec["minors"]))]
    load_save = task.get("load_save_path") or spec.get("load_save")
    if load_save:
        cmd += ["--load-save", str(load_save)]
        if spec.get("reseed", True):
            cmd += ["--reseed"]
    return cmd


def _run_shared_episode(task: Dict[str, Any]) -> Tuple[str, int, int, float]:
    """Worker process: run ONE shared civ5-headless game emitting all 3 streams, upload 1 tar."""
    spec = task["match_spec"]
    match_id = str(spec["match_id"])
    seed = int(spec["seed"])
    shm_root = Path(task["shm_dir"])
    gdir = shm_root / f"ep_{match_id}_{os.getpid()}"
    t0 = time.time()
    rc = -1
    http_status = 0
    timed_out = False

    try:
        gdir.mkdir(parents=True, exist_ok=True)
        (gdir / "match_spec.json").write_text(json.dumps(spec), encoding="utf-8")

        mp_init = spec.get("major_policy") or {}
        sharp_opp_z = bool(spec.get("sharp_opp_z", False))
        sharp_opp_arch = spec.get("sharp_opp_archetype")
        major_mask = int(mp_init.get("mask", -1))
        num_civs = int(spec.get("players") or spec.get("num_civs", 6))
        z_seed = int(spec.get("z_seed") or seed)
        major_env = _build_major_z_env(
            seed=z_seed,
            num_civs=num_civs,
            temp=float(spec.get("temp", 0.35)),
            archetype_prob=float(task.get("archetype_prob", 0.50)),
            sharp_opp_z=sharp_opp_z,
            major_mask=major_mask,
            sharp_opp_archetype=str(sharp_opp_arch) if sharp_opp_arch else None,
        )
        cli_handicap, is_hard_opp, spec_handicap, spec_handicap_pct, start_era = _resolve_episode_handicap_and_era(spec)
        job = {
            "match_id": match_id,
            "seed": seed,
            "map": spec["map"],
            "turns": int(spec["turns"]),
            "handicap": spec_handicap,
            "handicap_pct": int(spec_handicap_pct if spec_handicap_pct is not None else 100),
            "sharp_opp_z": sharp_opp_z,
            "env": major_env,
        }
        if start_era:
            job["era"] = start_era
        if spec.get("players") is not None:
            job["players"] = int(spec["players"])
        if spec.get("minors") is not None:
            job["minors"] = int(spec["minors"])
        (gdir / "job.json").write_text(json.dumps(job), encoding="utf-8")

        cmd = _build_headless_cmd(task, spec, gdir, cli_handicap, start_era)

        # Sanitize ALL inherited CIV5_* env vars so host shell state can never leak into episodes
        env = {k: v for k, v in os.environ.items() if not k.startswith("CIV5_")}
        mimalloc = task.get("mimalloc", "")
        if mimalloc and os.path.exists(mimalloc):
            prev = env.get("LD_PRELOAD", "")
            env["LD_PRELOAD"] = f"{mimalloc}:{prev}" if prev else mimalloc
        env["MIMALLOC_ALLOW_LARGE_OS_PAGES"] = "1"
        env["MIMALLOC_PURGE_DELAY"] = "-1"
        env.update(major_env)
        if is_hard_opp:
            env["CIV5_NN_OPPONENT_HANDICAP"] = spec_handicap
            if spec_handicap_pct is not None:
                env["CIV5_NN_OPPONENT_HANDICAP_PCT"] = str(int(spec_handicap_pct))

        # 1. Major policy env (Wave 10A: support distinct `nn_seed` for Turn-0 identical-map CRN GRPO!)
        eval_only = bool(spec.get("eval_only", False))
        nn_seed = int(spec.get("nn_seed") or seed)
        mp = spec.get("major_policy") or {}
        if task.get("major_weights") and mp.get("mode") != "off":
            env["CIV5_NN_WEIGHTS"] = str(task["major_weights"])
            env["CIV5_NN_MODE"] = "greedy" if eval_only else str(mp.get("mode", "sample"))
            env["CIV5_NN_SEED"] = str(nn_seed ^ 0x77777777)
            if "mask" in mp:
                env["CIV5_NN_MASK"] = str(mp["mask"])
            if task.get("major_opp_weights"):
                env["CIV5_NN_OPP_WEIGHTS"] = str(task["major_opp_weights"])
        else:
            env["CIV5_NN_MODE"] = "off"
        if eval_only:
            env.pop("CIV5_NN_LOG", None)
            env.pop("CIV5_NN_TRAJ", None)
        else:
            env["CIV5_NN_LOG"] = str(gdir / "traj_v2.cvtraj")
            env["CIV5_NN_TRAJ"] = str(gdir / "traj_v2.cvtraj")

        freeze_minors = bool(spec.get("freeze_minors", False)) or eval_only
        freeze_cs_barb = freeze_minors or bool(spec.get("freeze_cs_barb", False))

        # 2. City-State policy env (independent!)
        csp = spec.get("cs_policy") or {}
        if task.get("cs_weights") and csp.get("mode") != "off":
            env["CIV5_CS_NN_WEIGHTS"] = str(task["cs_weights"])
            env["CIV5_CS_NN_MODE"] = "greedy" if freeze_cs_barb else str(csp.get("mode", "sample"))
            env["CIV5_CS_NN_TEMP"] = "0.000" if freeze_cs_barb else f"{float(spec.get('minor_temp', 0.50)):.3f}"
            env["CIV5_CS_NN_SEED"] = str(nn_seed ^ 0x11111111)
        else:
            env["CIV5_CS_NN_MODE"] = "off"
        if not freeze_cs_barb:
            env["CIV5_CS_NN_LOG"] = str(gdir / "traj_cs.mtr1")
        else:
            env.pop("CIV5_CS_NN_LOG", None)

        # 3. Barbarian policy env (independent!)
        bp = spec.get("barb_policy") or {}
        if task.get("barb_weights") and bp.get("mode") != "off":
            env["CIV5_BARB_NN_WEIGHTS"] = str(task["barb_weights"])
            env["CIV5_BARB_NN_MODE"] = "greedy" if freeze_cs_barb else str(bp.get("mode", "sample"))
            env["CIV5_BARB_NN_TEMP"] = "0.000" if freeze_cs_barb else f"{float(spec.get('minor_temp', 0.50)):.3f}"
            env["CIV5_BARB_NN_SEED"] = str(nn_seed ^ 0x22222222)
        else:
            env["CIV5_BARB_NN_MODE"] = "off"
        if not freeze_cs_barb:
            env["CIV5_BARB_NN_LOG"] = str(gdir / "traj_barb.mtr1")
        else:
            env.pop("CIV5_BARB_NN_LOG", None)

        # 4. Tactical Combat Micro policy env (independent!)
        tp = spec.get("tact_policy") or {}
        if task.get("tact_weights") and tp.get("mode") != "off":
            env["CIV5_TACTICAL_NN_WEIGHTS"] = str(task["tact_weights"])
            env["CIV5_TACTICAL_NN_MODE"] = "greedy" if freeze_minors else str(tp.get("mode", "sample"))
            if "mask" in tp:
                env["CIV5_TACTICAL_NN_MASK"] = str(tp["mask"])
            env["CIV5_TACTICAL_NN_TEMP"] = "0.000" if freeze_minors else f"{float(spec.get('tact_temp', 0.50)):.3f}"
            env["CIV5_TACTICAL_NN_SEED"] = str(nn_seed ^ 0x33333333)
            if not freeze_minors:
                env["CIV5_TACTICAL_NN_LOG"] = str(gdir / "traj_tact.ttraj")
            else:
                env.pop("CIV5_TACTICAL_NN_LOG", None)
        else:
            env["CIV5_TACTICAL_NN_MODE"] = "off"
            env.pop("CIV5_TACTICAL_NN_LOG", None)

        # 5. Diplomacy & Alliance Collaboration policy env (independent!)
        dp = spec.get("diplo_policy") or {}
        if task.get("diplo_weights") and dp.get("mode") != "off":
            env["CIV5_DIPLO_NN_WEIGHTS"] = str(task["diplo_weights"])
            env["CIV5_DIPLO_NN_MODE"] = "greedy" if freeze_minors else str(dp.get("mode", "sample"))
            if "mask" in dp:
                env["CIV5_DIPLO_NN_MASK"] = str(dp["mask"])
            env["CIV5_DIPLO_NN_TEMP"] = "0.000" if freeze_minors else f"{float(spec.get('diplo_temp', 0.50)):.3f}"
            env["CIV5_DIPLO_NN_SEED"] = str(nn_seed ^ 0x44444444)
            if not freeze_minors:
                env["CIV5_DIPLO_NN_LOG"] = str(gdir / "traj_diplo.dtraj")
            else:
                env.pop("CIV5_DIPLO_NN_LOG", None)
        else:
            env["CIV5_DIPLO_NN_MODE"] = "off"
            env.pop("CIV5_DIPLO_NN_LOG", None)

        # 6. Civics, Faith & World Congress policy env (independent!)
        cvp = spec.get("civics_policy") or {}
        if task.get("civics_weights") and cvp.get("mode") != "off":
            env["CIV5_CIVICS_NN_WEIGHTS"] = str(task["civics_weights"])
            env["CIV5_CIVICS_WEIGHTS"] = str(task["civics_weights"])
            env["CIV5_CIVICS_NN_MODE"] = "greedy" if freeze_minors else str(cvp.get("mode", "sample"))
            if "mask" in cvp:
                env["CIV5_CIVICS_NN_MASK"] = str(cvp["mask"])
            env["CIV5_CIVICS_NN_TEMP"] = "0.000" if freeze_minors else f"{float(spec.get('civics_temp', 0.50)):.3f}"
            env["CIV5_CIVICS_NN_SEED"] = str(nn_seed ^ 0x55555555)
            if not freeze_minors:
                civics_log = str(gdir / "traj_civics.ctraj")
                env["CIV5_CIVICS_NN_LOG"] = civics_log
                env["CIV5_CIVICS_LOG"] = civics_log
            else:
                env.pop("CIV5_CIVICS_NN_LOG", None)
                env.pop("CIV5_CIVICS_LOG", None)
        else:
            env["CIV5_CIVICS_NN_MODE"] = "off"
            env.pop("CIV5_CIVICS_NN_LOG", None)
            env.pop("CIV5_CIVICS_LOG", None)

        # 7. Economic & Great Person Reranker policy env (independent 7th brain!)
        ecp = spec.get("econ_policy") or {}
        has_econ_spec = bool(ecp) or bool(spec.get("econ_id"))
        if task.get("econ_weights") and has_econ_spec and ecp.get("mode") != "off":
            env["CIV5_ECON_NN_WEIGHTS"] = str(task["econ_weights"])
            env["CIV5_ECON_NN_MODE"] = "greedy" if freeze_minors else str(ecp.get("mode", "sample"))
            econ_mask = ecp.get("mask", major_mask)
            env["CIV5_ECON_NN_MASK"] = str(econ_mask)
            env["CIV5_ECON_NN_TEMP"] = "0.000" if freeze_minors else f"{float(spec.get('econ_temp', 0.50)):.3f}"
            env["CIV5_ECON_NN_SEED"] = str(nn_seed ^ 0x66666666)
            if not freeze_minors:
                env["CIV5_ECON_NN_LOG"] = str(gdir / "econ.cvtraj")
            else:
                env.pop("CIV5_ECON_NN_LOG", None)
        else:
            env["CIV5_ECON_NN_MODE"] = "off"
            env.pop("CIV5_ECON_NN_LOG", None)

        try:
            ep_timeout = (
                max(1, int(spec["timeout"]))
                if spec.get("timeout") is not None
                else int(task["timeout"])
            )
            with open(gdir / "stdout.txt", "wb") as stdout_f:
                proc = subprocess.run(
                    cmd,
                    cwd=task["game_cwd"],
                    stdout=stdout_f,
                    stderr=subprocess.DEVNULL,
                    env=env,
                    timeout=ep_timeout,
                )
            rc = int(proc.returncode)
        except subprocess.TimeoutExpired:
            timed_out = True
            rc = 124
        except Exception:
            rc = 125

        if rc == 0 and (gdir / "summary.csv").exists():
            http_status, _mode = upload_episode_dir(
                task["learner_url"],
                gdir,
                spec,
                preparse=bool(task.get("preparse", False)),
                compress=task.get("compress", "none"),
                timeout=30.0,
                v_true_weights=task.get("v_true_adjudicator_path"),
            )
    finally:
        shutil.rmtree(gdir, ignore_errors=True)
        if timed_out or rc != 0:
            _cleanup_orphan_shm_dbs(ep_shm_dir=shm_root)

    return match_id, rc, http_status, round(time.time() - t0, 2)


def run_coev_actor_fleet(args: argparse.Namespace) -> None:
    stop_event = threading.Event()

    def _sig_handler(signum: int, _frame: Any) -> None:
        _log(f"received signal {signum}, stopping co-evolution actor fleet...")
        stop_event.set()

    signal.signal(signal.SIGTERM, _sig_handler)
    signal.signal(signal.SIGINT, _sig_handler)

    shm_dir = Path(args.shm_dir)
    shm_dir.mkdir(parents=True, exist_ok=True)
    cleaned_dbs = _cleanup_orphan_shm_dbs(ep_shm_dir=shm_dir)
    if cleaned_dbs > 0:
        _log(f"cleaned {cleaned_dbs} orphaned /dev/shm/civ5-run-*.db file(s) on startup")
    game_cwd = args.game_cwd or str(Path(args.binary).resolve().parent.parent)

    # Copy equal.db to /dev/shm/equal.db when /dev/shm exists to eliminate SQLite disk I/O
    effective_db_path = args.db_path
    if Path("/dev/shm").exists():
        src_db = Path(args.db_path) if Path(args.db_path).is_absolute() else (Path(game_cwd) / args.db_path)
        if src_db.exists():
            shm_db = Path("/dev/shm/equal.db")
            try:
                if not shm_db.exists() or shm_db.stat().st_size != src_db.stat().st_size:
                    tmp_db = shm_db.with_suffix(f".db.{os.getpid()}.tmp")
                    shutil.copy2(src_db, tmp_db)
                    os.replace(tmp_db, shm_db)
                effective_db_path = str(shm_db)
            except Exception as exc:
                _log(f"warning: failed to stage {src_db} to {shm_db}: {exc}")

    cache = PolicyCache(args.learner_url, shm_dir / "cache")
    workers = max(1, int(args.workers))
    ok_eps = 0
    fail_eps = 0
    t0 = time.time()

    in_flight: Dict[concurrent.futures.Future, Tuple[str, Set[Path]]] = {}
    match_batch_size = max(1, int(getattr(args, "match_batch_size", 16)))
    batch_supported = match_batch_size > 1
    spec_prefetch_q: collections.deque = collections.deque()
    spec_prefetch_ts = 0.0
    spec_prefetch_ttl_s = 15.0

    def _active_protected_paths() -> Set[Path]:
        prot: Set[Path] = set()
        for _, active_paths in in_flight.values():
            prot.update(active_paths)
        return prot

    def _task_weight_paths(task: Dict[str, Any]) -> Set[Path]:
        return {
            Path(task[k])
            for k in (
                "major_weights",
                "major_opp_weights",
                "cs_weights",
                "barb_weights",
                "tact_weights",
                "diplo_weights",
                "civics_weights",
                "econ_weights",
            )
            if task.get(k)
        }

    def _next_match_spec() -> Tuple[int, Optional[Dict[str, Any]]]:
        nonlocal batch_supported, spec_prefetch_ts
        if spec_prefetch_q and (time.time() - spec_prefetch_ts) <= spec_prefetch_ttl_s:
            return 200, spec_prefetch_q.popleft()
        spec_prefetch_q.clear()
        if batch_supported:
            req_n = min(match_batch_size, max(1, workers - len(in_flight)))
            req_n = max(1, min(match_batch_size, req_n if req_n > 1 else min(match_batch_size, workers)))
            st_b, batch_specs = fetch_match_spec_batch(args.learner_url, n=req_n)
            if st_b == 200 and batch_specs:
                spec_prefetch_ts = time.time()
                for extra_sp in batch_specs[1:]:
                    spec_prefetch_q.append(extra_sp)
                return 200, batch_specs[0]
            if st_b == 404:
                batch_supported = False
                return fetch_match_spec(args.learner_url)
            return st_b, None
        return fetch_match_spec(args.learner_url)

    def _prepare_next_task() -> Optional[Dict[str, Any]]:
        while not stop_event.is_set():
            status, spec = _next_match_spec()
            if status == 410:
                _log("learner returned 410 Gone -> stopping actor fleet.")
                stop_event.set()
                return None
            if status == 503:
                stop_event.wait(timeout=random.uniform(1.5, 4.0))
                continue
            if status != 200 or spec is None:
                stop_event.wait(timeout=2.0)
                continue
            try:
                prot = _active_protected_paths()
                m_path = cache.ensure_policy("major", spec.get("major_policy") or {}, protected_paths=prot)
                if m_path is not None:
                    prot.add(m_path)
                m_opp_spec = spec.get("major_opp_policy") or {}
                m_opp_path = cache.ensure_policy("major", m_opp_spec, protected_paths=prot) if m_opp_spec else None
                if m_opp_path is not None:
                    prot.add(m_opp_path)
                cs_path = cache.ensure_policy("citystate", spec.get("cs_policy") or {}, protected_paths=prot)
                if cs_path is not None:
                    prot.add(cs_path)
                b_path = cache.ensure_policy("barbarian", spec.get("barb_policy") or {}, protected_paths=prot)
                if b_path is not None:
                    prot.add(b_path)
                t_path = cache.ensure_policy("tactical", spec.get("tact_policy") or {}, protected_paths=prot)
                if t_path is not None:
                    prot.add(t_path)
                d_path = cache.ensure_policy("diplo", spec.get("diplo_policy") or {}, protected_paths=prot)
                if d_path is not None:
                    prot.add(d_path)
                cv_spec = spec.get("civics_policy") or {}
                cv_path = cache.ensure_policy("civics", cv_spec, protected_paths=prot) if cv_spec else None
                if cv_path is not None:
                    prot.add(cv_path)
                ec_spec = spec.get("econ_policy") or {}
                if not ec_spec and spec.get("econ_id"):
                    ec_spec = {
                        "id": str(spec["econ_id"]),
                        "role": "econ",
                        "mode": "sample",
                        "mask": (spec.get("major_policy") or {}).get("mask", -1),
                        "url": str(spec.get("econ_weights") or f"/weights/econ/{spec['econ_id']}"),
                    }
                elif ec_spec and not ec_spec.get("url") and spec.get("econ_weights"):
                    ec_spec = dict(ec_spec, url=str(spec["econ_weights"]))
                ec_path = cache.ensure_policy("econ", ec_spec, protected_paths=prot) if ec_spec else None
                if ec_path is not None:
                    prot.add(ec_path)
                adj_path = cache.ensure_adjudicator(spec.get("v_true_adjudicator"))
                save_snap_path = cache.ensure_save_snap(spec, saves_dir=shm_dir / "saves")
            except Exception as exc:
                _log(f"policy download error: {exc}")
                stop_event.wait(timeout=2.0)
                continue
            spec_timeout = spec.get("timeout")
            eff_timeout = max(1, int(spec_timeout)) if spec_timeout is not None else int(args.timeout)
            return {
                "binary": args.binary,
                "game_cwd": game_cwd,
                "db_path": effective_db_path,
                "shm_dir": str(shm_dir),
                "learner_url": args.learner_url,
                "timeout": eff_timeout,
                "mimalloc": args.mimalloc,
                "compress": args.compress,
                "preparse": bool(getattr(args, "preparse", _HAS_PREPARSER)),
                "archetype_prob": float(args.archetype_prob),
                "match_spec": spec,
                "major_weights": str(m_path) if m_path else None,
                "major_opp_weights": str(m_opp_path) if m_opp_path else None,
                "cs_weights": str(cs_path) if cs_path else None,
                "barb_weights": str(b_path) if b_path else None,
                "tact_weights": str(t_path) if t_path else None,
                "diplo_weights": str(d_path) if d_path else None,
                "civics_weights": str(cv_path) if cv_path else None,
                "econ_weights": str(ec_path) if ec_path else None,
                "v_true_adjudicator_path": str(adj_path) if adj_path else None,
                "load_save_path": str(save_snap_path) if save_snap_path else None,
            }
        return None

    _log(
        f"starting {workers} shared-sim workers -> {args.learner_url} "
        f"(shm={shm_dir}, preparse={bool(getattr(args, 'preparse', _HAS_PREPARSER)) and _HAS_PREPARSER})"
    )
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        try:
            for _ in range(workers):
                task = _prepare_next_task()
                if task is None:
                    break
                in_flight[pool.submit(_run_shared_episode, task)] = (
                    task["match_spec"]["match_id"],
                    _task_weight_paths(task),
                )

            while in_flight:
                done_futs, _ = concurrent.futures.wait(
                    list(in_flight.keys()),
                    timeout=1.0,
                    return_when=concurrent.futures.FIRST_COMPLETED,
                )
                for fut in done_futs:
                    in_flight.pop(fut, None)
                    try:
                        mid, rc, http_status, dt = fut.result()
                    except Exception as exc:
                        fail_eps += 1
                        _log(f"worker exception: {exc}")
                        mid, rc, http_status, dt = "err", -1, 0, 0.0

                    if http_status == 410:
                        _log("learner returned 410 Gone -> stopping fleet!")
                        stop_event.set()
                    elif rc == 0 and http_status in (200, 202):
                        ok_eps += 1
                        if ok_eps % max(1, workers // 2) == 0:
                            elapsed_m = max((time.time() - t0) / 60.0, 1e-3)
                            _log(
                                f"episodes ok={ok_eps} fail={fail_eps} rate={ok_eps/elapsed_m:.1f}/m "
                                f"cache(hits={cache.hits}, dl={cache.downloads}) last={dt:.1f}s"
                            )
                    else:
                        fail_eps += 1
                        if fail_eps <= 10 or fail_eps % 25 == 0:
                            _log(f"episode {mid} failed: rc={rc} http={http_status} ({dt:.1f}s)")

                    if not stop_event.is_set():
                        task = _prepare_next_task()
                        if task is not None:
                            in_flight[pool.submit(_run_shared_episode, task)] = (
                                task["match_spec"]["match_id"],
                                _task_weight_paths(task),
                            )

                if stop_event.is_set():
                    for pending in list(in_flight.keys()):
                        pending.cancel()
                    break
        except KeyboardInterrupt:
            stop_event.set()
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    elapsed_m = max((time.time() - t0) / 60.0, 1e-3)
    _log(f"shutdown complete: ok={ok_eps} fail={fail_eps} avg_rate={ok_eps/elapsed_m:.1f}/m")


def build_parser() -> argparse.ArgumentParser:
    default_cpus = os.cpu_count() or 16
    default_workers = max(1, default_cpus - 2)
    default_shm = "/dev/shm/coev_actor" if Path("/dev/shm").exists() else "/tmp/coev_actor"

    ap = argparse.ArgumentParser(description="Pure-NumPy 3-Role Co-Evolution Actor Fleet")
    ap.add_argument("--learner-url", required=True)
    ap.add_argument("--binary", default=DEFAULT_BIN)
    ap.add_argument("--game-cwd", default=DEFAULT_CWD)
    ap.add_argument("--db-path", default="data/equal.db")
    ap.add_argument("--shm-dir", default=default_shm)
    ap.add_argument("--workers", type=int, default=default_workers)
    ap.add_argument("--archetype-prob", type=float, default=0.50)
    ap.add_argument("--timeout", type=int, default=360)
    ap.add_argument("--mimalloc", default=DEFAULT_MIMALLOC)
    ap.add_argument("--compress", choices=["gzip", "none"], default="none")
    ap.add_argument(
        "--match-batch-size",
        type=int,
        default=16,
        help="Prefetch up to N match specs per GET /match_spec_batch call (falls back to /match_spec on 404; <=1 disables batching)",
    )
    ap.add_argument(
        "--preparse",
        action=argparse.BooleanOptionalAction,
        default=_HAS_PREPARSER,
        help="Pre-parse episodes into ragged COEV1BIN on actor VM and POST to /submit_parsed (auto-falls back to /submit_episode on missing parser or 404)",
    )
    return ap


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    run_coev_actor_fleet(args)


if __name__ == "__main__":
    main()
