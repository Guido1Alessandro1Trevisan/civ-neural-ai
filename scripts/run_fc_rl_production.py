#!/usr/bin/env python3
"""Production Async Multi-VM Full-Control RL Learner & Zero-Dependency Actor Fleet.

- `--mode actor`: 100% Python stdlib (ZERO torch/numpy required!) so ANY GCP Spot CPU VM
  can join in <5s, run parallel `civ5-headless-fc-pure-avx2` 6-seat or vs-Deity matches
  in `/dev/shm`, gzip the emitted `.fct1` stream, and POST to the learner over 10Gbps VPC.
- `--mode learner`: Runs on `civ5-rl-learner` (A100 BF16+TF32, no torch.compile),
  decodes incoming `.fct1.gz` streams in parallel, runs Elapsed-Turn V-Trace CISPO/PPO
  with 25-update Critic-Only Warmup + Decaying BC KL + R-NaD EMA Magnet + Automatic
  Prince -> King -> Emperor -> Immortal -> 100% Deity Curriculum, atomically publishes
  updated `.cvfc` binaries, and logs full live telemetry.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import copy
import csv
import gzip
import hashlib
import http.server
import io
import json
import multiprocessing
import os
import queue
import shutil
import signal
import socketserver
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


def _log(role: str, msg: str) -> None:
    ts = time.strftime("%H:%M:%S", time.gmtime())
    print(f"[{ts}] [fc-rl-{role}] {msg}", flush=True)


# ============================================================================
# Compact Binary Wire Envelope: [4B uint32 meta_len][meta_utf8][fct1_gz_bytes]
# ============================================================================
def pack_episode_envelope(meta: Dict[str, Any], fct1_bytes: bytes) -> bytes:
    meta_b = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    gz_b = gzip.compress(fct1_bytes, compresslevel=1)
    return struct.pack("<I", len(meta_b)) + meta_b + gz_b


def unpack_episode_envelope(raw: bytes) -> Tuple[Dict[str, Any], bytes]:
    if len(raw) < 4:
        raise ValueError("Truncated episode envelope")
    (meta_len,) = struct.unpack("<I", raw[:4])
    meta_b = raw[4 : 4 + meta_len]
    gz_b = raw[4 + meta_len :]
    meta = json.loads(meta_b.decode("utf-8"))
    fct1_bytes = gzip.decompress(gz_b) if gz_b[:2] == b"\x1f\x8b" else gz_b
    return meta, fct1_bytes


def _peek_envelope_meta(raw: bytes) -> Tuple[Dict[str, Any], bytes]:
    if len(raw) < 4:
        raise ValueError("Truncated episode envelope")
    (meta_len,) = struct.unpack("<I", raw[:4])
    meta = json.loads(raw[4 : 4 + meta_len].decode("utf-8"))
    return meta, raw[4 + meta_len :]


def _mp_decode_init() -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")


def _mp_decode_episode(
    meta: Dict[str, Any],
    gz_b: bytes,
    lag: int,
    ep_temp: float,
    seed_int: int,
) -> Optional[Tuple[Dict[str, Any], Dict[str, Any]]]:
    import numpy as np
    from civ_ai.civ5.training.fc_rl_ops import subsample_trajectory_micro
    from civ_ai.civ5.training.fct1_stream_reader import cpp_fct1_to_rl_trajectory

    fct1_bytes = gzip.decompress(gz_b) if gz_b[:2] == b"\x1f\x8b" else gz_b
    st_meta = meta.get("stats", {}) if isinstance(meta, dict) else {}
    # P0-6 Fix: Quarantine missing/incomplete summaries instead of silently defaulting to seat0_rank=6 (-1.00)!
    if not bool(st_meta.get("summary_valid", False)):
        return None
    raw_all_ranks = st_meta.get("all_seat_ranks") if isinstance(st_meta, dict) else None
    if isinstance(raw_all_ranks, dict) and raw_all_ranks:
        ext_rk_map = {int(k): int(v) for k, v in raw_all_ranks.items() if 1 <= int(v) <= 6}
    elif int(meta.get("fc_mask", 63)) == 1 and 1 <= int(st_meta.get("seat0_rank", 0)) <= 6:
        ext_rk_map = {0: int(st_meta["seat0_rank"])}
    else:
        return None
    ext_won_map = (
        {0: bool(st_meta.get("won", False))}
        if int(meta.get("fc_mask", 63)) == 1
        else None
    )
    raw_all_vts = st_meta.get("all_seat_vts") if isinstance(st_meta, dict) else None
    raw_all_alive = st_meta.get("all_seat_alive") if isinstance(st_meta, dict) else None
    ext_vts_map = (
        {int(k): float(v) for k, v in raw_all_vts.items()}
        if isinstance(raw_all_vts, dict) and raw_all_vts
        else ({0: float(st_meta.get("seat0_vts", 0.0))} if int(meta.get("fc_mask", 63)) == 1 else None)
    )
    ext_alive_map = (
        {int(k): bool(v) for k, v in raw_all_alive.items()}
        if isinstance(raw_all_alive, dict) and raw_all_alive
        else ({0: (not bool(st_meta.get("cap_fell", False)))} if int(meta.get("fc_mask", 63)) == 1 else None)
    )
    is_6seat_sp = (int(meta.get("fc_mask", 63)) == 63)
    with tempfile.NamedTemporaryFile(dir="/dev/shm" if os.path.isdir("/dev/shm") else None, suffix=".fct1") as tf:
        tf.write(fct1_bytes)
        tf.flush()
        # Wave A Speedup #4 + P0-3 + P1-2 Fix:
        #   - State-triggered high-leverage micro retention + split caps (512 unit / 256 sw)
        #   - Cap 6-seat self-play to 2 recorded seats (winner/rank-1 + 1 random rival) so Fair Prince + Boss >= 55%!
        compact = cpp_fct1_to_rl_trajectory(
            tf.name,
            policy_lag=lag,
            allow_truncated=True,
            external_rank_by_seat=ext_rk_map,
            external_won_by_seat=ext_won_map,
            external_vts_by_seat=ext_vts_map,
            external_alive_by_seat=ext_alive_map,
            subsample_routine_prob=0.15,
            max_routine_micro=512,
            max_routine_sw=256,
            max_seats_to_keep=2 if is_6seat_sp else None,
            subsample_seed=int(seed_int),
        )

    n_keep = int(compact["domain_id"].shape[0])
    if n_keep < 4:
        return None
    compact["ep_policy_version"] = int(meta.get("policy_version", 0))
    compact["is_full_game"] = bool(meta.get("is_full_game", True))
    compact["sample_temp"] = np.full((n_keep,), max(0.05, float(ep_temp)), dtype=np.float32)
    return meta, compact


def parse_summary_csv_stats(summary_path: Path, seat: int = 0) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "summary_valid": False,
        "final_turn": 0,
        "t100_cities": 0,
        "t100_workers": 0,
        "t200_sci": 0,
        "t150_alive": True,
        "final_alive": False,
        "final_cities": 0,
        "final_pop": 0,
        "final_sci": 0,
        "final_techs": 0,
        "final_score": 0,
        "bankrupt_turns": 0,
        "first_bankrupt_turn": None,
        "min_gpt": 0.0,
        "unhappy_turns": 0,
        "apollo_done": False,
        "ss_parts_added": 0,
        "won": False,
        "seat0_rank": 6,
    }
    if not summary_path.exists():
        return out
    try:
        rows_by_turn: Dict[int, List[Dict[str, str]]] = {}
        min_gpt: Optional[float] = None
        saw_t150 = False
        with open(summary_path, "r", encoding="utf-8", errors="replace") as fp:
            reader = csv.DictReader(fp)
            for row in reader:
                t = int(float(row.get("turn", 0) or 0))
                rows_by_turn.setdefault(t, []).append(row)
                p = int(float(row.get("player", row.get("seat", -1)) or -1))
                if p == seat:
                    c = int(float(row.get("cities", 0) or 0))
                    w = int(float(row.get("workers", 0) or 0))
                    sci = int(float(row.get("science", 0) or 0))
                    techs = int(float(row.get("techs", 0) or 0))
                    pop = int(float(row.get("pop", row.get("population", 0)) or 0))
                    sc = int(float(row.get("score", 0) or 0))
                    al_raw = row.get("alive", None)
                    is_alive = (c > 0) and (al_raw in (None, "") or int(float(al_raw)) == 1)

                    if is_alive:
                        gpt_raw = row.get("gold_per_turn", row.get("gpt", row.get("net_gpt", "")))
                        if gpt_raw not in (None, ""):
                            gpt = float(gpt_raw)
                            min_gpt = gpt if min_gpt is None else min(min_gpt, gpt)
                            tr_raw = row.get("gold", row.get("treasury", ""))
                            if tr_raw not in (None, ""):
                                treas = float(tr_raw)
                                is_bk = (treas <= 0.0 and gpt < 0.0) or (gpt <= -5.0 and treas < 50.0)
                            else:
                                is_bk = (gpt <= -5.0)
                            if is_bk:
                                out["bankrupt_turns"] += 1
                                if out["first_bankrupt_turn"] is None:
                                    out["first_bankrupt_turn"] = t
                        hap_raw = row.get("happiness", "")
                        if hap_raw not in (None, "") and float(hap_raw) < 0.0:
                            out["unhappy_turns"] += 1

                    if row.get("apollo_done") not in (None, ""):
                        if str(row.get("apollo_done")).strip().lower() in ("1", "true", "yes"):
                            out["apollo_done"] = True
                    if row.get("ss_parts_added") not in (None, ""):
                        out["ss_parts_added"] = max(out["ss_parts_added"], int(float(row["ss_parts_added"])))

                    if t <= 100:
                        out["t100_cities"] = c
                        out["t100_workers"] = w
                    if t <= 150:
                        out["t150_alive"] = is_alive
                        saw_t150 = True
                    if t <= 200:
                        out["t200_sci"] = sci
                    if t >= out["final_turn"]:
                        out["final_turn"] = t
                        out["final_alive"] = is_alive
                        out["final_cities"] = c
                        out["final_pop"] = pop
                        out["final_sci"] = sci
                        out["final_techs"] = techs
                        out["final_score"] = sc
                        vflag = str(row.get("winner", row.get("won", ""))).strip().lower()
                        if vflag in ("1", "true", "yes"):
                            out["won"] = True
        if min_gpt is not None:
            out["min_gpt"] = round(min_gpt, 2)
        if not saw_t150:
            out["t150_alive"] = bool(out["final_alive"])
        if rows_by_turn:
            last_t = max(rows_by_turn.keys())
            last_rows = rows_by_turn[last_t]
            if len(last_rows) >= 2:
                # P0-6 Fix: Use unified canonical Zero-Wonder Real-Empire VTS share ranker!
                def _fv(r: Dict[str, str], *keys: str) -> float:
                    for k in keys:
                        if k in r and r[k] not in (None, ""):
                            try:
                                return float(r[k])
                            except Exception:
                                pass
                    return 0.0

                tot_sci = max(1e-6, sum(max(0.0, _fv(r, "science")) for r in last_rows))
                tot_cit = max(1e-6, sum(max(0.0, _fv(r, "cities")) for r in last_rows))
                tot_mil = max(1e-6, sum(max(0.0, _fv(r, "military_might", "might")) for r in last_rows))
                tot_prd = max(1e-6, sum(max(0.0, _fv(r, "production")) for r in last_rows))
                tot_pop = max(1e-6, sum(max(0.0, _fv(r, "population", "pop")) for r in last_rows))
                tot_tec = max(1e-6, sum(max(0.0, _fv(r, "techs")) for r in last_rows))

                vts_entries: List[Tuple[float, int]] = []
                for r in last_rows:
                    pid = int(_fv(r, "player", "seat"))
                    c_i = max(0.0, _fv(r, "cities"))
                    al_raw = r.get("alive", None)
                    is_alive = (c_i > 0.0) and (al_raw in (None, "") or int(float(al_raw)) == 1)
                    if not is_alive:
                        vts_val = -1.0
                    else:
                        vts_val = (
                            0.24 * (max(0.0, _fv(r, "science")) / tot_sci)
                            + 0.18 * (c_i / tot_cit)
                            + 0.18 * (max(0.0, _fv(r, "military_might", "might")) / tot_mil)
                            + 0.15 * (max(0.0, _fv(r, "production")) / tot_prd)
                            + 0.15 * (max(0.0, _fv(r, "population", "pop")) / tot_pop)
                            + 0.10 * (max(0.0, _fv(r, "techs")) / tot_tec)
                        )
                    vts_entries.append((vts_val, pid))
                vts_entries.sort(reverse=True)
                vts_ranks: Dict[int, int] = {}
                vts_vals: Dict[int, float] = {}
                alive_map: Dict[int, bool] = {}
                for rk, (vv, pid) in enumerate(vts_entries, start=1):
                    eff_rk = 6 if vv < 0.0 else rk
                    vts_ranks[pid] = eff_rk
                    vts_vals[pid] = round(max(0.0, vv), 4)
                    alive_map[pid] = (vv >= 0.0)
                    if pid == seat:
                        out["seat0_rank"] = eff_rk
                        out["seat0_vts"] = vts_vals[pid]
                out["all_seat_ranks"] = vts_ranks
                out["all_seat_vts"] = vts_vals
                out["all_seat_alive"] = alive_map
                out["summary_valid"] = True
    except Exception:
        pass
    return out


def extract_space_funnel_from_compact(compact: Mapping[str, Any], seat: int = 0) -> Dict[str, Any]:
    """Zero-extra-sim-cost Space-closing funnel extractor from an already-decoded trajectory dict."""
    out: Dict[str, Any] = {
        "rocketry_turn": None,
        "apollo_offered": 0,
        "apollo_picked": 0,
        "apollo_done": False,
        "apollo_done_turn": None,
        "ss_parts_offered": 0,
        "ss_parts_picked": 0,
        "ss_parts_added": 0,
    }
    try:
        import numpy as np

        sub_id = np.asarray(compact.get("sub_id", ()), dtype=np.int64)
        if sub_id.size == 0:
            return out
        seats = np.asarray(compact.get("seats", np.zeros_like(sub_id)), dtype=np.int64)
        seat_mask = (seats == int(seat))
        if not bool(np.any(seat_mask)):
            # 6-seat self-play may have kept 2 non-zero seats; inspect first kept seat if seat 0 wasn't kept
            seat_mask = (seats == int(seats[0]))

        turns = np.asarray(compact.get("turns", np.zeros_like(sub_id)), dtype=np.int64)
        cand_verb = np.asarray(compact.get("cand_verb"))
        cand_feat = np.asarray(compact.get("cand_feat"))
        cand_mask = np.asarray(compact.get("cand_mask"), dtype=bool)
        act_idx = np.asarray(compact.get("action_idx"), dtype=np.int64)

        # SUB_CITY_PRODUCTION == 1: Rocketry (Apollo offered), Apollo picked, Apollo done (SS offered), SS picked
        prod_idx = np.flatnonzero(seat_mask & (sub_id == 1))
        if prod_idx.size > 0 and cand_feat.ndim == 3 and cand_feat.shape[2] > 12:
            pv = cand_verb[prod_idx]
            pf12 = cand_feat[prod_idx, :, 12]
            pm = cand_mask[prod_idx]
            pa = act_idx[prod_idx]
            pt = turns[prod_idx]

            ap_cand = pm & (pv == 6) & (pf12 > 0.75)
            ap_rows = np.any(ap_cand, axis=1)
            if bool(np.any(ap_rows)):
                out["apollo_offered"] = int(np.sum(ap_rows))
                out["rocketry_turn"] = int(np.min(pt[ap_rows]))
                valid_pa = np.clip(pa, 0, pv.shape[1] - 1)
                row_ar = np.arange(prod_idx.size)
                out["apollo_picked"] = int(np.sum(ap_cand[row_ar, valid_pa]))

            ss_cand = pm & (pv == 4) & (pf12 > 0.75)
            ss_rows = np.any(ss_cand, axis=1)
            if bool(np.any(ss_rows)):
                out["apollo_done"] = True
                out["apollo_done_turn"] = int(np.min(pt[ss_rows]))
                out["ss_parts_offered"] = int(np.sum(ss_rows))
                valid_pa = np.clip(pa, 0, pv.shape[1] - 1)
                row_ar = np.arange(prod_idx.size)
                out["ss_parts_picked"] = int(np.sum(ss_cand[row_ar, valid_pa]))

        # SUB_GREAT_PERSON == 14: GP_SPACESHIP consumes an SS part into the spaceship (0..6)
        gp_idx = np.flatnonzero(seat_mask & (sub_id == 14))
        if gp_idx.size > 0 and cand_feat.ndim == 3 and cand_feat.shape[2] > 12:
            pa = np.clip(act_idx[gp_idx], 0, cand_feat.shape[1] - 1)
            chosen_f = cand_feat[gp_idx, pa, :]
            added_mask = (chosen_f[:, 12] > 0.75) & (chosen_f[:, 0] >= 3.5) & (chosen_f[:, 2] >= 2.5)
            n_added = int(np.sum(added_mask))
            if n_added > 0:
                out["ss_parts_added"] = min(6, n_added)
                out["apollo_done"] = True
    except Exception:
        pass
    return out


def classify_episode_loss_cause(ep: Mapping[str, Any]) -> str:
    """Deterministic loss-cause classification matching `scripts/fc_eval.py`."""
    if bool(ep.get("off_win", False)):
        return "win"
    end_turn = int(ep.get("final_turn", 0) or 0)
    final_cities = int(ep.get("final_cities", 0) or 0)
    final_alive = bool(ep.get("final_alive", final_cities > 0))
    t150_alive = bool(ep.get("t150_alive", end_turn > 150 or final_alive))
    if (not final_alive or final_cities <= 0) and (end_turn <= 150 or not t150_alive):
        return "early_cap_fall"
    if (not final_alive) or final_cities <= 0:
        return "military_collapse"
    bk_turns = int(ep.get("bankrupt_turns", 0) or 0)
    min_gpt = float(ep.get("min_gpt", 0.0) or 0.0)
    if bk_turns >= 25 or (min_gpt <= -20.0 and bk_turns >= 15):
        return "economy_bankruptcy"
    if (not bool(ep.get("ss_launched", False))) and (
        ep.get("rocketry_turn") is not None
        or bool(ep.get("apollo_done", False))
        or int(ep.get("ss_parts_offered", 0) or 0) > 0
        or int(ep.get("final_techs", 0) or 0) >= 65
    ):
        return "space_stall"
    t200_sci = int(ep.get("t200_sci", 0) or 0)
    final_techs = int(ep.get("final_techs", 0) or 0)
    rk = int(ep.get("seat0_rank", 6) or 6)
    if (t200_sci > 0 and t200_sci < 120) or (final_techs > 0 and final_techs < 50) or (
        t200_sci == 0 and final_techs == 0 and rk >= 4
    ):
        return "tech_lag"
    vtype = str(ep.get("victory_type", "CUTOFF")).upper()
    if bool(ep.get("official_end", False)) and vtype not in ("TIME", "CUTOFF", "HARNESS_CUTOFF"):
        return "rival_victory"
    return "time_loss"


# ============================================================================
# PURE-STDLIB MULTI-THREADED ACTOR FLEET (`--mode actor`, ZERO torch/numpy!)
# ============================================================================
class ProductionActorFleet:
    def __init__(
        self,
        learner_url: str,
        *,
        binary: str,
        db_path: str,
        lua_root: str,
        m13_dir: str = "",
        shm_dir: str = "/dev/shm/fc_rl_actor",
        workers: int = 96,
        timeout_s: int = 420,
    ) -> None:
        self.learner_url = learner_url.rstrip("/")
        self.binary = binary
        self.db_path = db_path
        self.lua_root = Path(lua_root) if lua_root else None
        self.m13_dir = Path(m13_dir) if m13_dir else None
        self.shm_dir = Path(shm_dir)
        self.cache_dir = self.shm_dir / "cache"
        self.workers = max(1, int(workers))
        self.timeout_s = max(60, int(timeout_s))
        self._stop = threading.Event()
        self._cache_lock = threading.Lock()
        self._stats_lock = threading.Lock()
        self._completed = 0
        self._submitted = 0
        self._failed = 0
        self._t0 = time.monotonic()

        self._lua_flags: List[str] = []
        if self.lua_root and self.lua_root.exists():
            found = False
            for sub in ("1-base", "2-expansion1", "3-expansion2", "4-maps", "5-community-patch"):
                sd = self.lua_root / sub
                if sd.is_dir():
                    self._lua_flags.extend(["--scripts", str(sd)])
                    found = True
            if not found:
                self._lua_flags.extend(["--scripts", str(self.lua_root)])

        self._m13_env: Dict[str, str] = {}
        if self.m13_dir and self.m13_dir.is_dir():
            specs = (
                ("CIV5_NN_WEIGHTS", "CIV5_NN_MODE", ("policy_major_ema.cvnn", "policy_v3.cvnn")),
                ("CIV5_TACTICAL_NN_WEIGHTS", "CIV5_TACTICAL_NN_MODE", ("policy_tactical_ema.cvnn", "policy_tactical.cvnn")),
                ("CIV5_DIPLO_NN_WEIGHTS", "CIV5_DIPLO_NN_MODE", ("policy_diplo_ema.cvnn", "policy_diplo.cvnn")),
                ("CIV5_CIVICS_NN_WEIGHTS", "CIV5_CIVICS_NN_MODE", ("policy_civics_ema.cvnn", "policy_civics.cvnn")),
            )
            for w_env, m_env, cands in specs:
                for fn in cands:
                    p = self.m13_dir / fn
                    if p.is_file():
                        self._m13_env[w_env] = str(p.resolve())
                        self._m13_env[m_env] = "greedy"
                        break

    def _fetch_specs(self, n: int) -> Tuple[int, List[Dict[str, Any]]]:
        url = f"{self.learner_url}/match_spec_batch?n={max(1, min(64, n))}"
        try:
            with urllib.request.urlopen(url, timeout=15.0) as resp:
                obj = json.loads(resp.read().decode("utf-8"))
                return int(resp.status), list(obj.get("specs", []))
        except urllib.error.HTTPError as exc:
            return int(exc.code), []
        except Exception:
            return -1, []

    def _ensure_policy(self, policy_id: str, sha256: str = "") -> Optional[Path]:
        if not policy_id or policy_id in ("cp_ai", "off", "m13"):
            return None
        short = sha256[:12] if sha256 else "latest"
        dest = self.cache_dir / f"{policy_id}_{short}.cvfc"
        if dest.is_file():
            return dest
        with self._cache_lock:
            if dest.is_file():
                return dest
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            url = f"{self.learner_url}/policy/fc/{policy_id}"
            try:
                with urllib.request.urlopen(url, timeout=30.0) as resp:
                    raw = resp.read()
                if sha256 and hashlib.sha256(raw).hexdigest() != sha256:
                    return None
                tmp = dest.with_suffix(f".{threading.get_ident()}.tmp")
                tmp.write_bytes(raw)
                os.replace(tmp, dest)
                # Keep cache dir lean (keep newest 16 policy files)
                try:
                    files = sorted(self.cache_dir.glob("*.cvfc"), key=lambda p: p.stat().st_mtime, reverse=True)
                    for old in files[16:]:
                        old.unlink(missing_ok=True)
                except Exception:
                    pass
                return dest
            except Exception:
                return None

    def _ensure_save(self, save_id: str, sha256: str = "") -> Optional[Path]:
        if not save_id:
            return None
        short = sha256[:12] if sha256 else "latest"
        sdir = self.cache_dir / "saves"
        dest = sdir / f"{save_id}_{short}.Civ5Save"
        if dest.is_file() and dest.stat().st_size > 10000:
            return dest
        with self._cache_lock:
            if dest.is_file() and dest.stat().st_size > 10000:
                return dest
            sdir.mkdir(parents=True, exist_ok=True)
            url = f"{self.learner_url}/save/{save_id}"
            try:
                with urllib.request.urlopen(url, timeout=45.0) as resp:
                    gz_data = resp.read()
                raw_data = gzip.decompress(gz_data)
                if sha256 and hashlib.sha256(raw_data).hexdigest() != sha256:
                    return None
                tmp = sdir / f".{save_id}_{os.getpid()}_{threading.get_ident()}.tmp"
                tmp.write_bytes(raw_data)
                os.replace(tmp, dest)
                return dest
            except Exception:
                return None

    def _submit(self, payload: bytes) -> int:
        url = f"{self.learner_url}/submit_episode"
        for delay in (0.3, 1.0, 2.5, 0.0):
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
                with urllib.request.urlopen(req, timeout=30.0) as resp:
                    resp.read()
                    return int(resp.status)
            except urllib.error.HTTPError as exc:
                if exc.code == 410:
                    return 410
                if exc.code != 503 or delay <= 0.0:
                    return int(exc.code)
            except Exception:
                if delay <= 0.0:
                    return -1
            if delay > 0.0:
                time.sleep(delay)
        return -1

    def _run_one_match(self, spec: Dict[str, Any]) -> None:
        mid = str(spec.get("match_id", "m"))
        gdir = self.shm_dir / f"g_{mid}_{os.getpid()}_{threading.get_ident()}"
        try:
            pol_path = self._ensure_policy(str(spec.get("policy_id", "")), str(spec.get("policy_sha256", "")))
            if pol_path is None:
                with self._stats_lock:
                    self._failed += 1
                return
            gdir.mkdir(parents=True, exist_ok=True)
            fct1_path = gdir / "traj.fct1"
            summary_path = gdir / "summary.csv"
            local_db = gdir / "equal.db"
            shm_base_db = self.shm_dir / "_base_equal.db"
            src_db = shm_base_db if shm_base_db.is_file() else Path(self.db_path)
            shutil.copyfile(src_db, local_db)

            cmd = [
                self.binary,
                "--db", str(local_db),
                "--text-db", "",
                "--logs", "",
                *self._lua_flags,
                "--map", str(spec.get("map", "Pangaea.lua")),
                "--size", str(spec.get("size", "WORLDSIZE_SMALL")),
                "--speed", str(spec.get("speed", "GAMESPEED_QUICK")),
                "--handicap", "HANDICAP_PRINCE",
                "--players", str(int(spec.get("players", 6))),
                "--turns", str(int(spec.get("turns", 240))),
                "--seed", str(int(spec.get("seed", 1))),
                "--summary", str(summary_path),
            ]
            if spec.get("era"):
                cmd.extend(["--era", str(spec["era"])])
            if spec.get("load_save_id"):
                save_path = self._ensure_save(str(spec["load_save_id"]), str(spec.get("load_save_sha", "")))
                if save_path is None:
                    with self._stats_lock:
                        self._failed += 1
                    return
                cmd.extend(["--load-save", str(save_path), "--reseed"])
            elif spec.get("load_save"):
                cmd.extend(["--load-save", str(spec["load_save"]), "--reseed"])

            env = {k: v for k, v in os.environ.items() if not k.startswith("CIV5_")}
            env.setdefault("MIMALLOC_ALLOW_LARGE_OS_PAGES", "1")
            env.setdefault("MIMALLOC_PURGE_DELAY", "-1")
            fc_mask = int(spec.get("fc_mask", 63))
            env["CIV5_FULL_CONTROL_MASK"] = str(fc_mask)
            env["CIV5_FC_WEIGHTS"] = str(pol_path)
            env["CIV5_FC_FEAT_SCHEMA"] = "2"
            env["CIV5_FC_FCT1_PATH"] = str(fct1_path)
            env["CIV5_FC_TEMP"] = f"{float(spec.get('temp', 1.0)):.3f}"
            # P0 Fix (v22 Spend Gate): set unique per-match 64-bit CIV5_FC_SEED so save-fork rollouts
            # (and Turn-0 openers) NEVER collapse into deterministic clones sharing default 0x5EEDFC01ULL!
            _fc_seed_bytes = hashlib.blake2b(
                f"{spec.get('match_id', '')}:{spec.get('seed', 1)}".encode("utf-8"),
                digest_size=8,
            ).digest()
            env["CIV5_FC_SEED"] = str(int.from_bytes(_fc_seed_bytes, "little"))
            meps = float(spec.get("macro_eps", 0.0) or 0.0)
            if meps > 0.0:
                env["CIV5_FC_MACRO_EPS"] = f"{meps:.4f}"
            audit_path = gdir / "audit.json"
            env["CIV5_FC_AUDIT_PATH"] = str(audit_path)

            opp_kind = str(spec.get("opponent_kind", "self_play"))
            opp_h = str(spec.get("opponent_handicap", "HANDICAP_PRINCE"))
            opp_pct = int(spec.get("opponent_handicap_pct", 100))
            opp_pid = str(spec.get("opp_policy_id", ""))
            opp_psha = str(spec.get("opp_policy_sha256", ""))
            if opp_kind == "league_pfsp" and opp_pid:
                opp_path = self._ensure_policy(opp_pid, opp_psha)
                if opp_path is None:
                    with self._stats_lock:
                        self._failed += 1
                    return
                env["CIV5_FC_OPP_WEIGHTS"] = str(opp_path)
                env["CIV5_FC_RECORD_SEAT0_ONLY"] = "1"
                env["CIV5_NN_MASK"] = "0"
            elif opp_kind == "m13" and self._m13_env:
                opp_mask = 63 ^ fc_mask
                env["CIV5_NN_MASK"] = str(opp_mask)
                env.update(self._m13_env)
                for m_var in ("CIV5_TACTICAL_NN_MASK", "CIV5_DIPLO_NN_MASK", "CIV5_CIVICS_NN_MASK"):
                    env[m_var] = str(opp_mask)
            elif opp_h != "HANDICAP_PRINCE" and opp_pct > 0:
                # Omit CIV5_NN_MASK and set CIV5_VARIANT_MASK=fc_mask so handicap_eval.diff
                # keeps our FC seat on strict HANDICAP_PRINCE while rivals get true King..Deity!
                env["CIV5_VARIANT_MASK"] = str(fc_mask)
                env["CIV5_NN_OPPONENT_HANDICAP"] = opp_h
                env["CIV5_NN_OPPONENT_HANDICAP_PCT"] = str(opp_pct)
            else:
                env["CIV5_NN_MASK"] = "0"

            t0 = time.monotonic()
            proc = subprocess.run(
                cmd,
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=self.timeout_s,
                check=False,
            )
            elapsed = time.monotonic() - t0

            if proc.returncode != 0 or not fct1_path.is_file() or fct1_path.stat().st_size < 64:
                with self._stats_lock:
                    self._failed += 1
                return

            stats = parse_summary_csv_stats(summary_path, seat=0)
            audit_info: Dict[str, Any] = {}
            if audit_path.is_file():
                try:
                    audit_info = json.loads(audit_path.read_text(encoding="utf-8", errors="replace"))
                except Exception:
                    audit_info = {}
            meta = {
                "match_id": mid,
                "worker_host": os.uname().nodename,
                "policy_version": int(spec.get("policy_version", 0)),
                "policy_id": str(spec.get("policy_id", "")),
                "opp_policy_id": opp_pid,
                "fc_mask": fc_mask,
                "opponent_kind": opp_kind,
                "rung_name": str(spec.get("rung_name", "fair_prince")),
                "opponent_handicap": opp_h,
                "opponent_handicap_pct": opp_pct,
                "map": str(spec.get("map", "Pangaea.lua")),
                "seed": int(spec.get("seed", 1)),
                "turns": int(spec.get("turns", 220)),
                "era": str(spec.get("era", "")),
                "is_save_fork": bool(spec.get("is_save_fork", False)),
                "fork_turn": int(spec.get("fork_turn", 0)),
                "temp": float(spec.get("temp", 1.0)),
                "is_full_game": bool(spec.get("is_full_game", False)),
                "elapsed_s": round(elapsed, 2),
                "stats": stats,
                "audit": audit_info,
            }
            payload = pack_episode_envelope(meta, fct1_path.read_bytes())
            code = self._submit(payload)
            if code == 410:
                self._stop.set()
                return
            with self._stats_lock:
                self._completed += 1
                if code == 200:
                    self._submitted += 1
                else:
                    self._failed += 1
                c = self._completed
                if c % 25 == 0:
                    rate = c / max(1e-3, time.monotonic() - self._t0)
                    _log(
                        "actor",
                        f"done={c} submitted={self._submitted} failed={self._failed} "
                        f"rate={rate*60:.1f} games/min last={elapsed:.1f}s rung={meta['rung_name']} "
                        f"fc_mask={fc_mask} t100_c={stats['t100_cities']} rk={stats['seat0_rank']} won={stats['won']}",
                    )
        except Exception:
            with self._stats_lock:
                self._failed += 1
        finally:
            shutil.rmtree(gdir, ignore_errors=True)

    def run_forever(self) -> None:
        self.shm_dir.mkdir(parents=True, exist_ok=True)
        # Wave A Worker Freebie: stage equal.db once in /dev/shm RAM so 120 workers copy RAM->RAM!
        shm_base_db = self.shm_dir / "_base_equal.db"
        try:
            shutil.copyfile(self.db_path, shm_base_db)
        except Exception:
            pass
        _log("actor", f"starting workers={self.workers} -> {self.learner_url} bin={self.binary}")
        # Bug #4 Fix: Just-in-time spec fetching (NO 2*workers stale prefetch queue -> zero 404 churn!).
        q_cap = max(4, min(16, self.workers // 4))
        q_low = max(2, min(8, self.workers // 8))
        spec_q: queue.Queue[Dict[str, Any]] = queue.Queue(maxsize=q_cap)

        def _worker_loop() -> None:
            while not self._stop.is_set():
                try:
                    sp = spec_q.get(timeout=0.5)
                except queue.Empty:
                    continue
                self._run_one_match(sp)

        threads = [threading.Thread(target=_worker_loop, daemon=True) for _ in range(self.workers)]
        for th in threads:
            th.start()

        try:
            while not self._stop.is_set():
                if spec_q.qsize() < q_low:
                    want = min(16, max(4, q_cap - spec_q.qsize()))
                    code, specs = self._fetch_specs(want)
                    if code == 410:
                        _log("actor", "learner signaled 410 Gone; exiting cleanly.")
                        self._stop.set()
                        break
                    if code == 200 and specs:
                        for sp in specs:
                            if self._stop.is_set():
                                break
                            spec_q.put(sp)
                    else:
                        time.sleep(1.0)
                else:
                    time.sleep(0.2)
        finally:
            self._stop.set()
            deadline = time.monotonic() + 5.0
            for th in threads:
                rem = max(0.01, deadline - time.monotonic())
                th.join(timeout=rem)
            _log("actor", f"stopped: completed={self._completed} submitted={self._submitted} failed={self._failed}")


# ============================================================================
# PRODUCTION ASYNC LEARNER (`--mode learner`, runs on A100)
# ============================================================================
def run_production_learner(args: argparse.Namespace) -> int:
    import numpy as np
    import torch

    from civ_ai.civ5.models.pure_civformer import (
        DeepSetsPoolNet,
        PureCivFormer,
        export_cvfc_binary,
        load_cvfc_binary,
    )
    from civ_ai.civ5.training.fc_rl_learner import (
        DIFFICULTY_LADDER,
        FullControlLearnerConfig,
        FullControlRLLearner,
    )
    from civ_ai.civ5.training.fc_rl_ops import (
        subsample_trajectory_micro,
    )
    from civ_ai.civ5.training.fct1_stream_reader import cpp_fct1_to_rl_trajectory

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    work_dir = Path(args.work_dir)
    policy_dir = work_dir / "policies"
    ckpt_dir = work_dir / "checkpoints"
    work_dir.mkdir(parents=True, exist_ok=True)
    policy_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # 1. Build & optionally initialize model from P1 BC checkpoint
    arch = args.arch
    arch_kwargs = {
        "d_model": args.d_model,
        "n_heads": args.n_heads,
        "world_layers": args.world_layers,
        "action_layers": args.action_layers,
        "d_ffn": args.d_ffn,
        "d_mem": args.d_mem,
    }
    bc_state = None
    cvfc_loaded_model = None
    if args.init_ckpt:
        if not Path(args.init_ckpt).is_file():
            raise FileNotFoundError(f"--init-ckpt specified but file does not exist: {args.init_ckpt}")
        if str(args.init_ckpt).endswith(".cvfc"):
            cvfc_loaded_model = load_cvfc_binary(args.init_ckpt, device="cpu")
            _log("learner", f"loaded CVFC init binary {args.init_ckpt} arch={type(cvfc_loaded_model).__name__}")
        else:
            ckpt = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
            if isinstance(ckpt, dict) and "arch_kwargs" in ckpt:
                ak = ckpt["arch_kwargs"]
                arch = ak.get("arch", arch)
                arch_kwargs.update({k: ak[k] for k in arch_kwargs if k in ak})
                bc_state = ckpt["state_dict"]
            elif isinstance(ckpt, dict) and "state_dict" in ckpt:
                bc_state = ckpt["state_dict"]
            else:
                bc_state = ckpt
            _log("learner", f"loaded BC init checkpoint {args.init_ckpt} arch={arch} kwargs={arch_kwargs}")

    def _make_model() -> torch.nn.Module:
        if arch == "pure_civformer":
            return PureCivFormer(
                d_model=arch_kwargs["d_model"],
                n_heads=arch_kwargs["n_heads"],
                world_layers=arch_kwargs["world_layers"],
                action_layers=arch_kwargs["action_layers"],
                d_ffn_world=arch_kwargs["d_ffn"],
                d_ffn_action=arch_kwargs["d_ffn"],
                d_mem=arch_kwargs["d_mem"],
            )
        ds_ffn = 456 if (arch_kwargs["d_model"] == 128 and arch_kwargs["world_layers"] == 6 and arch_kwargs["d_ffn"] == 384) else arch_kwargs["d_ffn"]
        return DeepSetsPoolNet(
            d_model=arch_kwargs["d_model"],
            world_layers=arch_kwargs["world_layers"],
            action_layers=arch_kwargs["action_layers"],
            d_ffn_world=ds_ffn,
            d_ffn_action=ds_ffn,
            d_mem=arch_kwargs["d_mem"],
        )

    if cvfc_loaded_model is not None:
        model = cvfc_loaded_model
    else:
        model = _make_model()
        if bc_state is not None:
            model.load_state_dict(bc_state, strict=True)

    # V18 FEAT_SCHEMA_V2 Warm-Start Adapter:
    # Cleanly re-init changed cand_fc1 input columns [0..5] (pure raw facts replacing legacy val/urgency/riskPen)
    # and zero-init TOK_CIV_TRAIT (world_type_emb[11]) while preserving 100% of world_blocks, world_pma, mem_gru,
    # action_blocks, verb_emb, and unchanged cand_fc1 columns [6..15]!
    if bool(getattr(args, "reinit_cand_fc1_v2", False)):
        with torch.no_grad():
            if hasattr(model, "cand_fc1") and isinstance(model.cand_fc1, torch.nn.Linear):
                torch.nn.init.normal_(model.cand_fc1.weight[:, :6], mean=0.0, std=0.04)
                _log("learner", "re-initialized cand_fc1.weight[:, :6] (std=0.04) for FEAT_SCHEMA_V2")
            if hasattr(model, "world_type_emb") and isinstance(model.world_type_emb, torch.nn.Embedding):
                if model.world_type_emb.weight.shape[0] > 11:
                    model.world_type_emb.weight[11].zero_()
                    _log("learner", "zero-initialized world_type_emb.weight[11] for TOK_CIV_TRAIT")

    cfg = FullControlLearnerConfig(
        arch=arch,
        phase=args.phase,
        device=args.device,
        batch_size=args.batch_size,
        ppo_epochs=args.ppo_epochs,
        trajs_per_update=args.trajs_per_update,
        warmup_updates=args.warmup_updates,
        warmup_ev_shape_gate=args.warmup_ev_shape_gate,
        max_policy_lag=args.max_policy_lag,
        lr_actor=args.lr_actor,
        lr_critic=args.lr_critic,
        ema_start_upd=int(args.ema_start_upd) if args.ema_start_upd > 0 else (1 if args.phase == "P4" else 75),
        kl_ema_coef=0.010,
        alpha_adv=float(args.alpha_adv),
        work_dir=str(work_dir),
        torch_compile=False,
    )
    learner = FullControlRLLearner(model=model, config=cfg)
    if args.phase == "P4":
        # Release static BC anchor immediately in P4 so the moving R-NaD EMA magnet
        # governs trust-region smoothly without pulling back to old init weights.
        learner.anchors.bc_anchor = None

    # Atomic CVFC publisher + in-memory policy bytes cache (zero disk I/O for 14 workers!)
    telemetry_dir = work_dir / "telemetry"
    telemetry_dir.mkdir(parents=True, exist_ok=True)
    ep_telemetry_path = telemetry_dir / "metrics_episodes.jsonl"
    fleet_telemetry_path = telemetry_dir / "metrics_fleet.jsonl"
    telemetry_io_lock = threading.Lock()
    policy_bytes_cache: Dict[str, bytes] = {}
    ckpt_save_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)

    state_lock = threading.Lock()
    shared_state: Dict[str, Any] = {
        "policy_id": "fc_u000000",
        "policy_version": 0,
        "policy_sha256": "",
        "rung_idx": int(args.start_rung),
        "match_counter": 0,
        "episodes_received": 0,
        "episodes_decoded": 0,
        "decode_errors": 0,
        "http_503_count": 0,
        "dec_evicted": 0,
        "updates_since_publish": 0,
        "done": False,
        "recent_lags": deque(maxlen=256),
        "worker_last_seen": {},
        "worker_ep_counts": {},
        "worker_sim_s": {},
        "rung_wins": deque(maxlen=80),
        "rung_rank1": deque(maxlen=80),
        "rung_t100_cities": deque(maxlen=80),
        "rung_off_wins": deque(maxlen=80),
        "rung_nt_wins": deque(maxlen=80),
        "fair_off_wins": deque(maxlen=60),
        "deity_wins": deque(maxlen=80),
        "deity_rank1": deque(maxlen=80),
        "m13_wins": deque(maxlen=80),
        # Per-Seat Historical PFSP League Self-Play state:
        "league_pool": [],          # list of (pid, sha256) historical snapshots
        "league_opp_wins": {},      # opp_pid -> deque(maxlen=40) of Seat-0 win/rank1 outcomes
        "league_h2h_wins": deque(maxlen=80),
    }

    def publish_cvfc(upd: int) -> Tuple[str, str]:
        pid = f"fc_u{upd:06d}"
        out_path = policy_dir / f"{pid}.cvfc"
        tmp_path = policy_dir / f".{pid}.tmp"
        export_cvfc_binary(learner.model, tmp_path)
        blob = tmp_path.read_bytes()
        os.replace(tmp_path, out_path)
        sha = hashlib.sha256(blob).hexdigest()
        league_every = max(1, int(getattr(args, "league_add_every", 10)))
        with state_lock:
            new_pver = 0 if upd == 0 else (shared_state["policy_version"] + 1)
            shared_state["policy_id"] = pid
            shared_state["policy_version"] = new_pver
            shared_state["policy_sha256"] = sha
            shared_state["updates_since_publish"] = 0
            policy_bytes_cache[pid] = blob
            # Snapshot into PFSP League Pool at upd==0 and every league_add_every updates (cap 32, preserve u0!)
            if upd == 0 or (upd % league_every == 0):
                pool = shared_state["league_pool"]
                if not any(p_id == pid for p_id, _ in pool):
                    pool.append((pid, sha))
                    if len(pool) > 32:
                        # Keep u0 anchor + thin oldest non-anchor snapshot
                        ev_pid, _ = pool.pop(1)
                        shared_state["league_opp_wins"].pop(ev_pid, None)
            protected_pids = {p_id for p_id, _ in shared_state["league_pool"]}
            protected_pids.add(pid)
            while len(policy_bytes_cache) > 96:
                evict_k = next((k for k in policy_bytes_cache if k not in protected_pids), None)
                if evict_k is None:
                    break
                policy_bytes_cache.pop(evict_k, None)
        # Bug #4 Fix: Keep latest 64 policy files AND never delete any active PFSP league snapshot!
        try:
            old_files = sorted(policy_dir.glob("fc_u*.cvfc"), key=lambda p: p.stat().st_mtime, reverse=True)
            for old in old_files[64:]:
                if old.stem not in protected_pids:
                    old.unlink(missing_ok=True)
        except Exception:
            pass
        return pid, sha

    publish_cvfc(0)

    # Optional v19 Saved-Position Practice bank (strictly disjoint seeds, within-stratum replacement)
    save_bank_dir = Path(args.save_fork_dir) if getattr(args, "save_fork_dir", "") else None
    save_bank_by_rung: Dict[str, List[Dict[str, Any]]] = {}
    save_bank_files: Dict[str, Path] = {}
    if save_bank_dir is not None and (save_bank_dir / "manifest.json").is_file():
        _mf = json.loads((save_bank_dir / "manifest.json").read_text(encoding="utf-8"))
        for _ent in _mf.get("entries", []):
            _fp = save_bank_dir / str(_ent["filename"])
            if _fp.is_file():
                save_bank_by_rung.setdefault(str(_ent["rung_name"]), []).append(_ent)
                save_bank_files[str(_ent["save_id"])] = _fp
        _log("learner", f"loaded save-fork bank {save_bank_dir}: {len(save_bank_files)} saves across { {k: len(v) for k, v in save_bank_by_rung.items()} }")

    # Dynamic match scheduler: fast 6-seat Full-Control self-play + progressive Deity ladder + frozen M13!
    maps_list = ["Pangaea.lua", "Continents.lua", "Archipelago.lua"]
    run_tag = f"r{int(time.time()) % 1000000:06d}p{int(args.port)}"
    spec_temp_by_mid: Dict[str, float] = {}

    def next_specs(n: int) -> List[Dict[str, Any]]:
        specs: List[Dict[str, Any]] = []
        with state_lock:
            pid = shared_state["policy_id"]
            pver = shared_state["policy_version"]
            psha = shared_state["policy_sha256"]
            r_idx = shared_state["rung_idx"]
            rung_name, opp_h, opp_pct = DIFFICULTY_LADDER[min(r_idx, len(DIFFICULTY_LADDER) - 1)]

            for _ in range(n):
                shared_state["match_counter"] += 1
                mc = shared_state["match_counter"]
                m_script = maps_list[mc % len(maps_list)]
                # Strictly disjoint from debug (100001..), dev (700001..710018), and sealed (900001..900036)
                seed = 1_500_000 + mc * 7 + (r_idx * 1_000_000)

                # Curriculum mix:
                # - Phase P4 League PFSP (Owner Directive #10 + Anti-Collusion v18_b):
                #   20% current 6-seat self-play + 30% PFSP historical opponents (CIV5_FC_OPP_WEIGHTS)
                #   + 10% aggressive battle-hardened neural exploiter (vs_m13, strict Prince!)
                #   + 24% Fair Prince CP + 16% standing Boss Ladder (<= 18% hard cap, DEITY:100 from u1!)
                slot = mc % 20
                opp_pid, opp_psha = "", ""
                if args.phase == "P4" and args.curriculum == "league_pfsp":
                    s100 = mc % 100
                    if s100 < 20:
                        opp_kind, fc_mask, h, pct, rlabel = "self_play", 63, "HANDICAP_PRINCE", 100, "self_play_6seat"
                    elif s100 < 30:
                        opp_kind, fc_mask, h, pct, rlabel = "m13", 1, "HANDICAP_PRINCE", 100, "vs_m13"
                    elif s100 < 60:
                        # PFSP historical opponent sampling weighted by (1 - win_rate)^2 + 0.08
                        pool = shared_state["league_pool"]
                        if pool:
                            weights = []
                            for p_id, _ in pool:
                                wq = shared_state["league_opp_wins"].get(p_id)
                                wr = (sum(wq) / len(wq)) if (wq and len(wq) >= 2) else 0.25
                                weights.append(((1.0 - wr) ** 2.0) + 0.08)
                            tot_w = sum(weights)
                            # Deterministic-hash-free fast weighted pick via PRNG seeded per match
                            u = ((mc * 2654435761) & 0xFFFFFFFF) / float(0x100000000) * tot_w
                            acc = 0.0
                            chosen = pool[-1]
                            for item, w in zip(pool, weights):
                                acc += w
                                if u <= acc:
                                    chosen = item
                                    break
                            opp_pid, opp_psha = chosen
                        opp_kind, fc_mask, h, pct, rlabel = "league_pfsp", 63, "HANDICAP_PRINCE", 100, "league_pfsp"
                    elif s100 < 84:
                        opp_kind, fc_mask, h, pct, rlabel = "cp", 1, "HANDICAP_PRINCE", 100, "fair_prince"
                    elif r_idx == 0:
                        if s100 < 88:
                            opp_kind, fc_mask, h, pct, rlabel = "cp", 1, "HANDICAP_KING", 100, "king_100"
                        elif s100 < 92:
                            opp_kind, fc_mask, h, pct, rlabel = "cp", 1, "HANDICAP_EMPEROR", 100, "emperor_100"
                        elif s100 < 96:
                            opp_kind, fc_mask, h, pct, rlabel = "cp", 1, "HANDICAP_IMMORTAL", 100, "immortal_100"
                        else:
                            opp_kind, fc_mask, h, pct, rlabel = "cp", 1, "HANDICAP_DEITY", 100, "deity_100"
                    else:
                        if s100 < 94:
                            opp_kind, fc_mask, h, pct, rlabel = "cp", 1, opp_h, opp_pct, rung_name
                        else:
                            opp_kind, fc_mask, h, pct, rlabel = "cp", 1, "HANDICAP_DEITY", 100, "deity_100"
                elif args.phase == "P4" and args.curriculum == "deity_direct":
                    # High-pressure Deity-Forge: 25% 6-seat self-play, 15% King, 20% Emperor, 20% Immortal, 20% 100% Deity
                    if slot < 5:
                        opp_kind, fc_mask, h, pct, rlabel = "self_play", 63, "HANDICAP_PRINCE", 100, "self_play_6seat"
                    elif slot < 8:
                        opp_kind, fc_mask, h, pct, rlabel = "cp", 1, "HANDICAP_KING", 100, "king_100"
                    elif slot < 12:
                        opp_kind, fc_mask, h, pct, rlabel = "cp", 1, "HANDICAP_EMPEROR", 100, "emperor_100"
                    elif slot < 16:
                        opp_kind, fc_mask, h, pct, rlabel = "cp", 1, "HANDICAP_IMMORTAL", 100, "immortal_100"
                    else:
                        opp_kind, fc_mask, h, pct, rlabel = "cp", 1, "HANDICAP_DEITY", 100, "deity_100"
                elif args.phase == "P4" and args.curriculum == "progressive_boss":
                    # Strict <=18% hard-exposure progressive boss-raid ladder (AGENTS.md Rule #4):
                    #   - 82% pure Prince: 35% 6-seat self-play (guaranteed +1.25 vs -1.00 win contrast!)
                    #     + 47% Fair Prince CP retention (locks in crushing Vanilla Prince!)
                    #   - 18% Hard Boss Ladder: explicit DEITY:100 standing rung from Update 1!
                    s100 = mc % 100
                    if r_idx == 0:
                        if s100 < 35:
                            opp_kind, fc_mask, h, pct, rlabel = "self_play", 63, "HANDICAP_PRINCE", 100, "self_play_6seat"
                        elif s100 < 82:
                            opp_kind, fc_mask, h, pct, rlabel = "cp", 1, "HANDICAP_PRINCE", 100, "fair_prince"
                        elif s100 < 88:
                            opp_kind, fc_mask, h, pct, rlabel = "cp", 1, "HANDICAP_KING", 100, "king_100"
                        elif s100 < 94:
                            opp_kind, fc_mask, h, pct, rlabel = "cp", 1, "HANDICAP_EMPEROR", 100, "emperor_100"
                        else:
                            opp_kind, fc_mask, h, pct, rlabel = "cp", 1, "HANDICAP_DEITY", 100, "deity_100"
                    else:
                        if s100 < 35:
                            opp_kind, fc_mask, h, pct, rlabel = "self_play", 63, "HANDICAP_PRINCE", 100, "self_play_6seat"
                        elif s100 < 82:
                            opp_kind, fc_mask, h, pct, rlabel = "cp", 1, "HANDICAP_PRINCE", 100, "fair_prince"
                        elif s100 < 94:
                            opp_kind, fc_mask, h, pct, rlabel = "cp", 1, opp_h, opp_pct, rung_name
                        else:
                            opp_kind, fc_mask, h, pct, rlabel = "cp", 1, "HANDICAP_DEITY", 100, "deity_100"
                elif args.phase == "P4" and args.curriculum == "progressive":
                    # Auto-promoting ZPD Progressive Ladder:
                    # 15% 6-seat self-play (~45% of trajs), 10% Fair Prince retention,
                    # 15% previous rung (when r_idx >= 2) for positive boss-win gradient signal,
                    # 60% (or 75% when r_idx < 2) current ladder rung!
                    if slot < 3:
                        opp_kind, fc_mask, h, pct, rlabel = "self_play", 63, "HANDICAP_PRINCE", 100, "self_play_6seat"
                    elif slot < 5:
                        opp_kind, fc_mask, h, pct, rlabel = "cp", 1, "HANDICAP_PRINCE", 100, "fair_prince"
                    elif slot < 8 and r_idx >= 2:
                        prev_name, prev_h, prev_pct = DIFFICULTY_LADDER[r_idx - 1]
                        opp_kind, fc_mask, h, pct, rlabel = "cp", 1, prev_h, prev_pct, prev_name
                    else:
                        opp_kind, fc_mask, h, pct, rlabel = "cp", 1, opp_h, opp_pct, rung_name
                elif args.phase == "P4":
                    if slot < 6:
                        opp_kind, fc_mask, h, pct, rlabel = "self_play", 63, "HANDICAP_PRINCE", 100, "self_play_6seat"
                    elif slot < 9:
                        opp_kind, fc_mask, h, pct, rlabel = "m13", 1, "HANDICAP_PRINCE", 100, "vs_m13"
                    elif slot < 12:
                        opp_kind, fc_mask, h, pct, rlabel = "cp", 1, "HANDICAP_PRINCE", 100, "fair_prince"
                    elif slot < 14:
                        opp_kind, fc_mask, h, pct, rlabel = "cp", 1, "HANDICAP_KING", 100, "king_100"
                    elif slot < 16:
                        opp_kind, fc_mask, h, pct, rlabel = "cp", 1, "HANDICAP_EMPEROR", 100, "emperor_100"
                    elif slot < 18:
                        opp_kind, fc_mask, h, pct, rlabel = "cp", 1, "HANDICAP_IMMORTAL", 100, "immortal_100"
                    else:
                        opp_kind, fc_mask, h, pct, rlabel = "cp", 1, "HANDICAP_DEITY", 100, "deity_100"
                elif r_idx == 0:
                    if slot < 11:
                        opp_kind, fc_mask, h, pct, rlabel = "self_play", 63, "HANDICAP_PRINCE", 100, "self_play_6seat"
                    elif slot < 16:
                        opp_kind, fc_mask, h, pct, rlabel = "m13", 1, "HANDICAP_PRINCE", 100, "vs_m13"
                    else:
                        opp_kind, fc_mask, h, pct, rlabel = "cp", 1, "HANDICAP_PRINCE", 100, "fair_prince"
                else:
                    if slot < 7:
                        opp_kind, fc_mask, h, pct, rlabel = "self_play", 63, "HANDICAP_PRINCE", 100, "self_play_6seat"
                    elif slot < 10:
                        opp_kind, fc_mask, h, pct, rlabel = "m13", 1, "HANDICAP_PRINCE", 100, "vs_m13"
                    else:
                        opp_kind, fc_mask, h, pct, rlabel = "cp", 1, opp_h, opp_pct, rung_name

                mid = f"{run_tag}_m{mc:07d}"
                # v20 Pure-RL Exploration: uniform T=0.75 across all rungs + logged macro_eps mixture!
                spec_temp = 0.75
                spec_macro_eps = max(0.0, min(0.25, float(getattr(args, "macro_eps", 0.0))))
                spec_temp_by_mid[mid] = spec_temp
                if len(spec_temp_by_mid) > 8192:
                    # Prune oldest half without stalling
                    for _old_k in list(spec_temp_by_mid.keys())[:4096]:
                        spec_temp_by_mid.pop(_old_k, None)

                # Astra P0-1 Fix: Independent 64-bit SplitMix hashes (ZERO `mc % 100` rung aliasing!)
                # Guarantees unbiased save-fork, late-era, and full-horizon coverage across ALL 8 rungs!
                def _smix64(val: int) -> int:
                    z = (val + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
                    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
                    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
                    return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF

                h_mode = _smix64(mc * 1000003 + 17) % 100
                h_full = _smix64(mc * 2000003 + 53) % 100
                h_pick = _smix64(mc * 3000017 + 97)
                late_era = ""
                load_save_id = ""
                load_save_sha = ""
                fork_turn = 0
                is_save_fork = False
                late_pct = int(round(100.0 * float(getattr(args, "late_era_prob", 0.0))))
                sf_pct = int(round(100.0 * float(getattr(args, "save_fork_prob", 0.0))))
                full_pct = int(round(100.0 * float(args.genuine_ending_prob)))
                is_full_game = (h_full < full_pct)
                abs_target = int(args.full_turns) if is_full_game else int(args.turns)

                if sf_pct > 0 and save_bank_by_rung.get(rlabel) and h_mode < sf_pct:
                    # Within-stratum Saved-Position Practice: matches exact opponent/difficulty & absolute horizon!
                    # Filter saves strictly earlier than abs_target - 30; if bank contains late-game closing saves
                    # (e.g. ERA_FUTURE fork_turn 280..315 > 190), promote ONLY those save-fork matches to full_turns
                    # so late-game banks retain exact sf_pct without altering the 75% Ancient Turn-0 horizon mix!
                    elig_saves = [s for s in save_bank_by_rung[rlabel] if int(s["fork_turn"]) <= abs_target - 30]
                    if not elig_saves and int(args.full_turns) > abs_target:
                        elig_saves = [
                            s for s in save_bank_by_rung[rlabel]
                            if int(s["fork_turn"]) <= int(args.full_turns) - 20
                        ]
                        if elig_saves:
                            is_full_game = True
                            abs_target = int(args.full_turns)
                    if elig_saves:
                        s_ent = elig_saves[h_pick % len(elig_saves)]
                        load_save_id = str(s_ent["save_id"])
                        load_save_sha = str(s_ent.get("sha256", ""))
                        fork_turn = int(s_ent["fork_turn"])
                        m_script = str(s_ent["map"])
                        is_save_fork = True
                        ep_turns = abs_target - fork_turn
                    else:
                        ep_turns = abs_target
                elif late_pct > 0 and h_mode >= sf_pct and h_mode < (sf_pct + late_pct):
                    # Backwards-Closing Late-Era Curriculum (real BNW equal.db enums:
                    # ERA_FUTURE=Information 70T, ERA_POSTMODERN=Atomic 95T, ERA_MODERN=Modern 130T)
                    late_eras = (("ERA_FUTURE", 70), ("ERA_POSTMODERN", 95), ("ERA_MODERN", 130))
                    late_era, ep_turns = late_eras[h_pick % len(late_eras)]
                    is_full_game = True
                else:
                    ep_turns = abs_target
                specs.append(
                    {
                        "match_id": mid,
                        "policy_id": pid,
                        "policy_version": pver,
                        "policy_sha256": psha,
                        "opp_policy_id": opp_pid,
                        "opp_policy_sha256": opp_psha,
                        "fc_mask": fc_mask,
                        "opponent_kind": opp_kind,
                        "rung_name": rlabel,
                        "opponent_handicap": h,
                        "opponent_handicap_pct": pct,
                        "map": m_script,
                        "size": "WORLDSIZE_SMALL",
                        "speed": "GAMESPEED_QUICK",
                        "players": 6,
                        "turns": ep_turns,
                        "era": late_era,
                        "load_save_id": load_save_id,
                        "load_save_sha": load_save_sha,
                        "is_save_fork": is_save_fork,
                        "fork_turn": fork_turn,
                        "is_full_game": is_full_game,
                        "seed": seed,
                        "temp": spec_temp,
                        "macro_eps": spec_macro_eps,
                    }
                )
        return specs

    # P0-5 Fix: Thread-safe lock-guarded deque evicting OLDEST (popleft) on overflow (LifoQueue.get_nowait
    # was evicting the NEWEST episode while pinning stale ones at the bottom!) + active 0.9*maxsize backpressure!
    raw_queue_max = 256
    decoded_queue_max = max(256, int(args.trajs_per_update) * 2)
    raw_queue: queue.LifoQueue[bytes] = queue.LifoQueue(maxsize=raw_queue_max)
    decoded_deque: deque = deque()
    decoded_cond = threading.Condition()
    stop_event = threading.Event()
    gpu_updating = threading.Event()

    # True multi-process FCT1 decoder pool (spawn -> zero CUDA/fork hazard, zero GIL contention with GPU!)
    n_dec_procs = max(2, int(args.decode_threads))
    decode_pool = concurrent.futures.ProcessPoolExecutor(
        max_workers=n_dec_procs,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_mp_decode_init,
    )
    in_flight_sem = threading.Semaphore(max(16, n_dec_procs * 2))

    def _on_decoded(fut: concurrent.futures.Future) -> None:
        try:
            res = fut.result()
            if res is None:
                return
            meta, compact = res
            # Record live win-rate telemetry (strictly separating official endings from cutoffs!)
            st = meta.get("stats", {})
            won_i = 1.0 if st.get("won") else 0.0
            rk1_i = 1.0 if int(st.get("seat0_rank", 6)) == 1 else 0.0
            t100_c = float(st.get("t100_cities", 0))
            rname = str(meta.get("rung_name", ""))
            _rw_arr = np.asarray(compact["rewards_win"], dtype=np.float32)
            _tr_arr = np.asarray(compact["truncated"], dtype=bool)
            _dn_arr = np.asarray(compact["dones"], dtype=bool)
            _ew_arr = np.asarray(compact.get("engine_won", np.zeros_like(_dn_arr)), dtype=bool)
            _vt_arr = np.asarray(compact.get("victory_type", np.full_like(_dn_arr, -1, dtype=np.int64)), dtype=np.int64)
            _term_mask = _dn_arr & (~_tr_arr)
            _is_official_end = bool(np.any(_term_mask))
            # P0-6 Fix: Official win & Non-Time win strictly from engine won_flag + victory_type (NEVER _term_r > 0.5!)
            _seat0_mask = _term_mask & (np.asarray(compact.get("seats", np.zeros_like(_dn_arr)), dtype=np.int64) == 0)
            _s0_term_idx = np.flatnonzero(_seat0_mask)
            if _s0_term_idx.size > 0:
                _s0_last = int(_s0_term_idx[-1])
                _eng_won = bool(_ew_arr[_s0_last])
                _vt_s0 = int(_vt_arr[_s0_last])
                _off_win = 1.0 if _eng_won else 0.0
                _nt_win = 1.0 if (_eng_won and _vt_s0 in (1, 2, 3, 4)) else 0.0
            else:
                _off_win = 1.0 if (_is_official_end and bool(st.get("won", False))) else 0.0
                _vt_s0 = int(_vt_arr[-1]) if _vt_arr.size > 0 else -1
                _nt_win = 1.0 if (_off_win > 0.5 and _vt_s0 in (1, 2, 3, 4)) else 0.0
            with state_lock:
                shared_state["episodes_decoded"] += 1
                wh = str(meta.get("worker_host", "unknown"))
                shared_state["worker_last_seen"][wh] = time.time()
                shared_state["worker_ep_counts"][wh] = int(shared_state["worker_ep_counts"].get(wh, 0)) + 1
                w_sims = shared_state["worker_sim_s"].setdefault(wh, deque(maxlen=40))
                w_sims.append(float(meta.get("elapsed_s", 0.0)))
                cur_rung_name = DIFFICULTY_LADDER[min(shared_state["rung_idx"], len(DIFFICULTY_LADDER) - 1)][0]
                if rname == "fair_prince" and _is_official_end and meta.get("is_full_game", True):
                    shared_state["fair_off_wins"].append(_off_win)
                if rname == cur_rung_name or (args.curriculum == "deity_direct" and rname == "king_100"):
                    shared_state["rung_wins"].append(won_i)
                    shared_state["rung_rank1"].append(rk1_i)
                    shared_state["rung_t100_cities"].append(t100_c)
                    if _is_official_end and meta.get("is_full_game", True):
                        shared_state["rung_off_wins"].append(_off_win)
                        shared_state["rung_nt_wins"].append(_nt_win)
                elif rname == "vs_m13":
                    shared_state["m13_wins"].append(rk1_i)
                elif rname == "league_pfsp":
                    _lg_res = _off_win if _is_official_end else rk1_i
                    shared_state["league_h2h_wins"].append(_lg_res)
                    _opp_p = str(meta.get("opp_policy_id", ""))
                    if _opp_p:
                        shared_state["league_opp_wins"].setdefault(_opp_p, deque(maxlen=40)).append(_lg_res)
                if "deity" in rname:
                    shared_state["deity_wins"].append(won_i)
                    shared_state["deity_rank1"].append(rk1_i)

            # Append 1 structured row to telemetry/metrics_episodes.jsonl
            try:
                vt_arr = np.asarray(compact.get("victory_type", np.array([-1])), dtype=np.int64)
                vt_code = int(vt_arr[-1]) if vt_arr.size > 0 else -1
                vt_names = {0: "TIME", 1: "SPACE", 2: "DOM", 3: "CULT", 4: "DIPLO"}
                vt_label = vt_names.get(vt_code, "CUTOFF" if not _is_official_end else f"VT_{vt_code}")
                raw_audit = meta.get("audit", {})
                compact_audit = (
                    {k: v for k, v in raw_audit.items() if k != "per_turn"}
                    if isinstance(raw_audit, dict)
                    else {}
                )
                sf = extract_space_funnel_from_compact(compact, seat=0)
                ss_launched = bool((_off_win > 0.5) and (vt_label == "SPACE"))
                apollo_done = bool(
                    sf["apollo_done"]
                    or st.get("apollo_done", False)
                    or compact_audit.get("apollo_done", False)
                    or ss_launched
                )
                ss_parts_added = max(
                    int(sf["ss_parts_added"]),
                    int(st.get("ss_parts_added", 0) or 0),
                    int(compact_audit.get("ss_parts_added", 0) or 0),
                    6 if ss_launched else 0,
                )
                ep_row = {
                    "ts": round(time.time(), 2),
                    "match_id": meta.get("match_id", ""),
                    "worker": meta.get("worker_host", "unknown"),
                    "rung": rname,
                    "opp_policy_id": str(meta.get("opp_policy_id", "")),
                    "map": meta.get("map", ""),
                    "era": meta.get("era", ""),
                    "is_save_fork": bool(meta.get("is_save_fork", False)),
                    "fork_turn": int(meta.get("fork_turn", 0)),
                    "fc_mask": int(meta.get("fc_mask", 1)),
                    "policy_ver": int(meta.get("policy_version", 0)),
                    "sim_s": float(meta.get("elapsed_s", 0.0)),
                    "victory_type": vt_label,
                    "official_end": bool(_is_official_end),
                    "off_win": bool(_off_win > 0.5),
                    "non_time_win": bool(_nt_win > 0.5),
                    "seat0_rank": int(st.get("seat0_rank", 6)),
                    "final_turn": int(st.get("final_turn", 0)),
                    "t150_alive": bool(st.get("t150_alive", True)),
                    "final_alive": bool(st.get("final_alive", int(st.get("final_cities", 0)) > 0)),
                    "t100_cities": int(st.get("t100_cities", 0)),
                    "t100_workers": int(st.get("t100_workers", 0)),
                    "t200_sci": int(st.get("t200_sci", 0)),
                    "final_cities": int(st.get("final_cities", 0)),
                    "final_pop": int(st.get("final_pop", 0)),
                    "final_sci": int(st.get("final_sci", 0)),
                    "final_techs": int(st.get("final_techs", 0)),
                    "final_score": int(st.get("final_score", 0)),
                    "bankrupt_turns": int(st.get("bankrupt_turns", 0)),
                    "first_bankrupt_turn": st.get("first_bankrupt_turn"),
                    "min_gpt": float(st.get("min_gpt", 0.0)),
                    "unhappy_turns": int(st.get("unhappy_turns", 0)),
                    "rocketry_turn": sf["rocketry_turn"],
                    "apollo_offered": int(sf["apollo_offered"]),
                    "apollo_picked": int(sf["apollo_picked"]),
                    "apollo_done": apollo_done,
                    "apollo_done_turn": sf["apollo_done_turn"],
                    "ss_parts_offered": max(
                        int(sf["ss_parts_offered"]),
                        int(compact_audit.get("ss_parts_offered", 0) or 0),
                    ),
                    "ss_parts_picked": max(
                        int(sf["ss_parts_picked"]),
                        int(compact_audit.get("ss_parts_picked", 0) or 0),
                    ),
                    "ss_parts_added": ss_parts_added,
                    "ss_launched": ss_launched,
                    "n_kept_steps": int(compact["domain_id"].shape[0]),
                    "audit": compact_audit,
                }
                ep_row["loss_cause"] = classify_episode_loss_cause(ep_row)
                with telemetry_io_lock:
                    with open(ep_telemetry_path, "a", encoding="utf-8") as ef:
                        ef.write(json.dumps(ep_row, separators=(",", ":")) + "\n")
            except Exception:
                pass

            # P0-5 Fix: Evict OLDEST episode (popleft) when full so fresh episodes are NEVER discarded!
            with decoded_cond:
                while len(decoded_deque) >= decoded_queue_max:
                    decoded_deque.popleft()
                    with state_lock:
                        shared_state["dec_evicted"] += 1
                decoded_deque.append((meta, compact))
                decoded_cond.notify()
        except Exception as exc:
            with state_lock:
                shared_state["decode_errors"] += 1
                if shared_state["decode_errors"] <= 5:
                    _log("learner", f"decode warning: {exc}")
        finally:
            in_flight_sem.release()

    def _decode_feeder() -> None:
        seed_ctr = int(time.time() * 1000) % (2**31)
        dec_throttle = int(0.9 * decoded_queue_max)
        while not stop_event.is_set():
            with decoded_cond:
                dq_len = len(decoded_deque)
            if dq_len >= dec_throttle:
                time.sleep(0.05)
                continue
            if not in_flight_sem.acquire(timeout=0.2):
                continue
            try:
                raw = raw_queue.get(timeout=0.2)
            except queue.Empty:
                in_flight_sem.release()
                continue
            try:
                meta, gz_b = _peek_envelope_meta(raw)
                ep_mid = str(meta.get("match_id", ""))
                if not ep_mid.startswith(f"{run_tag}_"):
                    in_flight_sem.release()
                    continue
                with state_lock:
                    cur_ver = shared_state["policy_version"]
                    ep_temp = float(
                        spec_temp_by_mid.get(
                            ep_mid,
                            meta.get("temp", 0.85 if meta.get("opponent_kind") == "self_play" else 0.45),
                        )
                    )
                ep_ver = int(meta.get("policy_version", 0))
                lag = 0 if learner.actor_frozen else max(0, cur_ver - ep_ver)
                seed_ctr = (seed_ctr + 1) & 0x7FFFFFFF
                fut = decode_pool.submit(_mp_decode_episode, meta, gz_b, lag, ep_temp, seed_ctr)
                fut.add_done_callback(_on_decoded)
            except Exception as exc:
                in_flight_sem.release()
                with state_lock:
                    shared_state["decode_errors"] += 1
                    if shared_state["decode_errors"] <= 5:
                        _log("learner", f"decode feeder warning: {exc}")

    feeder_thread = threading.Thread(target=_decode_feeder, daemon=True)
    feeder_thread.start()

    # Threaded HTTP Server
    class _ThreadedHTTP(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True
        allow_reuse_address = True

    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *a: Any) -> None:
            return

        def _send_json(self, code: int, payload: Any) -> None:
            b = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            p = parsed.path
            if p == "/status":
                st = learner.status_dict()
                with state_lock:
                    r_idx = shared_state["rung_idx"]
                    rname = DIFFICULTY_LADDER[min(r_idx, len(DIFFICULTY_LADDER) - 1)][0]
                    rw = list(shared_state["rung_wins"])
                    rr1 = list(shared_state["rung_rank1"])
                    rt100 = list(shared_state["rung_t100_cities"])
                    mw = list(shared_state["m13_wins"])
                    dw = list(shared_state["deity_wins"])
                    dr1 = list(shared_state["deity_rank1"])
                    st.update({
                        "policy_id": shared_state["policy_id"],
                        "policy_version": shared_state["policy_version"],
                        "rung_idx": r_idx,
                        "current_rung": rname,
                        "episodes_received": shared_state["episodes_received"],
                        "episodes_decoded": shared_state["episodes_decoded"],
                        "decode_errors": shared_state["decode_errors"],
                        "raw_q": raw_queue.qsize(),
                        "dec_q": len(decoded_deque),
                        "rung_true_wr": round(sum(rw) / max(1, len(rw)), 3),
                        "rung_rank1_wr": round(sum(rr1) / max(1, len(rr1)), 3),
                        "rung_t100_cities": round(sum(rt100) / max(1, len(rt100)), 2),
                        "rung_n": len(rw),
                        "m13_rank1_wr": round(sum(mw) / max(1, len(mw)), 3),
                        "m13_n": len(mw),
                        "deity_true_wr": round(sum(dw) / max(1, len(dw)), 3),
                        "deity_rank1_wr": round(sum(dr1) / max(1, len(dr1)), 3),
                        "deity_n": len(dw),
                        "done": shared_state["done"],
                    })
                self._send_json(200, st)
                return

            with state_lock:
                is_done = shared_state["done"]
            if is_done and p in ("/match_spec", "/match_spec_batch"):
                self._send_json(410, {"status": "gone"})
                return

            if p == "/match_spec_batch":
                qs = urllib.parse.parse_qs(parsed.query)
                n = max(1, min(64, int((qs.get("n") or ["16"])[0])))
                self._send_json(200, {"specs": next_specs(n)})
                return

            if p.startswith("/save/"):
                sid = p[len("/save/") :].strip("/")
                sfp = save_bank_files.get(sid)
                if sfp is not None and sfp.is_file():
                    sdata = sfp.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/gzip")
                    self.send_header("Content-Length", str(len(sdata)))
                    self.end_headers()
                    self.wfile.write(sdata)
                    return
                self._send_json(404, {"error": f"save not found {sid}"})
                return

            if p.startswith("/policy/fc/"):
                pid = p[len("/policy/fc/") :].strip("/")
                with state_lock:
                    data = policy_bytes_cache.get(pid)
                if data is None:
                    fpath = policy_dir / f"{pid}.cvfc"
                    if fpath.is_file():
                        data = fpath.read_bytes()
                if data is not None:
                    self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                self._send_json(404, {"error": f"not found {pid}"})
                return

            self._send_json(404, {"error": "unknown"})

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path != "/submit_episode":
                self._send_json(404, {"error": "unknown"})
                return
            with state_lock:
                if shared_state["done"]:
                    self._send_json(410, {"status": "gone"})
                    return
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length > 0 else b""
            # Blocker #3 Fix: True HTTP 503 backpressure when raw_queue is full (NEVER silently evict acked games!)
            try:
                raw_queue.put_nowait(body)
                with state_lock:
                    shared_state["episodes_received"] += 1
                self._send_json(200, {"status": "ok"})
            except queue.Full:
                with state_lock:
                    shared_state["http_503_count"] += 1
                self._send_json(503, {"status": "queue_full"})

    srv = _ThreadedHTTP((args.host, int(args.port)), _Handler)
    srv_thread = threading.Thread(target=srv.serve_forever, daemon=True)
    srv_thread.start()
    _log(
        "learner",
        f"LIVE on http://{args.host}:{args.port} | arch={arch} d={arch_kwargs['d_model']} "
        f"{arch_kwargs['world_layers']}W+{arch_kwargs['action_layers']}A device={learner.device} "
        f"trajs/upd={args.trajs_per_update} max_upd={args.max_updates} max_min={args.max_minutes}",
    )

    def _collate_trajs(items: List[Dict[str, Any]], cur_policy_ver: int, actor_frozen: bool) -> Dict[str, Any]:
        # Pad candidate dimension K to batch max K and offset traj_ids cleanly;
        # Bug #4 Fix: Recompute exact true policy_lag right before step_update!
        k_max = max(int(t["cand_feat"].shape[1]) for t in items)
        tid_offset = 0
        padded: Dict[str, List[np.ndarray]] = {}
        eff_counts = np.zeros((14,), dtype=np.float64)
        map_w = int(items[0].get("map_w", 66))

        for t in items:
            if "effective_domain_counts" in t:
                ec = np.asarray(t["effective_domain_counts"], dtype=np.float64)
                eff_counts[: min(len(ec), 14)] += ec[: min(len(ec), 14)]
            ep_pver = int(t.get("ep_policy_version", cur_policy_ver))
            live_lag = 0 if actor_frozen else max(0, int(cur_policy_ver) - ep_pver)
            tids = np.asarray(t["traj_ids"], dtype=np.int64)
            n_t = int(tids.max()) + 1 if tids.size > 0 else 0
            k_cur = int(t["cand_feat"].shape[1])
            pad_k = k_max - k_cur

            for key, arr in t.items():
                if key in ("map_w", "effective_domain_counts", "ep_policy_version", "is_full_game", "engine_won"):
                    continue
                a = np.asarray(arr)
                if key == "traj_ids":
                    a = a + tid_offset
                elif key == "policy_lag":
                    a = np.full_like(a, live_lag)
                elif pad_k > 0 and key == "cand_feat":
                    a = np.pad(a, ((0, 0), (0, pad_k), (0, 0)), constant_values=0.0)
                elif pad_k > 0 and key == "cand_verb":
                    a = np.pad(a, ((0, 0), (0, pad_k)), constant_values=0)
                elif pad_k > 0 and key == "cand_ptr":
                    a = np.pad(a, ((0, 0), (0, pad_k)), constant_values=-1)
                elif pad_k > 0 and key == "cand_rel_qr":
                    a = np.pad(a, ((0, 0), (0, pad_k), (0, 0)), constant_values=9999)
                elif pad_k > 0 and key == "cand_mask":
                    a = np.pad(a, ((0, 0), (0, pad_k)), constant_values=False)
                padded.setdefault(key, []).append(a)
            tid_offset += max(1, n_t)

        batch: Dict[str, Any] = {k: np.concatenate(vs, axis=0) for k, vs in padded.items()}
        batch["map_w"] = map_w
        batch["effective_domain_counts"] = eff_counts
        return batch

    signal.signal(signal.SIGTERM, lambda *_: stop_event.set())
    signal.signal(signal.SIGINT, lambda *_: stop_event.set())

    # Periodic 30-second fleet telemetry thread -> telemetry/metrics_fleet.jsonl
    t_run_start = time.time()
    def _fleet_telemetry_loop() -> None:
        while not stop_event.wait(30.0):
            try:
                now = time.time()
                elapsed_h = max(1e-6, (now - t_run_start) / 3600.0)
                with state_lock:
                    ep_rx = int(shared_state["episodes_received"])
                    ep_dec = int(shared_state["episodes_decoded"])
                    dec_err = int(shared_state["decode_errors"])
                    c503 = int(shared_state["http_503_count"])
                    devict = int(shared_state["dec_evicted"])
                    lags = list(shared_state["recent_lags"])
                    w_seen = dict(shared_state["worker_last_seen"])
                    w_cnt = dict(shared_state["worker_ep_counts"])
                    w_sim = {k: list(v) for k, v in shared_state["worker_sim_s"].items()}
                    usp = int(shared_state["updates_since_publish"])
                lag_p95 = round(float(np.percentile(lags, 95)), 2) if lags else 0.0
                active_workers = sum(1 for ts_w in w_seen.values() if (now - ts_w) <= 180.0)
                # Est fleet burn: 2xA100 ($7.40/hr) + ~$0.40/hr per Spot 112-vCPU worker
                est_rate_hr = 7.40 + 0.40 * max(1, active_workers)
                est_cum_usd = est_rate_hr * elapsed_h
                row = {
                    "ts": round(now, 2),
                    "upd": int(learner.upd),
                    "elapsed_min": round(elapsed_h * 60.0, 2),
                    "active_workers": active_workers,
                    "ep_rx": ep_rx,
                    "ep_dec": ep_dec,
                    "games_per_min": round(ep_dec / max(1e-3, elapsed_h * 60.0), 2),
                    "decode_errors": dec_err,
                    "http_503": c503,
                    "dec_evicted": devict,
                    "raw_q": raw_queue.qsize(),
                    "dec_q": len(decoded_deque),
                    "lag_p95": lag_p95,
                    "updates_since_publish": usp,
                    "est_usd_per_hr": round(est_rate_hr, 2),
                    "est_cum_usd": round(est_cum_usd, 2),
                    "est_usd_per_upd": round(est_cum_usd / max(1, learner.upd), 4),
                    "workers": {
                        wk: {
                            "ep": int(w_cnt.get(wk, 0)),
                            "sim_p50_s": round(float(np.median(w_sim[wk])), 1) if w_sim.get(wk) else 0.0,
                            "age_s": round(now - w_seen[wk], 1),
                        }
                        for wk in sorted(w_seen.keys())
                    },
                }
                with telemetry_io_lock:
                    with open(fleet_telemetry_path, "a", encoding="utf-8") as ff:
                        ff.write(json.dumps(row, separators=(",", ":")) + "\n")
            except Exception:
                pass

    fleet_tel_thread = threading.Thread(target=_fleet_telemetry_loop, daemon=True)
    fleet_tel_thread.start()

    t_start = time.monotonic()
    pending_trajs: List[Dict[str, Any]] = []
    pending_traj_count = 0
    pending_cutoff_count = 0
    max_cutoff_quota = int(0.50 * int(args.trajs_per_update))
    t_wait0 = time.perf_counter()

    try:
        while not stop_event.is_set():
            elapsed_min = (time.monotonic() - t_start) / 60.0
            if args.max_updates > 0 and learner.upd >= args.max_updates:
                _log("learner", f"reached max_updates={args.max_updates}; finishing cleanly.")
                break
            if args.max_minutes > 0 and elapsed_min >= args.max_minutes:
                _log("learner", f"reached max_minutes={args.max_minutes}; finishing cleanly.")
                break

            with decoded_cond:
                if not decoded_deque:
                    decoded_cond.wait(timeout=0.5)
                if not decoded_deque:
                    continue
                _meta, compact = decoded_deque.pop()

            # P0-5 Fix: Immediately drop stale lag > max_policy_lag on pop (never waste batch slots/GPU!)
            with state_lock:
                cur_pver_check = int(shared_state["policy_version"])
            ep_pver_check = int(compact.get("ep_policy_version", cur_pver_check))
            if (not learner.actor_frozen) and (cur_pver_check - ep_pver_check) > int(args.max_policy_lag):
                continue

            tids = compact["traj_ids"]
            n_t = int(np.unique(tids).size) if tids.size > 0 else 0
            if n_t <= 0:
                continue

            # P0-5 Fix: Reserve >= 50% of batch trajectories for genuine full 360T games!
            is_fg = bool(compact.get("is_full_game", True))
            if (not is_fg) and (pending_cutoff_count >= max_cutoff_quota):
                continue
            if not is_fg:
                pending_cutoff_count += n_t

            pending_trajs.append(compact)
            pending_traj_count += n_t

            if pending_traj_count >= int(args.trajs_per_update):
                wait_batch_ms = (time.perf_counter() - t_wait0) * 1000.0
                t_col0 = time.perf_counter()
                with state_lock:
                    rw = list(shared_state["rung_wins"])
                    rr1 = list(shared_state["rung_rank1"])
                    r_idx = shared_state["rung_idx"]
                    cur_pver_now = int(shared_state["policy_version"])
                    rung_wr = (sum(rr1) / len(rr1)) if rr1 else 0.0
                    for pt in pending_trajs:
                        ep_v = int(pt.get("ep_policy_version", cur_pver_now))
                        shared_state["recent_lags"].append(0 if learner.actor_frozen else max(0, cur_pver_now - ep_v))
                batch = _collate_trajs(pending_trajs, cur_policy_ver=cur_pver_now, actor_frozen=learner.actor_frozen)
                collate_ms = (time.perf_counter() - t_col0) * 1000.0
                pending_trajs = []
                pending_traj_count = 0
                pending_cutoff_count = 0

                metrics = learner.step_update(batch, rung_wr=rung_wr)
                t_pub0 = time.perf_counter()
                # Blocker #3 Fix: Block policy publish on hard_aborts (list!) or nonfinite KL!
                ha_raw = metrics.get("hard_aborts", [])
                n_hard_aborts = len(ha_raw) if isinstance(ha_raw, (list, tuple)) else int(ha_raw)
                kl_val = float(metrics.get("approx_kl", 0.0))
                published_now = False
                if (
                    not learner.actor_frozen
                    and n_hard_aborts == 0
                    and np.isfinite(kl_val)
                    and int(metrics.get("n_valid_steps", 0)) >= 32000
                ):
                    publish_cvfc(learner.upd)
                    published_now = True
                elif not learner.actor_frozen:
                    with state_lock:
                        shared_state["updates_since_publish"] += 1
                publish_ms = (time.perf_counter() - t_pub0) * 1000.0
                if isinstance(metrics.get("timing_ms"), dict):
                    metrics["timing_ms"]["wait_batch"] = round(wait_batch_ms, 1)
                    metrics["timing_ms"]["collate"] = round(collate_ms, 1)
                    metrics["timing_ms"]["publish"] = round(publish_ms, 1)
                    metrics["published"] = published_now
                t_wait0 = time.perf_counter()

                # Ladder Progression (P0-6 Fix): promote strictly on engine official win rate >= 50%
                # AND Non-Time victory floor >= 10% (never promote on TIME-only VTS rank or Wonder farming!)
                with state_lock:
                    cur_r = shared_state["rung_idx"]
                    if (
                        not args.disable_auto_promote
                        and not learner.actor_frozen
                        and cur_r < len(DIFFICULTY_LADDER) - 1
                        and len(shared_state["rung_off_wins"]) >= 24
                    ):
                        off_wr = sum(shared_state["rung_off_wins"]) / len(shared_state["rung_off_wins"])
                        nt_wr_now = sum(shared_state["rung_nt_wins"]) / max(1, len(shared_state["rung_nt_wins"]))
                        if off_wr >= 0.50 and nt_wr_now >= 0.10:
                            shared_state["rung_idx"] = cur_r + 1
                            shared_state["rung_wins"].clear()
                            shared_state["rung_rank1"].clear()
                            shared_state["rung_t100_cities"].clear()
                            shared_state["rung_off_wins"].clear()
                            shared_state["rung_nt_wins"].clear()
                            new_name = DIFFICULTY_LADDER[shared_state["rung_idx"]][0]
                            _log("learner", f"PROMOTED LADDER -> {new_name} (prev official_wr={off_wr*100:.1f}%, nt_wr={nt_wr_now*100:.1f}%)")

                if learner.upd % max(1, args.log_every) == 0 or learner.upd <= 3:
                    with state_lock:
                        rname = DIFFICULTY_LADDER[min(shared_state["rung_idx"], len(DIFFICULTY_LADDER) - 1)][0]
                        ep_rx = shared_state["episodes_received"]
                        rr1_v = sum(shared_state["rung_rank1"]) / max(1, len(shared_state["rung_rank1"]))
                        ow_v = sum(shared_state["rung_off_wins"]) / max(1, len(shared_state["rung_off_wins"]))
                        nt_v = sum(shared_state["rung_nt_wins"]) / max(1, len(shared_state["rung_nt_wins"]))
                        ow_n = len(shared_state["rung_off_wins"])
                        fp_v = sum(shared_state["fair_off_wins"]) / max(1, len(shared_state["fair_off_wins"]))
                        fp_n = len(shared_state["fair_off_wins"])
                        mw_v = sum(shared_state["m13_wins"]) / max(1, len(shared_state["m13_wins"]))
                        lg_v = sum(shared_state["league_h2h_wins"]) / max(1, len(shared_state["league_h2h_wins"]))
                        lg_n = len(shared_state["league_h2h_wins"])
                        lg_pool_n = len(shared_state["league_pool"])
                    _log(
                        "learner",
                        f"upd={learner.upd:4d} stage={metrics['stage']} lr={metrics.get('actor_lr', 0.0):.1e} rung={rname} ep_rx={ep_rx} "
                        f"steps={metrics['n_valid_steps']} ev_win={metrics['ev_win']:.3f} ev_shp={metrics['ev_shape']:.3f} "
                        f"kl={metrics['approx_kl']:.4f} micro_w={metrics['micro_weight_share']:.2f} "
                        f"lag_drop={metrics['lag_drop_rate']:.2f} off_wr={ow_v*100:.0f}%(n={ow_n}) nt_wr={nt_v*100:.0f}% fp_wr={fp_v*100:.0f}%(n={fp_n}) lg_h2h={lg_v*100:.0f}%(n={lg_n},pool={lg_pool_n}) rung_rk1={rr1_v*100:.0f}% m13_rk1={mw_v*100:.0f}% "
                        f"t={metrics['elapsed_ms']:.0f}ms alarms={metrics['alarms']}",
                    )

                if learner.upd % max(1, args.save_every) == 0:
                    ckpt_pt = ckpt_dir / f"rl_{arch}_u{learner.upd:06d}.pt"
                    ckpt_cvfc = ckpt_dir / f"rl_{arch}_u{learner.upd:06d}.cvfc"
                    # Async CPU-cloned checkpoint save so GPU never stalls on disk I/O!
                    cpu_sd = {k: v.detach().cpu().clone() for k, v in learner.model.state_dict().items()}
                    ckpt_payload = {
                        "upd": learner.upd,
                        "arch": arch,
                        "arch_kwargs": arch_kwargs,
                        "state_dict": cpu_sd,
                        "metrics": copy.deepcopy(metrics),
                    }
                    export_cvfc_binary(learner.model, ckpt_cvfc)
                    shutil.copy2(ckpt_cvfc, work_dir / f"latest_{arch}.cvfc")
                    ckpt_save_pool.submit(torch.save, ckpt_payload, ckpt_pt)
    finally:
        with state_lock:
            shared_state["done"] = True
        stop_event.set()
        # Final export
        final_pt = work_dir / f"final_{arch}.pt"
        final_cvfc = work_dir / f"final_{arch}.cvfc"
        torch.save(
            {
                "upd": learner.upd,
                "arch": arch,
                "arch_kwargs": arch_kwargs,
                "state_dict": learner.model.state_dict(),
            },
            final_pt,
        )
        export_cvfc_binary(learner.model, final_cvfc)
        _log("learner", f"saved final {final_pt} & {final_cvfc} (upd={learner.upd})")
        time.sleep(2.0)
        try:
            decode_pool.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass
        srv.shutdown()
        srv.server_close()

    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Production Full-Control RL Learner & Actor Fleet")
    ap.add_argument("--mode", choices=("learner", "actor"), required=True)
    # Learner args
    ap.add_argument("--arch", choices=("pure_civformer", "deepsets"), default="pure_civformer")
    ap.add_argument("--phase", choices=("P3", "P4"), default="P3")
    ap.add_argument("--init-ckpt", default="")
    ap.add_argument("--reinit-cand-fc1-v2", action="store_true", help="Re-init cand_fc1[:, :6] for FEAT_SCHEMA_V2 + zero-init TOK_CIV_TRAIT[11]")
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--world-layers", type=int, default=6)
    ap.add_argument("--action-layers", type=int, default=2)
    ap.add_argument("--d-ffn", type=int, default=384)
    ap.add_argument("--d-mem", type=int, default=64)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=8192)
    ap.add_argument("--ppo-epochs", type=int, default=2)
    ap.add_argument("--trajs-per-update", type=int, default=96)
    ap.add_argument("--warmup-updates", type=int, default=20)
    ap.add_argument("--warmup-ev-shape-gate", type=float, default=0.25)
    ap.add_argument("--max-policy-lag", type=int, default=4)
    ap.add_argument("--lr-actor", type=float, default=1.5e-4)
    ap.add_argument("--lr-critic", type=float, default=4.0e-4)
    ap.add_argument("--curriculum", choices=("mix", "progressive", "progressive_boss", "deity_direct", "league_pfsp"), default="mix")
    ap.add_argument("--league-add-every", type=int, default=10, help="Add published snapshot to PFSP league pool every N updates")
    ap.add_argument("--alpha-adv", type=float, default=0.15)
    ap.add_argument("--ema-start-upd", type=int, default=0)
    ap.add_argument("--start-rung", type=int, default=0)
    ap.add_argument("--turns", type=int, default=220)
    ap.add_argument("--full-turns", type=int, default=360)
    ap.add_argument("--genuine-ending-prob", type=float, default=0.50)
    ap.add_argument("--late-era-prob", type=float, default=0.0)
    ap.add_argument("--save-fork-dir", default="", help="Directory containing manifest.json + .Civ5Save.gz files for Saved-Position Practice")
    ap.add_argument("--save-fork-prob", type=float, default=0.0, help="Fraction of matches per stratum started from curated midgame save-forks")
    ap.add_argument("--macro-eps", type=float, default=0.0, help="Logged uniform legal-action exploration mixture eps on macro subsystems (CIV5_FC_MACRO_EPS)")
    ap.add_argument("--disable-auto-promote", action="store_true")
    ap.add_argument("--max-updates", type=int, default=0)
    ap.add_argument("--max-minutes", type=float, default=110.0)
    ap.add_argument("--log-every", type=int, default=5)
    ap.add_argument("--save-every", type=int, default=25)
    ap.add_argument("--decode-threads", type=int, default=6)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--work-dir", default="/home/guido/civ5-work/fc_rl_run")
    # Actor args
    ap.add_argument("--learner-url", default="http://10.128.0.6:8765")
    ap.add_argument("--workers", type=int, default=96)
    ap.add_argument("--binary", default="/home/guido/civ5-work/bin/civ5-headless-fc-pure-avx2")
    ap.add_argument("--db-path", default="/home/guido/civ5-work/data/equal.db")
    ap.add_argument("--lua-root", default="/home/guido/civ5-work/data/lua")
    ap.add_argument("--m13-dir", default="/home/guido/civ5-work/fc_code/weights/milestones/m13_w2_ctrl_emp8")
    ap.add_argument("--shm-dir", default="/dev/shm/fc_rl_actor")
    ap.add_argument("--timeout", type=int, default=900)
    args = ap.parse_args()

    if args.mode == "actor":
        fleet = ProductionActorFleet(
            learner_url=args.learner_url,
            binary=args.binary,
            db_path=args.db_path,
            lua_root=args.lua_root,
            m13_dir=args.m13_dir,
            shm_dir=args.shm_dir,
            workers=args.workers,
            timeout_s=args.timeout,
        )
        signal.signal(signal.SIGTERM, lambda *_: fleet._stop.set())
        signal.signal(signal.SIGINT, lambda *_: fleet._stop.set())
        fleet.run_forever()
        return 0

    return run_production_learner(args)


if __name__ == "__main__":
    raise SystemExit(main())
