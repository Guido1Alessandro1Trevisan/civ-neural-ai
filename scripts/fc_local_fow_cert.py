#!/usr/bin/env python3
"""Reusable Local Strict Hidden-State FoW Certificate Runner (`scripts/fc_local_fow_cert.py`).

Certifies any `(binary, checkpoint, env)` arm locally before cloud launch:
  1. >=4 hidden-state mutation probes across 3 maps (Pangaea, Continents, Archipelago),
     including >=1 active major-war hidden-city probe (`city[1] > 0`) and >=1 visible-city
     positive control (`visible_city_positive == True`).
  2. Verifies byte-identical worlds, decisions, score/job traces, events, summary, trace,
     and recorded choices through the mutation turn (`cp_leak == 0`, `unhandled == 0`).
  3. Automatically classifies any mid-turn divergence via `classify_mid_turn_reveal` —
     ONLY passing probes count toward the >=4 requirement; explained mid-turn reveals
     automatically retry nearby turns (`t-1`, `t+1`, `t-5`, plus at most `t-15` for
     `post_turn_incoming_deal`) so the seed still gets a full passing probe.
  4. Verifies live FP32 C++<->Python log-prob parity `< 5e-5` on 200 decisions.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import copy
import csv
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

try:
    import numpy as np
except ImportError:  # Allow zero-numpy/zero-torch helper imports in lightweight test envs.
    np = None  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT / "scripts"), str(REPO_ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    from civ_ai.civ5.models.pure_civformer import load_cvfc_binary  # noqa: E402
    from civ_ai.civ5.training.fct1_stream_reader import (  # noqa: E402
        read_cpp_fct1_stream,
        verify_live_fct1_logprob_parity,
    )
except ImportError:  # Allow zero-torch helper & cache tests without torch installed.
    load_cvfc_binary = None  # type: ignore[assignment]
    read_cpp_fct1_stream = None  # type: ignore[assignment]
    verify_live_fct1_logprob_parity = None  # type: ignore[assignment]

try:
    import fc_eval  # noqa: E402
except ImportError:
    fc_eval = None  # type: ignore[assignment]

DEFAULT_DB = "/home/guido/civ5-work/data/equal.db"
DEFAULT_LUA = "/home/guido/civ5-work/data/lua"
DEFAULT_MIMALLOC = "/home/guido/civ/runs/stage3_arb984/llvm/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"

BASE_ENV: Dict[str, str] = {
    "CIV5_FC_V23_INTERFACE": "1",
    "CIV5_FC_V24_PLAN_PERSIST": "1",
    "CIV5_FC_V24_PLAN_EMA": "0.15",
    "CIV5_FC_V24_RIVAL_OBS": "1",
    "CIV5_FC_V25_NAVAL_ECON": "1",
    "CIV5_FC_V25_SAFE_EMERG_SS": "0",
    "CIV5_FC_VARLEN_WORLD": "1",
    "CIV5_FC_V26_SPACE_CONV": "1",
    "CIV5_FC_STRICT_AUDIT": "1",
    "CIV5_FC_RECORD_SEAT0_ONLY": "1",
    "CIV5_FC_TEST_TRACE_SCORES": "1",
    "CIV5_FC_FCT1_FP32": "1",
    "CIV5_FC_PATH2_SHADOW_LABEL": "0",
    "CIV5_FC_PATH2_SPACE": "0",
    "CIV5_FC_PATH2_MACRO": "0",
    "CIV5_FC_PATH2_TACTICS": "0",
    "CIV5_FC_PATH2_DIPLO": "0",
    "CIV5_FC_PATH2_WAR_PORTFOLIO": "off",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
}

# Canonical 6-probe strict hidden-state FoW suites spanning all 3 maps + active major war.
# Zero overlap with protected promotion (970001..970072) or sealed Deity (900001..900036) seeds.
WAR_MID_PROBES: List[Tuple[int, str, int]] = [
    (991022, "Pangaea", 60),
    (960001, "Pangaea", 40),
    (960003, "Archipelago", 40),
    (960030, "Pangaea", 90),
    (960050, "Continents", 95),
    (991040, "Pangaea", 55),
]
DEFAULT_PROBES: List[Tuple[int, str, int]] = [
    (991022, "Pangaea", 50),
    (960001, "Pangaea", 40),
    (960003, "Archipelago", 40),
    (960030, "Pangaea", 90),
    (960050, "Continents", 95),
    (991040, "Pangaea", 45),
]
ALT_3MAP_PROBES: List[Tuple[int, str, int]] = [
    (991022, "Pangaea", 65),
    (991040, "Pangaea", 60),
    (960003, "Archipelago", 40),
    (960050, "Continents", 99),
    (991025, "Pangaea", 90),
    (960030, "Pangaea", 80),
]
WAR_T65_PROBES: List[Tuple[int, str, int]] = [
    (991022, "Pangaea", 65),
    (960001, "Pangaea", 40),
    (960003, "Archipelago", 40),
    (960030, "Pangaea", 90),
    (960050, "Continents", 95),
    (991040, "Pangaea", 45),
]
WAR_T115_PROBES: List[Tuple[int, str, int]] = [
    (991022, "Pangaea", 115),
    (960001, "Pangaea", 40),
    (960003, "Archipelago", 40),
    (960030, "Pangaea", 90),
    (960050, "Continents", 95),
    (991040, "Pangaea", 55),
]
WAR_LATE_PROBES: List[Tuple[int, str, int]] = [
    (991022, "Pangaea", 135),
    (960001, "Pangaea", 40),
    (960003, "Archipelago", 40),
    (960030, "Pangaea", 125),
    (960050, "Continents", 95),
    (991040, "Pangaea", 85),
]
WAR_MID_LATE_PROBES: List[Tuple[int, str, int]] = [
    (991022, "Pangaea", 60),
    (960001, "Pangaea", 40),
    (960003, "Archipelago", 40),
    (960030, "Pangaea", 125),
    (960050, "Continents", 95),
    (991040, "Pangaea", 85),
]
PROBE_SETS: Dict[str, List[Tuple[int, str, int]]] = {
    "war_mid": WAR_MID_PROBES,
    "primary": DEFAULT_PROBES,
    "alt_3map": ALT_3MAP_PROBES,
    "war_t65": WAR_T65_PROBES,
    "war_t115": WAR_T115_PROBES,
    "war_late": WAR_LATE_PROBES,
    "war_mid_late": WAR_MID_LATE_PROBES,
}


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


_PROBE_CACHE_SCHEMA_VERSION = 1
_PROBE_CACHE_LOCK = threading.Lock()
_PROBE_MEM_CACHE: Dict[Tuple[str, str], Dict[str, Any]] = {}
_CONTROL_ARM_MARKERS: Tuple[str, ...] = ("_shuf", "_null", "_ctrl", "_perm")


def clear_probe_cache() -> None:
    """Clear the in-process FoW probe result cache."""
    with _PROBE_CACHE_LOCK:
        _PROBE_MEM_CACHE.clear()


def canonical_env_sha(env_map: Mapping[str, Any]) -> str:
    """Bind the probe environment to the contents of referenced policy files."""
    items = sorted((str(k), str(v)) for k, v in env_map.items())
    payload: Dict[str, Any] = {"env": items}
    if env_map.get("CIV5_FC_REPLAY_SCRIPT"):
        payload["replay_sha256"] = sha_file(Path(env_map["CIV5_FC_REPLAY_SCRIPT"]))
    ens_raw = str(env_map.get("CIV5_FC_ENSEMBLE_WEIGHTS") or "").strip()
    if ens_raw:
        ens_hashes: List[Tuple[str, str]] = []
        for p_str in ens_raw.split(":"):
            p_str = p_str.strip()
            if not p_str:
                continue
            p = Path(p_str)
            ens_hashes.append((p_str, sha_file(p) if p.is_file() else ""))
        payload["ensemble_member_shas"] = ens_hashes
    for _ck in ("CIV5_FC_CRITIC_ENCODER", "CIV5_FC_CRITIC_HEAD"):
        _cp_raw = str(env_map.get(_ck) or "").strip()
        if _cp_raw:
            _cp = Path(_cp_raw)
            payload[f"sha_{_ck}"] = sha_file(_cp) if _cp.is_file() else ""
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def probe_cache_key(
    *,
    binary_sha: str,
    checkpoint_sha: str,
    env_sha: str,
    seed: int,
    map_name: str,
    turn: int,
) -> str:
    """Strict content-addressed cache key for a single FoW mutation probe."""
    payload = {
        "v": _PROBE_CACHE_SCHEMA_VERSION,
        "binary_sha": str(binary_sha),
        "checkpoint_sha": str(checkpoint_sha),
        "env_sha": str(env_sha),
        "seed": int(seed),
        "map_name": str(map_name),
        "turn": int(turn),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _load_cached_probe(cache_dir: Path, key: str) -> Optional[Dict[str, Any]]:
    mem_k = (str(cache_dir), key)
    with _PROBE_CACHE_LOCK:
        hit = _PROBE_MEM_CACHE.get(mem_k)
        if hit is not None:
            return copy.deepcopy(hit)
    path = cache_dir / f"{key}.json"
    if not path.is_file():
        return None
    try:
        blob = json.loads(path.read_text(encoding="utf-8"))
        if (
            not isinstance(blob, dict)
            or blob.get("schema_version") != _PROBE_CACHE_SCHEMA_VERSION
            or blob.get("cache_key") != key
            or not isinstance(blob.get("result"), dict)
            or not isinstance(blob["result"].get("passed"), bool)
        ):
            return None
        res = blob["result"]
    except Exception:
        return None
    with _PROBE_CACHE_LOCK:
        _PROBE_MEM_CACHE[mem_k] = copy.deepcopy(res)
    return copy.deepcopy(res)


def _store_cached_probe(cache_dir: Path, key: str, result: Dict[str, Any]) -> None:
    if not isinstance(result, dict) or not isinstance(result.get("passed"), bool):
        return
    mem_k = (str(cache_dir), key)
    snap = copy.deepcopy(result)
    with _PROBE_CACHE_LOCK:
        _PROBE_MEM_CACHE[mem_k] = snap
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        path = cache_dir / f"{key}.json"
        tmp_path = cache_dir / f".{key}.{os.getpid()}.{threading.get_ident()}.tmp"
        blob = {
            "schema_version": _PROBE_CACHE_SCHEMA_VERSION,
            "cache_key": key,
            "result": snap,
        }
        tmp_path.write_text(json.dumps(blob, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp_path, path)
    except Exception:
        pass


def should_certify_arm(
    eval_metrics: Optional[Mapping[str, Any]],
    *,
    arm_name: str = "",
    force: bool = False,
) -> Tuple[bool, str]:
    """Return `(True, reason)` iff an offline arm should run expensive local FoW cert.

    Skips control/null/shuffled/permuted arms (`_shuf`, `_null`, `_ctrl`, `_perm`)
    and non-positive offline-margin arms (`op_margin <= 0.0` or
    `val_opening_margin_mean <= 0.0`) unless `force=True`.
    """
    if force:
        return True, "forced"
    name_lc = str(arm_name or "").strip().lower()
    if name_lc:
        for marker in _CONTROL_ARM_MARKERS:
            bare = marker.lstrip("_")
            if marker in name_lc or name_lc == bare or name_lc.startswith(f"{bare}_") or f"-{bare}" in name_lc:
                return False, f"control_or_null_arm:{marker}"
    metrics: Mapping[str, Any] = eval_metrics if isinstance(eval_metrics, Mapping) else {}
    nested_val = metrics.get("final_val") if isinstance(metrics.get("final_val"), Mapping) else {}
    for metric_key in ("op_margin", "val_opening_margin_mean"):
        val = metrics.get(metric_key)
        if val is None and metric_key in nested_val:
            val = nested_val.get(metric_key)
        if val is not None:
            try:
                fval = float(val)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(fval) or fval <= 0.0:
                return False, f"non_positive_{metric_key}:{fval}"
    return True, "ok"


def single_policy_frontier_env(binary: Path, checkpoint: Path) -> Dict[str, str]:
    """Pin the live frontier replay to a single model and the selected engine."""
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("CIV5_FOW_TEST_", "CIV5_FC_ENSEMBLE_", "CIV5_FC_CRITIC_"))}
    env.update(CIV5_FOW_TEST_BINARY=str(binary.resolve()),
               CIV5_FOW_TEST_ELITE=str(checkpoint.resolve()),
               CIV5_FOW_TEST_CHECKPOINT_SHA256=sha_file(checkpoint))
    return env


def diagnose_cert_failure_mode(reasons: Sequence[str]) -> str:
    """Classify a failed FoW cert into passed | harness_coverage_miss | parity_error | trace_divergence."""
    rs = [str(r or "") for r in reasons if str(r or "").strip()]
    if not rs:
        return "passed"
    if any("unexplained failure" in r or "probe_exception" in r or "retry_exception" in r for r in rs):
        return "trace_divergence"
    if any("parity" in r for r in rs):
        return "parity_error"
    return "harness_coverage_miss"


def verify_single_policy_certificate(cert: Dict[str, Any], binary: Path, checkpoint: Path) -> Tuple[bool, str]:
    """Bind a strict, completed single-policy certificate to both evaluated files."""
    if cert.get("passed") is not True:
        return False, "cert_json_passed_not_true"
    if cert.get("frontier_water_passed") is not True:
        return False, "cert_json_frontier_water_not_true"
    if cert.get("ensemble_sha256"):
        return False, "unexpected_ensemble"
    parity = cert.get("parity") or {}
    error = parity.get("max_abs_diff")
    if (parity.get("feat_dtype") != "fp32" or parity.get("n_checked") != 200
            or type(error) not in (float, int) or not 0 <= error < 5e-5):
        return False, "invalid_parity"
    for field, path in (("checkpoint", checkpoint), ("engine", binary)):
        if not path.is_file() or cert.get(f"{field}_sha256") != sha_file(path):
            return False, f"{field}_sha_mismatch"
    return True, "ok"


def _equal_objs(xs: Sequence[Any], ys: Sequence[Any]) -> bool:
    if len(xs) != len(ys) or not xs:
        return False
    for a, b in zip(xs, ys):
        for field, val in vars(a).items():
            if not np.array_equal(val, getattr(b, field)):
                return False
    return True


def _run_local_game(
    work_dir: Path,
    *,
    binary: Path,
    checkpoint: Path,
    seed: int,
    map_name: str,
    turns: int,
    env_map: Dict[str, str],
) -> Dict[str, Any]:
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    local_db = work_dir / "equal.db"
    shutil.copyfile(DEFAULT_DB, local_db)
    lua_flags = fc_eval._discover_lua_flags(Path(DEFAULT_LUA))
    map_arg = map_name if map_name.endswith(".lua") else f"{map_name}.lua"
    cmd = [
        str(binary),
        "--db", str(local_db),
        "--text-db", "",
        "--logs", "",
        *lua_flags,
        "--map", map_arg,
        "--size", "WORLDSIZE_SMALL",
        "--speed", "GAMESPEED_QUICK",
        "--handicap", "HANDICAP_PRINCE",
        "--players", "6",
        "--turns", str(turns),
        "--seed", str(seed),
        "--summary", str(work_dir / "summary.csv"),
        "--events", str(work_dir / "events.csv"),
        "--wars", str(work_dir / "wars.csv"),
    ]
    env = {k: v for k, v in os.environ.items() if not k.startswith("CIV5_")}
    env.update(env_map)
    env["CIV5_FULL_CONTROL_MASK"] = "1"
    env["CIV5_FC_WEIGHTS"] = str(checkpoint)
    if not str(env.get("CIV5_FC_TEMP") or "").strip():
        env["CIV5_FC_TEMP"] = "0.000"
    env["CIV5_FC_FEAT_SCHEMA"] = "2"
    env["CIV5_VARIANT_MASK"] = "1"
    env["CIV5_NN_OPPONENT_HANDICAP"] = "HANDICAP_KING"
    env["CIV5_NN_OPPONENT_HANDICAP_PCT"] = "100"
    env["CIV5_FC_AUDIT_PATH"] = str(work_dir / "audit.json")
    env["CIV5_FC_TRACE_PATH"] = str(work_dir / "trace.jsonl")
    if Path(DEFAULT_MIMALLOC).is_file():
        env["LD_PRELOAD"] = DEFAULT_MIMALLOC

    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
    (work_dir / "stderr.log").write_text(proc.stderr + "\n" + proc.stdout, encoding="utf-8")
    audit_path = work_dir / "audit.json"
    cp_leak, unhandled = -1, -1
    if audit_path.is_file():
        aud = json.loads(audit_path.read_text(encoding="utf-8"))
        tot = aud.get("totals") if isinstance(aud.get("totals"), dict) else {}
        cp_leak = int(tot.get("orders_cp_leak", aud.get("cp_leak_total", aud.get("cp_leak", -1))))
        unhandled = int(tot.get("unhandled_events", aud.get("unhandled_total", aud.get("unhandled", -1))))
    return {"rc": proc.returncode, "cp_leak": cp_leak, "unhandled": unhandled}


_PER_TOKEN = ("type_id", "mask", "hex_qr", "feat", "rel_id", "n_active")
_TOK_EMP, _TOK_OWN_CITY, _TOK_OPP_CIV, _TOK_OWN_UNIT, _TOK_ENEMY_UNIT = 0, 3, 5, 7, 8
# Empire-token columns derived from the set of met rivals (capF[21..23]).
_MET_DERIVED_EMP_COLS = {21, 22, 23}


_TOK_SETTLE = 9


def _settle_terrain_reveal(a: Any, b: Any, r: int, prefix: Sequence[Any], own: Sequence[Sequence[int]]) -> bool:
    """True only for a settle-site token whose newly sighted neighbours carry the probe's
    grass<->plains swap (Bug #368, 991022@64).

    The terrain mutation touches never-revealed plots only and swaps 1 food for 1 production.
    Settle tokens sum yields over *visible* adjacent plots, so a mid-turn own-unit move that
    newly reveals a mutated neighbour legitimately shifts food/prod/score. Fail closed unless:
    same hex, only cols {0 food/20, 1 prod/15, 9 score/40} differ, the shift conserves
    food+prod with a non-zero integer swap and the exact score identity (food + 1.1*prod),
    the site's features are new in this frame (absent or different in the previous same-turn
    frame of the unmutated run), and an own unit/city stands within 3 hexes of the site.
    """
    x, y = tuple(int(v) for v in a.hex_qr[r]), tuple(int(v) for v in b.hex_qr[r])
    if x != y or not a.mask[r] or not b.mask[r] or int(b.type_id[r]) != _TOK_SETTLE:
        return False
    cols = set(int(c) for c in np.flatnonzero(a.feat[r] != b.feat[r]))
    if not cols or cols - {0, 1, 9}:
        return False
    d_food = (float(b.feat[r, 0]) - float(a.feat[r, 0])) * 20.0
    d_prod = (float(b.feat[r, 1]) - float(a.feat[r, 1])) * 15.0
    d_score = (float(b.feat[r, 9]) - float(a.feat[r, 9])) * 40.0
    k = round(d_food)
    if k == 0 or abs(d_food - k) > 1e-3 or abs(d_food + d_prod) > 1e-3:
        return False
    if abs(d_score - (d_food + 1.1 * d_prod)) > 1e-3:
        return False
    if not prefix:
        return False
    prev = prefix[-1]
    for j in np.flatnonzero(prev.mask):
        if (int(prev.type_id[j]) == _TOK_SETTLE and tuple(int(v) for v in prev.hex_qr[j]) == x
                and np.array_equal(prev.feat[j], a.feat[r])):
            return False  # Site unchanged in the unmutated run: nothing was newly revealed.
    return any(_hex_distance(a, x, o) <= 3 for o in own)


def _hex_distance(world: Any, a: Sequence[int], b: Sequence[int]) -> int:
    dq, dr = (int(x) - int(y) for x, y in zip(a, b))
    width = int(getattr(world, "map_w", 0)) if getattr(world, "wrap_x", False) else 0
    offsets = (-width, 0, width) if width > 0 else (0,)
    return min(max(abs(dq + dx), abs(dr), abs(dq + dx + dr)) for dx in offsets)


def _align_kept_rows(big: Any, small: Any, keep: Sequence[int], nb: int) -> Optional[List[int]]:
    """Return an aligned row-index list into `big` matching `small[:nb]`, or None.

    First checks exact in-order alignment. If only `type_id == 8` (enemy unit) rows are
    permuted due to frozen v17 `std::sort` equal-priority tie-swaps (Bug #335), returns the
    strict 1-to-1 bijection ONLY when every non-enemy row stays at its exact index with
    bit-identical `(type_id, hex_qr, feat)`, every kept enemy row matches a unique `small`
    enemy row with bit-identical `(hex_qr, feat)`, and `rel_id` matches bit-identically.
    """
    keep_list = list(keep)
    if (
        np.array_equal(big.type_id[keep_list], small.type_id[:nb])
        and np.array_equal(big.hex_qr[keep_list], small.hex_qr[:nb])
        and (
            not (hasattr(big, "rel_id") and np.ndim(big.rel_id) == 2)
            or np.array_equal(big.rel_id[np.ix_(keep_list, keep_list)], small.rel_id[:nb, :nb])
        )
    ):
        return keep_list

    if not np.array_equal(big.type_id[keep_list], small.type_id[:nb]):
        return None
    non_en = [i for i in range(nb) if int(small.type_id[i]) != _TOK_ENEMY_UNIT]
    if not all(
        np.array_equal(big.hex_qr[keep_list[i]], small.hex_qr[i])
        and np.array_equal(big.feat[keep_list[i]], small.feat[i])
        for i in non_en
    ):
        return None
    en_slots = [i for i in range(nb) if int(small.type_id[i]) == _TOK_ENEMY_UNIT]
    buckets: Dict[Tuple[int, int, bytes], List[int]] = {}
    for i in en_slots:
        r_big = keep_list[i]
        sig = (int(big.hex_qr[r_big, 0]), int(big.hex_qr[r_big, 1]), big.feat[r_big].tobytes())
        buckets.setdefault(sig, []).append(r_big)
    aligned = list(keep_list)
    for i in en_slots:
        sig = (int(small.hex_qr[i, 0]), int(small.hex_qr[i, 1]), small.feat[i].tobytes())
        cand_rows = buckets.get(sig)
        if not cand_rows:
            return None
        aligned[i] = cand_rows.pop(0)
    if hasattr(big, "rel_id") and np.ndim(big.rel_id) == 2:
        if not np.array_equal(big.rel_id[np.ix_(aligned, aligned)], small.rel_id[:nb, :nb]):
            return None
    return aligned


def _find_extra_enemy_rows(
    big: Any, small: Any, na: int, nb: int, seen: set, own: Sequence[Tuple[int, int]]
) -> Optional[List[int]]:
    """Find exact subsequence alignment removing 1..4 newly-visible nearby enemy-unit rows.

    Returns dropped row indices in `big` only when every dropped row is a newly sighted
    enemy unit (`type_id == 8`, hex not in `seen`, hex distance <= 3 from an own unit/city)
    and the remaining rows match `small` identically in `type_id`, `hex_qr`, and `rel_id`
    (allowing strictly bit-identical equal-priority `type_id == 8` tie-swaps, Bug #335).
    """
    from collections import Counter
    from itertools import combinations, product

    k = na - nb
    if k < 1 or k > 4:
        return None
    big_keys = [(int(big.type_id[r]), tuple(int(v) for v in big.hex_qr[r])) for r in range(na)]
    small_keys = [(int(small.type_id[r]), tuple(int(v) for v in small.hex_qr[r])) for r in range(nb)]
    c_big, c_small = Counter(big_keys), Counter(small_keys)
    if c_small - c_big:
        return None
    extra_counts = c_big - c_small
    if sum(extra_counts.values()) != k:
        return None
    # Every extra token must be a newly-sighted nearby enemy unit.
    per_key_choices: List[List[Tuple[int, ...]]] = []
    for (tok, hx), cnt in extra_counts.items():
        if tok != _TOK_ENEMY_UNIT or hx in seen:
            return None
        if not any(_hex_distance(big, hx, o) <= 3 for o in own):
            return None
        matching_rows = [r for r, key in enumerate(big_keys) if key == (tok, hx)]
        per_key_choices.append(list(combinations(matching_rows, cnt)))

    for choice_groups in product(*per_key_choices):
        drop = sorted(r for grp in choice_groups for r in grp)
        drop_set = set(drop)
        keep = [r for r in range(na) if r not in drop_set]
        if _align_kept_rows(big, small, keep, nb) is not None:
            return drop
    return None


def _classify_token_presence(a: Any, b: Any, prefix: Sequence[Any], seen: set) -> Optional[Dict[str, Any]]:
    """Explain a first divergence where 1..4 world tokens exist in one run only.

    The hidden-unit probe hops hidden enemy units one hex. Two rule-driven consequences are
    possible once the seat acts:
      1. One or more newly sighted nearby enemy units (up to 4, e.g. a stacked combat+civilian
         pair or two co-sighted hexes) exist in one run only, optionally triggering C++
         `DIRTY_ENEMY_REVEALED_4` (`plan_probs` fresh recompute while `mem` stays identical)
         and/or revealing an adjacent newly-sighted major city's mutated HP.
      2. For a single extra token, BNW contact rules flip `isHasMet`, adding one rival-civ
         token and updating only `_MET_DERIVED_EMP_COLS` (with `plan_probs` and `mem` identical).
    Returns None (fail closed) on anything else.
    """
    ra, rb = np.flatnonzero(a.mask), np.flatnonzero(b.mask)
    delta = abs(len(ra) - len(rb))
    if delta < 1 or delta > 4:
        return None
    big, small = (a, b) if len(ra) > len(rb) else (b, a)
    na, nb = max(len(ra), len(rb)), min(len(ra), len(rb))
    if not (np.array_equal(np.flatnonzero(big.mask), np.arange(na))
            and np.array_equal(np.flatnonzero(small.mask), np.arange(nb))):
        return None
    non_pt_diffs = [
        k for k, v in vars(big).items()
        if k not in _PER_TOKEN and not np.array_equal(v, getattr(small, k))
    ]
    # `plan_probs` is the model's own output computed during EncodeWorld and legitimately
    # recomputes on `DIRTY_ENEMY_REVEALED_4` (enemy revealed within 4 hexes). `mem` and all
    # other metadata are pre-frame inputs and must always match bit-identically.
    plan_only_meta_diff = (non_pt_diffs == ["plan_probs"])
    if non_pt_diffs and not plan_only_meta_diff:
        return None
    if hasattr(big, "n_active") and (int(big.n_active) != na or int(small.n_active) != nb):
        return None
    # Padding rows must match. Masked-out type ids keep stale values and are ignored.
    for f in ("hex_qr", "feat"):
        x, y = getattr(big, f), getattr(small, f)
        if not np.array_equal(x[na:], y[na:]):
            return None
        if na < len(x):
            for pad_r in range(nb, na):
                if not np.array_equal(x[na], y[pad_r]):
                    return None

    extra = "unmutated" if big is a else "mutated"
    own = [tuple(int(v) for v in small.hex_qr[r]) for r in range(nb)
           if small.type_id[r] in (_TOK_OWN_CITY, _TOK_OWN_UNIT)]

    # Path 1: 1..4 newly visible nearby enemy-unit tokens (handles stacked/co-sighted units
    # and DIRTY_ENEMY_REVEALED_4 plan_probs refresh).
    drop = _find_extra_enemy_rows(big, small, na, nb, seen, own)
    if drop is not None:
        drop_set = set(drop)
        keep = [r for r in range(na) if r not in drop_set]
        aligned = _align_kept_rows(big, small, keep, nb)
        if aligned is None:
            aligned = keep
        diff = big.feat[aligned] != small.feat[:nb]
        dropped_hexes = [tuple(int(v) for v in big.hex_qr[r]) for r in drop]
        if diff.any():
            # After removing the extra enemy units, `_find_extra_enemy_rows` has already
            # verified identical `type_id`, `hex_qr`, and `rel_id` on every kept row.
            # Only two rule-driven residuals are permitted (matching `_classify_mid_turn_reveal`):
            #   (a) newly seen visible major city HP (`type_id==4`, col 2) adjacent to a dropped hex,
            #   (b) same-hex enemy-unit swap (`type_id==8`, `hx not in seen`, `dist<=3` to own unit/city).
            changes = np.argwhere(diff)
            ok_residual = True
            has_city_hp = False
            has_enemy_swap = False
            for r, col in changes:
                r_i = int(r)
                t_i = int(small.type_id[r_i])
                hx = tuple(int(v) for v in small.hex_qr[r_i])
                if t_i == 4:
                    if (int(col) != 2 or small.feat[r_i, 8] != 1
                            or small.feat[r_i, 9] != 0 or hx in seen
                            or not any(_hex_distance(small, h, hx) == 1 for h in dropped_hexes)):
                        ok_residual = False
                        break
                    has_city_hp = True
                elif t_i == _TOK_ENEMY_UNIT:
                    if hx in seen or not any(_hex_distance(small, hx, o) <= 3 for o in own):
                        ok_residual = False
                        break
                    has_enemy_swap = True
                else:
                    ok_residual = False
                    break
            if ok_residual:
                if has_city_hp and has_enemy_swap:
                    kind_name = "enemy_unit_swap_and_city_hp"
                    diff_types = [4, _TOK_ENEMY_UNIT]
                elif has_city_hp:
                    kind_name = "enemy_unit_and_city_hp"
                    diff_types = [4, _TOK_ENEMY_UNIT]
                else:
                    kind_name = "enemy_unit_presence_and_swap"
                    diff_types = [_TOK_ENEMY_UNIT]
                return {
                    "kind": kind_name,
                    "extra_in": extra,
                    "extra_count": len(drop),
                    "plan_emergency": plan_only_meta_diff,
                    "diff_types": diff_types,
                }
        else:
            return {
                "kind": "enemy_unit_presence",
                "extra_in": extra,
                "extra_count": len(drop),
                "plan_emergency": plan_only_meta_diff,
                "diff_types": [_TOK_ENEMY_UNIT],
            }

    # Path 1b (Bug #334b): 1..4 newly-visible nearby enemy units in `big` plus 1..2 newly-visible
    # nearby enemy units in `small` where every unmatched enemy unit in `small` is a 1-hex hop
    # partner of an unmatched enemy unit in `big` (simultaneous extra unit reveal + 1-hex hop).
    from collections import Counter
    from itertools import combinations, product

    big_keys = [(int(big.type_id[r]), tuple(int(v) for v in big.hex_qr[r])) for r in range(na)]
    small_keys = [(int(small.type_id[r]), tuple(int(v) for v in small.hex_qr[r])) for r in range(nb)]
    c_big, c_small = Counter(big_keys), Counter(small_keys)
    only_big_c = c_big - c_small
    only_small_c = c_small - c_big
    n_only_big = sum(only_big_c.values())
    n_only_small = sum(only_small_c.values())
    if (
        1 <= n_only_small <= 2
        and 1 <= n_only_big <= 4
        and (n_only_big - n_only_small) == delta
        and all(
            tok == _TOK_ENEMY_UNIT
            and hx not in seen
            and any(_hex_distance(big, hx, o) <= 3 for o in own)
            for (tok, hx) in only_big_c
        )
        and all(
            tok == _TOK_ENEMY_UNIT
            and hx not in seen
            and any(_hex_distance(small, hx, o) <= 3 for o in own)
            for (tok, hx) in only_small_c
        )
    ):
        big_hexes = [hx for (_, hx), cnt in only_big_c.items() for _ in range(cnt)]
        small_hexes = [hx for (_, hx), cnt in only_small_c.items() for _ in range(cnt)]
        # Every unmatched newly-sighted enemy unit in `small` must have a 1-hex hop partner in `big`.
        if all(any(_hex_distance(big, sh, bh) == 1 for bh in big_hexes) for sh in small_hexes):
            big_choices = [
                list(combinations([r for r, key in enumerate(big_keys) if key == k], cnt))
                for k, cnt in only_big_c.items()
            ]
            small_choices = [
                list(combinations([r for r, key in enumerate(small_keys) if key == k], cnt))
                for k, cnt in only_small_c.items()
            ]
            for bg in product(*big_choices):
                drop_b = sorted(r for grp in bg for r in grp)
                keep_b = [r for r in range(na) if r not in set(drop_b)]
                for sg in product(*small_choices):
                    drop_s = sorted(r for grp in sg for r in grp)
                    keep_s = [r for r in range(nb) if r not in set(drop_s)]
                    if not (
                        np.array_equal(big.type_id[keep_b], small.type_id[keep_s])
                        and np.array_equal(big.hex_qr[keep_b], small.hex_qr[keep_s])
                    ):
                        continue
                    if hasattr(big, "rel_id") and np.ndim(big.rel_id) == 2:
                        if not np.array_equal(
                            big.rel_id[np.ix_(keep_b, keep_b)],
                            small.rel_id[np.ix_(keep_s, keep_s)],
                        ):
                            continue
                    if np.array_equal(big.feat[keep_b], small.feat[keep_s]):
                        return {
                            "kind": "enemy_unit_presence_and_hop",
                            "extra_in": extra,
                            "extra_count": delta,
                            "hopped_count": n_only_small,
                            "plan_emergency": plan_only_meta_diff,
                            "diff_types": [_TOK_ENEMY_UNIT],
                        }

    # Path 1c (Bug #334a): 1..4 newly-visible nearby enemy units PLUS 1 newly met rival-civ
    # token (BNW first-contact triggered simultaneously by sighting the mutated enemy unit).
    # Strictly requires bit-identical plan_probs/mem, stable prefix met count, and kept feat
    # diffs confined exclusively to `_MET_DERIVED_EMP_COLS` on `_TOK_EMP`.
    if (
        not plan_only_meta_diff
        and not only_small_c
        and only_big_c.get((_TOK_OPP_CIV, (-1, -1)), 0) == 1
        and delta >= 2
    ):
        non_civ_extra = {k: cnt for k, cnt in only_big_c.items() if k != (_TOK_OPP_CIV, (-1, -1))}
        n_enemy_extra = sum(non_civ_extra.values())
        if (
            1 <= n_enemy_extra <= 4
            and n_enemy_extra + 1 == delta
            and all(
                tok == _TOK_ENEMY_UNIT
                and hx not in seen
                and any(_hex_distance(big, hx, o) <= 3 for o in own)
                for (tok, hx) in non_civ_extra
            )
        ):
            n_met = int(np.sum(small.type_id[:nb] == _TOK_OPP_CIV))
            stable = all(int(np.sum((w.type_id == _TOK_OPP_CIV) & (w.mask > 0))) == n_met for w in prefix)
            if stable:
                opp_rows = [r for r in range(na) if int(big.type_id[r]) == _TOK_OPP_CIV]
                enemy_choices = [
                    list(combinations([r for r, key in enumerate(big_keys) if key == k], cnt))
                    for k, cnt in non_civ_extra.items()
                ]
                for opp_r in opp_rows:
                    for eg in product(*enemy_choices):
                        drop_all = sorted([opp_r] + [r for grp in eg for r in grp])
                        drop_set = set(drop_all)
                        keep = [r for r in range(na) if r not in drop_set]
                        if not (
                            np.array_equal(big.type_id[keep], small.type_id[:nb])
                            and np.array_equal(big.hex_qr[keep], small.hex_qr[:nb])
                        ):
                            continue
                        if hasattr(big, "rel_id") and np.ndim(big.rel_id) == 2:
                            if not np.array_equal(
                                big.rel_id[np.ix_(keep, keep)],
                                small.rel_id[:nb, :nb],
                            ):
                                continue
                        diff = big.feat[keep] != small.feat[:nb]
                        kept_types = big.type_id[keep]
                        ok_1c = True
                        has_city_hp_1c = False
                        for r_i in np.flatnonzero(diff.any(axis=1)):
                            r_idx = int(r_i)
                            t_i = int(kept_types[r_idx])
                            cols = set(np.flatnonzero(diff[r_idx]).tolist())
                            if t_i == _TOK_EMP and cols <= _MET_DERIVED_EMP_COLS:
                                continue
                            hx = tuple(int(v) for v in small.hex_qr[r_idx])
                            if (
                                t_i == 4
                                and cols == {2}
                                and small.feat[r_idx, 8] == 1
                                and small.feat[r_idx, 9] == 0
                                and hx not in seen
                            ):
                                has_city_hp_1c = True
                                continue
                            ok_1c = False
                            break
                        if ok_1c:
                            return {
                                "kind": "enemy_unit_rival_contact_and_city_hp" if has_city_hp_1c else "enemy_unit_and_rival_contact",
                                "extra_in": extra,
                                "extra_count": n_enemy_extra,
                                "diff_types": ([4, _TOK_OPP_CIV, _TOK_ENEMY_UNIT] if has_city_hp_1c else [_TOK_OPP_CIV, _TOK_ENEMY_UNIT]),
                            }

    # Path 2: Single newly met rival-civ token (strictly requires bit-identical plan_probs).
    if delta != 1 or plan_only_meta_diff:
        return None
    rows = [k for k in range(na)
            if np.array_equal(np.delete(big.type_id[:na], k), small.type_id[:nb])
            and np.array_equal(np.delete(big.hex_qr[:na], k, axis=0), small.hex_qr[:nb])]
    for k in rows:
        if hasattr(big, "rel_id") and np.ndim(big.rel_id) == 2:
            rel = np.delete(np.delete(big.rel_id[:na, :na], k, axis=0), k, axis=1)
            if not np.array_equal(rel, small.rel_id[:nb, :nb]):
                continue
        if int(big.type_id[k]) != _TOK_OPP_CIV:
            continue
        diff = np.delete(big.feat[:na], k, axis=0) != small.feat[:nb]
        kept_types = np.delete(big.type_id[:na], k)
        n_met = int(np.sum(small.type_id[:nb] == _TOK_OPP_CIV))
        stable = all(int(np.sum((w.type_id == _TOK_OPP_CIV) & (w.mask > 0))) == n_met for w in prefix)
        bad_rows = [r for r in np.flatnonzero(diff.any(axis=1))
                    if kept_types[r] != _TOK_EMP
                    or not set(np.flatnonzero(diff[r]).tolist()) <= _MET_DERIVED_EMP_COLS]
        if bad_rows or not stable:
            continue
        return {"kind": "rival_contact", "extra_in": extra, "diff_types": [_TOK_OPP_CIV]}
    return None


_SUB_DIPLOMACY_PROACTIVE = 12
_INCOMING_TAGS = ("incoming_reject", "incoming_accept")


def _load_choice_tags(fct1_path: Path) -> List[Tuple[int, int, Tuple[str, ...]]]:
    """Per-decision `(turn, sub_id, candidate tags)` from the probe's recorded choices."""
    rows = []
    with (Path(fct1_path).with_suffix("") / "choices.jsonl").open(encoding="utf-8") as f:
        for line in f:
            j = json.loads(line)
            rows.append((int(j["turn"]), int(j["sub_id"]), tuple(c["tag"] for c in j["candidates"])))
    return rows


def _align_scripted_prefix(paths: Sequence[Path], turn: int, common: int) -> Optional[List[List[Any]]]:
    """Align BC records with neural decisions only after comparing the entire common prefix.

    ScriptedReplayBrain records matching commands in BC but does not score them in FCT1.
    Never discard a script difference or explain a command after an incoming request.
    """
    prefixes, aligned = [], []
    for path in paths:
        prefix, tags = [], []
        with (path.with_suffix("") / "choices.jsonl").open(encoding="utf-8") as source:
            for line in source:
                row = json.loads(line)
                scripted = row.get("origin") == "replay_script"
                if row.get("seat") != 0 or row.get("origin") not in ("neural", "replay_script"):
                    return None
                if row["turn"] <= turn:
                    if scripted and len(tags) > common:
                        return None
                    if scripted or len(tags) < common:
                        prefix.append(line)
                if not scripted:
                    tags.append((row["turn"], row["sub_id"], tuple(c["tag"] for c in row["candidates"])))
        prefixes.append(prefix)
        aligned.append(tags)
    return aligned if prefixes[0] == prefixes[1] else None


def _classify_post_turn_incoming(
    s0: Any,
    s1: Any,
    turn: int,
    f0: Path,
    f1: Path,
    *,
    min_epoch: Optional[int] = None,
) -> Dict[str, Any]:
    """Explain a divergence made only of rival-initiated deal requests after the seat's turn.

    Rivals move after the seat within a turn and may react to the mutated world. Their
    offers reach the seat as accept/reject decisions carrying the same turn number, and
    may encode a fresh post-rival-move world frame at `world_epoch_id >= min_epoch`.
    Verb ids are shared with seat-initiated diplomacy, so the recorded candidate tags
    decide. Everything the seat saw and chose before the first request must be identical.
    """
    reject: Dict[str, Any] = {"verdict": "NON_WORLD_DIFF"}
    full = [[d for d in s.decisions if d.seat == 0] for s in (s0, s1)]
    ds = [[d for d in x if d.turn <= turn] for x in full]
    n = min(len(ds[0]), len(ds[1]))
    i = next((j for j in range(n) if not _equal_objs([ds[0][j]], [ds[1][j]])), n)
    if min_epoch is not None:
        i_ep = min(
            next((j for j, d in enumerate(ds[0]) if int(d.world_epoch_id) >= int(min_epoch)), len(ds[0])),
            next((j for j, d in enumerate(ds[1]) if int(d.world_epoch_id) >= int(min_epoch)), len(ds[1])),
        )
        i = min(i, i_ep)
    raw_tail = [d for k in (0, 1) for d in ds[k][i:]]
    reject.update({
        "n_dec": [len(ds[0]), len(ds[1])],
        "first_div_idx": int(i),
        "tail_turns": sorted({int(d.turn) for d in raw_tail})[:8],
        "tail_sub_ids": sorted({int(getattr(d, "sub_id", -1)) for d in raw_tail})[:8],
    })
    if not raw_tail or not any(d.turn == turn for d in ds[0][:i]):
        reject["detail"] = "empty_tail_or_no_prior_turn_decision"
        return reject
    if any(d.turn != turn or int(getattr(d, "sub_id", -1)) != _SUB_DIPLOMACY_PROACTIVE for d in raw_tail):
        reject["detail"] = "non_proactive_diplo_in_tail"
        return reject
    tags = [_load_choice_tags(f) for f in (f0, f1)]
    if any(len(tg) > len(decisions) for decisions, tg in zip(full, tags)):
        aligned = _align_scripted_prefix((f0, f1), turn, i)
        if aligned is None:
            return reject
        tags = aligned
    for ds_all, tg in zip(full, tags):
        if len(tg) != len(ds_all) or any((int(d.turn), int(d.sub_id)) != t[:2] for d, t in zip(ds_all, tg)):
            return reject
    tail = [(d, tags[k][i + j]) for k in (0, 1) for j, d in enumerate(ds[k][i:])]
    if not tail or not any(d.turn == turn for d in ds[0][:i]):
        return reject
    for d, t in tail:
        if d.turn != turn or int(d.sub_id) != _SUB_DIPLOMACY_PROACTIVE or t[2] != _INCOMING_TAGS:
            return reject
    ep = min(int(d.world_epoch_id) for d, _ in tail)
    if min_epoch is not None:
        ep = min(ep, int(min_epoch))
    ws = [[w for w in s.worlds if w.seat == 0 and w.turn <= turn and int(w.world_epoch_id) < ep] for s in (s0, s1)]
    if not _equal_objs(*ws):
        return reject
    return {"verdict": "LEGIT_REVEAL", "kind": "post_turn_incoming_deal", "epoch": ep,
            "identical_turn_decisions_before": sum(d.turn == turn for d in ds[0][:i]),
            "divergent_requests": [len(ds[0]) - i, len(ds[1]) - i]}


def _reordered_enemy_hop(a: Any, b: Any, changed: np.ndarray, seen: set, previous: Any) -> bool:
    """Explain one newly visible unit changing sort priority with distance to our cities.

    Called only after identical metadata, relations and decision prefixes. Removing the
    moved row must restore the exact original order, including previously seen units.
    This only authorizes a retry, never a passing probe.
    """
    if (len(changed) < 2 or np.any(np.diff(changed) != 1)
            or np.shape(getattr(a, "rel_id", None)) != (len(a.mask), len(a.mask))
            or not np.all(a.mask[changed]) or not np.all(a.type_id[changed] == _TOK_ENEMY_UNIT)):
        return False

    def positions(w, token):
        return {tuple(w.hex_qr[j]) for j in np.flatnonzero(w.mask) if w.type_id[j] == token}

    cities = positions(a, _TOK_OWN_CITY)
    arrivals = positions(a, _TOK_OWN_UNIT) - positions(previous, _TOK_OWN_UNIT)
    if not cities or not arrivals:
        return False
    # Increasing distance lowers priority. Try either direction of the stable shift.
    for src, dst in ((a, b), (b, a)):
        i, j = int(changed[0]), int(changed[-1])
        x, y = tuple(src.hex_qr[i]), tuple(dst.hex_qr[j])
        if x in seen or y in seen or _hex_distance(a, x, y) != 1:
            continue
        if not any(max(_hex_distance(a, h, u) for h in (x, y)) <= 3 for u in arrivals):
            continue
        dx, dy = (min(_hex_distance(a, h, c) for c in cities) for h in (x, y))
        if dy != dx + 1 or dy > 50:
            continue
        if (src.feat[i, 7] != np.float32(dx / 25) or dst.feat[j, 7] != np.float32(dy / 25)
                or not np.array_equal(np.flatnonzero(src.feat[i] != dst.feat[j]), [7])):
            continue
        order = np.arange(len(a.mask))
        order[i:j + 1] = np.roll(changed, 1)
        if (np.array_equal(src.hex_qr[i + 1:j + 1], dst.hex_qr[i:j])
                and np.array_equal(src.feat[i + 1:j + 1], dst.feat[i:j])
                and np.array_equal(src.rel_id, dst.rel_id[np.ix_(order, order)])):
            return True
    return False


def _classify_mid_turn_reveal(f0: Path, f1: Path, turn: int) -> Dict[str, Any]:
    s0 = read_cpp_fct1_stream(str(f0), allow_truncated=False)
    s1 = read_cpp_fct1_stream(str(f1), allow_truncated=False)
    worlds = [[w for w in s.worlds if w.seat == 0 and w.turn <= turn] for s in (s0, s1)]
    for i, (a, b) in enumerate(zip(*worlds)):
        if not _equal_objs([a], [b]):
            break
    else:
        return _classify_post_turn_incoming(s0, s1, turn, f0, f1)
    prefix = [w for w in worlds[0][:i] if w.turn == turn]
    ep = a.world_epoch_id
    pre = [[d for d in s.decisions if d.seat == 0 and d.world_epoch_id < ep and d.turn <= turn]
           for s in (s0, s1)]
    if (not prefix or a.turn != turn or b.turn != turn or b.world_epoch_id != ep
            or not any(d.turn == turn for d in pre[0]) or not _equal_objs(*pre)):
        return {
            "verdict": "PREFIX_DIFF",
            "world_idx": int(i),
            "turn_a": int(a.turn),
            "turn_b": int(b.turn),
            "epoch_a": int(ep),
            "epoch_b": int(b.world_epoch_id),
            "n_prefix_frames": len(prefix),
            "pre_decisions_equal": bool(_equal_objs(*pre)),
            "has_turn_decision_before": bool(any(d.turn == turn for d in pre[0])),
        }
    # Check whether `ep` is already a post-turn rival-initiated incoming deal frame
    # encoded after rivals moved on `turn` (all worlds/decisions < ep bit-identical,
    # and every decision >= ep on `turn` in both runs is `sub=12 incoming_reject/accept`).
    post_inc = _classify_post_turn_incoming(s0, s1, turn, f0, f1, min_epoch=int(ep))
    if post_inc.get("verdict") == "LEGIT_REVEAL":
        return post_inc
    # The city intervention changes HP only. Feature 8 means visible now,
    # feature 9 identifies minor civs. Enemy units are emitted only in sight.
    # Validate metadata before considering a distance-driven enemy reorder.
    reject = {"verdict": "UNEXPLAINED_WORLD_DIFF", "epoch": int(ep)}
    seen = {tuple(w.hex_qr[r]) for w in prefix for r in np.flatnonzero(w.mask)
            if w.type_id[r] == 8 or (w.type_id[r] == 4 and w.feat[r, 8] == 1)}
    if any(not np.array_equal(v, getattr(b, k)) for k, v in vars(a).items()
           if k not in ("feat", "hex_qr")):
        kind = _classify_token_presence(a, b, prefix, seen)
        if kind is None:
            return reject
        return {"verdict": "LEGIT_REVEAL", "epoch": int(ep), **kind,
                "identical_turn_frames_before": len(prefix),
                "identical_turn_decisions_before": sum(d.turn == turn for d in pre[0])}
    changed = np.flatnonzero(np.any(a.feat != b.feat, axis=1) |
                              np.any(a.hex_qr != b.hex_qr, axis=1))
    if not len(changed):
        return reject
    if _reordered_enemy_hop(a, b, changed, seen, prefix[-1]):
        return {"verdict": "LEGIT_REVEAL", "epoch": int(ep), "diff_types": [8],
                "reordered_enemy_hop": True, "identical_turn_frames_before": len(prefix),
                "identical_turn_decisions_before": sum(d.turn == turn for d in pre[0])}
    own = [tuple(int(v) for v in a.hex_qr[j]) for j in np.flatnonzero(a.mask)
           if int(a.type_id[j]) in (_TOK_OWN_CITY, _TOK_OWN_UNIT)]
    for r in changed:
        x, y = tuple(a.hex_qr[r]), tuple(b.hex_qr[r])
        cols = set(np.flatnonzero(a.feat[r] != b.feat[r]))
        if not a.mask[r] or x in seen or y in seen:
            return reject
        if a.type_id[r] == 4:
            if x != y or cols != {2} or a.feat[r, 8] != 1 or a.feat[r, 9] != 0:
                return reject
        elif a.type_id[r] == 8:
            # The unit probe moves hidden units to neighbouring hexes: either the same
            # newly-sighted unit is offset by 1 hex (distance-only col 7 diff), or a
            # different hidden unit hopped onto the exact newly-revealed nearby hex.
            same_hex_swap = (x == y and any(_hex_distance(a, x, o) <= 3 for o in own))
            one_hex_hop = (_hex_distance(a, x, y) == 1 and not (cols - {7}))
            if not (one_hex_hop or same_hex_swap):
                return reject
        elif a.type_id[r] == _TOK_SETTLE:
            if not _settle_terrain_reveal(a, b, int(r), prefix, own):
                return reject
        else:
            return reject
    return {"verdict": "LEGIT_REVEAL", "epoch": int(ep),
            "identical_turn_frames_before": len(prefix),
            "identical_turn_decisions_before": sum(d.turn == turn for d in pre[0]),
            "diff_types": sorted(set(map(int, a.type_id[changed])))}


def _has_initial_visible_major_city(worlds: Sequence[Any], turn: int) -> bool:
    """The HP mutation runs before movement. Later sightings cannot be targets."""
    first = next((w for w in worlds if w.turn == turn), None)
    if first is None:
        raise ValueError(f"no initial world for turn {turn}")
    return bool(np.any((first.type_id == 4) & (first.mask > 0) &
                       (first.feat[:, 8] == 1) & (first.feat[:, 9] == 0)))


def run_probe(
    td: Path,
    *,
    binary: Path,
    checkpoint: Path,
    env_map: Dict[str, str],
    seed: int,
    map_name: str,
    turn: int,
    keep_fct1_out: Optional[Path] = None,
) -> Dict[str, Any]:
    data: List[Any] = []
    pos = False
    has_vis_city = 0
    city_counts = [0, 0]
    mm_hidden: List[Any] = []
    scores_cnt = 0
    fct_paths: List[Path] = []
    for mutate in (0, 1, 2):
        if mutate == 2 and not has_vis_city:
            break
        key = f"{seed}_{turn}_{mutate}"
        dest = td / key
        f = td / f"{key}.fct1"
        opt = dict(env_map)
        opt["CIV5_FC_FCT1_PATH"] = str(f)
        opt["CIV5_FC_RECORD_BC_PATH"] = str(dest / "choices.jsonl")
        if mutate:
            opt["CIV5_FC_TEST_MUTATE_HIDDEN_TURN"] = str(turn)
            opt["CIV5_FC_TEST_CITY_PROBE"] = "hidden" if mutate == 1 else "visible"
        info = _run_local_game(
            dest, binary=binary, checkpoint=checkpoint, seed=seed, map_name=map_name, turns=turn + 3, env_map=opt
        )
        assert info["rc"] == 0 and info["cp_leak"] == 0 and info["unhandled"] == 0, f"probe failed: {info}"
        log = (dest / "stderr.log").read_text(encoding="utf-8", errors="replace")
        lines = [l for l in log.splitlines() if l.startswith(("[fc_scores]", "[fc_job]")) and int(l.split()[1]) <= turn]
        scores = [l.split() for l in lines if l.startswith("[fc_scores]")]
        scores_cnt = len(scores)
        mm = re.findall(r"path2_fow_test. seat=0 turn=(\d+) mutated_hidden_plots=(\d+) mutated_hidden_units=(\d+)", log)
        if mutate:
            assert len(mm) == 1 and int(mm[0][0]) == turn and min(map(int, mm[0][1:])) > 0, f"no mutation: {mm}"
            if mutate == 1:
                mm_hidden = [list(mm[0])]
        else:
            assert not mm, f"unexpected mutation on mutate=0: {mm}"
        s = read_cpp_fct1_stream(str(f), allow_truncated=False)
        assert s.header.dtype_name == "fp32"
        d = [x for x in s.decisions if x.seat == 0 and x.turn <= turn]
        w = [x for x in s.worlds if x.seat == 0 and x.turn <= turn]
        assert d and d[-1].turn == turn and w
        event: List[str] = []
        for fn, col in (("events", 2), ("summary", 1)):
            event += [
                l for l in (dest / f"{fn}.csv").read_text(encoding="utf-8").splitlines()[1:]
                if ",turn_time," not in l and int(l.split(",")[0]) <= turn and l.split(",")[col] == "0"
            ]
        trace = [l for l in (dest / "trace.jsonl").read_text(encoding="utf-8").splitlines() if json.loads(l)["turn"] <= turn]
        wars = [
            r for r in csv.DictReader((dest / "wars.csv").open(encoding="utf-8"))
            if int(r["turn"]) == turn and 0 in (int(r["a"]), int(r["b"])) and max(int(r["a"]), int(r["b"])) < 6
        ]
        if mutate == 0:
            has_vis_city = _has_initial_visible_major_city(w, turn)
            if keep_fct1_out is not None:
                shutil.copyfile(f, keep_fct1_out)
        if mutate:
            m_city = re.findall(r"fc_city_probe. (hidden|visible) (\d+) (\d+)", log)
            expected = "hidden" if mutate == 1 else "visible"
            assert len(m_city) == 1 and m_city[0][0] == expected and int(m_city[0][1]) > 0, (
                f"missing or invalid {expected} city probe log: {m_city}"
            )
            if mutate == 1:
                city_counts = [int(m_city[0][1]), int(m_city[0][2])]
            else:
                for f1, f2 in zip(data[0][1], w):
                    if f1.turn == f2.turn == turn and np.array_equal(f1.hex_qr, f2.hex_qr) and np.array_equal(f1.type_id, f2.type_id):
                        vis = (f1.type_id == 4) & (f1.feat[:, 8] == 1) & (f1.feat[:, 9] == 0) & (f1.mask > 0)
                        if np.any(f1.feat[vis, 2] != f2.feat[vis, 2]):
                            pos = True
                break
        choices = [l for l in (dest / "choices.jsonl").read_text(encoding="utf-8").splitlines() if json.loads(l)["turn"] <= turn]
        data.append((d, w, lines, event, trace, wars, choices))
        fct_paths.append(f)

    x, y = data[0], data[1]
    checks = [_equal_objs(x[i], y[i]) for i in (0, 1)] + [bool(x[i]) and x[i] == y[i] for i in (2, 3, 4, 6)]
    passed = all(checks)
    why = None
    if not passed:
        why = _classify_mid_turn_reveal(fct_paths[0], fct_paths[1], turn)
    return {
        "seed": seed,
        "map": map_name,
        "t": turn,
        "hidden": mm_hidden,
        "decisions": len(x[0]),
        "worlds": len(x[1]),
        "scores": scores_cnt,
        "trace": len(x[4]),
        "active_major_war": bool(x[5]),
        "checks": checks,
        "passed": passed,
        "city": city_counts,
        "visible_city_positive": pos,
        "why": why,
    }


def _run_probe_cached(
    td: Path,
    *,
    binary: Path,
    checkpoint: Path,
    binary_sha: str,
    checkpoint_sha: str,
    env_map: Dict[str, str],
    env_sha: str,
    seed: int,
    map_name: str,
    turn: int,
    keep_fct1_out: Optional[Path] = None,
    use_cache: bool = True,
    cache_dir: Optional[Path] = None,
) -> Tuple[Dict[str, Any], bool]:
    """Run `run_probe` with deterministic cross-suite disk+memory caching.

    NEVER serves or stores cached entries when `keep_fct1_out is not None`, so live
    FP32 parity always reads a freshly generated `.fct1` file.
    """
    can_cache = bool(use_cache and keep_fct1_out is None and cache_dir is not None)
    ckey: Optional[str] = None
    if can_cache and cache_dir is not None:
        ckey = probe_cache_key(
            binary_sha=binary_sha,
            checkpoint_sha=checkpoint_sha,
            env_sha=env_sha,
            seed=seed,
            map_name=map_name,
            turn=turn,
        )
        cached = _load_cached_probe(cache_dir, ckey)
        if cached is not None:
            return cached, True

    res = run_probe(
        td,
        binary=binary,
        checkpoint=checkpoint,
        env_map=env_map,
        seed=seed,
        map_name=map_name,
        turn=turn,
        keep_fct1_out=keep_fct1_out,
    )
    if can_cache and ckey is not None and cache_dir is not None:
        _store_cached_probe(cache_dir, ckey, res)
    return res, False


def certify_arm(
    *,
    key: str,
    binary: Path,
    checkpoint: Path,
    env_overrides: Dict[str, str],
    out_json: Path,
    probes: Sequence[Tuple[int, str, int]],
    use_cache: bool = True,
    cache_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    env_map = dict(BASE_ENV)
    env_map.update(env_overrides)
    binary_sha = sha_file(binary)
    checkpoint_sha = sha_file(checkpoint)
    env_sha = canonical_env_sha(env_map)
    resolved_cache_dir: Optional[Path] = None
    if use_cache:
        resolved_cache_dir = (
            Path(cache_dir).resolve()
            if cache_dir is not None
            else (out_json.parent / ".fow_probe_cache").resolve()
        )
    passing: List[Dict[str, Any]] = []
    explained: List[Dict[str, Any]] = []
    reasons: List[str] = []
    cache_hits = 0

    tmp_base = "/dev/shm" if Path("/dev/shm").is_dir() else None
    with tempfile.TemporaryDirectory(dir=tmp_base) as td_str:
        td = Path(td_str)
        parity_fct1 = td / "parity_ref.fct1"

        def _exec_one(
            idx_job: Tuple[int, Tuple[int, str, int]],
        ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[str], int]:
            idx, (seed, mp, turn) = idx_job
            p_list: List[Dict[str, Any]] = []
            e_list: List[Dict[str, Any]] = []
            r_list: List[str] = []
            hits = 0
            keep_f = parity_fct1 if idx == len(probes) - 1 else None
            try:
                res, hit = _run_probe_cached(
                    td,
                    binary=binary,
                    checkpoint=checkpoint,
                    binary_sha=binary_sha,
                    checkpoint_sha=checkpoint_sha,
                    env_map=env_map,
                    env_sha=env_sha,
                    seed=seed,
                    map_name=mp,
                    turn=turn,
                    keep_fct1_out=keep_f,
                    use_cache=use_cache,
                    cache_dir=resolved_cache_dir,
                )
                if hit:
                    hits += 1
            except Exception as exc:
                msg = f"probe_exception {seed}@{turn}: {type(exc).__name__}: {exc}"
                print(f"[fow-cert:{key}] {msg}", flush=True)
                r_list.append(msg)
                return p_list, e_list, r_list, hits
            tag = " [CACHE_HIT]" if hit else ""
            print(f"[fow-cert:{key}] {seed} {mp} T{turn}{tag} passed={res['passed']} war={res['active_major_war']} city={res['city']} vis_pos={res['visible_city_positive']} why={res['why']}", flush=True)
            if res["passed"]:
                p_list.append(res)
            elif (res.get("why") or {}).get("verdict") == "LEGIT_REVEAL":
                e_list.append(res)
                # Retry up to 3 high-yield neighboring turns (t-1, t+1, max(15, t-5)),
                # plus at most 1 extra turn (max(15, t-15)) ONLY when every attempt so far
                # is post_turn_incoming_deal. Still requires a 100% bit-exact passing probe
                # and fails closed immediately on any unexplained diff.
                retry_turns = [
                    t for t in dict.fromkeys((turn - 1, turn + 1, max(15, turn - 5)))
                    if t >= 1 and t != turn
                ]
                all_post_turn_deal = ((res.get("why") or {}).get("kind") == "post_turn_incoming_deal")
                idx_r = 0
                extended = False
                while idx_r < len(retry_turns):
                    alt_t = retry_turns[idx_r]
                    idx_r += 1
                    try:
                        res2, hit2 = _run_probe_cached(
                            td,
                            binary=binary,
                            checkpoint=checkpoint,
                            binary_sha=binary_sha,
                            checkpoint_sha=checkpoint_sha,
                            env_map=env_map,
                            env_sha=env_sha,
                            seed=seed,
                            map_name=mp,
                            turn=alt_t,
                            keep_fct1_out=None,
                            use_cache=use_cache,
                            cache_dir=resolved_cache_dir,
                        )
                        if hit2:
                            hits += 1
                    except Exception as exc:
                        msg = f"retry_exception {seed}@{alt_t}: {type(exc).__name__}: {exc}"
                        print(f"[fow-cert:{key}] {msg}", flush=True)
                        r_list.append(msg)
                        break
                    tag2 = " [CACHE_HIT]" if hit2 else ""
                    print(f"[fow-cert:{key}] retry {seed} {mp} T{alt_t}{tag2} passed={res2['passed']} war={res2['active_major_war']} city={res2['city']} vis_pos={res2['visible_city_positive']}", flush=True)
                    if res2["passed"]:
                        p_list.append(res2)
                        break
                    elif (res2.get("why") or {}).get("verdict") == "LEGIT_REVEAL":
                        e_list.append(res2)
                        if (res2.get("why") or {}).get("kind") != "post_turn_incoming_deal":
                            all_post_turn_deal = False
                        if idx_r == len(retry_turns) and all_post_turn_deal and not extended:
                            extended = True
                            extra_t = max(15, turn - 15)
                            if extra_t >= 1 and extra_t != turn and extra_t not in retry_turns:
                                retry_turns.append(extra_t)
                    else:
                        r_list.append(f"unexplained failure {seed}@{alt_t}: {res2.get('why')}")
                        break
                else:
                    r_list.append(f"no full passing probe on seed {seed}")
            else:
                r_list.append(f"unexplained failure {seed}@{turn}: {res.get('why')}")
            return p_list, e_list, r_list, hits

        cert_workers = min(4, max(2, os.cpu_count() or 2))
        with concurrent.futures.ThreadPoolExecutor(max_workers=cert_workers) as ex:
            for p_l, e_l, r_l, h_cnt in ex.map(_exec_one, list(enumerate(probes))):
                passing.extend(p_l)
                explained.extend(e_l)
                reasons.extend(r_l)
                cache_hits += h_cnt

        needs_single_parity = bool(
            env_map.get("CIV5_FC_ENSEMBLE_WEIGHTS")
            or env_map.get("CIV5_FC_PLAN_BIAS")
            or (str(env_map.get("CIV5_FC_MACRO_EPS") or "").strip() not in ("", "0", "0.0", "0.000"))
            or (env_map.get("CIV5_FC_TEMP") not in (None, "", "0", "0.0", "0.000"))
        )
        if needs_single_parity:
            # Verify live ensemble/plan-bias/temp FoW invariance on all probes above, and check primary checkpoint FP32 parity cleanly.
            single_env = dict(env_map)
            for _k in (
                "CIV5_FC_ENSEMBLE_WEIGHTS",
                "CIV5_FC_ENSEMBLE_MODE",
                "CIV5_FC_CRITIC_ENCODER",
                "CIV5_FC_CRITIC_HEAD",
                "CIV5_FC_CRITIC_THETA",
                "CIV5_FC_CRITIC_THETA_OFF",
                "CIV5_FC_CRITIC_DIFF_ID",
                "CIV5_FC_PLAN_BIAS",
                "CIV5_FC_PLAN_BIAS_STRENGTH",
                "CIV5_FC_PLAN_START_TURN",
                "CIV5_FC_PLAN_END_TURN",
                "CIV5_FC_PLAN_SUB_MASK",
                "CIV5_FC_MACRO_EPS",
                "CIV5_FC_SEED",
            ):
                single_env.pop(_k, None)
            single_env["CIV5_FC_TEMP"] = "0"
            single_fct1 = td / "parity_single.fct1"
            single_env["CIV5_FC_FCT1_PATH"] = str(single_fct1)
            p_seed, p_map, p_turn = probes[-1]
            s_info = _run_local_game(
                td / "parity_single_game",
                binary=binary,
                checkpoint=checkpoint,
                seed=p_seed,
                map_name=p_map,
                turns=p_turn + 1,
                env_map=single_env,
            )
            if s_info != {"rc": 0, "cp_leak": 0, "unhandled": 0}:
                reasons.append(f"parity_single game failed: {s_info}")
                par = {"n_checked": 0, "max_abs_diff": 1.0, "feat_dtype": "error"}
            else:
                if load_cvfc_binary is None or verify_live_fct1_logprob_parity is None:
                    raise RuntimeError("torch/civ_ai parity dependencies unavailable")
                par = verify_live_fct1_logprob_parity(
                    single_fct1, load_cvfc_binary(str(checkpoint)), temperature=0.0, max_decisions=200
                )
        elif parity_fct1.is_file():
            if load_cvfc_binary is None or verify_live_fct1_logprob_parity is None:
                raise RuntimeError("torch/civ_ai parity dependencies unavailable")
            par = verify_live_fct1_logprob_parity(
                parity_fct1, load_cvfc_binary(str(checkpoint)), temperature=0.0, max_decisions=200
            )
        else:
            par = {"n_checked": 0, "max_abs_diff": 1.0, "feat_dtype": "missing"}

    if env_map.get("CIV5_FC_REPLAY_SCRIPT") and canonical_env_sha(env_map) != env_sha:
        reasons.append("replay policy changed during certification")
    if len(passing) < 4:
        reasons.append(f"fewer than 4 passing probes ({len(passing)})")
    if len({p["map"] for p in passing}) < 3:
        reasons.append("fewer than 3 maps")
    if not any(p["active_major_war"] and p["city"][1] > 0 for p in passing):
        reasons.append("no active-war hidden city probe")
    # `visible_city_positive` compares mutate=0 vs mutate=2 (visible-city HP probe at turn start)
    # independently of mutate=1 (hidden-state probe), so a `LEGIT_REVEAL` retry that passed its
    # visible positive control before retrying an earlier turn still proves the probe is live.
    if not any(p["visible_city_positive"] for p in (*passing, *explained)):
        reasons.append("no visible positive control")
    if not (par.get("n_checked") == 200 and float(par.get("max_abs_diff", 1.0)) < 5e-5 and par.get("feat_dtype") == "fp32"):
        reasons.append(f"parity failed: {par}")

    ens_sha = [
        sha_file(Path(p))
        for p in str(env_map.get("CIV5_FC_ENSEMBLE_WEIGHTS", "") or "").split(":")
        if p.strip()
    ]
    cert = {
        "key": key,
        "passed": len(reasons) == 0,
        "reasons": reasons,
        "failure_mode": diagnose_cert_failure_mode(reasons),
        "engine_sha256": binary_sha,
        "checkpoint_sha256": checkpoint_sha,
        "ensemble_sha256": ens_sha,
        "env": env_map,
        "env_sha256": env_sha,
        "parity": par,
        "cache_hits": int(cache_hits),
        "passing_probes": passing,
        "explained_mid_turn_reveals": explained,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(cert, indent=2) + "\n", encoding="utf-8")
    print(f"[fow-cert:{key}] FINAL passed={cert['passed']} reasons={reasons} parity_max={par.get('max_abs_diff')} cache_hits={cache_hits}", flush=True)
    return cert


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Strict local hidden-state FoW certificate runner")
    ap.add_argument("--key", required=True)
    ap.add_argument("--binary", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--macro", default="0")
    ap.add_argument("--space", default="0")
    ap.add_argument("--tactics", default="0")
    ap.add_argument("--diplo", default="0")
    ap.add_argument("--war-seed", type=int, default=991040)
    ap.add_argument("--war-turn", type=int, default=50)
    ap.add_argument("--extra-probe", action="append", default=[], help="Optional extra seed:Map:turn probe (e.g. 1000438:Pangaea:210)")
    ap.add_argument("--ensemble-weights", default="", help="Optional colon-separated extra .cvfc ensemble member paths")
    ap.add_argument("--ensemble-mode", default="prob", choices=["prob", "logit"], help="Ensemble combination mode")
    ap.add_argument("--cache-dir", default="", help="Optional directory for cross-suite FoW probe cache")
    ap.add_argument("--no-cache", action="store_true", help="Disable cross-suite FoW probe cache")
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args(argv)

    probes = [
        (int(args.war_seed), "Pangaea", int(args.war_turn)),
        (960001, "Pangaea", 40),
        (960050, "Continents", 99),
        (960030, "Archipelago", 140),
    ]
    for spec in args.extra_probe:
        s_str, m_str, t_str = spec.split(":", 2)
        probes.append((int(s_str), m_str, int(t_str)))
    env_ov = {
        "CIV5_FC_PATH2_MACRO": str(args.macro),
        "CIV5_FC_PATH2_SPACE": str(args.space),
        "CIV5_FC_PATH2_TACTICS": str(args.tactics),
        "CIV5_FC_PATH2_DIPLO": str(args.diplo),
    }
    if str(args.ensemble_weights).strip():
        resolved_ens = ":".join(str(Path(p).resolve()) for p in str(args.ensemble_weights).split(":") if p.strip())
        env_ov["CIV5_FC_ENSEMBLE_WEIGHTS"] = resolved_ens
        env_ov["CIV5_FC_ENSEMBLE_MODE"] = str(args.ensemble_mode)
    cert = certify_arm(
        key=args.key,
        binary=Path(args.binary).resolve(),
        checkpoint=Path(args.checkpoint).resolve(),
        env_overrides=env_ov,
        out_json=Path(args.out_json).resolve(),
        probes=probes,
        use_cache=not args.no_cache,
        cache_dir=Path(args.cache_dir).resolve() if str(args.cache_dir).strip() else None,
    )
    return 0 if cert["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
