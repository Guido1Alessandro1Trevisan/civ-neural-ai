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
     automatically retry nearby turns (`t-1`, `t+1`, `t-5`, `t-10`, `t-15`) so the seed still gets
     a full passing probe.
  4. Verifies live FP32 C++<->Python log-prob parity `< 5e-5` on 200 decisions.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT / "scripts"), str(REPO_ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from civ_ai.civ5.models.pure_civformer import load_cvfc_binary  # noqa: E402
from civ_ai.civ5.training.fct1_stream_reader import (  # noqa: E402
    read_cpp_fct1_stream,
    verify_live_fct1_logprob_parity,
)
import fc_eval  # noqa: E402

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
PROBE_SETS: Dict[str, List[Tuple[int, str, int]]] = {
    "war_mid": WAR_MID_PROBES,
    "primary": DEFAULT_PROBES,
    "alt_3map": ALT_3MAP_PROBES,
    "war_t65": WAR_T65_PROBES,
    "war_t115": WAR_T115_PROBES,
    "war_late": WAR_LATE_PROBES,
}


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def single_policy_frontier_env(binary: Path, checkpoint: Path) -> Dict[str, str]:
    """Pin the live frontier replay to a single model and the selected engine."""
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("CIV5_FOW_TEST_", "CIV5_FC_ENSEMBLE_"))}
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


def _hex_distance(world: Any, a: Sequence[int], b: Sequence[int]) -> int:
    dq, dr = (int(x) - int(y) for x, y in zip(a, b))
    width = int(getattr(world, "map_w", 0)) if getattr(world, "wrap_x", False) else 0
    offsets = (-width, 0, width) if width > 0 else (0,)
    return min(max(abs(dq + dx), abs(dr), abs(dq + dx + dr)) for dx in offsets)


def _find_extra_enemy_rows(
    big: Any, small: Any, na: int, nb: int, seen: set, own: Sequence[Tuple[int, int]]
) -> Optional[List[int]]:
    """Find exact subsequence alignment removing 1..4 newly-visible nearby enemy-unit rows.

    Returns dropped row indices in `big` only when every dropped row is a newly sighted
    enemy unit (`type_id == 8`, hex not in `seen`, hex distance <= 3 from an own unit/city)
    and the remaining rows match `small` identically in `type_id`, `hex_qr`, and `rel_id`.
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
        if not (
            np.array_equal(big.type_id[keep], small.type_id[:nb])
            and np.array_equal(big.hex_qr[keep], small.hex_qr[:nb])
        ):
            continue
        if hasattr(big, "rel_id") and np.ndim(big.rel_id) == 2:
            if not np.array_equal(big.rel_id[np.ix_(keep, keep)], small.rel_id[:nb, :nb]):
                continue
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
        diff = big.feat[keep] != small.feat[:nb]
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
    # Fail closed on reordered tokens, different metadata and previously visible hexes.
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


def certify_arm(
    *,
    key: str,
    binary: Path,
    checkpoint: Path,
    env_overrides: Dict[str, str],
    out_json: Path,
    probes: Sequence[Tuple[int, str, int]],
) -> Dict[str, Any]:
    env_map = dict(BASE_ENV)
    env_map.update(env_overrides)
    passing: List[Dict[str, Any]] = []
    explained: List[Dict[str, Any]] = []
    reasons: List[str] = []

    with tempfile.TemporaryDirectory(dir="/dev/shm") as td_str:
        td = Path(td_str)
        parity_fct1 = td / "parity_ref.fct1"

        def _exec_one(idx_job: Tuple[int, Tuple[int, str, int]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[str]]:
            idx, (seed, mp, turn) = idx_job
            p_list: List[Dict[str, Any]] = []
            e_list: List[Dict[str, Any]] = []
            r_list: List[str] = []
            keep_f = parity_fct1 if idx == len(probes) - 1 else None
            try:
                res = run_probe(td, binary=binary, checkpoint=checkpoint, env_map=env_map, seed=seed, map_name=mp, turn=turn, keep_fct1_out=keep_f)
            except Exception as exc:
                msg = f"probe_exception {seed}@{turn}: {type(exc).__name__}: {exc}"
                print(f"[fow-cert:{key}] {msg}", flush=True)
                r_list.append(msg)
                return p_list, e_list, r_list
            print(f"[fow-cert:{key}] {seed} {mp} T{turn} passed={res['passed']} war={res['active_major_war']} city={res['city']} vis_pos={res['visible_city_positive']} why={res['why']}", flush=True)
            if res["passed"]:
                p_list.append(res)
            elif res.get("why", {}).get("verdict") == "LEGIT_REVEAL":
                e_list.append(res)
                # Retry neighboring turn so this seed still gets a full passing probe.
                # For post-turn rival incoming deals (Seat 0's entire turn T was bit-identical,
                # then a rival at war reacted to its own mutated city during the rival's turn),
                # prolonged wars can span >15 turns; extend the search further back ONLY when
                # every attempt on this seed so far is post_turn_incoming_deal. Still requires
                # a 100% bit-exact passing probe and fails closed on any unexplained diff.
                retry_turns = list(dict.fromkeys((
                    turn - 1, turn + 1, max(15, turn - 5),
                    max(15, turn - 10), max(15, turn - 15),
                )))
                all_post_turn_deal = (res.get("why", {}).get("kind") == "post_turn_incoming_deal")
                idx_r = 0
                extended = False
                while idx_r < len(retry_turns):
                    alt_t = retry_turns[idx_r]
                    idx_r += 1
                    try:
                        res2 = run_probe(td, binary=binary, checkpoint=checkpoint, env_map=env_map, seed=seed, map_name=mp, turn=alt_t)
                    except Exception as exc:
                        msg = f"retry_exception {seed}@{alt_t}: {type(exc).__name__}: {exc}"
                        print(f"[fow-cert:{key}] {msg}", flush=True)
                        r_list.append(msg)
                        break
                    print(f"[fow-cert:{key}] retry {seed} {mp} T{alt_t} passed={res2['passed']} war={res2['active_major_war']} city={res2['city']} vis_pos={res2['visible_city_positive']}", flush=True)
                    if res2["passed"]:
                        p_list.append(res2)
                        break
                    elif res2.get("why", {}).get("verdict") == "LEGIT_REVEAL":
                        e_list.append(res2)
                        if res2.get("why", {}).get("kind") != "post_turn_incoming_deal":
                            all_post_turn_deal = False
                        if idx_r == len(retry_turns) and all_post_turn_deal and not extended:
                            extended = True
                            for extra_t in (max(15, turn - 25), max(15, turn - 35), max(15, turn - 45)):
                                if extra_t != turn and extra_t not in retry_turns:
                                    retry_turns.append(extra_t)
                    else:
                        r_list.append(f"unexplained failure {seed}@{alt_t}: {res2.get('why')}")
                        break
                else:
                    r_list.append(f"no full passing probe on seed {seed}")
            else:
                r_list.append(f"unexplained failure {seed}@{turn}: {res.get('why')}")
            return p_list, e_list, r_list

        cert_workers = min(4, max(2, os.cpu_count() or 2))
        with concurrent.futures.ThreadPoolExecutor(max_workers=cert_workers) as ex:
            for p_l, e_l, r_l in ex.map(_exec_one, list(enumerate(probes))):
                passing.extend(p_l)
                explained.extend(e_l)
                reasons.extend(r_l)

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
                par = verify_live_fct1_logprob_parity(
                    single_fct1, load_cvfc_binary(str(checkpoint)), temperature=0.0, max_decisions=200
                )
        elif parity_fct1.is_file():
            par = verify_live_fct1_logprob_parity(
                parity_fct1, load_cvfc_binary(str(checkpoint)), temperature=0.0, max_decisions=200
            )
        else:
            par = {"n_checked": 0, "max_abs_diff": 1.0, "feat_dtype": "missing"}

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
        "engine_sha256": sha_file(binary),
        "checkpoint_sha256": sha_file(checkpoint),
        "ensemble_sha256": ens_sha,
        "env": env_map,
        "parity": par,
        "passing_probes": passing,
        "explained_mid_turn_reveals": explained,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(cert, indent=2) + "\n", encoding="utf-8")
    print(f"[fow-cert:{key}] FINAL passed={cert['passed']} reasons={reasons} parity_max={par.get('max_abs_diff')}", flush=True)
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
    )
    return 0 if cert["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
