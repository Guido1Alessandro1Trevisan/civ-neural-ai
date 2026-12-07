#!/usr/bin/env python3
"""Unified Parameterized Save-Fork Bank Builder (`--preset {midgame,defense,space}`).

Consolidates `fc_build_save_bank.py`, `fc_build_v21_defense_bank.py`, and
`fc_build_v22_space_bank.py` into one canonical CLI with strictly disjoint seed blocks
and mandatory full 64-hex uncompressed SHA256 verification:

  - `--preset midgame` (`--profile v19` -> seeds 8_000_001+, `--profile v20` -> 8_500_001+):
      Balanced opening/midgame forks across all 8 curriculum rungs.
  - `--preset defense` (seeds 8_800_001+):
      Zero-leakage FoW paired Threatened-Border vs Matched Quiet-Border saves (1-to-1
      matched on different seeds by rung, map, fork_turn +-5, cities, military units).
  - `--preset space` (seeds 8_910_001+):
      Backwards-chaining ERA_FUTURE Space-closing bank with negative-control greedy
      filtering (rejecting auto-wins) across 7 strata (`s5_close`, `s4_parts`, `s3_parts`,
      `s1_2_parts`, `s0_post_apollo`, `pre_apollo`, `late_threat`).
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

MAPS: Tuple[str, ...] = ("Pangaea.lua", "Continents.lua", "Archipelago.lua")

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_GAME_OVER_RE = re.compile(
    r"game over on turn\s+(\d+):\s+winning team\s+(-?\d+),\s+victory type\s+(-?\d+)",
    re.I,
)

# ============================================================================
# Preset Plans & Strictly Disjoint Seed Ranges
# ============================================================================
STRATUM_PLAN_V19 = [
    # (rung_name, opp_kind, fc_mask, opp_h, opp_pct, count, fork_turns)
    ("fair_prince",     "cp",          1,  "HANDICAP_PRINCE",   100, 24, (45, 65, 85, 110)),
    ("self_play_6seat", "self_play",   63, "HANDICAP_PRINCE",   100, 16, (50, 75, 100, 130)),
    ("league_pfsp",     "league_pfsp", 63, "HANDICAP_PRINCE",   100, 16, (50, 75, 100, 130)),
    ("vs_m13",          "m13",         1,  "HANDICAP_PRINCE",   100, 12, (55, 80, 110)),
    ("king_100",        "cp",          1,  "HANDICAP_KING",     100, 12, (55, 80, 105, 130)),
    ("emperor_100",     "cp",          1,  "HANDICAP_EMPEROR",  100, 10, (55, 80, 105, 130)),
    ("immortal_100",    "cp",          1,  "HANDICAP_IMMORTAL", 100,  8, (50, 75, 100)),
    ("deity_100",       "cp",          1,  "HANDICAP_DEITY",    100,  8, (45, 65, 85)),
]

STRATUM_PLAN_V20 = [
    ("fair_prince",     "cp",          1,  "HANDICAP_PRINCE",   100, 32, (15, 25, 35, 45, 65, 85, 105, 125)),
    ("self_play_6seat", "self_play",   63, "HANDICAP_PRINCE",   100, 24, (15, 25, 35, 45, 65, 85, 105, 125)),
    ("league_pfsp",     "league_pfsp", 63, "HANDICAP_PRINCE",   100, 24, (15, 25, 35, 45, 65, 85, 105, 125)),
    ("vs_m13",          "m13",         1,  "HANDICAP_PRINCE",   100, 16, (15, 25, 35, 45, 65, 85, 105, 125)),
    ("king_100",        "cp",          1,  "HANDICAP_KING",     100, 20, (15, 25, 35, 45, 65, 85, 105, 125)),
    ("emperor_100",     "cp",          1,  "HANDICAP_EMPEROR",  100, 16, (15, 25, 35, 45, 60, 80, 100, 120)),
    ("immortal_100",    "cp",          1,  "HANDICAP_IMMORTAL", 100, 16, (15, 25, 35, 45, 60, 75,  90, 110)),
    ("deity_100",       "cp",          1,  "HANDICAP_DEITY",    100, 12, (15, 25, 35, 40, 50, 65)),
]

DEFENSE_PAIR_PLAN = [
    # (rung_name, opp_kind, fc_mask, opp_h, opp_pct, target_pairs, scout_games)
    ("fair_prince",     "cp",          1,  "HANDICAP_PRINCE",   100, 24, 96),
    ("king_100",        "cp",          1,  "HANDICAP_KING",     100, 16, 66),
    ("emperor_100",     "cp",          1,  "HANDICAP_EMPEROR",  100, 12, 54),
    ("immortal_100",    "cp",          1,  "HANDICAP_IMMORTAL", 100,  8, 42),
    ("deity_100",       "cp",          1,  "HANDICAP_DEITY",    100,  8, 42),
    ("league_pfsp",     "league_pfsp", 63, "HANDICAP_PRINCE",   100, 12, 48),
    ("self_play_6seat", "self_play",   63, "HANDICAP_PRINCE",   100, 12, 48),
    ("vs_m13",          "m13",         1,  "HANDICAP_PRINCE",   100,  8, 42),
]

SPACE_RUNG_SPECS = [
    # (rung_name, opp_h, opp_pct, is_hard, n_scout)
    ("fair_prince",     "HANDICAP_PRINCE",   100, False, 48),
    ("league_pfsp",     "HANDICAP_PRINCE",   100, False, 48),
    ("self_play_6seat", "HANDICAP_PRINCE",   100, False, 48),
    ("vs_m13",          "HANDICAP_PRINCE",   100, False, 36),
    ("king_100",        "HANDICAP_KING",     100, True,  42),
    ("emperor_100",     "HANDICAP_EMPEROR",  100, True,  42),
    ("immortal_100",    "HANDICAP_IMMORTAL", 100, True,  42),
    ("deity_100",       "HANDICAP_DEITY",    100, True,  42),
]

SPACE_STRATUM_QUOTAS: Tuple[Tuple[str, int], ...] = (
    ("s5_close",       8),
    ("s4_parts",       3),
    ("s3_parts",       2),
    ("s1_2_parts",     1),
    ("s0_post_apollo", 2),
    ("pre_apollo",     2),
    ("late_threat",    2),
)

_HDR = struct.Struct("<6I")
_FTYPE = struct.Struct("<I")
_WMETA = struct.Struct("<Iii2h4B")
_DMETA = struct.Struct("<2i4BI4h2f")


# ============================================================================
# Shared Helpers & Strict 64-Hex SHA256 Verification
# ============================================================================
def validate_sha256_64(sha: Any) -> str:
    """Assert `sha` is an exact lowercase 64-hex SHA256 digest (reject truncated hashes)."""
    s = str(sha or "").strip().lower()
    if not _SHA256_HEX_RE.match(s):
        raise ValueError(f"Invalid SHA256 digest (must be 64 hex chars): {sha!r}")
    return s


def verify_manifest_sha256(entries: Sequence[Mapping[str, Any]]) -> None:
    """Validate that every manifest entry carries a full 64-hex SHA256 digest."""
    for idx, ent in enumerate(entries):
        try:
            validate_sha256_64(ent.get("sha256"))
        except ValueError as exc:
            raise ValueError(f"Manifest entry #{idx} ({ent.get('save_id')}): {exc}") from exc


def sha256_bytes_64(raw_bytes: bytes) -> str:
    return validate_sha256_64(hashlib.sha256(raw_bytes).hexdigest())


def get_preset_config(preset: str, profile: str = "v19") -> Dict[str, Any]:
    """Return canonical preset defaults (seed start, default out-dir, bank name, plan size)."""
    p = preset.strip().lower()
    if p == "midgame":
        prof = profile.strip().lower()
        if prof not in ("v19", "v20"):
            raise ValueError(f"Invalid midgame profile: {profile!r}")
        plan = STRATUM_PLAN_V20 if prof == "v20" else STRATUM_PLAN_V19
        return {
            "preset": "midgame",
            "profile": prof,
            "bank_name": f"{prof}_midgame_save_bank",
            "default_seed_start": 8_500_001 if prof == "v20" else 8_000_001,
            "default_out_dir": f"/tmp/{prof}_save_bank",
            "target_saves": sum(row[5] for row in plan),
            "rungs": [row[0] for row in plan],
        }
    if p == "defense":
        return {
            "preset": "defense",
            "profile": "v21_defense",
            "bank_name": "v21_defense_bank",
            "default_seed_start": 8_800_001,
            "default_out_dir": "/tmp/v21_defense_bank",
            "target_saves": sum(row[5] * 2 for row in DEFENSE_PAIR_PLAN),
            "rungs": [row[0] for row in DEFENSE_PAIR_PLAN],
        }
    if p == "space":
        per_rung = sum(q for _, q in SPACE_STRATUM_QUOTAS)
        return {
            "preset": "space",
            "profile": "v22_space",
            "bank_name": "v22_space_bank",
            "default_seed_start": 8_910_001,
            "default_out_dir": "/tmp/v22_space_bank",
            "target_saves": per_rung * len(SPACE_RUNG_SPECS),
            "rungs": [row[0] for row in SPACE_RUNG_SPECS],
            "strata": dict(SPACE_STRATUM_QUOTAS),
        }
    raise ValueError(f"Unknown save-bank preset: {preset!r} (expected midgame|defense|space)")


def _load_m13_env(m13_dir: Path) -> Dict[str, str]:
    out: Dict[str, str] = {}
    if not m13_dir.is_dir():
        return out
    specs = (
        ("CIV5_NN_WEIGHTS", "CIV5_NN_MODE", ("policy_major_ema.cvnn", "policy_v3.cvnn")),
        ("CIV5_TACTICAL_NN_WEIGHTS", "CIV5_TACTICAL_NN_MODE", ("policy_tactical_ema.cvnn", "policy_tactical.cvnn")),
        ("CIV5_DIPLO_NN_WEIGHTS", "CIV5_DIPLO_NN_MODE", ("policy_diplo_ema.cvnn", "policy_diplo.cvnn")),
        ("CIV5_CIVICS_NN_WEIGHTS", "CIV5_CIVICS_NN_MODE", ("policy_civics_ema.cvnn", "policy_civics.cvnn")),
    )
    for w_env, m_env, cands in specs:
        for fn in cands:
            p = m13_dir / fn
            if p.is_file():
                out[w_env] = str(p.resolve())
                out[m_env] = "greedy"
                break
    return out


def _base_env() -> Dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("CIV5_")}
    if os.path.exists("/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"):
        env["LD_PRELOAD"] = "/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"
        env["MIMALLOC_ALLOW_LARGE_OS_PAGES"] = "1"
        env["MIMALLOC_PURGE_DELAY"] = "-1"
    return env


def _write_manifest(out_dir: Path, bank_name: str, preset: str, entries: List[Dict[str, Any]]) -> Path:
    verify_manifest_sha256(entries)
    payload = {
        "bank_name": bank_name,
        "preset": preset,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_saves": len(entries),
        "entries": entries,
    }
    mf_path = out_dir / "manifest.json"
    mf_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return mf_path


# ============================================================================
# Preset 1: MIDGAME (v19 / v20)
# ============================================================================
def _gen_midgame_one(job: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    sid = job["save_id"]
    d = Path(job["tmp_root"]) / f"mid_{sid}_{os.getpid()}"
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True, exist_ok=True)
    try:
        local_db = d / "equal.db"
        shutil.copyfile(job["db_path"], local_db)
        raw_save = d / f"{sid}.Civ5Save"
        sum_csv = d / "summary.csv"

        env = _base_env()
        env["CIV5_FULL_CONTROL_MASK"] = str(job["fc_mask"])
        env["CIV5_FC_WEIGHTS"] = job["model"]
        env["CIV5_FC_FEAT_SCHEMA"] = "2"
        env["CIV5_FC_TEMP"] = "0.45"

        if job["opp_kind"] == "m13" and job["m13_env"]:
            opp_mask = 63 ^ int(job["fc_mask"])
            env["CIV5_NN_MASK"] = str(opp_mask)
            env.update(job["m13_env"])
            for mv in ("CIV5_TACTICAL_NN_MASK", "CIV5_DIPLO_NN_MASK", "CIV5_CIVICS_NN_MASK"):
                env[mv] = str(opp_mask)
        elif job["opp_h"] != "HANDICAP_PRINCE":
            env["CIV5_VARIANT_MASK"] = str(job["fc_mask"])
            env["CIV5_NN_OPPONENT_HANDICAP"] = job["opp_h"]
            env["CIV5_NN_OPPONENT_HANDICAP_PCT"] = str(job["opp_pct"])
        else:
            env["CIV5_NN_MASK"] = "0"

        ft = int(job["fork_turn"])
        cmd = [
            job["binary"],
            "--db", str(local_db),
            "--text-db", "",
            "--logs", "",
            "--scripts", job["lua_root"],
            "--map", job["map"],
            "--size", "WORLDSIZE_SMALL",
            "--speed", "GAMESPEED_QUICK",
            "--handicap", "HANDICAP_PRINCE",
            "--players", "6",
            "--turns", str(ft + 2),
            "--seed", str(job["seed"]),
            "--summary", str(sum_csv),
            "--save-turn", str(ft),
            "--save-out", str(raw_save),
        ]
        p = subprocess.run(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=300)
        if p.returncode != 0 or not raw_save.is_file() or raw_save.stat().st_size < 10000 or not sum_csv.is_file():
            return None

        with open(sum_csv, "r", encoding="utf-8", errors="replace") as fp:
            rows = [r for r in csv.DictReader(fp) if int(float(r.get("player", -1) or -1)) == 0]
        r_ft = next((r for r in rows if int(float(r.get("turn", -1) or -1)) == ft), None)
        if r_ft is None or int(float(r_ft.get("alive", 0) or 0)) != 1 or int(float(r_ft.get("cities", 0) or 0)) < 1:
            return None

        out_gz = Path(job["out_dir"]) / f"{sid}.Civ5Save.gz"
        raw_bytes = raw_save.read_bytes()
        sha = sha256_bytes_64(raw_bytes)
        with gzip.open(out_gz, "wb", compresslevel=4) as gf:
            gf.write(raw_bytes)

        at_war = int(float(r_ft.get("wars", 0) or 0)) > 0
        return {
            "save_id": sid,
            "filename": out_gz.name,
            "sha256": sha,
            "raw_bytes": len(raw_bytes),
            "gz_bytes": out_gz.stat().st_size,
            "source_seed": int(job["seed"]),
            "fork_turn": ft,
            "map": job["map"],
            "rung_name": job["rung_name"],
            "opp_kind": job["opp_kind"],
            "fc_mask": int(job["fc_mask"]),
            "opponent_handicap": job["opp_h"],
            "opponent_handicap_pct": int(job["opp_pct"]),
            "fork_cities": int(float(r_ft["cities"])),
            "fork_wars": int(float(r_ft.get("wars", 0) or 0)),
            "fork_mil": int(float(r_ft.get("military_might", 0) or 0)),
            "fork_sci": int(float(r_ft.get("science", 0) or 0)),
            "tag": "invasion_defense" if (at_war or job["opp_h"] != "HANDICAP_PRINCE") else "peaceful_expansion",
        }
    except Exception:
        return None
    finally:
        shutil.rmtree(d, ignore_errors=True)


def run_preset_midgame(args: argparse.Namespace, cfg: Dict[str, Any]) -> int:
    out_dir = Path(args.out_dir)
    tmp_root = Path(args.tmp_root)
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_root.mkdir(parents=True, exist_ok=True)
    m13_env = _load_m13_env(Path(args.m13_dir))

    plan = STRATUM_PLAN_V20 if args.profile == "v20" else STRATUM_PLAN_V19
    seed_cur = int(args.seed_start)
    jobs: List[Dict[str, Any]] = []
    for rname, opp_kind, fc_mask, opp_h, opp_pct, cnt, fturns in plan:
        for i in range(cnt):
            ft = fturns[i % len(fturns)]
            mp = MAPS[seed_cur % len(MAPS)]
            jobs.append(
                {
                    "save_id": f"sb_{rname}_t{ft}_s{seed_cur}",
                    "seed": seed_cur,
                    "fork_turn": ft,
                    "map": mp,
                    "rung_name": rname,
                    "opp_kind": opp_kind,
                    "fc_mask": fc_mask,
                    "opp_h": opp_h,
                    "opp_pct": opp_pct,
                    "binary": args.binary,
                    "model": args.model,
                    "db_path": args.db_path,
                    "lua_root": args.lua_root,
                    "m13_env": m13_env,
                    "out_dir": str(out_dir),
                    "tmp_root": str(tmp_root),
                }
            )
            seed_cur += 1

    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=min(args.workers, len(jobs))) as ex:
        entries = [e for e in ex.map(_gen_midgame_one, jobs) if e is not None]

    _write_manifest(out_dir, cfg["bank_name"], "midgame", entries)
    by_r = Counter(e["rung_name"] for e in entries)
    by_t = Counter(e["tag"] for e in entries)
    tot_gz = sum(e["gz_bytes"] for e in entries) / 1e6
    print(
        f"SAVE_BANK_BUILT[midgame/{args.profile}]: {len(entries)}/{len(jobs)} saves ({tot_gz:.1f} MB gz, 64-hex sha256) "
        f"in {time.monotonic()-t0:.1f}s | tags={dict(by_t)} rungs={dict(by_r)}",
        flush=True,
    )
    return 0 if len(entries) >= 40 else 1


# ============================================================================
# Preset 2: DEFENSE (Paired Threatened-Border vs Quiet-Border, Zero-Leakage FoW)
# ============================================================================
def _make_defense_env(job: Dict[str, Any]) -> Dict[str, str]:
    env = _base_env()
    env["CIV5_FULL_CONTROL_MASK"] = str(job["fc_mask"])
    env["CIV5_FC_WEIGHTS"] = job["model"]
    env["CIV5_FC_FEAT_SCHEMA"] = "2"
    env["CIV5_FC_TEMP"] = "0.0"
    if job["opp_kind"] == "m13" and job["m13_env"]:
        env["CIV5_NN_MASK"] = "62"
        env.update(job["m13_env"])
    elif job["opp_kind"] == "league_pfsp":
        env["CIV5_FC_OPP_WEIGHTS"] = job["model"]
        env["CIV5_FC_RECORD_SEAT0_ONLY"] = "1"
        env["CIV5_NN_MASK"] = "0"
    elif job["opp_kind"] == "self_play":
        env["CIV5_NN_MASK"] = "0"
    elif job["opp_h"] != "HANDICAP_PRINCE":
        env["CIV5_VARIANT_MASK"] = "1"
        env["CIV5_NN_OPPONENT_HANDICAP"] = job["opp_h"]
        env["CIV5_NN_OPPONENT_HANDICAP_PCT"] = str(job["opp_pct"])
    else:
        env["CIV5_NN_MASK"] = "0"
    return env


def _scout_defense_game(job: Dict[str, Any]) -> Dict[str, Any]:
    d = Path(job["scout_dir"]) / f"{job['rung_name']}_{job['seed']}"
    d.mkdir(parents=True, exist_ok=True)
    try:
        local_db = d / "equal.db"
        shutil.copyfile(job["db_path"], local_db)
        sc = d / "summary.csv"
        wc = d / "wars.csv"
        p = subprocess.run(
            [
                job["binary"], "--db", str(local_db), "--text-db", "", "--logs", "",
                "--scripts", job["lua_root"], "--map", job["map"],
                "--size", "WORLDSIZE_SMALL", "--speed", "GAMESPEED_QUICK",
                "--handicap", "HANDICAP_PRINCE", "--players", "6",
                "--turns", "92", "--seed", str(job["seed"]),
                "--summary", str(sc), "--wars", str(wc),
            ],
            env=_make_defense_env(job),
            capture_output=True,
            text=True,
            timeout=300,
        )
        if p.returncode != 0 or not sc.is_file():
            return {"ok": False}

        inv_turns: Dict[int, int] = defaultdict(int)
        if wc.is_file():
            with wc.open(encoding="utf-8", errors="replace") as wfp:
                for r in csv.DictReader(wfp):
                    t = int(float(r.get("turn", 0) or 0))
                    a, b = int(float(r.get("a", -1))), int(float(r.get("b", -1)))
                    if a == 0 and 1 <= b <= 5:
                        inv_turns[t] = max(inv_turns[t], int(float(r.get("b_units_in_a", 0) or 0)))
                    elif b == 0 and 1 <= a <= 5:
                        inv_turns[t] = max(inv_turns[t], int(float(r.get("a_units_in_b", 0) or 0)))

        threat_turn: Optional[Tuple[int, int, int, int]] = None
        quiet_turns: List[Tuple[int, int, int]] = []
        max_c = 0
        with sc.open(encoding="utf-8", errors="replace") as sfp:
            for r in csv.DictReader(sfp):
                if int(float(r.get("player", -1) or -1)) != 0:
                    continue
                t = int(float(r.get("turn", 0) or 0))
                c = int(float(r.get("cities", 0) or 0))
                w = int(float(r.get("wars", 0) or 0))
                mu = int(float(r.get("military_units", 0) or 0))
                if c > max_c:
                    max_c = c
                if max_c >= 2 and c < max_c:
                    break
                if 35 <= t <= 90 and c >= 1:
                    inv = inv_turns.get(t, 0)
                    if (w > 0 or inv > 0) and threat_turn is None:
                        threat_turn = (t, c, mu, inv)
                    elif w == 0 and inv == 0 and (t % 5 == 0):
                        quiet_turns.append((t, c, mu))
        return {"ok": True, "job": job, "threat_turn": threat_turn, "quiet_turns": quiet_turns}
    finally:
        shutil.rmtree(d, ignore_errors=True)


def match_defense_pairs(
    scouts: Sequence[Mapping[str, Any]],
    pair_plan: Sequence[Tuple[Any, ...]] = DEFENSE_PAIR_PLAN,
) -> List[Dict[str, Any]]:
    """Pure 1-to-1 Threatened + Quiet Border matcher (same rung & map, different seeds)."""
    by_rung: Dict[str, List[Mapping[str, Any]]] = defaultdict(list)
    for sc in scouts:
        if sc.get("ok"):
            by_rung[str(sc["job"]["rung_name"])].append(sc)

    save_jobs: List[Dict[str, Any]] = []
    pair_idx = 0
    for row in pair_plan:
        rname, tgt_pairs = row[0], int(row[5])
        pool = by_rung[rname]
        threats = [s for s in pool if s.get("threat_turn") is not None]
        threats.sort(key=lambda s: (-s["threat_turn"][3], s["threat_turn"][0], s["job"]["seed"]))
        quiets = [s for s in pool if s.get("quiet_turns")]
        used_seeds = set()
        matched_here = 0

        for _ in range(tgt_pairs):
            if matched_here >= tgt_pairs:
                break
            for mp in MAPS:
                if matched_here >= tgt_pairs:
                    break
                t_cand = next(
                    (s for s in threats if s["job"]["map"] == mp and s["job"]["seed"] not in used_seeds),
                    None,
                )
                if t_cand is None:
                    continue
                ft_t, c_t, mu_t, _ = t_cand["threat_turn"]
                best_q = None
                best_key = None
                for q in quiets:
                    if q["job"]["map"] != mp or q["job"]["seed"] in used_seeds or q["job"]["seed"] == t_cand["job"]["seed"]:
                        continue
                    for ft_q, c_q, mu_q in q["quiet_turns"]:
                        dt = abs(ft_q - ft_t)
                        if dt > 10:
                            continue
                        dc = abs(c_q - c_t)
                        dm = abs(mu_q - mu_t)
                        key = (dc, dt > 5, dt, dm, q["job"]["seed"])
                        if best_key is None or key < best_key:
                            best_key = key
                            best_q = (q, ft_q, c_q, mu_q)
                if best_q is None:
                    continue
                q_sc, ft_q, c_q, mu_q = best_q
                used_seeds.add(t_cand["job"]["seed"])
                used_seeds.add(q_sc["job"]["seed"])
                pair_idx += 1
                pid = f"p{pair_idx:03d}"

                jt = dict(t_cand["job"])
                jt.update({
                    "save_id": f"v21_{rname}_{pid}_thr_t{ft_t}_s{jt['seed']}",
                    "fork_turn": ft_t, "tag": "threatened_border", "pair_id": pid,
                    "s0_cities": c_t, "s0_mil_units": mu_t,
                })
                jq = dict(q_sc["job"])
                jq.update({
                    "save_id": f"v21_{rname}_{pid}_qui_t{ft_q}_s{jq['seed']}",
                    "fork_turn": ft_q, "tag": "peaceful_border", "pair_id": pid,
                    "s0_cities": c_q, "s0_mil_units": mu_q,
                })
                save_jobs.append(jt)
                save_jobs.append(jq)
                matched_here += 1
    return save_jobs


def _save_defense_one(job: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    sid = job["save_id"]
    ft = int(job["fork_turn"])
    d = Path(job["out_dir"]) / f"_tmp_{sid}"
    d.mkdir(parents=True, exist_ok=True)
    try:
        local_db = d / "equal.db"
        shutil.copyfile(job["db_path"], local_db)
        raw_save = d / f"{sid}.Civ5Save"
        sc = d / "summary.csv"
        p = subprocess.run(
            [
                job["binary"], "--db", str(local_db), "--text-db", "", "--logs", "",
                "--scripts", job["lua_root"], "--map", job["map"],
                "--size", "WORLDSIZE_SMALL", "--speed", "GAMESPEED_QUICK",
                "--handicap", "HANDICAP_PRINCE", "--players", "6",
                "--turns", str(ft + 1), "--seed", str(job["seed"]),
                "--summary", str(sc), "--save-turn", str(ft), "--save-out", str(raw_save),
            ],
            env=_make_defense_env(job),
            capture_output=True,
            text=True,
            timeout=300,
        )
        if p.returncode != 0 or not raw_save.is_file() or raw_save.stat().st_size < 10000:
            return None
        raw_bytes = raw_save.read_bytes()
        sha = sha256_bytes_64(raw_bytes)
        gz_path = Path(job["out_dir"]) / f"{sid}.Civ5Save.gz"
        with gzip.open(gz_path, "wb", compresslevel=5) as fp:
            fp.write(raw_bytes)
        return {
            "save_id": sid,
            "filename": gz_path.name,
            "sha256": sha,
            "rung_name": job["rung_name"],
            "map": job["map"],
            "seed": job["seed"],
            "fork_turn": ft,
            "tag": job["tag"],
            "pair_id": job["pair_id"],
            "s0_cities": job["s0_cities"],
            "s0_mil_units": job["s0_mil_units"],
            "raw_bytes": len(raw_bytes),
            "gz_bytes": gz_path.stat().st_size,
        }
    finally:
        shutil.rmtree(d, ignore_errors=True)


def run_preset_defense(args: argparse.Namespace, cfg: Dict[str, Any]) -> int:
    out_dir = Path(args.out_dir)
    scout_dir = out_dir / "_scout"
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    scout_dir.mkdir(parents=True, exist_ok=True)
    m13_env = _load_m13_env(Path(args.m13_dir))

    scout_jobs = []
    seed_cur = int(args.seed_start)
    for rname, opp_kind, fc_mask, opp_h, opp_pct, _tgt_pairs, n_scout in DEFENSE_PAIR_PLAN:
        for i in range(n_scout):
            scout_jobs.append({
                "rung_name": rname, "opp_kind": opp_kind, "fc_mask": fc_mask,
                "opp_h": opp_h, "opp_pct": opp_pct, "seed": seed_cur,
                "map": MAPS[i % len(MAPS)], "binary": args.binary, "model": args.model,
                "db_path": args.db_path, "lua_root": args.lua_root,
                "m13_env": m13_env, "scout_dir": str(scout_dir), "out_dir": str(out_dir),
            })
            seed_cur += 1

    t0 = time.monotonic()
    print(f"[defense] Phase 1: scouting {len(scout_jobs)} disjoint games on {args.workers} workers...", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        scouts = [r for r in ex.map(_scout_defense_game, scout_jobs) if r.get("ok")]
    print(f"[defense] Phase 1 done in {time.monotonic()-t0:.1f}s ({len(scouts)}/{len(scout_jobs)} valid).", flush=True)

    save_jobs = match_defense_pairs(scouts, DEFENSE_PAIR_PLAN)
    t1 = time.monotonic()
    print(f"[defense] Phase 2: generating {len(save_jobs)} paired .Civ5Save.gz snapshots...", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        entries = [e for e in ex.map(_save_defense_one, save_jobs) if e is not None]
    shutil.rmtree(scout_dir, ignore_errors=True)

    by_pair: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for e in entries:
        by_pair[e["pair_id"]].append(e)
    complete_entries: List[Dict[str, Any]] = []
    for _pid, es in sorted(by_pair.items()):
        if {e["tag"] for e in es} == {"threatened_border", "peaceful_border"}:
            complete_entries.extend(es)

    _write_manifest(out_dir, cfg["bank_name"], "defense", complete_entries)
    by_r = Counter(e["rung_name"] for e in complete_entries)
    by_t = Counter(e["tag"] for e in complete_entries)
    tot_gz = sum(e["gz_bytes"] for e in complete_entries) / 1e6
    print(
        f"SAVE_BANK_BUILT[defense]: {len(complete_entries)} complete paired saves ({len(complete_entries)//2} pairs, "
        f"{tot_gz:.1f} MB gz, 64-hex sha256) in {time.monotonic()-t1:.1f}s | tags={dict(by_t)} rungs={dict(by_r)}",
        flush=True,
    )
    return 0 if len(complete_entries) >= 80 else 1


# ============================================================================
# Preset 3: SPACE (Backwards-Chaining ERA_FUTURE Negative-Controlled Bank)
# ============================================================================
def _make_space_env(
    opp_h: str,
    opp_pct: int,
    mask: str = "0",
    model: str = "",
    temp: str = "0.0",
    eps: str = "0.0",
    fct1: str = "",
    fc_seed: int = 0,
) -> Dict[str, str]:
    env = _base_env()
    env["CIV5_FULL_CONTROL_MASK"] = mask
    env["CIV5_OPP_HANDICAP"] = opp_h
    env["CIV5_OPP_HANDICAP_PCT"] = str(opp_pct)
    if opp_h != "HANDICAP_PRINCE" and opp_pct > 0:
        env["CIV5_VARIANT_MASK"] = "1"
    if mask != "0":
        env["CIV5_FC_WEIGHTS"] = model
        env["CIV5_FC_FEAT_SCHEMA"] = "2"
        env["CIV5_FC_TEMP"] = temp
        if float(eps) > 0.0:
            env["CIV5_FC_MACRO_EPS"] = eps
        if fc_seed:
            env["CIV5_FC_SEED"] = str(fc_seed)
    if fct1:
        env["CIV5_FC_FCT1_PATH"] = fct1
    return env


def _parse_victory(out: str) -> Tuple[Optional[int], int, int]:
    m = _GAME_OVER_RE.search(out)
    if not m:
        return None, -1, -1
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def _inspect_space_fct1(path: Path) -> Dict[str, Any]:
    res: Dict[str, Any] = {
        "first_turn": None,
        "ss_first": None,
        "ss_max": -1,
        "apollo_first": None,
        "offered": 0,
        "apollo_offered": 0,
        "at_war_first": False,
        "chosen": 0,
    }
    if not path.is_file() or path.stat().st_size < 24:
        return res
    raw = path.read_bytes()
    _magic, _ver, dw, dc, fdtype, _ = _HDR.unpack_from(raw, 0)
    ffmt = "e" if fdtype == 1 else "f"
    fsz = 2 if fdtype == 1 else 4
    pos = 24
    while pos + 4 <= len(raw):
        (ft,) = _FTYPE.unpack_from(raw, pos)
        pos += 4
        if ft == 1:
            _weid, turn, seat, _mw, _mh, _wrap_x, n_act, has_mp, _ = _WMETA.unpack_from(raw, pos)
            pos += 20 + 64
            mask = raw[pos : pos + 64]
            pos += 64 + 256 + 1024
            act_feats = struct.unpack_from(f"<{n_act * dw}{ffmt}", raw, pos)
            pos += n_act * dw * fsz
            if has_mp:
                pos += (64 + 10) * fsz
            if res["first_turn"] is None:
                res["first_turn"] = turn
            active_slots = [i for i in range(64) if mask[i]]
            if seat == 0 and turn == res["first_turn"]:
                for ai, slot in enumerate(active_slots):
                    if 23 <= slot <= 27:
                        f = act_feats[ai * dw : (ai + 1) * dw]
                        if f[1] > 0.5:
                            res["at_war_first"] = True
            elif seat != 0:
                for ai, slot in enumerate(active_slots):
                    if 23 <= slot <= 27:
                        f = act_feats[ai * dw : (ai + 1) * dw]
                        if f[0] > 0.5 and abs(f[11]) < 0.01:
                            ss = int(round(f[12] * 6.0))
                            ap = int(round(f[13]))
                            if res["ss_first"] is None:
                                res["ss_first"] = ss
                                res["apollo_first"] = ap
                            if ss > res["ss_max"]:
                                res["ss_max"] = ss
                            break
        elif ft == 2:
            _turn, seat, sub_id, _is_t, _orig, k_n, _weid, _q0, _r0, ch, _pad, _lp, _val = _DMETA.unpack_from(raw, pos)
            pos += 32 + 16 * fsz
            c_verb = raw[pos : pos + k_n]
            pos += k_n + k_n + k_n * 4
            c_feat = struct.unpack_from(f"<{k_n * dc}{ffmt}", raw, pos)
            pos += k_n * dc * fsz
            if seat == 0 and sub_id == 1:
                ss_k = [k for k in range(k_n) if c_verb[k] == 4 and c_feat[k * dc + 12] > 0.75]
                ap_k = [k for k in range(k_n) if c_verb[k] == 6 and c_feat[k * dc + 12] > 0.75]
                if ss_k:
                    res["offered"] += 1
                    if ch in ss_k:
                        res["chosen"] += 1
                if ap_k:
                    res["apollo_offered"] += 1
        elif ft == 3:
            pos += 16
        else:
            break
    return res


def _scout_space_future(job: Dict[str, Any]) -> Dict[str, Any]:
    gd = Path(job["tmp_root"]) / f"sc_{job['rung']}_{job['seed']}"
    gd.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(job["db"], gd / "equal.db")
    p = subprocess.run(
        [
            job["bin"], "--db", str(gd / "equal.db"), "--text-db", "", "--logs", "",
            "--scripts", job["lua"], "--map", job["map"],
            "--size", "WORLDSIZE_SMALL", "--speed", "GAMESPEED_QUICK",
            "--handicap", "HANDICAP_PRINCE", "--players", "6",
            "--era", "ERA_FUTURE", "--turns", "65", "--seed", str(job["seed"]),
            "--summary", str(gd / "summary.csv"),
        ],
        env=_make_space_env(job["opp_h"], job["opp_pct"], "0"),
        capture_output=True,
        text=True,
        timeout=180,
    )
    ft, win, vt = _parse_victory(p.stdout + "\n" + p.stderr)
    s0_alive, s0_wars = False, 0
    sp = gd / "summary.csv"
    if sp.is_file():
        lines = sp.read_text(errors="replace").splitlines()
        for ln in reversed(lines[1:]):
            parts = ln.split(",")
            if len(parts) > 16 and parts[1] == "0":
                s0_alive = int(float(parts[4] or 0)) > 0
                s0_wars = int(float(parts[16] or 0))
                break
    shutil.rmtree(gd, ignore_errors=True)
    return {
        **job,
        "rc": p.returncode,
        "fin_turn": ft or 65,
        "winner": win,
        "vt": vt,
        "s0_space_win": (win == 0 and vt == 1),
        "s0_alive": s0_alive,
        "s0_wars": s0_wars,
    }


def _probe_space_candidate(job: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    seed = job["seed"]
    save_t = job["save_t"]
    gd = Path(job["tmp_root"]) / f"sv_{job['rung']}_{seed}_t{save_t}"
    gd.mkdir(parents=True, exist_ok=True)
    try:
        shutil.copyfile(job["db"], gd / "equal.db")
        raw_sv = gd / f"s{seed}_t{save_t}.Civ5Save"
        p = subprocess.run(
            [
                job["bin"], "--db", str(gd / "equal.db"), "--text-db", "", "--logs", "",
                "--scripts", job["lua"], "--map", job["map"],
                "--size", "WORLDSIZE_SMALL", "--speed", "GAMESPEED_QUICK",
                "--handicap", "HANDICAP_PRINCE", "--players", "6",
                "--era", "ERA_FUTURE", "--turns", str(save_t + 1), "--seed", str(seed),
                "--save-turn", str(save_t), "--save-out", str(raw_sv),
            ],
            env=_make_space_env(job["opp_h"], job["opp_pct"], "0"),
            capture_output=True,
            text=True,
            timeout=120,
        )
        if p.returncode != 0 or not raw_sv.is_file() or raw_sv.stat().st_size < 10000:
            return None

        shutil.copyfile(job["db"], gd / "eq_p.db")
        fct1 = gd / "probe.fct1"
        p2 = subprocess.run(
            [
                job["bin"], "--db", str(gd / "eq_p.db"), "--text-db", "", "--logs", "",
                "--scripts", job["lua"], "--map", job["map"],
                "--size", "WORLDSIZE_SMALL", "--speed", "GAMESPEED_QUICK",
                "--handicap", "HANDICAP_PRINCE", "--players", "6",
                "--load-save", str(raw_sv), "--turns", "28", "--seed", str(seed),
            ],
            env=_make_space_env(job["opp_h"], job["opp_pct"], "3", job["model"], "0.0", "0.0", str(fct1)),
            capture_output=True,
            text=True,
            timeout=180,
        )
        _g_ft, g_win, g_vt = _parse_victory(p2.stdout + "\n" + p2.stderr)
        info = _inspect_space_fct1(fct1)
        if info["first_turn"] is None or info["first_turn"] > 335:
            return None
        if g_win == 0 and g_vt == 1:
            return None

        stage_sv = Path(job["tmp_root"]) / "staged_raw" / f"{job['rung']}_s{seed}_t{save_t}.Civ5Save"
        stage_sv.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(raw_sv, stage_sv)
        return {
            "rung": job["rung"],
            "opp_h": job["opp_h"],
            "opp_pct": job["opp_pct"],
            "is_hard": job["is_hard"],
            "map": job["map"],
            "seed": seed,
            "save_t": save_t,
            "fork_turn": int(info["first_turn"]),
            "s0_cp_win": job["s0_space_win"],
            "ss_first": info["ss_first"] if info["ss_first"] is not None else -1,
            "ss_max_greedy": info["ss_max"],
            "apollo_first": info["apollo_first"] if info["apollo_first"] is not None else 0,
            "offered": info["offered"],
            "apollo_offered": info["apollo_offered"],
            "at_war": info["at_war_first"],
            "raw_path": str(stage_sv),
        }
    finally:
        shutil.rmtree(gd, ignore_errors=True)


def select_space_strata(pool: Sequence[Dict[str, Any]]) -> List[Tuple[str, Dict[str, Any]]]:
    """Select 20 Space-closing saves for one rung matching SPACE_STRATUM_QUOTAS."""
    used_files = set()
    used_seeds_by_strat: Dict[str, set] = defaultdict(set)

    def pick_n(
        strat: str,
        quota: int,
        pred: Callable[[Dict[str, Any]], bool],
        sort_key: Callable[[Dict[str, Any]], Any],
    ) -> List[Dict[str, Any]]:
        cands = [x for x in pool if x["raw_path"] not in used_files and pred(x)]
        cands.sort(key=sort_key)
        chosen: List[Dict[str, Any]] = []
        for x in cands:
            if len(chosen) >= quota:
                break
            if x["seed"] not in used_seeds_by_strat[strat]:
                chosen.append(x)
                used_files.add(x["raw_path"])
                used_seeds_by_strat[strat].add(x["seed"])
        for x in cands:
            if len(chosen) >= quota:
                break
            if x["raw_path"] not in used_files:
                chosen.append(x)
                used_files.add(x["raw_path"])
        return chosen

    selected: List[Tuple[str, Dict[str, Any]]] = []

    c_s5 = pick_n(
        "s5_close", 8,
        lambda x: x["offered"] > 0 and x["ss_max_greedy"] >= 4,
        lambda x: (-(1 if x["s0_cp_win"] else 0), -x["ss_max_greedy"], -x["offered"], -x["save_t"]),
    )
    if len(c_s5) < 8:
        c_s5 += pick_n(
            "s5_close", 8 - len(c_s5),
            lambda x: x["offered"] > 0 and x["apollo_first"] >= 1,
            lambda x: (-(1 if x["s0_cp_win"] else 0), -x["ss_max_greedy"], -x["offered"]),
        )
    selected.extend(("s5_close", x) for x in c_s5)

    c_s4 = pick_n(
        "s4_parts", 3,
        lambda x: x["offered"] > 0 and (x["ss_first"] in (3, 4) or x["ss_max_greedy"] in (3, 4)),
        lambda x: (-(1 if x["s0_cp_win"] else 0), -x["ss_first"], -x["offered"]),
    )
    if len(c_s4) < 3:
        c_s4 += pick_n("s4_parts", 3 - len(c_s4), lambda x: x["offered"] > 0, lambda x: (-x["ss_max_greedy"], -x["offered"]))
    selected.extend(("s4_parts", x) for x in c_s4)

    c_s3 = pick_n(
        "s3_parts", 2,
        lambda x: x["offered"] > 0 and x["ss_first"] in (2, 3),
        lambda x: (-(1 if x["s0_cp_win"] else 0), -x["offered"]),
    )
    if len(c_s3) < 2:
        c_s3 += pick_n("s3_parts", 2 - len(c_s3), lambda x: x["offered"] > 0, lambda x: (-x["ss_first"], -x["offered"]))
    selected.extend(("s3_parts", x) for x in c_s3)

    c_s12 = pick_n(
        "s1_2_parts", 1,
        lambda x: x["offered"] > 0 and x["ss_first"] in (1, 2),
        lambda x: (-(1 if x["s0_cp_win"] else 0), -x["offered"]),
    )
    if len(c_s12) < 1:
        c_s12 += pick_n("s1_2_parts", 1 - len(c_s12), lambda x: x["offered"] > 0, lambda x: (x["ss_first"], -x["offered"]))
    selected.extend(("s1_2_parts", x) for x in c_s12)

    c_s0 = pick_n(
        "s0_post_apollo", 2,
        lambda x: x["apollo_first"] == 1 and x["ss_first"] == 0 and x["offered"] > 0,
        lambda x: (-(1 if x["s0_cp_win"] else 0), -x["offered"]),
    )
    if len(c_s0) < 2:
        c_s0 += pick_n("s0_post_apollo", 2 - len(c_s0), lambda x: x["offered"] > 0, lambda x: (x["ss_first"], -x["offered"]))
    selected.extend(("s0_post_apollo", x) for x in c_s0)

    c_pre = pick_n(
        "pre_apollo", 2,
        lambda x: x["apollo_first"] == 0 and x["apollo_offered"] > 0,
        lambda x: (-(1 if x["s0_cp_win"] else 0), -x["apollo_offered"], x["save_t"]),
    )
    if len(c_pre) < 2:
        c_pre += pick_n("pre_apollo", 2 - len(c_pre), lambda x: x["apollo_offered"] > 0, lambda x: x["save_t"])
    selected.extend(("pre_apollo", x) for x in c_pre)

    c_thr = pick_n(
        "late_threat", 2,
        lambda x: bool(x["at_war"]),
        lambda x: (-x["save_t"], -x["offered"]),
    )
    if len(c_thr) < 2:
        c_thr += pick_n("late_threat", 2 - len(c_thr), lambda x: True, lambda x: -x["save_t"])
    selected.extend(("late_threat", x) for x in c_thr)

    return selected


def run_preset_space(args: argparse.Namespace, cfg: Dict[str, Any]) -> int:
    out_dir = Path(args.out_dir)
    tmp_root = Path(args.tmp_root)
    shutil.rmtree(out_dir, ignore_errors=True)
    shutil.rmtree(tmp_root, ignore_errors=True)
    out_dir.mkdir(parents=True)
    tmp_root.mkdir(parents=True)

    t0 = time.monotonic()
    scout_jobs = []
    seed_cur = int(args.seed_start)
    for rname, opp_h, opp_pct, is_hard, n_sc in SPACE_RUNG_SPECS:
        for i in range(n_sc):
            scout_jobs.append({
                "rung": rname, "opp_h": opp_h, "opp_pct": opp_pct, "is_hard": is_hard,
                "seed": seed_cur, "map": MAPS[i % len(MAPS)],
                "bin": args.binary, "model": args.model, "db": args.db_path,
                "lua": args.lua_root, "tmp_root": str(tmp_root),
            })
            seed_cur += 1

    print(f"[space] Phase 1: scouting {len(scout_jobs)} ERA_FUTURE games on {args.workers} workers...", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        scouts = list(ex.map(_scout_space_future, scout_jobs))
    by_rung: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for sc in scouts:
        if sc["rc"] == 0:
            by_rung[sc["rung"]].append(sc)
    print(f"[space] Phase 1 done in {time.monotonic()-t0:.1f}s.", flush=True)

    cand_jobs = []
    for rname, *_ in SPACE_RUNG_SPECS:
        arr = by_rung[rname]
        wins = [x for x in arr if x["s0_space_win"]]
        others = sorted([x for x in arr if not x["s0_space_win"] and x["s0_alive"]], key=lambda x: (-x["fin_turn"], x["seed"]))
        picked_for_close = wins[:18] + others[: max(0, 14 - len(wins))]
        for x in picked_for_close:
            ft = x["fin_turn"]
            turns_to_try = sorted(set(max(8, min(ft - 3, t)) for t in (ft - 20, ft - 14, ft - 10, ft - 7, ft - 5)))
            for st in turns_to_try:
                cand_jobs.append({**x, "save_t": st})
        for x in (others + wins)[:12]:
            for st in (7, 13, 24):
                if st < x["fin_turn"] - 4:
                    cand_jobs.append({**x, "save_t": st})

    seen_k = set()
    uniq_jobs = []
    for j in cand_jobs:
        k = (j["rung"], j["seed"], j["save_t"])
        if k not in seen_k:
            seen_k.add(k)
            uniq_jobs.append(j)

    t1 = time.monotonic()
    print(f"[space] Phase 2: probing & negative-controlling {len(uniq_jobs)} candidates...", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        probed = [r for r in ex.map(_probe_space_candidate, uniq_jobs) if r is not None]
    print(f"[space] Phase 2 done in {time.monotonic()-t1:.1f}s ({len(probed)} valid non-autowin).", flush=True)

    pr_by_rung: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in probed:
        pr_by_rung[r["rung"]].append(r)

    manifest_entries: List[Dict[str, Any]] = []
    for rname, *_ in SPACE_RUNG_SPECS:
        selected = select_space_strata(pr_by_rung[rname])
        strat_c = Counter()
        for idx_s, (strat, x) in enumerate(selected, start=1):
            strat_c[strat] += 1
            sid = f"v22_{rname}_{strat}_{idx_s:02d}_t{x['fork_turn']}_s{x['seed']}"
            raw_bytes = Path(x["raw_path"]).read_bytes()
            full_sha = sha256_bytes_64(raw_bytes)
            gz_path = out_dir / f"{sid}.Civ5Save.gz"
            with gzip.open(gz_path, "wb", compresslevel=5) as fp:
                fp.write(raw_bytes)
            manifest_entries.append({
                "save_id": sid,
                "filename": gz_path.name,
                "sha256": full_sha,
                "rung_name": rname,
                "stratum": strat,
                "map": x["map"],
                "seed": x["seed"],
                "fork_turn": x["fork_turn"],
                "ss_first": x["ss_first"],
                "ss_max_greedy": x["ss_max_greedy"],
                "apollo_first": x["apollo_first"],
                "offered": x["offered"],
                "s0_cp_win": x["s0_cp_win"],
                "at_war": x["at_war"],
                "raw_bytes": len(raw_bytes),
                "gz_bytes": gz_path.stat().st_size,
            })
        print(f"  FINAL {rname:16s}: total={len(selected):2d} strata={dict(strat_c)}", flush=True)

    _write_manifest(out_dir, cfg["bank_name"], "space", manifest_entries)
    shutil.rmtree(tmp_root, ignore_errors=True)
    print(
        f"SAVE_BANK_BUILT[space]: {len(manifest_entries)} saves (all 64-hex sha256) in {time.monotonic()-t0:.1f}s -> {out_dir}",
        flush=True,
    )
    return 0


# ============================================================================
# Unified CLI
# ============================================================================
def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Unified Save-Fork Bank Builder (--preset {midgame,defense,space}) with full 64-hex SHA256 verification"
    )
    ap.add_argument(
        "--preset",
        choices=("midgame", "defense", "space"),
        default="midgame",
        help="Save-bank preset: midgame (v19/v20), defense (v21 paired border), or space (v22 ERA_FUTURE closing)",
    )
    ap.add_argument("--profile", choices=("v19", "v20"), default="v19", help="Sub-profile for --preset midgame")
    ap.add_argument("--binary", required=True, help="Path to civ5-headless-fc-pure-avx2 binary")
    ap.add_argument("--model", required=True, help="Path to frozen .cvfc checkpoint")
    ap.add_argument("--db-path", default="/home/guido/civ5-work/data/equal.db")
    ap.add_argument("--lua-root", default="/home/guido/civ5-work/data/lua")
    ap.add_argument("--m13-dir", default="/home/guido/civ5-work/fc_code/weights/milestones/m13_w2_ctrl_emp8")
    ap.add_argument("--out-dir", default="", help="Output directory (defaults per preset)")
    ap.add_argument("--tmp-root", default="/dev/shm/fc_save_bank_tmp", help="Scratch directory in RAM/tmp")
    ap.add_argument("--seed-start", type=int, default=0, help="Override disjoint starting seed (0 = preset default)")
    ap.add_argument("--workers", type=int, default=96)
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    cfg = get_preset_config(args.preset, args.profile)
    if not args.out_dir:
        args.out_dir = cfg["default_out_dir"]
    if int(args.seed_start) <= 0:
        args.seed_start = int(cfg["default_seed_start"])

    if args.preset == "midgame":
        return run_preset_midgame(args, cfg)
    if args.preset == "defense":
        return run_preset_defense(args, cfg)
    if args.preset == "space":
        return run_preset_space(args, cfg)
    raise ValueError(f"Unsupported preset: {args.preset}")


if __name__ == "__main__":
    raise SystemExit(main())
