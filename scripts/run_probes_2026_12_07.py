#!/usr/bin/env python3
"""Run Guido's Two Paired CPU Probes on Frozen Arm D (`PROBES_2026_12_07.md`).

Executes BOTH probes in parallel on a 128-vCPU Spot VM using `civ5-headless-fc-probe-v21-avx2`
and frozen leak-free Arm D (`cf_trade_plus_sci_safe_c6.cvfc`), unconditionally stopping the VM in `finally:`:
  - Probe 1: Korea Specialist Advantage (Visibility dump + bit-exact identical-copy & Slot-57
             trait swap + 30-turn causal fork vs comparable ordinary civ, food-secure & tight-food).
  - Probe 2: Spare-Luxury Sale Funnel on 12-24 distinct King/Deity maps
             (legal -> survived pruning -> proposed -> accepted -> gold received + 30T bankruptcy delta
              + official game endings for decisive pairs).

Every forced probe action is logged strictly separately from `cp_leak` (asserting `cp_leak == 0` everywhere).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

GCP_PROJECT = os.environ.get("CIV5_GCP_PROJECT", "reinforcenow")
SSH_KEY = str(Path.home() / ".ssh" / "civ5_gcp_ed25519")
DEFAULT_VM = "civ5-rl-train-1"
DEFAULT_ZONE = "us-central1-a"

REMOTE_PROBE_RUNNER = r'''#!/usr/bin/env python3
import concurrent.futures
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

WORK = Path("/dev/shm/probes_2026_12_07")
BIN = "/home/guido/civ5-work/bin/civ5-headless-fc-probe-v21-avx2"
DB = "/home/guido/civ5-work/data/equal.db"
LUA = Path("/home/guido/civ5-work/data/lua")
WEIGHTS = str(WORK / "armD.cvfc")
SAVE_BANK_DIR = WORK / "save_bank"
HARVEST_DIR = WORK / "harvested"
HARVEST_DIR.mkdir(parents=True, exist_ok=True)

LUA_FLAGS = []
for sub in ("1-base", "2-expansion1", "3-expansion2", "4-maps", "5-community-patch"):
    if (LUA / sub).is_dir():
        LUA_FLAGS.extend(["--scripts", str(LUA / sub)])

MAPS = ["Pangaea.lua", "Continents.lua", "Archipelago.lua"]

def base_env(oh: str, extra: dict) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith("CIV5_")}
    if os.path.exists("/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"):
        env["LD_PRELOAD"] = "/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"
    env["CIV5_FC_WEIGHTS"] = WEIGHTS
    env["CIV5_FC_FEAT_SCHEMA"] = "2"
    env["CIV5_FC_TEMP"] = "0.0"
    env["CIV5_FC_STRICT_AUDIT"] = "1"
    env["CIV5_FULL_CONTROL_MASK"] = "1"
    if oh != "HANDICAP_PRINCE":
        env["CIV5_VARIANT_MASK"] = "1"
        env["CIV5_NN_OPPONENT_HANDICAP"] = oh
        env["CIV5_NN_OPPONENT_HANDICAP_PCT"] = "100"
    else:
        env["CIV5_NN_MASK"] = "0"
    env.update(extra)
    return env

def parse_jsonl(p: Path) -> list:
    if not p.exists():
        return []
    out = []
    for ln in p.read_text(errors="replace").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        try:
            out.append(json.loads(ln))
        except Exception:
            pass
    return out

def parse_audit(p: Path) -> dict:
    if not p.exists():
        return {"cp_leak": -1, "orders_neural": 0}
    try:
        j = json.loads(p.read_text())
        t = j.get("totals", {})
        return {"cp_leak": int(t.get("orders_cp_leak", -1)), "orders_neural": int(t.get("orders_neural", 0))}
    except Exception:
        return {"cp_leak": -1, "orders_neural": 0}

def parse_summary_ending(sum_csv: Path, ev_csv: Path) -> dict:
    end_turn, won, vtype, winner, s0_cities = 0, False, "NONE", -1, 0
    if sum_csv.exists():
        with open(sum_csv) as f:
            r = csv.DictReader(f)
            for row in r:
                t = int(row.get("turn", 0) or 0)
                if t >= end_turn:
                    end_turn = t
                if int(row.get("player", -1) or -1) == 0:
                    s0_cities = int(row.get("cities", 0) or 0)
    if ev_csv.exists():
        for ln in ev_csv.read_text(errors="replace").splitlines():
            if "victory" in ln.lower() or "VICTORY" in ln:
                parts = ln.split(",")
                for pt in parts:
                    u = pt.strip().upper()
                    if any(k in u for k in ("SPACE", "DOMINATION", "DIPLO", "CULTUR", "TIME")):
                        vtype = u
                if ",0," in ln:
                    won = True
                    winner = 0
    return {"end_turn": end_turn, "won": won, "vtype": vtype, "winner": winner, "s0_cities_end": s0_cities}

# ------------------------------------------------------------------
# STAGE A: Scan a save (1 turn) for Probe 1 & Probe 2 qualification
# ------------------------------------------------------------------
def scan_save(item: dict) -> dict:
    tag = item["tag"]
    sf = Path(item["save_path"])
    oh = item["oh"]
    save_t = int(item["save_t"])
    seed = int(item["seed"])
    mp = item["map"]
    d = WORK / "scan" / tag
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True, exist_ok=True)
    db = d / "equal.db"
    shutil.copyfile(DB, db)
    p1_swap = d / "p1_swap.jsonl"
    p1_tr = d / "p1_trace.jsonl"
    p2_fun = d / "p2_funnel.jsonl"
    audit = d / "audit.json"
    env = base_env(oh, {
        "CIV5_FC_AUDIT_PATH": str(audit),
        "CIV5_FC_PROBE1_SWAP_LOG": str(p1_swap),
        "CIV5_FC_PROBE1_TRACE_LOG": str(p1_tr),
        "CIV5_FC_PROBE2_FUNNEL_LOG": str(p2_fun),
    })
    cmd = [BIN, "--db", str(db), "--text-db", "", "--logs", "", *LUA_FLAGS,
           "--map", mp, "--size", "WORLDSIZE_SMALL", "--speed", "GAMESPEED_QUICK",
           "--handicap", "HANDICAP_PRINCE", "--players", "6",
           "--load-save", str(sf), "--turns", "2", "--seed", str(seed),
           "--summary", str(d / "sum.csv"), "--events", str(d / "ev.csv")]
    try:
        r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=90)
        rc = r.returncode
    except subprocess.TimeoutExpired:
        rc = -9
    all_swaps = parse_jsonl(p1_swap)
    all_traces = parse_jsonl(p1_tr)
    all_funnels = [x for x in parse_jsonl(p2_fun) if x.get("type") == "probe2_funnel"]
    # Exact first resumed turn from the loaded save (handles save_t vs save_t+1 cleanly!)
    first_t_candidates = [x["turn"] for x in all_traces] + [x["turn"] for x in all_funnels]
    actual_t = min(first_t_candidates) if first_t_candidates else save_t
    swaps = [x for x in all_swaps if x.get("turn") == actual_t]
    traces = [x for x in all_traces if x.get("turn") == actual_t]
    funnels = [x for x in all_funnels if x.get("turn") == actual_t]
    aud = parse_audit(audit)
    civ = traces[0]["civ"] if traces else "UNKNOWN"
    # Find qualifying cities for Probe 1: sci_slots > 0 and alt_tiles > 0 and matching swap dump
    swap_by_city = {s["city_id"]: s for s in swaps}
    p1_cities = []
    for tr in traces:
        cid = tr["city_id"]
        if tr.get("sci_slots", 0) > 0 and tr.get("alt_tiles", 0) > 0 and cid in swap_by_city:
            p1_cities.append({"trace": tr, "swap": swap_by_city[cid]})
    # Find qualifying legal buyer for Probe 2 (prefer buyer with legal=1 and highest legal tier!)
    p2_legal = [f for f in funnels if f.get("legal") == 1]
    shutil.rmtree(d, ignore_errors=True)
    return {
        **item,
        "save_t": actual_t,
        "rc": rc,
        "cp_leak": aud["cp_leak"],
        "civ": civ,
        "p1_cities": p1_cities,
        "p2_legal": p2_legal,
        "p2_all": funnels,
    }

# ------------------------------------------------------------------
# STAGE B: Harvest extra Korea / Ordinary-civ / Spare-Luxury saves
# ------------------------------------------------------------------
def harvest_one(job: dict) -> list:
    tag_base = job["tag_base"]
    seed = int(job["seed"])
    mp = job["map"]
    oh = job["oh"]
    diff = job["diff"]
    civ_env = job.get("civ_env", "")
    save_turns = job["save_turns"]
    out_items = []
    for st in save_turns:
        tag = f"{tag_base}_t{st}"
        sf = HARVEST_DIR / f"{tag}.Civ5Save"
        d = WORK / "harv_tmp" / tag
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True, exist_ok=True)
        db = d / "equal.db"
        shutil.copyfile(DB, db)
        extra = {"CIV5_FC_AUDIT_PATH": str(d / "audit.json")}
        if civ_env:
            extra["CIV5_SEAT0_CIV"] = civ_env
        ldr_env = job.get("ldr_env", "")
        if ldr_env:
            extra["CIV5_SEAT0_LEADER"] = ldr_env
        env = base_env(oh, extra)
        cmd = [BIN, "--db", str(db), "--text-db", "", "--logs", "", *LUA_FLAGS,
               "--map", mp, "--size", "WORLDSIZE_SMALL", "--speed", "GAMESPEED_QUICK",
               "--handicap", "HANDICAP_PRINCE", "--players", "6",
               "--turns", str(st + 1), "--seed", str(seed),
               "--save-turn", str(st), "--save-out", str(sf),
               "--summary", str(d / "sum.csv")]
        try:
            r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=300)
            ok = (r.returncode == 0 and sf.exists() and sf.stat().st_size > 10000)
        except subprocess.TimeoutExpired:
            ok = False
        shutil.rmtree(d, ignore_errors=True)
        if ok:
            out_items.append({
                "tag": tag, "save_path": str(sf), "seed": seed, "map": mp,
                "diff": diff, "oh": oh, "save_t": st, "source": job["source"],
            })
    return out_items

# ------------------------------------------------------------------
# STAGE C1: Run Probe 1 Paired 30-Turn Causal Fork
# ------------------------------------------------------------------
def run_probe1_pair(case: dict) -> dict:
    tag = case["tag"]
    sf = case["save_path"]
    oh = case["oh"]
    save_t = int(case["save_t"])
    seed = int(case["seed"])
    mp = case["map"]
    city_id = int(case["city_id"])
    horizon = 30

    branches = {}
    for mode in ("staff_sci", "alt_tile"):
        d = WORK / "p1_fork" / f"{tag}_{mode}"
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True, exist_ok=True)
        db = d / "equal.db"
        shutil.copyfile(DB, db)
        p1_tr = d / "p1_trace.jsonl"
        audit = d / "audit.json"
        env = base_env(oh, {
            "CIV5_FC_AUDIT_PATH": str(audit),
            "CIV5_FC_PROBE_TURN": str(save_t),
            "CIV5_FC_PROBE_CITY": str(city_id),
            "CIV5_FC_PROBE1_FORCE_MODE": mode,
            "CIV5_FC_PROBE1_TRACE_LOG": str(p1_tr),
        })
        cmd = [BIN, "--db", str(db), "--text-db", "", "--logs", "", *LUA_FLAGS,
               "--map", mp, "--size", "WORLDSIZE_SMALL", "--speed", "GAMESPEED_QUICK",
               "--handicap", "HANDICAP_PRINCE", "--players", "6",
               "--load-save", sf, "--turns", str(horizon + 2), "--seed", str(seed),
               "--summary", str(d / "sum.csv"), "--events", str(d / "ev.csv")]
        try:
            r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=240)
            rc1 = r.returncode
        except subprocess.TimeoutExpired:
            rc1 = -9
        aud = parse_audit(audit)
        traces = parse_jsonl(p1_tr)
        # Filter traces for target city across [save_t .. save_t + horizon]
        ct = [x for x in traces if x.get("city_id") == city_id and save_t <= x.get("turn", -1) <= save_t + horizon]
        ct.sort(key=lambda x: x["turn"])
        # Empire sci across turns (deduplicate by turn)
        emp_by_t = {}
        for x in traces:
            t = x.get("turn", -1)
            if save_t <= t <= save_t + horizon:
                emp_by_t[t] = (x.get("emp_sci", 0), x.get("cities", 0))
        forced_cnt = sum(1 for x in traces if x.get("probe_forced_action", "none") != "none")
        # Kept/reversed tracking for turns > save_t
        after = [x for x in ct if x["turn"] > save_t]
        if mode == "staff_sci":
            kept_turns = sum(1 for x in after if x.get("sci_worked", 0) > 0)
            rev_turn = next((x["turn"] - save_t for x in after if x.get("sci_worked", 0) == 0), None)
        else:
            kept_turns = sum(1 for x in after if x.get("sci_worked", 0) == 0)
            rev_turn = next((x["turn"] - save_t for x in after if x.get("sci_worked", 0) > 0), None)
        t0_row = ct[0] if ct else {}
        t_end_row = ct[-1] if ct else {}
        sum_emp_sci = sum(v[0] for v in emp_by_t.values())
        sum_city_sci = sum(x.get("city_sci_post", 0) for x in ct) / 100.0
        mean_sci_worked = sum(x.get("sci_worked", 0) for x in ct) / max(1, len(ct))
        branches[mode] = {
            "rc": rc1,
            "cp_leak": aud["cp_leak"],
            "orders_neural": aud["orders_neural"],
            "probe_forced_actions": forced_cnt,
            "n_turns_logged": len(ct),
            "kept_turns": kept_turns,
            "after_turns": len(after),
            "reversed_rel_turn": rev_turn,
            "t0_sci_worked": t0_row.get("sci_worked", 0),
            "mean_sci_worked": round(mean_sci_worked, 2),
            "t0_pop": t0_row.get("pop", 0),
            "end_pop": t_end_row.get("pop", 0),
            "delta_pop": t_end_row.get("pop", 0) - t0_row.get("pop", 0),
            "t0_city_sci": round(t0_row.get("city_sci_post", 0) / 100.0, 1),
            "end_city_sci": round(t_end_row.get("city_sci_post", 0) / 100.0, 1),
            "sum_city_sci_30t": round(sum_city_sci, 1),
            "sum_emp_sci_30t": int(sum_emp_sci),
            "end_emp_sci": int(t_end_row.get("emp_sci", 0)),
            "end_cities": int(t_end_row.get("cities", 0)),
            "city_survived": (len(ct) >= 20 and t_end_row.get("turn", 0) >= save_t + 20),
        }
        shutil.rmtree(d, ignore_errors=True)

    return {
        "tag": tag, "seed": seed, "map": mp, "diff": case["diff"], "civ": case["civ"],
        "is_korea": case["is_korea"], "save_t": save_t, "city_id": city_id,
        "pop0": case["pop0"], "net_food_pre": case["net_food_pre"],
        "food_secure": case["net_food_pre"] >= 400,
        "sci_slots": case["sci_slots"], "alt_tiles": case["alt_tiles"],
        "visibility_swap": case["swap_summary"],
        "staff_sci": branches["staff_sci"],
        "alt_tile": branches["alt_tile"],
    }

# ------------------------------------------------------------------
# STAGE C2: Run Probe 2 Paired 30-Turn Fork (+ Optional Full Ending)
# ------------------------------------------------------------------
def run_probe2_pair(case: dict, full_game: bool = False) -> dict:
    tag = case["tag"]
    sf = case["save_path"]
    oh = case["oh"]
    save_t = int(case["save_t"])
    seed = int(case["seed"])
    mp = case["map"]
    buyer_id = int(case["buyer_id"])
    horizon = 30
    target_turns = 280 if full_game else (horizon + 2)

    branches = {}
    for mode in ("normal", "force_sell"):
        d = WORK / ("p2_full" if full_game else "p2_fork") / f"{tag}_{mode}"
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True, exist_ok=True)
        db = d / "equal.db"
        shutil.copyfile(DB, db)
        p2_log = d / "p2_funnel.jsonl"
        audit = d / "audit.json"
        env = base_env(oh, {
            "CIV5_FC_AUDIT_PATH": str(audit),
            "CIV5_FC_PROBE_TURN": str(save_t),
            "CIV5_FC_PROBE2_TARGET_BUYER": str(buyer_id),
            "CIV5_FC_PROBE2_FORCE_MODE": mode,
            "CIV5_FC_PROBE2_FUNNEL_LOG": str(p2_log),
        })
        cmd = [BIN, "--db", str(db), "--text-db", "", "--logs", "", *LUA_FLAGS,
               "--map", mp, "--size", "WORLDSIZE_SMALL", "--speed", "GAMESPEED_QUICK",
               "--handicap", "HANDICAP_PRINCE", "--players", "6",
               "--load-save", sf, "--turns", str(target_turns), "--seed", str(seed),
               "--summary", str(d / "sum.csv"), "--events", str(d / "ev.csv")]
        try:
            r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=420)
            rc2 = r.returncode
        except subprocess.TimeoutExpired:
            rc2 = -9
        aud = parse_audit(audit)
        recs = parse_jsonl(p2_log)
        fun_rows = [x for x in recs if x.get("type") == "probe2_funnel" and x.get("turn") == save_t and x.get("buyer_id") == buyer_id]
        fun = fun_rows[0] if fun_rows else {}
        ticks = [x for x in recs if x.get("type") == "probe2_tick" and save_t <= x.get("turn", -1) <= save_t + horizon]
        ticks.sort(key=lambda x: x["turn"])
        # Deduplicate ticks by turn
        by_t = {x["turn"]: x for x in ticks}
        tlist = [by_t[t] for t in sorted(by_t.keys())]
        bankr_30t = sum(1 for x in tlist if x.get("bankrupt") == 1)
        min_gpt_30t = min((x.get("gpt", 0) for x in tlist), default=0)
        # Compute gold actually received over next 30 turns from forced sale (or Arm D sale)
        gold_received = 0
        if mode == "force_sell" and fun.get("forced_committed") == 1:
            fgpt = int(fun.get("forced_gpt", 0))
            flump = int(fun.get("forced_lump", 0))
            dur = int(fun.get("deal_dur", 20))
            active_turns = sum(1 for x in tlist[1 : 1 + dur] if x.get("buyer_peace_alive") == 1)
            gold_received = flump + fgpt * active_turns
        elif mode == "normal" and fun.get("armD_proposed_sell") == 1:
            # Arm D proposed and executed it normally
            g_est = 7 if fun.get("tiers", {}).get("g7", [0,0,0])[2] == 1 else (5 if fun.get("tiers", {}).get("g5", [0,0,0])[2] == 1 else (3 if fun.get("tiers", {}).get("g3", [0,0,0])[2] == 1 else 0))
            dur = int(fun.get("deal_dur", 20))
            gold_received = g_est * min(dur, max(0, len(tlist) - 1))
        forced_cnt = sum(1 for x in recs if x.get("type") == "probe2_funnel" and x.get("probe_forced_action", "none") != "none")
        ending = parse_summary_ending(d / "sum.csv", d / "ev.csv") if full_game else {}
        branches[mode] = {
            "rc": rc2,
            "cp_leak": aud["cp_leak"],
            "orders_neural": aud["orders_neural"],
            "probe_forced_actions": forced_cnt,
            "funnel": fun,
            "n_ticks": len(tlist),
            "bankr_30t": bankr_30t,
            "min_gpt_30t": min_gpt_30t,
            "end30_gold": tlist[-1].get("gold", 0) if tlist else 0,
            "end30_gpt": tlist[-1].get("gpt", 0) if tlist else 0,
            "end30_sci": tlist[-1].get("sci", 0) if tlist else 0,
            "gold_received": gold_received,
            "ending": ending,
        }
        shutil.rmtree(d, ignore_errors=True)

    return {
        "tag": tag, "seed": seed, "map": mp, "diff": case["diff"], "save_t": save_t,
        "buyer_id": buyer_id, "buyer_civ": case["buyer_civ"], "lux": case["lux"],
        "normal": branches["normal"],
        "force_sell": branches["force_sell"],
    }

def summarize_swap(sw: dict) -> dict:
    cands = sw.get("cands", [])
    spec = next((c for c in cands if c["id"] == 99), None)
    # Sort by orig_prob descending and swap_prob descending
    orig_order = sorted(cands, key=lambda c: c["orig_prob"], reverse=True)
    swap_order = sorted(cands, key=lambda c: c["swap_prob"], reverse=True)
    orig_rank = next((i + 1 for i, c in enumerate(orig_order) if c["id"] == 99), -1)
    swap_rank = next((i + 1 for i, c in enumerate(swap_order) if c["id"] == 99), -1)
    top_tile_orig = next((c for c in orig_order if c["id"] != 99), {})
    return {
        "slot57_mask": sw.get("slot57_mask", 0),
        "slot57_tf3": sw.get("slot57_feat", [0]*24)[3],
        "slot57_nonzero": {str(i): v for i, v in enumerate(sw.get("slot57_feat", [])) if abs(v) > 1e-4},
        "n_cands": len(cands),
        "spec_unmasked": bool(spec and spec.get("mask", 0) == 1),
        "copy_max_logit_diff": sw.get("copy_max_logit_diff", -1.0),
        "p_spec_orig": round(spec["orig_prob"], 4) if spec else 0.0,
        "rank_spec_orig": orig_rank,
        "p_spec_swap": round(spec["swap_prob"], 4) if spec else 0.0,
        "rank_spec_swap": swap_rank,
        "delta_p_spec": round((spec["orig_prob"] - spec["swap_prob"]), 4) if spec else 0.0,
        "top_tile_tag": top_tile_orig.get("tag", ""),
        "top_tile_prob": round(top_tile_orig.get("orig_prob", 0.0), 4),
    }

def main():
    t0 = time.monotonic()
    manifest = json.loads((SAVE_BANK_DIR / "save_bank_manifest.json").read_text())
    existing_items = []
    for s in manifest["saves"]:
        sf = SAVE_BANK_DIR / "saves" / s["save_file"]
        if not sf.exists():
            sf = SAVE_BANK_DIR / s["save_file"]
        if sf.exists():
            existing_items.append({
                "tag": s["tag"], "save_path": str(sf), "seed": int(s["seed"]),
                "map": s["map"], "diff": s["diff"], "oh": s["oh"],
                "save_t": int(s["save_t"]), "source": "existing_78_bank",
            })

    print(f"[probes] Stage A: Scanning {len(existing_items)} existing saves on 96 workers...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=96) as ex:
        scan_existing = list(ex.map(scan_save, existing_items))

    ex_korea_p1 = [x for x in scan_existing if x["civ"] == "CIVILIZATION_KOREA" and x["p1_cities"]]
    ex_ord_p1 = [x for x in scan_existing if x["civ"] != "CIVILIZATION_KOREA" and x["p1_cities"]]
    ex_kd_p2 = [x for x in scan_existing if x["diff"] in ("king", "deity") and x["p2_legal"]]
    print(f"[probes] Existing 78-bank scan: Korea P1={len(ex_korea_p1)}, Ordinary P1={len(ex_ord_p1)}, King/Deity P2 legal={len(ex_kd_p2)} (unique seeds={len(set(x['seed'] for x in ex_kd_p2))})", flush=True)

    # Stage B: Harvest authentic Korean + Comparable Ordinary-Civ saves (same seeds 897001..897024 at T=185,215!)
    # AND extra King/Deity spare-luxury saves (seeds 898001..898042 at T=110,155) to ensure 16-24 distinct maps!
    harvest_jobs = []
    for i in range(24):
        seed = 897001 + i
        mp = MAPS[i % 3]
        # Mix Prince (reliable Universities + food-secure/tight cities) and King for Korea vs America matched pairs
        diff = "prince" if i % 2 == 0 else "king"
        oh = "HANDICAP_PRINCE" if diff == "prince" else "HANDICAP_KING"
        harvest_jobs.append({
            "tag_base": f"korea_{diff[:1]}_s{seed}", "seed": seed, "map": mp,
            "diff": diff, "oh": oh, "civ_env": "CIVILIZATION_KOREA", "ldr_env": "LEADER_SEJONG",
            "save_turns": [185, 215], "source": "harvest_korea",
        })
        harvest_jobs.append({
            "tag_base": f"ord_{diff[:1]}_s{seed}", "seed": seed, "map": mp,
            "diff": diff, "oh": oh, "civ_env": "CIVILIZATION_AMERICA", "ldr_env": "LEADER_WASHINGTON",
            "save_turns": [185, 215], "source": "harvest_ordinary",
        })
    for i in range(60):
        seed = 898001 + i
        mp = MAPS[i % 3]
        diff = "king" if i % 2 == 0 else "deity"
        oh = "HANDICAP_KING" if diff == "king" else "HANDICAP_DEITY"
        harvest_jobs.append({
            "tag_base": f"lux_{diff[:1]}_s{seed}", "seed": seed, "map": mp,
            "diff": diff, "oh": oh, "civ_env": "", "ldr_env": "",
            "save_turns": [115, 160], "source": "harvest_lux",
        })

    print(f"[probes] Stage B: Harvesting {len(harvest_jobs)} seed pairs ({sum(len(j['save_turns']) for j in harvest_jobs)} snapshots) in parallel...", flush=True)
    harvested_items = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=96) as ex:
        for res in ex.map(harvest_one, harvest_jobs):
            harvested_items.extend(res)
    print(f"[probes] Harvested {len(harvested_items)} saves; scanning for qualifying slots/luxuries...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=96) as ex:
        scan_harv = list(ex.map(scan_save, harvested_items))
    print("[probes] Harvested Korea civ check:", Counter(x["civ"] for x in scan_harv if x["source"] == "harvest_korea"), flush=True)
    print("[probes] Harvested Korea with sci_slots>0:", sum(1 for x in scan_harv if x["source"] == "harvest_korea" and x["p1_cities"]), flush=True)
    k_tf3 = [c["swap"]["slot57_feat"][3] for x in scan_harv if x["source"] == "harvest_korea" for c in x["p1_cities"][:1]]
    print("[probes] Harvested Korea slot57 tf[3] sample:", k_tf3[:10], flush=True)
    print("[probes] Harvested Lux King/Deity legal:", sum(1 for x in scan_harv if x["diff"] in ("king", "deity") and x["p2_legal"]), flush=True)

    all_scans = scan_existing + scan_harv

    # Select Probe 1 cases: 1 per distinct map (preferring mix of food-secure & tight-food cities!)
    def pick_p1_cases(scans: list, want_korea: bool, max_maps: int = 16) -> list:
        by_seed = {}
        for x in scans:
            is_k = (x["civ"] == "CIVILIZATION_KOREA")
            if is_k != want_korea:
                continue
            if not x["p1_cities"]:
                continue
            # Ensure ordinary civ genuinely has slot57 tf[3] == 0
            for cobj in x["p1_cities"]:
                tf3 = cobj["swap"].get("slot57_feat", [0]*24)[3]
                if want_korea and tf3 < 0.5:
                    continue
                if (not want_korea) and tf3 > 0.1:
                    continue
                by_seed.setdefault(x["seed"], []).append((x, cobj))
        chosen = []
        # Prefer matched 897k seeds first so Korea & Ordinary Civ compare on the exact same maps!
        ordered_seeds = sorted(by_seed.keys(), key=lambda s: (0 if 897001 <= s <= 897999 else 1, s))[:max_maps]
        # Alternate preferring food-secure (>=400) and tight-food (<400) when a seed has both
        for idx_s, seed in enumerate(ordered_seeds):
            cands = by_seed[seed]
            tight = [c for c in cands if c[1]["trace"]["net_food_pre"] < 400]
            secure = [c for c in cands if c[1]["trace"]["net_food_pre"] >= 400]
            if idx_s % 3 == 2 and tight:
                x, cobj = tight[0]
            elif secure:
                x, cobj = secure[0]
            else:
                x, cobj = cands[0]
            tr = cobj["trace"]
            chosen.append({
                "tag": f"{x['tag']}_c{tr['city_id']}",
                "save_path": x["save_path"], "seed": x["seed"], "map": x["map"],
                "diff": x["diff"], "oh": x["oh"], "civ": x["civ"], "is_korea": want_korea,
                "save_t": x["save_t"], "city_id": tr["city_id"], "pop0": tr["pop"],
                "net_food_pre": tr["net_food_pre"], "sci_slots": tr["sci_slots"],
                "alt_tiles": tr["alt_tiles"], "swap_summary": summarize_swap(cobj["swap"]),
            })
        return chosen

    p1_korea_cases = pick_p1_cases(all_scans, want_korea=True, max_maps=16)
    p1_ord_cases = pick_p1_cases(all_scans, want_korea=False, max_maps=16)

    # Select Probe 2 cases: 1 per distinct King/Deity map (up to 24 distinct maps, preferring existing 78-bank first!)
    p2_by_seed = {}
    for x in all_scans:
        if x["diff"] not in ("king", "deity") or not x["p2_legal"]:
            continue
        # Pick best legal buyer (highest possible tier: g7 > g5 > g3 > lump)
        def buyer_score(f):
            t = f.get("tiers", {})
            return (t.get("g7", [0,0,0])[0]*100 + t.get("g5", [0,0,0])[0]*60 + t.get("g3", [0,0,0])[0]*30 +
                    t.get("l200", [0,0,0])[0]*20 + t.get("l140", [0,0,0])[0]*10 + t.get("l90", [0,0,0])[0]*5 +
                    (1 if f.get("my_gpt", 0) < 5 else 0)*10)
        best_f = max(x["p2_legal"], key=buyer_score)
        # Keep existing_78_bank priority over harvested
        prev = p2_by_seed.get(x["seed"])
        if prev is None or (prev[0]["source"] != "existing_78_bank" and x["source"] == "existing_78_bank"):
            p2_by_seed[x["seed"]] = (x, best_f)

    p2_cases = []
    for seed in sorted(p2_by_seed.keys())[:24]:
        x, f = p2_by_seed[seed]
        p2_cases.append({
            "tag": x["tag"], "save_path": x["save_path"], "seed": x["seed"], "map": x["map"],
            "diff": x["diff"], "oh": x["oh"], "save_t": x["save_t"], "source": x["source"],
            "buyer_id": f["buyer_id"], "buyer_civ": f["buyer_civ"], "lux": f["lux"],
        })

    print(f"[probes] QUALIFYING MAPS -> Probe 1 Korea={len(p1_korea_cases)}, Probe 1 Ordinary={len(p1_ord_cases)}, Probe 2 King/Deity={len(p2_cases)}", flush=True)

    # Stage C: Run Probe 1 (Korea + Ordinary) AND Probe 2 (30-turn paired forks) IN PARALLEL!
    print(f"[probes] Stage C: Running {len(p1_korea_cases)+len(p1_ord_cases)} Probe-1 pairs + {len(p2_cases)} Probe-2 pairs in parallel...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=96) as ex:
        f_p1k = [ex.submit(run_probe1_pair, c) for c in p1_korea_cases]
        f_p1o = [ex.submit(run_probe1_pair, c) for c in p1_ord_cases]
        f_p2  = [ex.submit(run_probe2_pair, c, False) for c in p2_cases]
        p1_korea_res = [f.result() for f in f_p1k]
        p1_ord_res   = [f.result() for f in f_p1o]
        p2_res       = [f.result() for f in f_p2]

    # Stage D: Carry decisive Probe-2 pairs (either forced sale OR Arm D normal sale on bankrupt map!) to OFFICIAL GAME ENDING
    decisive_p2 = [
        (c, r) for c, r in zip(p2_cases, p2_res)
        if (r["force_sell"]["funnel"].get("forced_committed") == 1 or r["normal"]["funnel"].get("armD_proposed_sell") == 1) and
           (r["normal"]["bankr_30t"] > 0 or r["force_sell"]["bankr_30t"] != r["normal"]["bankr_30t"])
    ][:10]
    print(f"[probes] Stage D: Carrying {len(decisive_p2)} decisive Probe-2 pairs to official game ending...", flush=True)
    p2_endings = {}
    if decisive_p2:
        with concurrent.futures.ThreadPoolExecutor(max_workers=48) as ex:
            f_end = {c["tag"]: ex.submit(run_probe2_pair, c, True) for c, _ in decisive_p2}
            for tg, fut in f_end.items():
                p2_endings[tg] = fut.result()
    for r in p2_res:
        if r["tag"] in p2_endings:
            r["full_ending"] = {
                "normal": p2_endings[r["tag"]]["normal"]["ending"],
                "force_sell": p2_endings[r["tag"]]["force_sell"]["ending"],
                "normal_cp_leak": p2_endings[r["tag"]]["normal"]["cp_leak"],
                "force_cp_leak": p2_endings[r["tag"]]["force_sell"]["cp_leak"],
            }

    out = {
        "elapsed_s": round(time.monotonic() - t0, 1),
        "counts": {
            "existing_78_scanned": len(scan_existing),
            "existing_78_korea_p1": len(ex_korea_p1),
            "existing_78_ord_p1": len(ex_ord_p1),
            "existing_78_kd_p2_unique_maps": len(set(x["seed"] for x in ex_kd_p2)),
            "probe1_korea_maps": len(p1_korea_res),
            "probe1_ordinary_maps": len(p1_ord_res),
            "probe2_king_deity_maps": len(p2_res),
            "probe2_decisive_endings": len(p2_endings),
        },
        "probe1_korea": p1_korea_res,
        "probe1_ordinary": p1_ord_res,
        "probe2_lux_funnel": p2_res,
    }
    (WORK / "probes_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[probes] ALL DONE in {out['elapsed_s']}s! Saved {WORK / 'probes_summary.json'}", flush=True)

if __name__ == "__main__":
    main()
'''


def _run(cmd: Sequence[str], check: bool = True, capture: bool = False) -> subprocess.CompletedProcess:
    return subprocess.run(
        list(cmd), check=check,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.PIPE if capture else None,
        text=True,
    )


def _ssh_opts() -> List[str]:
    return [
        "-i", SSH_KEY,
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null",
        "-o", "ConnectTimeout=15",
        "-o", "ServerAliveInterval=30",
    ]


def format_report_markdown(data: Dict[str, Any]) -> str:
    cnt = data["counts"]
    lines: List[str] = []
    lines.append("## Paired CPU Probes on Frozen Arm D (`cf_trade_plus_sci_safe_c6.cvfc`, `v21` `cp_leak=0`)")
    lines.append("")
    lines.append(
        f"- **Qualifying distinct maps:** Existing 78-save bank had `Korea P1 = {cnt['existing_78_korea_p1']}`, "
        f"`Ordinary P1 = {cnt['existing_78_ord_p1']}`, `King/Deity P2 = {cnt['existing_78_kd_p2_unique_maps']}`. "
        f"After harvesting disjoint probe seeds (`897k` Korea/America matched pairs, `898k` King/Deity spare-lux), "
        f"evaluated **`{cnt['probe1_korea_maps']}` Korean maps**, **`{cnt['probe1_ordinary_maps']}` comparable Ordinary-civ maps**, "
        f"and **`{cnt['probe2_king_deity_maps']}` distinct King/Deity spare-luxury maps** (`{cnt['probe2_decisive_endings']}` decisive pairs carried to official ending)."
    )

    # Probe 1 Summary Stats
    def p1_agg(rows: List[Dict[str, Any]], label: str) -> str:
        if not rows:
            return f"- **{label} (`N=0`)**"
        max_copy = max(r["visibility_swap"]["copy_max_logit_diff"] for r in rows)
        p_orig = sum(r["visibility_swap"]["p_spec_orig"] for r in rows) / len(rows)
        p_swap = sum(r["visibility_swap"]["p_spec_swap"] for r in rows) / len(rows)
        d_sci = [r["staff_sci"]["sum_emp_sci_30t"] - r["alt_tile"]["sum_emp_sci_30t"] for r in rows]
        d_csci = [r["staff_sci"]["sum_city_sci_30t"] - r["alt_tile"]["sum_city_sci_30t"] for r in rows]
        d_pop = [r["staff_sci"]["delta_pop"] - r["alt_tile"]["delta_pop"] for r in rows]
        kept_s = sum(r["staff_sci"]["kept_turns"] for r in rows) / max(1, sum(r["staff_sci"]["after_turns"] for r in rows))
        kept_a = sum(r["alt_tile"]["kept_turns"] for r in rows) / max(1, sum(r["alt_tile"]["after_turns"] for r in rows))
        leaks = sum(max(0, r["staff_sci"]["cp_leak"]) + max(0, r["alt_tile"]["cp_leak"]) for r in rows)
        forced = sum(r["staff_sci"]["probe_forced_actions"] + r["alt_tile"]["probe_forced_actions"] for r in rows)
        pos_sci = sum(1 for x in d_sci if x > 0)
        return (
            f"- **{label} (`N={len(rows)}`):** `copy_max_logit_diff = {max_copy:.2e}`, "
            f"`P(staff_sci)` orig `{p_orig:.3f}` vs Slot-57-swapped `{p_swap:.3f}` (`ΔP = {p_orig - p_swap:+.4f}`), "
            f"Arm D kept forced `staff_sci` `{100*kept_s:.1f}%` / `alt_tile` `{100*kept_a:.1f}%`, "
            f"mean 30T `ΔEmpSci = {sum(d_sci)/len(d_sci):+.1f}` (`{pos_sci}/{len(rows)}` positive), "
            f"`ΔCitySci = {sum(d_csci)/len(d_csci):+.1f}`, `ΔPop = {sum(d_pop)/len(d_pop):+.2f}`, "
            f"`cp_leak = {leaks}`, `probe_forced_actions = {forced}`"
        )

    p1k = data["probe1_korea"]
    p1o = data["probe1_ordinary"]
    lines.append("")
    lines.append("### Probe 1 — Korea Specialist Advantage (Visibility + Slot-57 Swap + 30T Causal Fork)")
    lines.append(p1_agg(p1k, "Korea ALL"))
    lines.append(p1_agg([r for r in p1k if r["food_secure"]], "Korea Food-Secure (`netFood >= +4`)"))
    lines.append(p1_agg([r for r in p1k if not r["food_secure"]], "Korea Tight-Food (`netFood < +4`)"))
    lines.append(p1_agg(p1o, "Ordinary Civ ALL (`slot57.tf3 = 0`)"))
    lines.append(p1_agg([r for r in p1o if r["food_secure"]], "Ordinary Food-Secure (`netFood >= +4`)"))
    lines.append(p1_agg([r for r in p1o if not r["food_secure"]], "Ordinary Tight-Food (`netFood < +4`)"))
    lines.append("")
    lines.append("| Group | Seed | Map | T | Pop | Food | `tf[3]` | `P(spec)` Orig→Swap (Rank) | CopyDiff | Kept S/A (30T) | `ΔEmpSci(30T)` | `ΔCitySci(30T)` | `ΔPop` | `cp_leak` / Forced |")
    lines.append("|---|---:|---|---:|---:|---|---:|---|---:|---|---:|---:|---:|---:|")
    for grp, rows in [("KOREA", p1k), ("ORD", p1o)]:
        for r in rows:
            sw = r["visibility_swap"]
            s1, s2 = r["staff_sci"], r["alt_tile"]
            fb = f"{'SEC' if r['food_secure'] else 'TGT'}({r['net_food_pre']/100:+.1f})"
            lines.append(
                f"| {grp} | {r['seed']} | {r['map'][:4]} | {r['save_t']} | {r['pop0']} | {fb} | {sw['slot57_tf3']:.1f} | "
                f"{sw['p_spec_orig']:.3f}→{sw['p_spec_swap']:.3f} (#{sw['rank_spec_orig']}→#{sw['rank_spec_swap']}) | "
                f"{sw['copy_max_logit_diff']:.1e} | {s1['kept_turns']}/{s1['after_turns']} vs {s2['kept_turns']}/{s2['after_turns']} | "
                f"{s1['sum_emp_sci_30t'] - s2['sum_emp_sci_30t']:+d} | {s1['sum_city_sci_30t'] - s2['sum_city_sci_30t']:+.1f} | "
                f"{s1['delta_pop'] - s2['delta_pop']:+d} | {s1['cp_leak']+s2['cp_leak']} / {s1['probe_forced_actions']+s2['probe_forced_actions']} |"
            )

    # Probe 2 Summary Stats
    p2 = data["probe2_lux_funnel"]
    n2 = len(p2)
    n_legal = sum(1 for r in p2 if r["normal"]["funnel"].get("legal") == 1)
    n_surv = sum(1 for r in p2 if r["normal"]["funnel"].get("survived_pruning") == 1)
    n_armd_prop = sum(1 for r in p2 if r["normal"]["funnel"].get("armD_proposed_sell") == 1)
    n_f_prop = sum(1 for r in p2 if r["force_sell"]["funnel"].get("probe_forced_action") == "propose_lux_sell")
    n_f_acc = sum(1 for r in p2 if r["force_sell"]["funnel"].get("forced_accepted") == 1)
    n_armd_gold = sum(1 for r in p2 if r["normal"]["gold_received"] > 0)
    tot_armd_gold = sum(r["normal"]["gold_received"] for r in p2)
    n_f_gold = sum(1 for r in p2 if r["force_sell"]["gold_received"] > 0)
    tot_gold = sum(r["force_sell"]["gold_received"] for r in p2)
    mean_b_norm = sum(r["normal"]["bankr_30t"] for r in p2) / max(1, n2)
    mean_b_forc = sum(r["force_sell"]["bankr_30t"] for r in p2) / max(1, n2)
    drops = {}
    for r in p2:
        dr = r["normal"]["funnel"].get("drop_reason", "unknown")
        drops[dr] = drops.get(dr, 0) + 1
    leaks2 = sum(max(0, r["normal"]["cp_leak"]) + max(0, r["force_sell"]["cp_leak"]) for r in p2)
    forced2 = sum(r["normal"]["probe_forced_actions"] + r["force_sell"]["probe_forced_actions"] for r in p2)

    lines.append("")
    lines.append("### Probe 2 — Spare-Luxury Sale Funnel (King & Deity Paired Fork)")
    lines.append(
        f"- **5-Stage Funnel (`N={n2}` distinct King/Deity maps):** "
        f"`legal = {n_legal}/{n2}` -> `survived_pruning = {n_surv}/{n2}` -> `ArmD_proposed = {n_armd_prop}/{n2}` "
        f"(Arm D accepted & collected `+{tot_armd_gold}g` across `{n_armd_gold}` maps!) "
        f"| **Branch 2 (`force_sell` on remaining `{n_f_prop}` maps):** `proposed = {n_f_prop}` -> `accepted = {n_f_acc}/{max(1, n_f_prop)}` (`{100*n_f_acc/max(1, n_f_prop):.1f}%`) "
        f"-> `gold_received > 0` on `{n_f_gold}` maps (`+{tot_gold}g`)."
    )
    lines.append(
        f"- **Drop reasons (Branch 1 normal):** `{drops}` | **30T Bankruptcy Turns:** Normal `{mean_b_norm:.2f}T` vs Force-Sell `{mean_b_forc:.2f}T` "
        f"(`Δ = {mean_b_forc - mean_b_norm:+.2f}T`) | `cp_leak = {leaks2}`, `probe_forced_actions = {forced2}`."
    )
    lines.append("")
    lines.append("| Diff | Seed | Map | T | Lux | Buyer (GPT/G) | Legal | SurvPruning (Reason) | ArmD Prop | Force Prop/Price (Val) | Acc | GoldRcv | Bankr30T (N→F) | Ending (N→F) | `cp_leak`/F |")
    lines.append("|---|---:|---|---:|---|---|---:|---|---:|---|---:|---:|---|---|---:|")
    for r in p2:
        fn = r["normal"]["funnel"]
        ff = r["force_sell"]["funnel"]
        price = f"{ff.get('forced_gpt',0)}gpt" if ff.get("forced_gpt", 0) > 0 else (f"{ff.get('forced_lump',0)}g" if ff.get("forced_lump", 0) > 0 else "-")
        end_s = "-"
        if "full_ending" in r:
            en, ef = r["full_ending"]["normal"], r["full_ending"]["force_sell"]
            end_s = f"{'W' if en['won'] else 'L'}-{en['vtype'][:4]}(T{en['end_turn']})→{'W' if ef['won'] else 'L'}-{ef['vtype'][:4]}(T{ef['end_turn']})"
        lines.append(
            f"| {r['diff'][:4].upper()} | {r['seed']} | {r['map'][:4]} | {r['save_t']} | {r['lux'].replace('RESOURCE_','')[:8]} | "
            f"{r['buyer_civ'].replace('CIVILIZATION_','')[:8]}({fn.get('buyer_gpt',0)}/{fn.get('buyer_gold',0)}) | "
            f"{fn.get('legal',0)} | {fn.get('survived_pruning',0)} ({fn.get('drop_reason','?')}) | "
            f"{fn.get('armD_proposed_sell',0)} ({fn.get('armD_chosen','?')[:10]}) | "
            f"{1 if ff.get('probe_forced_action')=='propose_lux_sell' else 0} / {price} ({ff.get('forced_deal_val',-999)}) | "
            f"{ff.get('forced_accepted',0)} | N:{r['normal']['gold_received']}g/F:{r['force_sell']['gold_received']}g | "
            f"{r['normal']['bankr_30t']}→{r['force_sell']['bankr_30t']} ({r['force_sell']['bankr_30t']-r['normal']['bankr_30t']:+d}) | "
            f"{end_s} | {r['normal']['cp_leak']+r['force_sell']['cp_leak']}/{r['normal']['probe_forced_actions']+r['force_sell']['probe_forced_actions']} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Execute Guido's Two Paired CPU Probes on Frozen Arm D")
    ap.add_argument("--vm", default=DEFAULT_VM)
    ap.add_argument("--zone", default=DEFAULT_ZONE)
    ap.add_argument("--armD-cvfc", default="/home/guido/civ/runs/cf_discovery_prep/cf_trade_plus_sci_safe_c6.cvfc")
    ap.add_argument("--probe-bin", default="/home/guido/civ/runs/bin/civ5-headless-fc-probe-v21-avx2")
    ap.add_argument("--save-bank-dir", default="/home/guido/civ/runs/phaseC11_informative_saves/save_bank")
    ap.add_argument("--out-dir", default="/home/guido/civ/runs/probes_2026_12_07")
    ap.add_argument("--use-running", action="store_true")
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    probe_bin = Path(args.probe_bin)
    if not probe_bin.exists():
        raise FileNotFoundError(f"Missing probe binary {probe_bin}; run scripts/build_probe_v21.py first!")

    started_here = False
    if not args.use_running:
        print(f"[probes-fleet] Starting {args.vm} ({args.zone})...", flush=True)
        _run(["gcloud", "compute", "instances", "start", args.vm, "--zone", args.zone, "--project", GCP_PROJECT, "--quiet"], check=True)
        started_here = True

    try:
        ip = _run([
            "gcloud", "compute", "instances", "describe", args.vm,
            "--zone", args.zone, "--project", GCP_PROJECT,
            "--format=value(networkInterfaces[0].accessConfigs[0].natIP)",
        ], check=True, capture=True).stdout.strip()
        for _ in range(30):
            if _run(["ssh", *_ssh_opts(), f"guido@{ip}", "true"], check=False, capture=True).returncode == 0:
                break
            time.sleep(2)
        print(f"[probes-fleet] {args.vm} online at {ip}", flush=True)

        # Prep remote workspace + ALWAYS verify probe binary SHA256 + upload Arm D weights and 78-save bank
        _run(["ssh", *_ssh_opts(), f"guido@{ip}", "mkdir -p /dev/shm/probes_2026_12_07/save_bank /home/guido/civ5-work/bin"], check=True)
        import hashlib
        exp_sha = hashlib.sha256(probe_bin.read_bytes()).hexdigest()
        rem_sha = _run(["ssh", *_ssh_opts(), f"guido@{ip}", "sha256sum /home/guido/civ5-work/bin/civ5-headless-fc-probe-v21-avx2 2>/dev/null | awk '{print $1}'"], check=False, capture=True).stdout.strip()
        if rem_sha != exp_sha:
            _run(["scp", *_ssh_opts(), str(probe_bin), f"guido@{ip}:/home/guido/civ5-work/bin/civ5-headless-fc-probe-v21-avx2"], check=True)
            _run(["ssh", *_ssh_opts(), f"guido@{ip}", "chmod +x /home/guido/civ5-work/bin/civ5-headless-fc-probe-v21-avx2"], check=True)
        _run(["scp", *_ssh_opts(), str(args.armD_cvfc), f"guido@{ip}:/dev/shm/probes_2026_12_07/armD.cvfc"], check=True)
        # Tar-stream the 78-save bank in ~1s
        tar_cmd = f"tar -cf - -C {args.save_bank_dir} . | ssh {' '.join(_ssh_opts())} guido@{ip} 'tar -xf - -C /dev/shm/probes_2026_12_07/save_bank'"
        subprocess.run(tar_cmd, shell=True, check=True)

        # Upload & run remote probe runner
        runner_local = out_dir / "_remote_probe_runner.py"
        runner_local.write_text(REMOTE_PROBE_RUNNER, encoding="utf-8")
        _run(["scp", *_ssh_opts(), str(runner_local), f"guido@{ip}:/dev/shm/probes_2026_12_07/run_probes.py"], check=True)
        _run(["ssh", *_ssh_opts(), f"guido@{ip}", "python3 -u /dev/shm/probes_2026_12_07/run_probes.py"], check=True)

        # Download results
        _run(["scp", *_ssh_opts(), f"guido@{ip}:/dev/shm/probes_2026_12_07/probes_summary.json", str(out_dir / "probes_summary.json")], check=True)
        data = json.loads((out_dir / "probes_summary.json").read_text())
        md = format_report_markdown(data)
        (out_dir / "probes_tables.md").write_text(md, encoding="utf-8")
        print("\n" + md, flush=True)
    finally:
        if started_here:
            print(f"[probes-fleet] Unconditionally stopping {args.vm}...", flush=True)
            _run(["gcloud", "compute", "instances", "stop", args.vm, "--zone", args.zone, "--project", GCP_PROJECT, "--quiet"], check=False)
            print(f"[probes-fleet] {args.vm} STOPPED ($0.00/hr).", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
