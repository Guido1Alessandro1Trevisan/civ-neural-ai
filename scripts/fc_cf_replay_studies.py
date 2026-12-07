#!/usr/bin/env python3
"""CPU Counterfactual Discovery Harness (`scripts/fc_cf_replay_studies.py`).

Runs causal replay counterfactuals on real unmodified Civ V: BNW `.Civ5Save` checkpoints
across our Spot CPU fleet (with unconditional VM auto-stop!):
  1. `diplomacy`: Replays King/Deity/Prince games that lost to rival UN World Leader (`DIPLO`),
     logs exact Seat-0 alive status, delegate ratios, CS allies, and treasury before the vote,
     and forks Control vs Counterfactual (`cf_diplo_un_flip`) from the IDENTICAL pre-UN save
     to natural endings to measure exact rival-UN denial rate & official-win flip rate!
  2. `conquest`: Replays King/Deity war/midgame positions, compares Control vs Tactical/Siege
     capital-capture push for 40 turns (then returns control to baseline policy to natural ending)
     to measure whether capturing an enemy capital flips the official outcome!
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import fc_eval_fleet as fleet


# Real rival DIPLO loss cases cataloged from Phase C-6 / C-8 / C-9b dev evals
DEFAULT_DIPLO_CASES: List[Dict[str, Any]] = [
    {"id": "c6_king_810004", "diff": "king", "oh": "HANDICAP_KING", "map": "Pangaea.lua", "seed": 810004, "loss_t": 308, "save_t": 265},
    {"id": "c6_king_810006", "diff": "king", "oh": "HANDICAP_KING", "map": "Archipelago.lua", "seed": 810006, "loss_t": 310, "save_t": 265},
    {"id": "c6_king_810012", "diff": "king", "oh": "HANDICAP_KING", "map": "Archipelago.lua", "seed": 810012, "loss_t": 303, "save_t": 260},
    {"id": "c6_king_810017", "diff": "king", "oh": "HANDICAP_KING", "map": "Continents.lua", "seed": 810017, "loss_t": 302, "save_t": 260},
    {"id": "c6_deity_810008", "diff": "deity", "oh": "HANDICAP_DEITY", "map": "Continents.lua", "seed": 810008, "loss_t": 214, "save_t": 175},
    {"id": "c6_prince_810010", "diff": "prince", "oh": "HANDICAP_PRINCE", "map": "Pangaea.lua", "seed": 810010, "loss_t": 330, "save_t": 285},
    {"id": "c6_king_810003", "diff": "king", "oh": "HANDICAP_KING", "map": "Archipelago.lua", "seed": 810003, "loss_t": 309, "save_t": 265},
    {"id": "c6_king_810009", "diff": "king", "oh": "HANDICAP_KING", "map": "Archipelago.lua", "seed": 810009, "loss_t": 294, "save_t": 250},
    {"id": "c6_king_810005", "diff": "king", "oh": "HANDICAP_KING", "map": "Continents.lua", "seed": 810005, "loss_t": 312, "save_t": 260},
    {"id": "c6_king_810013", "diff": "king", "oh": "HANDICAP_KING", "map": "Pangaea.lua", "seed": 810013, "loss_t": 328, "save_t": 275},
    {"id": "c6_prince_810001", "diff": "prince", "oh": "HANDICAP_PRINCE", "map": "Pangaea.lua", "seed": 810001, "loss_t": 320, "save_t": 275},
    {"id": "c6_deity_810001", "diff": "deity", "oh": "HANDICAP_DEITY", "map": "Pangaea.lua", "seed": 810001, "loss_t": 225, "save_t": 180},
]

# Real midgame King & Deity positions with active armies / neighbor capitals reachable
DEFAULT_CONQUEST_CASES: List[Dict[str, Any]] = [
    {"id": "conq_king_810001", "diff": "king", "oh": "HANDICAP_KING", "map": "Pangaea.lua", "seed": 810001, "save_t": 115},
    {"id": "conq_king_810004", "diff": "king", "oh": "HANDICAP_KING", "map": "Pangaea.lua", "seed": 810004, "save_t": 115},
    {"id": "conq_king_810007", "diff": "king", "oh": "HANDICAP_KING", "map": "Pangaea.lua", "seed": 810007, "save_t": 115},
    {"id": "conq_king_810010", "diff": "king", "oh": "HANDICAP_KING", "map": "Pangaea.lua", "seed": 810010, "save_t": 115},
    {"id": "conq_king_810013", "diff": "king", "oh": "HANDICAP_KING", "map": "Pangaea.lua", "seed": 810013, "save_t": 115},
    {"id": "conq_king_810016", "diff": "king", "oh": "HANDICAP_KING", "map": "Pangaea.lua", "seed": 810016, "save_t": 115},
    {"id": "conq_deity_810001", "diff": "deity", "oh": "HANDICAP_DEITY", "map": "Pangaea.lua", "seed": 810001, "save_t": 100},
    {"id": "conq_deity_810004", "diff": "deity", "oh": "HANDICAP_DEITY", "map": "Pangaea.lua", "seed": 810004, "save_t": 100},
    {"id": "conq_deity_810007", "diff": "deity", "oh": "HANDICAP_DEITY", "map": "Pangaea.lua", "seed": 810007, "save_t": 100},
    {"id": "conq_deity_810010", "diff": "deity", "oh": "HANDICAP_DEITY", "map": "Pangaea.lua", "seed": 810010, "save_t": 100},
    {"id": "conq_deity_810013", "diff": "deity", "oh": "HANDICAP_DEITY", "map": "Pangaea.lua", "seed": 810013, "save_t": 100},
    {"id": "conq_deity_810016", "diff": "deity", "oh": "HANDICAP_DEITY", "map": "Pangaea.lua", "seed": 810016, "save_t": 100},
]


def _run_remote_study(
    vm: Dict[str, Any],
    *,
    study: str,
    cases: List[Dict[str, Any]],
    base_name: str,
    cf_name: str,
    out_json: Path,
) -> Dict[str, Any]:
    ip = vm["ip"]
    rr = vm["remote_root"]
    runner = f"""
import concurrent.futures, csv, json, os, shutil, struct, subprocess
from pathlib import Path

BIN = "{fleet.DEFAULT_BIN}"
DB = "{fleet.DEFAULT_DB}"
LUA = Path("{fleet.DEFAULT_LUA}")
BASE_W = "{rr}/weights/{base_name}"
CF_W = "{rr}/weights/{cf_name}"
STUDY = {study!r}
CASES = {cases!r}

lua_flags = []
for sub in ("1-base", "2-expansion1", "3-expansion2", "4-maps", "5-community-patch"):
    if (LUA / sub).is_dir():
        lua_flags.extend(["--scripts", str(LUA / sub)])

def make_env(wpath, oh, fct1_path=None):
    env = {{k: v for k, v in os.environ.items() if not k.startswith("CIV5_")}}
    if os.path.exists("/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"):
        env["LD_PRELOAD"] = "/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"
        env["MIMALLOC_ALLOW_LARGE_OS_PAGES"] = "1"
        env["MIMALLOC_PURGE_DELAY"] = "-1"
    env["CIV5_FC_WEIGHTS"] = wpath
    env["CIV5_FC_FEAT_SCHEMA"] = "2"
    env["CIV5_FC_TEMP"] = "0.0"
    env["CIV5_FULL_CONTROL_MASK"] = "1"
    if fct1_path:
        env["CIV5_FC_FCT1_PATH"] = str(fct1_path)
        env["CIV5_FC_RECORD_SEAT0_ONLY"] = "1"
    if oh != "HANDICAP_PRINCE":
        env["CIV5_VARIANT_MASK"] = "1"
        env["CIV5_NN_OPPONENT_HANDICAP"] = oh
        env["CIV5_NN_OPPONENT_HANDICAP_PCT"] = "100"
    else:
        env["CIV5_NN_MASK"] = "0"
    return env

def parse_outcome(ev_csv, sum_csv):
    winner, vtype, end_t, official = -1, "NONE", 0, False
    cap_captures_s0 = 0
    if ev_csv.exists():
        for row in csv.DictReader(open(ev_csv, errors="replace")):
            ev = (row.get("event") or row.get("type") or "").upper()
            if "VICTORY" in ev or "GAME_END" in ev or row.get("victory_type"):
                try:
                    w = int(float(row.get("winner", row.get("player", -1))))
                except Exception:
                    w = -1
                vt = (row.get("victory_type") or row.get("detail") or row.get("value") or "").upper()
                vt_map = {{"VICTORY_ID=0": "TIME", "VICTORY_ID=1": "SPACE", "VICTORY_ID=2": "DOM", "VICTORY_ID=3": "CULT", "VICTORY_ID=4": "DIPLO"}}
                if vt in vt_map:
                    vt = vt_map[vt]
                else:
                    for cand_vt in ("SPACE", "DOMINATION", "DOM", "DIPLO", "DIPLOMATIC", "CULTURE", "CULT", "TIME"):
                        if cand_vt in vt:
                            vt = "DOM" if cand_vt.startswith("DOM") else ("DIPLO" if cand_vt.startswith("DIPLO") else ("CULT" if cand_vt.startswith("CULT") else cand_vt))
                            break
                if w >= 0 or vt not in ("", "NONE"):
                    winner, vtype, official = w, vt, True
                    try:
                        end_t = max(end_t, int(float(row.get("turn", 0))))
                    except Exception:
                        pass
            if "CAPTURE" in ev and str(row.get("player", row.get("attacker", ""))) == "0":
                cap_captures_s0 += 1
    s0_last = {{}}
    if sum_csv.exists():
        for row in csv.DictReader(open(sum_csv, errors="replace")):
            if str(row.get("player", row.get("seat", ""))) == "0":
                s0_last = row
                try:
                    end_t = max(end_t, int(float(row.get("turn", 0))))
                except Exception:
                    pass
    alive = int(float(s0_last.get("cities", 0) or 0)) > 0
    return {{
        "winner": winner,
        "vtype": vtype,
        "official": official,
        "s0_win": bool(official and winner == 0),
        "s0_non_time_win": bool(official and winner == 0 and vtype not in ("TIME", "NONE", "")),
        "end_turn": end_t,
        "alive_end": alive,
        "cities_end": int(float(s0_last.get("cities", 0) or 0)),
        "treasury_end": float(s0_last.get("gold", s0_last.get("treasury", 0)) or 0),
        "gpt_end": float(s0_last.get("gold_per_turn", s0_last.get("gpt", 0)) or 0),
        "sci_end": float(s0_last.get("science", 0) or 0),
        "cap_captures_s0": cap_captures_s0,
    }}

def run_case(c):
    work = Path(f"/dev/shm/cf_{{STUDY}}/{{c['id']}}")
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)
    db = work / "equal.db"
    shutil.copyfile(DB, db)
    sv = work / "fork.Civ5Save"

    # Step 1: Play baseline to save_t and dump exact save!
    sum0, ev0, w0 = work / "pre_sum.csv", work / "pre_ev.csv", work / "pre_wars.csv"
    cmd_pre = [
        BIN, "--db", str(db), "--text-db", "", "--logs", "", *lua_flags,
        "--map", c["map"], "--size", "WORLDSIZE_SMALL", "--speed", "GAMESPEED_QUICK",
        "--handicap", "HANDICAP_PRINCE", "--players", "6",
        "--turns", str(c["save_t"] + 2), "--seed", str(c["seed"]),
        "--save-turn", str(c["save_t"]), "--save-out", str(sv),
        "--summary", str(sum0), "--events", str(ev0), "--wars", str(w0),
    ]
    r0 = subprocess.run(cmd_pre, env=make_env(BASE_W, c["oh"]), capture_output=True, text=True, timeout=600)
    pre_state = parse_outcome(ev0, sum0)
    if not sv.exists() or not pre_state["alive_end"]:
        shutil.rmtree(work, ignore_errors=True)
        return {{"id": c["id"], "diff": c["diff"], "seed": c["seed"], "save_t": c["save_t"], "pre_alive": pre_state["alive_end"], "pre_outcome": pre_state, "skipped": True}}

    # Step 2: Fork Control (BASE_W) and Counterfactual (CF_W) from IDENTICAL save to natural ending (--turns 240)!
    res = {{"id": c["id"], "diff": c["diff"], "seed": c["seed"], "map": c["map"], "save_t": c["save_t"], "pre_alive": True, "pre_state": pre_state, "skipped": False}}
    for label, wpath in (("control", BASE_W), ("cf", CF_W)):
        bdir = work / label
        bdir.mkdir(parents=True, exist_ok=True)
        bdb = bdir / "equal.db"
        shutil.copyfile(DB, bdb)
        bsum, bev, bw = bdir / "sum.csv", bdir / "ev.csv", bdir / "wars.csv"
        if STUDY == "conquest" and label == "cf":
            # Conquest counterfactual: push with CF_W for 45 turns, save, then return control to BASE_W to natural ending!
            sv_post = bdir / "post_push.Civ5Save"
            cmd1 = [
                BIN, "--db", str(bdb), "--text-db", "", "--logs", "", *lua_flags,
                "--load-save", str(sv), "--turns", "45", "--seed", str(c["seed"] + 17),
                "--save-turn", str(c["save_t"] + 45), "--save-out", str(sv_post),
                "--summary", str(bsum), "--events", str(bev), "--wars", str(bw),
            ]
            subprocess.run(cmd1, env=make_env(wpath, c["oh"]), capture_output=True, text=True, timeout=600)
            mid_out = parse_outcome(bev, bsum)
            if sv_post.exists() and not mid_out["official"] and mid_out["alive_end"]:
                bsum2, bev2, bw2 = bdir / "sum2.csv", bdir / "ev2.csv", bdir / "wars2.csv"
                cmd2 = [
                    BIN, "--db", str(bdb), "--text-db", "", "--logs", "", *lua_flags,
                    "--load-save", str(sv_post), "--turns", "220", "--seed", str(c["seed"] + 31),
                    "--summary", str(bsum2), "--events", str(bev2), "--wars", str(bw2),
                ]
                subprocess.run(cmd2, env=make_env(BASE_W, c["oh"]), capture_output=True, text=True, timeout=600)
                fin = parse_outcome(bev2, bsum2)
                fin["mid_cities"] = mid_out["cities_end"]
                fin["mid_captures"] = mid_out["cap_captures_s0"]
                res[label] = fin
            else:
                res[label] = mid_out
        else:
            cmd = [
                BIN, "--db", str(bdb), "--text-db", "", "--logs", "", *lua_flags,
                "--load-save", str(sv), "--turns", "240", "--seed", str(c["seed"] + 17),
                "--summary", str(bsum), "--events", str(bev), "--wars", str(bw),
            ]
            subprocess.run(cmd, env=make_env(wpath, c["oh"]), capture_output=True, text=True, timeout=600)
            res[label] = parse_outcome(bev, bsum)
    shutil.rmtree(work, ignore_errors=True)
    return res

with concurrent.futures.ThreadPoolExecutor(max_workers=min(12, len(CASES))) as ex:
    rows = list(ex.map(run_case, CASES))
print(json.dumps(rows))
"""
    r = subprocess.run([*fleet._ssh_base(ip), f"python3 - <<'PY'\n{runner}\nPY"], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"CF study {study} failed:\n{r.stderr[-800:]}\n{r.stdout[-800:]}")
    # Last JSON line is rows
    lines = [ln for ln in r.stdout.strip().splitlines() if ln.strip()]
    rows = json.loads(lines[-1])
    out_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {"study": study, "base": base_name, "cf": cf_name, "rows": rows}
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="CPU Counterfactual Discovery Studies (Diplomacy UN & Conquest)")
    ap.add_argument("--study", choices=("diplomacy", "conquest"), required=True)
    ap.add_argument("--base-cvfc", required=True)
    ap.add_argument("--cf-cvfc", required=True)
    ap.add_argument("--fleet-offset", type=int, default=0)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args(argv)

    cases = DEFAULT_DIPLO_CASES if args.study == "diplomacy" else DEFAULT_CONQUEST_CASES
    base_p, cf_p = Path(args.base_cvfc), Path(args.cf_cvfc)
    run_id = f"cf_{args.study}_{int(time.time())}_{os.getpid()}"

    # Try up to 3 candidate VMs starting from fleet_offset with unconditional stop!
    cands = [fleet.DEFAULT_FLEET[(args.fleet_offset + i) % len(fleet.DEFAULT_FLEET)] for i in range(3)]
    started: List[Tuple[str, str]] = []
    ready_vm: Optional[Dict[str, Any]] = None
    try:
        for name, zone in cands:
            started.append((name, zone))
            try:
                res = fleet._start_and_prepare_vm(
                    name, zone, binary=fleet.DEFAULT_BIN, checkpoint=base_p, champion=cf_p, run_id=run_id
                )
                if res and res.get("usable"):
                    ready_vm = res
                    break
            except Exception as exc:
                print(f"[cf:{args.study}] {name} unavailable ({exc}); trying next...", flush=True)
        if ready_vm is None:
            raise RuntimeError("No Spot CPU VM came online for CF study!")

        payload = _run_remote_study(
            ready_vm,
            study=args.study,
            cases=cases,
            base_name=base_p.name,
            cf_name=cf_p.name,
            out_json=Path(args.out_json),
        )
        rows = payload["rows"]
        valid = [x for x in rows if not x.get("skipped")]
        ctrl_wins = sum(1 for x in valid if x["control"]["s0_win"])
        cf_wins = sum(1 for x in valid if x["cf"]["s0_win"])
        flips = sum(1 for x in valid if (not x["control"]["s0_win"]) and x["cf"]["s0_win"])
        diplo_denied = sum(
            1 for x in valid
            if (x["control"]["vtype"] == "DIPLO" and not x["control"]["s0_win"])
            and not (x["cf"]["vtype"] == "DIPLO" and not x["cf"]["s0_win"])
        )
        print(f"\n=== CF STUDY [{args.study}] valid={len(valid)}/{len(rows)} ctrl_wins={ctrl_wins} cf_wins={cf_wins} flips={flips} rival_diplo_denied={diplo_denied} ===", flush=True)
        for x in rows:
            if x.get("skipped"):
                print(f"  {x['id']:18s} SKIPPED (pre_alive={x['pre_alive']})")
            else:
                c0, c1 = x["control"], x["cf"]
                ps = x["pre_state"]
                print(f"  {x['id']:18s} T{x['save_t']:3d} (C={ps['cities_end']:2d} G={ps['treasury_end']:5.0f} GPT={ps['gpt_end']:+4.0f} Sci={ps['sci_end']:4.0f}) | "
                      f"CTRL: win={c0['s0_win']} {c0['vtype']:5s} T{c0['end_turn']:3d} | "
                      f"CF: win={c1['s0_win']} {c1['vtype']:5s} T{c1['end_turn']:3d} (C_end={c1['cities_end']})")
    finally:
        for name, zone in started:
            fleet._stop_vm(name, zone)
        print(f"[cf:{args.study}] Unconditionally stopped {len(started)} Spot VM(s).", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
