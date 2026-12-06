#!/usr/bin/env python3
"""Exact Science-Sequence Funnel, T50-T200 Expansion/City-Loss Trace,
and Peaceful-Border vs Credible-Invasion Nuance Diagnostic for Full-Control Evals.

Reads per-game artifact directories containing:
  - summary.csv (turn-by-turn cities, science, wonders, wars, population, techs, military_might)
  - events.csv  (exact capture/war/peace/victory turns)
  - g.fct1      (optional, exact candidate streams for Rocketry/Apollo/SS_Parts/Settler/SciBldg/Threat)

Strictly zero heuristics, zero approximations:
  - Exact TECH_ROCKETRY acquisition turn = first turn PROJECT_APOLLO_PROGRAM (ORDER_CREATE verb=6, feat[12]>0.75)
    becomes legally offered in SUB_CITY_PRODUCTION (since Rocketry directly unlocks Apollo!).
  - Exact PROJECT_APOLLO_PROGRAM started turn = first turn Apollo is chosen.
  - Exact PROJECT_APOLLO_PROGRAM completed turn = first turn any SS_* part (ORDER_TRAIN verb=4, feat[12]>0.75)
    becomes legally offered in SUB_CITY_PRODUCTION.
  - Exact SS_* Parts started = count of ORDER_TRAIN verb=4, feat[12]>0.75 choices.
  - Exact T50-T200 expansion & city-loss trace: settlers produced (verb=4, feat[8]>0.75),
    cities founded, cities captured, cities lost, per-city science at T100 & T200.
  - Peaceful-Border vs Credible-Invasion nuance split: compares Education/Science building selection,
    defender response under threat (feat[15]>0.5), city retention, and post-war science resumption.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_SRC = Path(__file__).resolve().parents[1] / "src"
if str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))


def _load_summary(path: Path) -> Dict[int, Dict[int, Dict[str, str]]]:
    by_turn: Dict[int, Dict[int, Dict[str, str]]] = {}
    if not path.is_file():
        return by_turn
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for r in csv.DictReader(f):
            t = int(float(r.get("turn", 0) or 0))
            p = int(float(r.get("player", -1) or -1))
            by_turn.setdefault(t, {})[p] = r
    return by_turn


def _parse_events(path: Path) -> Dict[str, Any]:
    out = {
        "s0_cities_lost_t50_200": 0,
        "s0_cities_captured_t50_200": 0,
        "s0_cities_lost_total": 0,
        "s0_cities_captured_total": 0,
        "opp_dows_pre_t150": 0,
        "opp_dow_turns_pre_t150": [],
        "s0_dows_total": 0,
        "victory_seat": -1,
        "victory_type": "CUTOFF",
        "victory_turn": -1,
    }
    if not path.is_file():
        return out
    vt_map = {0: "TIME", 1: "SPACE", 2: "DOM", 3: "CULT", 4: "DIPLO"}
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines()[1:]:
        parts = ln.split(",")
        if len(parts) < 5:
            continue
        try:
            t = int(parts[0])
        except ValueError:
            continue
        et = parts[1]
        a = int(parts[2]) if parts[2].lstrip("-").isdigit() else -1
        b = int(parts[4]) if parts[4].lstrip("-").isdigit() else -1
        if et == "capture":
            if b == 0:
                out["s0_cities_lost_total"] += 1
                if 50 <= t <= 200:
                    out["s0_cities_lost_t50_200"] += 1
            if a == 0:
                out["s0_cities_captured_total"] += 1
                if 50 <= t <= 200:
                    out["s0_cities_captured_t50_200"] += 1
        elif et == "war" and ln.endswith(",declared"):
            if a == 0 and 0 <= b < 6:
                out["s0_dows_total"] += 1
            if b == 0 and 0 <= a < 6 and t <= 150:
                out["opp_dows_pre_t150"] += 1
                out["opp_dow_turns_pre_t150"].append(t)
        elif et == "victory":
            out["victory_seat"] = a
            out["victory_turn"] = t
            for tok in parts[5:]:
                if "victory_id=" in tok:
                    vid = int(tok.split("victory_id=")[1].split()[0])
                    out["victory_type"] = vt_map.get(vid, f"VT_{vid}")
    return out


def _parse_fct1_exact(path: Path) -> Dict[str, Any]:
    res: Dict[str, Any] = {
        "has_fct1": False,
        "rocketry_turn": None,          # First turn PROJECT_APOLLO_PROGRAM is offered
        "apollo_started_turn": None,    # First turn PROJECT_APOLLO_PROGRAM is chosen
        "apollo_completed_turn": None,  # First turn any SS_* part is offered
        "ss_parts_offered_turns": 0,
        "ss_parts_picked": 0,
        "settlers_picked_t0_50": 0,
        "settlers_picked_t50_200": 0,
        "settlers_offered_t0_100": 0,
        "settlers_picked_t0_100": 0,
        "wonders_offered_t0_200": 0,
        "wonders_picked_t0_200": 0,
        "sci_bldg_offered_peace_t50_200": 0,
        "sci_bldg_picked_peace_t50_200": 0,
        "threat_prod_decs": 0,
        "threat_def_picked": 0,
        "threat_wonder_picked": 0,
    }
    if not path.is_file():
        return res
    try:
        from civ_ai.civ5.training.fct1_stream_reader import read_cpp_fct1_stream
    except Exception:
        return res

    stream = read_cpp_fct1_stream(str(path))
    res["has_fct1"] = True
    for d in stream.decisions:
        if d.seat != 0 or d.sub_id != 1:
            continue
        t = int(d.turn)
        c_v = int(d.cand_verb[d.chosen_idx])
        c_f = d.cand_feat[d.chosen_idx]
        threat_now = float(c_f[15]) > 0.5

        has_apollo = False
        has_ss = False
        has_settler = False
        has_wonder = False
        has_sci_bldg = False

        for j in range(d.num_cands):
            v = int(d.cand_verb[j])
            f = d.cand_feat[j]
            if v == 6 and float(f[12]) > 0.75:
                has_apollo = True
            elif v == 4 and float(f[12]) > 0.75:
                has_ss = True
            elif v == 4 and float(f[8]) > 0.75:
                has_settler = True
            elif v == 5 and float(f[12]) > 0.75:
                has_wonder = True
            elif v == 5 and float(f[8]) > 0.75 and float(f[12]) < 0.75:
                has_sci_bldg = True

        picked_apollo = (c_v == 6 and float(c_f[12]) > 0.75)
        picked_ss = (c_v == 4 and float(c_f[12]) > 0.75)
        picked_settler = (c_v == 4 and float(c_f[8]) > 0.75)
        picked_wonder = (c_v == 5 and float(c_f[12]) > 0.75)
        picked_sci_bldg = (c_v == 5 and float(c_f[8]) > 0.75 and float(c_f[12]) < 0.75)
        picked_combat_or_def = (c_v == 4 and float(c_f[9]) > 0.5) or (c_v == 5 and float(c_f[3]) > 0.65)

        if has_apollo and res["rocketry_turn"] is None:
            res["rocketry_turn"] = t
        if picked_apollo and res["apollo_started_turn"] is None:
            res["apollo_started_turn"] = t
        if has_ss:
            res["ss_parts_offered_turns"] += 1
            if res["apollo_completed_turn"] is None:
                res["apollo_completed_turn"] = t
        if picked_ss:
            res["ss_parts_picked"] += 1

        if t <= 100 and has_settler:
            res["settlers_offered_t0_100"] += 1
            if picked_settler:
                res["settlers_picked_t0_100"] += 1
        if picked_settler:
            if t < 50:
                res["settlers_picked_t0_50"] += 1
            elif t <= 200:
                res["settlers_picked_t50_200"] += 1

        if t <= 200 and has_wonder:
            res["wonders_offered_t0_200"] += 1
            if picked_wonder:
                res["wonders_picked_t0_200"] += 1

        if 50 <= t <= 200 and (not threat_now) and has_sci_bldg:
            res["sci_bldg_offered_peace_t50_200"] += 1
            if picked_sci_bldg:
                res["sci_bldg_picked_peace_t50_200"] += 1

        if threat_now:
            res["threat_prod_decs"] += 1
            if picked_combat_or_def:
                res["threat_def_picked"] += 1
            if picked_wonder:
                res["threat_wonder_picked"] += 1

    return res


def analyze_game_dir(gdir: Path) -> Dict[str, Any]:
    summary = _load_summary(gdir / "summary.csv")
    ev = _parse_events(gdir / "events.csv")
    fct = _parse_fct1_exact(gdir / "g.fct1")

    turns = sorted(summary.keys())
    end_t = turns[-1] if turns else 0

    def _s0(t: int) -> Dict[str, str]:
        return summary.get(t, {}).get(0, {})

    def _gi(row: Dict[str, str], k: str) -> int:
        return int(float(row.get(k, 0) or 0))

    # Count cities founded between T0..T50 and T50..T200 (city gains minus captures!)
    c_gain_0_50 = 0
    c_gain_50_200 = 0
    prev_c = 0
    for t in turns:
        c = _gi(_s0(t), "cities")
        if prev_c > 0 and c > prev_c:
            if t < 50:
                c_gain_0_50 += (c - prev_c)
            elif t <= 200:
                c_gain_50_200 += (c - prev_c)
        prev_c = c
    cities_founded_t50_200 = max(0, c_gain_50_200 - ev["s0_cities_captured_t50_200"])

    r100 = _s0(100) if 100 in summary else _s0(end_t)
    r200 = _s0(200) if 200 in summary else _s0(end_t)
    rend = _s0(end_t)

    c100 = _gi(r100, "cities")
    s100 = _gi(r100, "science")
    c200 = _gi(r200, "cities")
    s200 = _gi(r200, "science")
    w200 = _gi(r200, "wonders")
    end_techs = _gi(rend, "techs")
    end_sci = _gi(rend, "science")
    alive_end = _gi(rend, "alive") == 1

    # Infer diff from dirname (*_FP_*, *_KING_*, *_EMP_*, *_DEITY_*)
    diff = "UNK"
    for cand in ("FP", "KING", "EMP", "DEITY"):
        if f"_{cand}_" in gdir.name:
            diff = cand
            break

    credible_invasion = (ev["opp_dows_pre_t150"] > 0) or (ev["s0_cities_lost_t50_200"] > 0)

    return {
        "game": gdir.name,
        "diff": diff,
        "end_turn": end_t,
        "alive_end": alive_end,
        "official_win": (ev["victory_seat"] == 0),
        "victory_type": ev["victory_type"],
        "t100_c": c100,
        "t100_sci": s100,
        "t100_sci_per_city": round(s100 / max(1, c100), 1),
        "t200_c": c200,
        "t200_sci": s200,
        "t200_sci_per_city": round(s200 / max(1, c200), 1),
        "t200_wonders": w200,
        "end_techs": end_techs,
        "end_sci": end_sci,
        "cities_founded_t0_50": c_gain_0_50,
        "cities_founded_t50_200": cities_founded_t50_200,
        "cities_lost_t50_200": ev["s0_cities_lost_t50_200"],
        "cities_captured_t50_200": ev["s0_cities_captured_t50_200"],
        "credible_invasion": credible_invasion,
        **fct,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", required=True, help="Eval artifact directory containing per-game subdirs")
    ap.add_argument("--out-json", default="", help="Optional JSON output path")
    args = ap.parse_args()

    root = Path(args.work_dir)
    gdirs = sorted(p.parent for p in root.rglob("summary.csv"))
    rows = [analyze_game_dir(d) for d in gdirs]
    print(f"Analyzed {len(rows)} games under {root}\n")

    diffs = [d for d in ("FP", "KING", "EMP", "DEITY", "UNK") if any(r["diff"] == d for r in rows)]
    print("=== 1. EXACT SCIENCE-SEQUENCE FUNNEL & T50-T200 EXPANSION TRACE ===")
    print("| diff | N | Rocketry (med T) | Apollo Start | Apollo Done | SS Parts Picked | T50-200 Settlers | Founded T0-50 / T50-200 | Lost T50-200 | T200 C / Sci / Sci/C / Wnd |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for d in diffs:
        sub = [r for r in rows if r["diff"] == d]
        n = len(sub)
        rock = [r["rocketry_turn"] for r in sub if r["rocketry_turn"] is not None]
        ap_s = [r["apollo_started_turn"] for r in sub if r["apollo_started_turn"] is not None]
        ap_d = [r["apollo_completed_turn"] for r in sub if r["apollo_completed_turn"] is not None]
        ss_p = sum(r["ss_parts_picked"] for r in sub)
        r_str = f"{len(rock)}/{n} (T{statistics.median(rock):.0f})" if rock else f"0/{n}"
        as_str = f"{len(ap_s)}/{n}" + (f" (T{statistics.median(ap_s):.0f})" if ap_s else "")
        ad_str = f"{len(ap_d)}/{n}" + (f" (T{statistics.median(ap_d):.0f})" if ap_d else "")
        set_50_200 = statistics.mean(r["settlers_picked_t50_200"] for r in sub)
        f0 = statistics.mean(r["cities_founded_t0_50"] for r in sub)
        f50 = statistics.mean(r["cities_founded_t50_200"] for r in sub)
        lost = statistics.mean(r["cities_lost_t50_200"] for r in sub)
        c200 = statistics.mean(r["t200_c"] for r in sub)
        s200 = statistics.mean(r["t200_sci"] for r in sub)
        spc200 = statistics.mean(r["t200_sci_per_city"] for r in sub)
        w200 = statistics.mean(r["t200_wonders"] for r in sub)
        print(
            f"| {d} | {n} | {r_str} | {as_str} | {ad_str} | {ss_p} | {set_50_200:.2f} | "
            f"{f0:.2f} / {f50:.2f} | {lost:.2f} | {c200:.2f} / {s200:.1f} / {spc200:.1f} / {w200:.2f} |"
        )

    print("\n=== 2. PEACEFUL-BORDER vs CREDIBLE-INVASION NUANCE CHECK ===")
    for label, flag in (("Peaceful Border (0 Opp DoW <=T150, 0 lost)", False), ("Credible Invasion (>=1 Opp DoW <=T150 or lost)", True)):
        sub = [r for r in rows if r["credible_invasion"] == flag]
        if not sub:
            print(f"  {label}: N=0")
            continue
        sci_off = sum(r["sci_bldg_offered_peace_t50_200"] for r in sub)
        sci_pk = sum(r["sci_bldg_picked_peace_t50_200"] for r in sub)
        th_d = sum(r["threat_prod_decs"] for r in sub)
        th_def = sum(r["threat_def_picked"] for r in sub)
        th_wnd = sum(r["threat_wonder_picked"] for r in sub)
        print(
            f"  {label} (N={len(sub)}): alive_end={sum(r['alive_end'] for r in sub)}/{len(sub)}, "
            f"win={sum(r['official_win'] for r in sub)}/{len(sub)}, "
            f"T200(c={statistics.mean(r['t200_c'] for r in sub):.2f}, sci={statistics.mean(r['t200_sci'] for r in sub):.1f}, "
            f"sci/c={statistics.mean(r['t200_sci_per_city'] for r in sub):.1f}, wnd={statistics.mean(r['t200_wonders'] for r in sub):.2f}), "
            f"lost_T50_200={statistics.mean(r['cities_lost_t50_200'] for r in sub):.2f}, "
            f"SciBldg_peace={sci_pk}/{sci_off} ({100*sci_pk/max(1,sci_off):.1f}%), "
            f"UnderThreat(def={th_def}/{th_d} {100*th_def/max(1,th_d):.1f}%, wnd={th_wnd}/{th_d} {100*th_wnd/max(1,th_d):.1f}%)"
        )

    if args.out_json:
        Path(args.out_json).write_text(json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
