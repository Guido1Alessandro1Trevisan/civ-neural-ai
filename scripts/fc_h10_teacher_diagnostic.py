#!/usr/bin/env python3
"""Hypothesis #10 & §4 Multi-Horizon Capital-Loss Intervention Diagnostic (`scripts/fc_h10_teacher_diagnostic.py`).

Empirically arbitrates the King siege-defense & full-game stagnation bottleneck under strict
HANDICAP_PRINCE parity (`CIV5_VARIANT_MASK=1`, `CIV5_NN_OPPONENT_HANDICAP=HANDICAP_KING`,
pinned Wave 13 binary `6d7a0e5c88b5`):

  1. `h10-combined` (launcher -> `h10-worker` on N Spot CPU VMs):
     - Part A (72 King siege saves in `w13_siege_bank_v1`: 50 train + 22 held-out, 40T):
         * `w7_greedy`: PureCivFormer `w7pi05` full neural (`MASK=1`, `temp=0.0`, `strict=1`, `cp_leak=0`).
         * `tact_sub`:  `w7pi05` macro + built-in TacticalAI combat ONLY (`CIV5_FC_TACTICAL_SUBSTITUTE=1`,
                        `CIV5_FC_TEACHER_MASK=1`, `CIV5_FC_TEACHER_STRICT_MATCH=1`). Also packs
                        strict-matched `.fct1` teacher trajectories (`teacher.npz` & `all.npz`) for train saves!
         * `builtin_ai`: 100% built-in CP AI (`MASK=0`, strict Prince handicap via `CIV5_VARIANT_MASK=1`).
     - Part B (36 disjoint Turn-0 King seeds `8600001..8600036`, 12/12/12 Pangaea/Continents/Archipelago):
         * Same 3 arms (`w7_greedy`, `tact_sub`, `builtin_ai`) from Turn 0 -> measures exact upper-bound
           full-game King win rate, capital survival, K/D, and Space conversion.

  2. `multi-horizon-ladder` (launcher -> `ladder-worker` on N Spot CPU VMs):
     - Takes `w7_greedy` capital-loss seeds from Part B (with recorded `cap_loss_turn`), regenerates
       saves locally in `/dev/shm` at `-5T / -15T / -30T / -50T / -100T` before `cap_loss_turn`,
       and runs paired interventions (`w7_greedy`, `w7_stoch` x6, `tact_sub`, `builtin_ai`) for 60T
       (or past `cap_loss_turn + 20T`) to localize the exact intervention horizon with peak lift per dollar.

Always run detached (`setsid nohup`) with unconditional `finally:` `$0/hr` VM teardown and claim release.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
SRC_ROOT = REPO_ROOT / "src"
for _p in (str(SCRIPTS_DIR), str(SRC_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fc_eval  # noqa: E402
import fc_eval_fleet as fleet  # noqa: E402
import fc_online_actor_worker as worker_mod  # noqa: E402
import fc_tactical_ei_diagnostic as ei  # noqa: E402

DEFAULT_OUT_DIR = REPO_ROOT / "runs/h10_teacher_diagnostic_v1"
DEFAULT_FULLGAME_SEED_BASE = 8_600_001
DEFAULT_FULLGAME_MAPS = ("Pangaea.lua", "Continents.lua", "Archipelago.lua")
DEFAULT_HORIZONS = (5, 15, 30, 50, 100)


def build_disjoint_fullgame_jobs(
    *,
    seed_base: int = DEFAULT_FULLGAME_SEED_BASE,
    n_per_map: int = 12,
    maps: Sequence[str] = DEFAULT_FULLGAME_MAPS,
) -> List[Dict[str, Any]]:
    """Build balanced Turn-0 King jobs strictly disjoint from eval (810k..999k) and w13 siege (8.5M)."""
    jobs: List[Dict[str, Any]] = []
    idx = 0
    for i in range(int(n_per_map)):
        for m in maps:
            seed = int(seed_base) + idx
            if 810_001 <= seed <= 999_999:
                raise ValueError(f"Seed {seed} overlaps forbidden eval/sealed range 810001..999999")
            jobs.append({"seed": seed, "map": str(m), "difficulty": "king"})
            idx += 1
    return jobs


def build_arm_env(
    arm: str,
    *,
    engine_profile: str,
    db_path: str,
    lua_path: str,
    checkpoint: str,
    audit_path: str,
    seed: int,
    temp: float = 0.0,
    rep: int = 0,
    fct1_path: Optional[str] = None,
    opp_handicap: str = "HANDICAP_KING",
) -> Dict[str, str]:
    """Construct strict HANDICAP_PRINCE asymmetric env for `w7_greedy`, `w7_stoch`, `tact_sub`, `builtin_ai`."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("CIV5_")}
    env.update(worker_mod.build_engine_env(engine_profile, db_path=str(db_path), lua_path=str(lua_path)))
    # Strict zero-buff human Prince handicap for Seat 0 vs opp_handicap AI opponents (all arms!).
    if opp_handicap != "HANDICAP_PRINCE":
        env["CIV5_VARIANT_MASK"] = "1"
        env["CIV5_NN_OPPONENT_HANDICAP"] = opp_handicap
        env["CIV5_NN_OPPONENT_HANDICAP_PCT"] = "100"
    else:
        env["CIV5_NN_MASK"] = "0"

    env["CIV5_FC_AUDIT_PATH"] = str(audit_path)
    fc_seed = (int(seed) * 1009 + int(rep) * 9176 + int(round(float(temp) * 1000)) * 37) & 0x7FFFFFFF

    if arm in ("w7_greedy", "w7_stoch"):
        env["CIV5_FULL_CONTROL_MASK"] = "1"
        env["CIV5_FULL_CONTROL_STRICT"] = "1"
        env["CIV5_FC_WEIGHTS"] = str(checkpoint)
        env["CIV5_FC_TEMP"] = f"{float(temp):.3f}"
        env["CIV5_FC_SEED"] = str(fc_seed)
        if fct1_path:
            env["CIV5_FC_FCT1_PATH"] = str(fct1_path)
    elif arm == "tact_sub":
        env["CIV5_FULL_CONTROL_MASK"] = "1"
        env["CIV5_FULL_CONTROL_STRICT"] = "0"
        env["CIV5_FC_TACTICAL_SUBSTITUTE"] = "1"
        env["CIV5_FC_WEIGHTS"] = str(checkpoint)
        env["CIV5_FC_TEMP"] = f"{float(temp):.3f}"
        env["CIV5_FC_SEED"] = str(fc_seed)
        if fct1_path:
            env["CIV5_FC_TEACHER_MASK"] = "1"
            env["CIV5_FC_TEACHER_STRICT_MATCH"] = "1"
            env["CIV5_FC_FCT1_PATH"] = str(fct1_path)
    elif arm == "builtin_ai":
        env["CIV5_FULL_CONTROL_MASK"] = "0"
        env["CIV5_FULL_CONTROL_STRICT"] = "0"
        if fct1_path:
            env["CIV5_FC_TEACHER_MASK"] = "1"
            env["CIV5_FC_TEACHER_STRICT_MATCH"] = "1"
            env["CIV5_FC_FCT1_PATH"] = str(fct1_path)
    else:
        raise ValueError(f"Unknown arm: {arm}")
    return env


def first_capital_loss_turn(events_csv: Path, *, seat: int = 0) -> Optional[int]:
    """Turn of the first `capture` event in which `seat` loses a capital (None if never).

    `fc_eval.parse_events_csv` only returns the boolean `cap_lost`; the multi-horizon ladder needs the turn.
    Mirrors its matching rule exactly (type in capture/city_capture/city_captured, b == seat, "capital" in detail).
    """
    import csv

    if not Path(events_csv).is_file():
        return None
    first: Optional[int] = None
    with open(events_csv, "r", encoding="utf-8", errors="replace") as fp:
        for row in csv.DictReader(fp):
            if str(row.get("type", "")).strip().lower() not in ("capture", "city_capture", "city_captured"):
                continue
            try:
                b_id = int(float(row.get("b", -1) or -1))
                t = int(float(row.get("turn", 0) or 0))
            except (TypeError, ValueError):
                continue
            if b_id == int(seat) and "capital" in str(row.get("detail", "")).lower():
                if first is None or t < first:
                    first = t
    return first


def seat_official_win(e_info: Mapping[str, Any], s_info: Mapping[str, Any], *, seat: int = 0) -> Tuple[bool, int]:
    """(official_win, winner) for `seat`, mirroring `fc_eval.run_one_game` (Bug #55).

    `fc_eval.parse_events_csv` never emits an `official_win` key; it reports `official_ended` + `winner`.
    Reading `e_info["official_win"]` therefore scored every game as a non-win.
    """
    ended = bool(e_info.get("official_ended", False))
    w_raw = e_info.get("winner", -1)
    winner = -1 if w_raw is None else int(w_raw)
    sw_raw = s_info.get("summary_winner", -1)
    summary_winner = -1 if sw_raw is None else int(sw_raw)
    if not ended and summary_winner >= 0:
        ended = True
        winner = summary_winner
    return bool(ended and winner == int(seat)), int(winner)


def extract_space_and_science(s_info: Mapping[str, Any], e_info: Mapping[str, Any]) -> Tuple[bool, int, float]:
    """(apollo_done, ss_parts_added, t200_science) using the real `fc_eval` parser keys.

    The v2 run read `apollo_completed` / top-level `ss_parts_added` / snapshot `science`, none of which exist,
    so every game reported Apollo=0, SS=0, T200 science=0.
    """
    sp_e = e_info.get("space") or {}
    sp_s = s_info.get("space") or {}
    apollo_turn = sp_e.get("apollo_done_turn")
    if apollo_turn is None:
        apollo_turn = sp_s.get("apollo_done_turn")
    ss = sp_e.get("ss_parts_added")
    if ss is None:
        ss = sp_s.get("ss_parts_added")
    t200 = (s_info.get("snapshots") or {}).get("t200") or {}
    return bool(apollo_turn is not None), int(ss or 0), float(t200.get("sci", 0) or 0)


def run_one_rollout(
    *,
    arm: str,
    seed: int,
    map_name: str,
    binary: str,
    checkpoint: str,
    db_path: str,
    lua_path: str,
    lua_flags: Sequence[str],
    turns: int,
    load_save: Optional[Path] = None,
    save_turn_out: Optional[Tuple[int, Path]] = None,
    temp: float = 0.0,
    rep: int = 0,
    record_fct1: bool = False,
    engine_profile: str = ei.DEFAULT_ENGINE_PROFILE,
    timeout_sec: float = 420.0,
) -> Dict[str, Any]:
    """Run one headless Civ V rollout (save-reload or Turn-0) in `/dev/shm`."""
    t0 = time.monotonic()
    shm_root = Path("/dev/shm") if Path("/dev/shm").is_dir() else Path(tempfile.gettempdir())
    # uuid suffix: ladder snapshot jobs share (arm, seed, rep) and start in the same millisecond.
    gdir = shm_root / f"fc_h10_{os.getpid()}_{arm}_s{seed}_r{rep}_{uuid.uuid4().hex[:12]}"
    shutil.rmtree(gdir, ignore_errors=True)
    gdir.mkdir(parents=True, exist_ok=True)
    try:
        db_local = gdir / "equal.db"
        shutil.copyfile(db_path, db_local)
        sc = gdir / "summary.csv"
        ev = gdir / "events.csv"
        wars = gdir / "wars.csv"
        aud = gdir / "audit.json"
        fct1 = gdir / "g.fct1"

        env = build_arm_env(
            arm,
            engine_profile=engine_profile,
            db_path=str(db_local),
            lua_path=str(lua_path),
            checkpoint=checkpoint,
            audit_path=str(aud),
            seed=seed,
            temp=temp,
            rep=rep,
            fct1_path=str(fct1) if record_fct1 else None,
            opp_handicap="HANDICAP_KING",
        )
        cmd = [
            binary,
            "--db", str(db_local),
            "--text-db", "",
            "--logs", "",
            *lua_flags,
            "--map", str(map_name),
            "--size", "WORLDSIZE_SMALL",
            "--speed", "GAMESPEED_QUICK",
            "--handicap", "HANDICAP_PRINCE",
            "--players", "6",
            "--turns", str(int(turns)),
            "--seed", str(int(seed)),
            "--summary", str(sc),
            "--events", str(ev),
            "--wars", str(wars),
        ]
        if load_save is not None:
            cmd.extend(["--load-save", str(load_save.resolve())])
        if save_turn_out is not None:
            st, sp = save_turn_out
            cmd.extend(["--save-turn", str(int(st)), "--save-out", str(sp)])

        stdout_tail = ""
        stderr_tail = ""
        try:
            proc = subprocess.run(
                cmd, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout_sec
            )
            rc = int(proc.returncode)
            stdout_tail = (proc.stdout or "")[-400:]
            stderr_tail = (proc.stderr or "")[-400:]
        except subprocess.TimeoutExpired:
            rc = 124

        cp_leak = 0
        missing_audit = False
        if arm in ("w7_greedy", "w7_stoch"):
            aud_info = fc_eval.parse_audit_json(aud, stdout_text=stdout_tail, seat=0)
            cp_leak = int(aud_info.get("cp_leak", -1))
            missing_audit = cp_leak < 0

        s_info = fc_eval.parse_summary_csv(sc, seat=0) if sc.is_file() else {}
        e_info = fc_eval.parse_events_csv(ev, seat=0) if ev.is_file() else {}
        xray = e_info.get("xray") or {}

        kills_total = (
            int(xray.get("units_killed_land", 0) or 0)
            + int(xray.get("units_killed_naval", 0) or 0)
            + int(xray.get("units_killed_embarked", 0) or 0)
        )
        losses_total = (
            int(xray.get("units_lost_land", 0) or 0)
            + int(xray.get("units_lost_naval", 0) or 0)
            + int(xray.get("units_lost_embarked", 0) or 0)
        )
        major_kills = int(xray.get("major_combat_kills", 0) or 0)
        major_losses = int(xray.get("major_combat_losses", 0) or 0)

        cap_lost = bool(e_info.get("cap_lost", False))
        term_alive = bool((s_info.get("snapshots") or {}).get("terminal", {}).get("alive", True))
        if not term_alive:
            cap_lost = True
        cap_loss_turn = first_capital_loss_turn(ev, seat=0)
        end_turn = int(s_info.get("end_turn", 0) or 0)
        official_win, winner = seat_official_win(e_info, s_info, seat=0)
        victory_type = str(e_info.get("victory_type", "") or "")
        bankrupt_turns = int(s_info.get("bankrupt_turns", 0) or 0)
        apollo, ss_parts_added, t200_sci = extract_space_and_science(s_info, e_info)

        recs: List[Dict[str, Any]] = []
        n_teacher_recs = 0
        if record_fct1 and rc == 0 and (not missing_audit) and fct1.is_file():
            recs = worker_mod.parse_fct1_with_returns(
                fct1,
                {0: 0.0, max(1, end_turn): 0.0},
                seed=int(seed),
                unit_order_keep_prob=1.0,
                micro_keep_prob=1.0,
                rng=np.random.default_rng((int(seed) * 31 + int(rep)) & 0x7FFFFFFF),
                siege_keep_all=True,
            )
            ep_id = (int(seed) * 100 + int(rep)) * 10 + (2 if arm == "tact_sub" else 3)
            for idx_r, rec in enumerate(recs):
                is_t = bool(rec.get("is_teacher", False))
                if is_t:
                    n_teacher_recs += 1
                rec["turn_reward"] = 0.0
                rec["done"] = False
                rec["episode_id"] = int(ep_id)
                rec["ret"] = 0.0
                rec["diff_id"] = 1  # king
                rec["behavior_temp"] = 1.0
                rec["cap_risk_20t_label"] = float(1.0 if cap_lost else 0.0)
                rec["cap_risk_20t_valid"] = True
                rec["cf_score"] = float(1.0 if is_t else 0.0)
                rec["cf_group_id"] = int(seed)
                rec["official_outcome"] = int(1 if not cap_lost else -1)
                rec["decision_id"] = int(ep_id * 1_000_000 + idx_r)

        return {
            "ok": bool(rc == 0 and (not missing_audit)),
            "rc": rc,
            "cp_leak": max(0, cp_leak) + (1 if (missing_audit and rc == 0) else 0),
            "arm": arm,
            "seed": int(seed),
            "map": str(map_name),
            "temp": float(temp),
            "rep": int(rep),
            "end_turn": end_turn,
            "official_win": official_win,
            "winner": winner,
            "victory_type": victory_type,
            "cap_lost": cap_lost,
            "cap_loss_turn": cap_loss_turn,
            "cities_lost": int(e_info.get("cities_lost", 0) or 0),
            "cities_captured": int(e_info.get("cities_captured", 0) or 0),
            "kills_total": kills_total,
            "losses_total": losses_total,
            "major_kills": major_kills,
            "major_losses": major_losses,
            "net_kd": kills_total - losses_total,
            "bankrupt_turns": bankrupt_turns,
            "apollo": apollo,
            "ss_parts_added": ss_parts_added,
            "t200_sci": round(t200_sci, 1),
            "n_recs": len(recs),
            "n_teacher_recs": n_teacher_recs,
            "wall_s": round(time.monotonic() - t0, 2),
            "stderr_tail": stderr_tail if rc != 0 else "",
            "recs": recs,
        }
    finally:
        shutil.rmtree(gdir, ignore_errors=True)


def exact_mcnemar_p(b_improved: int, c_worsened: int) -> float:
    """Two-sided exact binomial McNemar p-value."""
    n = int(b_improved) + int(c_worsened)
    if n <= 0:
        return 1.0
    k = min(int(b_improved), int(c_worsened))
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2.0 ** n)
    return min(1.0, 2.0 * tail)


def summarize_arm_rows(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    ok = [r for r in rows if r.get("ok")]
    n = len(ok)
    if n == 0:
        return {"n": 0}
    wins = sum(1 for r in ok if r.get("official_win"))
    cap_lost = sum(1 for r in ok if r.get("cap_lost"))
    kills = sum(int(r.get("kills_total", 0) or 0) for r in ok)
    losses = sum(int(r.get("losses_total", 0) or 0) for r in ok)
    mk = sum(int(r.get("major_kills", 0) or 0) for r in ok)
    ml = sum(int(r.get("major_losses", 0) or 0) for r in ok)
    cl_turns = [int(r["cap_loss_turn"]) for r in ok if r.get("cap_lost") and r.get("cap_loss_turn") is not None]
    by_map: Dict[str, Dict[str, Any]] = {}
    for m in sorted({str(r.get("map", "")) for r in ok}):
        mr = [r for r in ok if str(r.get("map", "")) == m]
        by_map[m] = {
            "n": len(mr),
            "wins": sum(1 for r in mr if r.get("official_win")),
            "cap_lost": sum(1 for r in mr if r.get("cap_lost")),
        }
    return {
        "n": n,
        "failed": len(rows) - n,
        "wins": wins,
        "win_pct": round(100.0 * wins / n, 2),
        "cap_lost": cap_lost,
        "cap_lost_pct": round(100.0 * cap_lost / n, 2),
        "cap_loss_turn_median": round(float(np.median(cl_turns)), 1) if cl_turns else None,
        "cities_lost_mean": round(sum(int(r.get("cities_lost", 0) or 0) for r in ok) / n, 3),
        "kills_total": kills,
        "losses_total": losses,
        "pooled_kd": round(kills / max(1, losses), 3),
        "major_kills": mk,
        "major_losses": ml,
        "major_kd": round(mk / max(1, ml), 3),
        "net_kd_mean": round((kills - losses) / n, 2),
        "bankrupt_turns_mean": round(sum(int(r.get("bankrupt_turns", 0) or 0) for r in ok) / n, 1),
        "apollo_count": sum(1 for r in ok if r.get("apollo")),
        "ss_parts_added": sum(int(r.get("ss_parts_added", 0) or 0) for r in ok),
        "cp_leak": sum(max(0, int(r.get("cp_leak", 0) or 0)) for r in ok),
        "by_map": by_map,
    }


def summarize_paired_vs_base(
    base_rows: Sequence[Mapping[str, Any]],
    cand_rows: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    b_map = {int(r["seed"]): r for r in base_rows if r.get("ok")}
    c_map = {int(r["seed"]): r for r in cand_rows if r.get("ok")}
    common = sorted(set(b_map) & set(c_map))
    if not common:
        return {"n_paired": 0}
    rescued = sum(1 for s in common if b_map[s]["cap_lost"] and not c_map[s]["cap_lost"])
    regressed = sum(1 for s in common if not b_map[s]["cap_lost"] and c_map[s]["cap_lost"])
    win_gain = sum(1 for s in common if not b_map[s].get("official_win") and c_map[s].get("official_win"))
    win_loss = sum(1 for s in common if b_map[s].get("official_win") and not c_map[s].get("official_win"))
    kd_diffs = [int(c_map[s]["net_kd"]) - int(b_map[s]["net_kd"]) for s in common]
    return {
        "n_paired": len(common),
        "cap_rescued": rescued,
        "cap_regressed": regressed,
        "cap_delta_pp": round(-100.0 * (rescued - regressed) / len(common), 2),
        "cap_mcnemar_p": round(exact_mcnemar_p(rescued, regressed), 5),
        "win_gained": win_gain,
        "win_lost": win_loss,
        "win_mcnemar_p": round(exact_mcnemar_p(win_gain, win_loss), 5),
        "net_kd_diff_mean": round(float(np.mean(kd_diffs)), 2),
        "net_kd_diff_se": round(float(np.std(kd_diffs, ddof=1) / math.sqrt(len(kd_diffs))), 2) if len(kd_diffs) > 1 else 0.0,
    }


def run_h10_worker(args: argparse.Namespace) -> None:
    """CPU VM worker for Part A (72 King siege saves) + Part B (36 disjoint Turn-0 King seeds)."""
    bank_dir = Path(args.bank_dir)
    manifest = json.loads((bank_dir / "manifest.json").read_text())
    train_saves, test_saves = ei.split_king_siege_saves(manifest, difficulty="king", n_train=int(args.n_train))
    lua_flags = worker_mod._discover_lua_flags(Path(args.lua_root))

    si = int(args.shard_idx)
    n_sh = int(args.num_shards)
    my_siege = [("train", e) for i, e in enumerate(train_saves) if i % n_sh == si] + [
        ("test", e) for i, e in enumerate(test_saves) if i % n_sh == si
    ]
    if getattr(args, "skip_siege", False):
        my_siege = []
    all_fg = build_disjoint_fullgame_jobs(seed_base=int(args.fullgame_seed_base), n_per_map=int(args.fullgame_per_map))
    my_fg = [j for i, j in enumerate(all_fg) if i % n_sh == si]

    arms = ("w7_greedy", "tact_sub", "builtin_ai")
    # Build combined job queue (fullgame first so long jobs start immediately on all cores!)
    jobs: List[Tuple[str, str, str, Dict[str, Any]]] = []
    if not args.skip_fullgame:
        for j in my_fg:
            for arm in arms:
                jobs.append(("fullgame", "turn0", arm, j))
    for split, ent in my_siege:
        for arm in arms:
            jobs.append(("siege", split, arm, ent))

    workers = max(1, min(int(args.workers), len(jobs) if jobs else 1))
    print(f"[h10-worker shard {si}/{n_sh}] siege={len(my_siege)} fg={len(my_fg)} jobs={len(jobs)} workers={workers}", flush=True)

    siege_rows: List[Dict[str, Any]] = []
    fg_rows: List[Dict[str, Any]] = []
    tact_teacher_recs: List[Dict[str, Any]] = []
    tact_all_recs: List[Dict[str, Any]] = []

    def _exec(item: Tuple[str, str, str, Dict[str, Any]]) -> Tuple[str, str, Dict[str, Any]]:
        suite, split, arm, ent = item
        if suite == "siege":
            rec_f = (arm == "tact_sub" and split == "train")
            res = run_one_rollout(
                arm=arm,
                seed=int(ent["seed"]),
                map_name=str(ent["map"]),
                binary=args.binary,
                checkpoint=args.checkpoint,
                db_path=args.db_path,
                lua_path=args.lua_root,
                lua_flags=lua_flags,
                turns=int(ent.get("horizon_turns", 40) or 40),
                load_save=(bank_dir / str(ent["save_rel"])),
                temp=0.0,
                rep=0,
                record_fct1=rec_f,
                timeout_sec=240.0,
            )
            res["save_turn"] = int(ent["save_turn"])
            res["split"] = split
            return suite, split, res
        else:
            res = run_one_rollout(
                arm=arm,
                seed=int(ent["seed"]),
                map_name=str(ent["map"]),
                binary=args.binary,
                checkpoint=args.checkpoint,
                db_path=args.db_path,
                lua_path=args.lua_root,
                lua_flags=lua_flags,
                turns=330,
                load_save=None,
                temp=0.0,
                rep=0,
                record_fct1=False,
                timeout_sec=600.0,
            )
            res["split"] = "turn0"
            return suite, split, res

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for suite, split, res in ex.map(_exec, jobs):
            recs = res.pop("recs", [])
            if suite == "siege":
                siege_rows.append(res)
                if res["arm"] == "tact_sub" and split == "train" and res.get("ok") and recs:
                    tact_all_recs.extend(recs)
                    tact_teacher_recs.extend([r for r in recs if r.get("is_teacher")])
            else:
                fg_rows.append(res)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Write meta FIRST so evaluation metrics are never lost if optional NPZ packing fails.
    meta = {
        "shard_idx": si,
        "num_shards": n_sh,
        "n_teacher_recs": len(tact_teacher_recs),
        "n_all_recs": len(tact_all_recs),
        "siege_rows": siege_rows,
        "fullgame_rows": fg_rows,
    }
    (out_dir / f"shard_{si:02d}_meta.json").write_text(json.dumps(meta, indent=2))
    # Teacher-only frames legitimately have old_logp==0.0 (non-neural CP TacticalAI actions).
    # For supervised CE NPZ packing via pack_31key_batch_npz (which enforces non-zero old_logp for PPO),
    # assign -log(k) as the uniform-prior placeholder on teacher frames while preserving cf_score=1.0.
    if tact_teacher_recs:
        t_pack = []
        for r in tact_teacher_recs:
            rcopy = dict(r)
            if abs(float(rcopy.get("old_logp", 0.0))) < 1e-9:
                rcopy["old_logp"] = float(-math.log(max(2, int(rcopy.get("k", 2)))))
            t_pack.append(rcopy)
        worker_mod.pack_31key_batch_npz(t_pack, out_dir / f"shard_{si:02d}_tact_teacher.npz", max_cands=64)
    if tact_all_recs:
        a_pack = []
        for r in tact_all_recs:
            rcopy = dict(r)
            if bool(rcopy.get("is_teacher")) and abs(float(rcopy.get("old_logp", 0.0))) < 1e-9:
                rcopy["old_logp"] = float(-math.log(max(2, int(rcopy.get("k", 2)))))
            a_pack.append(rcopy)
        worker_mod.pack_31key_batch_npz(a_pack, out_dir / f"shard_{si:02d}_tact_all.npz", max_cands=64)
    print(f"[h10-worker shard {si}] DONE siege={len(siege_rows)} fg={len(fg_rows)} teacher_recs={len(tact_teacher_recs)} all_recs={len(tact_all_recs)}", flush=True)


def run_ladder_worker(args: argparse.Namespace) -> None:
    """CPU VM worker for §4 Multi-Horizon Capital-Loss Intervention Ladder (-5/-15/-30/-50/-100T)."""
    targets = json.loads(Path(args.targets_json).read_text())
    horizons = [int(x) for x in str(args.horizons).split(",") if x.strip()]
    lua_flags = worker_mod._discover_lua_flags(Path(args.lua_root))
    si = int(args.shard_idx)
    n_sh = int(args.num_shards)
    my_targets = [t for i, t in enumerate(targets) if i % n_sh == si]
    print(f"[ladder-worker shard {si}/{n_sh}] targets={len(my_targets)} horizons={horizons}", flush=True)

    shm_root = Path("/dev/shm") if Path("/dev/shm").is_dir() else Path(tempfile.gettempdir())
    snap_dir = shm_root / f"fc_ladder_snaps_{os.getpid()}"
    shutil.rmtree(snap_dir, ignore_errors=True)
    snap_dir.mkdir(parents=True, exist_ok=True)
    try:
        # Phase 1: generate snapshots in parallel for every valid (seed, horizon) where save_turn >= 10
        snap_specs: List[Tuple[Dict[str, Any], int, int, Path]] = []
        for t in my_targets:
            clt = int(t["cap_loss_turn"])
            for h in horizons:
                st = clt - h
                if st >= 10:
                    sp = snap_dir / f"s{t['seed']}_h{h}_t{st}.Civ5Save"
                    snap_specs.append((t, h, st, sp))

        def _make_snap(spec: Tuple[Dict[str, Any], int, int, Path]) -> Optional[Tuple[Dict[str, Any], int, int, Path]]:
            t, h, st, sp = spec
            res = run_one_rollout(
                arm="w7_greedy",
                seed=int(t["seed"]),
                map_name=str(t["map"]),
                binary=args.binary,
                checkpoint=args.checkpoint,
                db_path=args.db_path,
                lua_path=args.lua_root,
                lua_flags=lua_flags,
                turns=st + 1,
                load_save=None,
                save_turn_out=(st, sp),
                temp=0.0,
                rep=0,
                timeout_sec=300.0,
            )
            return spec if (res.get("ok") and sp.is_file()) else None

        workers = max(1, min(int(args.workers), max(1, len(snap_specs))))
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            valid_snaps = [s for s in ex.map(_make_snap, snap_specs) if s is not None]
        print(f"[ladder-worker shard {si}] generated {len(valid_snaps)}/{len(snap_specs)} snapshots", flush=True)

        # Phase 2: run interventions from every valid snapshot for horizon + 20T (min 40T)
        eval_jobs: List[Tuple[Dict[str, Any], int, int, Path, str, float, int]] = []
        n_stoch = int(args.stoch_reps)
        for t, h, st, sp in valid_snaps:
            eval_jobs.append((t, h, st, sp, "w7_greedy", 0.0, 0))
            eval_jobs.append((t, h, st, sp, "tact_sub", 0.0, 0))
            eval_jobs.append((t, h, st, sp, "builtin_ai", 0.0, 0))
            for r in range(1, n_stoch + 1):
                eval_jobs.append((t, h, st, sp, "w7_stoch", 0.35, r))

        def _eval_snap(item: Tuple[Dict[str, Any], int, int, Path, str, float, int]) -> Dict[str, Any]:
            t, h, st, sp, arm, tv, rep = item
            run_turns = max(40, h + 20)
            res = run_one_rollout(
                arm=arm,
                seed=int(t["seed"]),
                map_name=str(t["map"]),
                binary=args.binary,
                checkpoint=args.checkpoint,
                db_path=args.db_path,
                lua_path=args.lua_root,
                lua_flags=lua_flags,
                turns=run_turns,
                load_save=sp,
                temp=tv,
                rep=rep,
                timeout_sec=360.0,
            )
            res.pop("recs", None)
            res["horizon"] = h
            res["save_turn"] = st
            res["orig_cap_loss_turn"] = int(t["cap_loss_turn"])
            res["run_turns"] = run_turns
            return res

        workers2 = max(1, min(int(args.workers), max(1, len(eval_jobs))))
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers2) as ex:
            rows = list(ex.map(_eval_snap, eval_jobs))

        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"ladder_shard_{si:02d}.json").write_text(json.dumps({"rows": rows}, indent=2))
        print(f"[ladder-worker shard {si}] DONE rows={len(rows)}", flush=True)
    finally:
        shutil.rmtree(snap_dir, ignore_errors=True)


def summarize_h10(out_dir: Path, *, stage1_dir: Optional[Path] = None) -> Dict[str, Any]:
    siege_rows: List[Dict[str, Any]] = []
    fg_rows: List[Dict[str, Any]] = []
    teacher_recs = 0
    all_recs = 0
    for mp in sorted(out_dir.glob("shard_*_meta.json")):
        m = json.loads(mp.read_text())
        siege_rows.extend(m.get("siege_rows") or [])
        fg_rows.extend(m.get("fullgame_rows") or [])
        teacher_recs += int(m.get("n_teacher_recs", 0) or 0)
        all_recs += int(m.get("n_all_recs", 0) or 0)

    # Identify Stage-1 always_lost / mixed / always_survived seed buckets if present
    s1_buckets: Dict[str, set] = {"always_lost": set(), "mixed": set(), "always_survived": set()}
    if stage1_dir and stage1_dir.is_dir():
        by_s: Dict[int, List[bool]] = {}
        for sp in sorted(stage1_dir.glob("shard_*_meta.json")):
            sm = json.loads(sp.read_text())
            for r in (sm.get("results") or {}).get("train_search") or []:
                by_s.setdefault(int(r["seed"]), []).append(bool(r.get("cap_lost")))
        for s, flags in by_s.items():
            if all(flags):
                s1_buckets["always_lost"].add(s)
            elif not any(flags):
                s1_buckets["always_survived"].add(s)
            else:
                s1_buckets["mixed"].add(s)

    def _block(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        by_arm = {a: [r for r in rows if r.get("arm") == a] for a in ("w7_greedy", "tact_sub", "builtin_ai")}
        return {
            "arms": {a: summarize_arm_rows(v) for a, v in by_arm.items()},
            "paired_vs_w7_greedy": {
                a: summarize_paired_vs_base(by_arm["w7_greedy"], by_arm[a])
                for a in ("tact_sub", "builtin_ai")
            },
        }

    siege_summary = {
        "all_72": _block(siege_rows),
        "train_50": _block([r for r in siege_rows if r.get("split") == "train"]),
        "test_22": _block([r for r in siege_rows if r.get("split") == "test"]),
    }
    for bname, seeds in s1_buckets.items():
        if seeds:
            siege_summary[f"stage1_{bname}"] = _block([r for r in siege_rows if int(r["seed"]) in seeds])

    # Extract w7_greedy full-game capital losses as targets for multi-horizon ladder
    w7_fg_losses = [
        {"seed": int(r["seed"]), "map": str(r["map"]), "cap_loss_turn": int(r["cap_loss_turn"])}
        for r in fg_rows
        if r.get("arm") == "w7_greedy" and r.get("ok") and r.get("cap_lost") and r.get("cap_loss_turn") is not None
    ]
    w7_fg_losses.sort(key=lambda x: x["seed"])

    return {
        "teacher_recs_total": teacher_recs,
        "tact_all_recs_total": all_recs,
        "siege_72": siege_summary,
        "fullgame_36": _block(fg_rows) if fg_rows else {},
        "w7_fullgame_loss_targets": w7_fg_losses,
    }


def summarize_ladder(out_dir: Path) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    for p in sorted(out_dir.glob("ladder_shard_*.json")):
        rows.extend(json.loads(p.read_text()).get("rows") or [])
    by_h: Dict[str, Any] = {}
    for h in sorted({int(r["horizon"]) for r in rows}):
        hr = [r for r in rows if int(r["horizon"]) == h]
        w7g = [r for r in hr if r["arm"] == "w7_greedy"]
        ts = [r for r in hr if r["arm"] == "tact_sub"]
        bi = [r for r in hr if r["arm"] == "builtin_ai"]
        st = [r for r in hr if r["arm"] == "w7_stoch" and r.get("ok")]
        # Per-save mixed share & best-of-N under w7_stoch
        by_seed: Dict[int, List[Dict[str, Any]]] = {}
        for r in st:
            by_seed.setdefault(int(r["seed"]), []).append(r)
        surv_fracs = {s: sum(1 for r in v if not r["cap_lost"]) / len(v) for s, v in by_seed.items() if v}
        best_rows = [max(v, key=ei.compute_tactical_rank_key) for v in by_seed.values() if v]
        n_s = max(1, len(surv_fracs))
        by_h[f"-{h}T"] = {
            "n_saves": len({int(r["seed"]) for r in hr}),
            "w7_greedy": summarize_arm_rows(w7g),
            "w7_stoch_all": summarize_arm_rows(st),
            "w7_stoch_best": summarize_arm_rows(best_rows),
            "w7_stoch_mixed_stats": {
                "always_lost": sum(1 for p in surv_fracs.values() if p == 0.0),
                "always_survived": sum(1 for p in surv_fracs.values() if p == 1.0),
                "mixed": sum(1 for p in surv_fracs.values() if 0.0 < p < 1.0),
                "mixed_pct": round(100.0 * sum(1 for p in surv_fracs.values() if 0.0 < p < 1.0) / n_s, 1),
            },
            "tact_sub": summarize_arm_rows(ts),
            "builtin_ai": summarize_arm_rows(bi),
            "paired_tact_sub_vs_w7": summarize_paired_vs_base(w7g, ts),
            "paired_builtin_ai_vs_w7": summarize_paired_vs_base(w7g, bi),
        }
    return {"total_rows": len(rows), "horizons": by_h}


def launch_fleet(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_id = f"h10_{args.mode}_{int(time.time())}"
    owner = f"fc_h10_{args.mode}:{os.getpid()}"
    claims_dir = fleet.DEFAULT_CLAIMS_DIR
    ckpt = Path(args.checkpoint)
    bank = Path(args.bank_dir)
    claimed: List[Tuple[str, str]] = []
    started: List[Tuple[str, str]] = []
    status: Dict[str, Any] = {"run_id": run_id, "mode": args.mode, "state": "booting", "ts": time.time()}

    def _status(**kw: Any) -> None:
        status.update(kw, ts=time.time())
        (out_dir / "launch_status.json").write_text(json.dumps(status, indent=2))

    with fleet._termination_signal_guard(f"h10-{args.mode}"):
        try:
            _t, claimed, owner = fleet.select_and_claim_vms(
                vms=int(args.vms) + 4, use_claims=True, claims_dir=claims_dir, claim_owner=owner,
                claim_ttl_sec=3600.0, note=f"h10_{args.mode}",
            )
            started = list(claimed)
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(claimed) or 1) as ex:
                infos = list(ex.map(
                    lambda nz: fleet._start_and_prepare_vm(
                        nz[0], nz[1], binary=args.binary, checkpoint=ckpt, champion=None, run_id=run_id
                    ),
                    claimed,
                ))
            usable = [i for i in infos if i and i.get("usable")][: int(args.vms)]
            use_names = {i["name"] for i in usable}
            spare = [nz for nz in claimed if nz[0] not in use_names]
            if spare:
                fleet._stop_vms_checked(spare)
                fleet.release_vm_claims(spare, claims_dir=claims_dir, owner=owner)
                # Released spares may be re-claimed by another job; never stop them at teardown (Bug #49).
                started = fleet.without_released_vms(started, spare)
                claimed = fleet.without_released_vms(claimed, spare)
            if not usable:
                _status(state="failed_no_vms")
                return 3
            n_sh = len(usable)
            _status(state="running", vms=[i["name"] for i in usable], num_shards=n_sh)
            print(f"[h10-{args.mode}] {n_sh} VMs usable: {[i['name'] for i in usable]}", flush=True)

            manifest = json.loads((bank / "manifest.json").read_text()) if args.mode == "h10-combined" else {}
            train_saves, test_saves = (
                ei.split_king_siege_saves(manifest, difficulty="king", n_train=int(args.n_train))
                if args.mode == "h10-combined" else ([], [])
            )

            def _run(si_info: Tuple[int, Dict[str, Any]]) -> Dict[str, Any]:
                si, info = si_info
                ip, rr = info["ip"], info["remote_root"]
                ssh = " ".join(fleet._ssh_base(ip)).replace("ssh -n", "ssh", 1)
                code_cmd = (
                    f"set -o pipefail; tar -C {REPO_ROOT} --exclude=__pycache__ -cf - "
                    f"scripts/fc_h10_teacher_diagnostic.py scripts/fc_tactical_ei_diagnostic.py "
                    f"scripts/fc_online_actor_worker.py scripts/fc_build_preserve_bank.py "
                    f"scripts/fc_eval_fleet.py scripts/fc_lab_coord.py scripts/fc_eval.py src | {ssh} 'tar -C {rr} -xf -'"
                )
                subprocess.run(["bash", "-c", code_cmd], check=True, timeout=600)

                if args.mode == "h10-combined":
                    saves = [e for i, e in enumerate(train_saves) if i % n_sh == si] + [
                        e for i, e in enumerate(test_saves) if i % n_sh == si
                    ]
                    rel = ["manifest.json"] + [str(e["save_rel"]) for e in saves]
                    bank_cmd = f"set -o pipefail; tar -C {bank} -cf - {' '.join(rel)} | {ssh} 'mkdir -p {rr}/bank && tar -C {rr}/bank -xf -'"
                    subprocess.run(["bash", "-c", bank_cmd], check=True, timeout=600)
                    skip_fg_flag = "--skip-fullgame" if args.skip_fullgame else ""
                    if args.skip_siege:
                        skip_fg_flag += " --skip-siege"
                    cmd = (
                        f"cd {rr} && PYTHONPATH={rr}/scripts:{rr}/src python3 -u scripts/fc_h10_teacher_diagnostic.py "
                        f"--mode h10-worker --bank-dir {rr}/bank --binary {info['binary']} "
                        f"--checkpoint {rr}/weights/{ckpt.name} --db-path {fleet.DEFAULT_DB} --lua-root {fleet.DEFAULT_LUA} "
                        f"--n-train {args.n_train} --fullgame-seed-base {args.fullgame_seed_base} "
                        f"--fullgame-per-map {args.fullgame_per_map} {skip_fg_flag} "
                        f"--shard-idx {si} --num-shards {n_sh} --workers {args.workers} --out-dir {rr}/out"
                    )
                    r = subprocess.run([*fleet._ssh_base(ip), cmd], capture_output=True, text=True, timeout=args.remote_timeout_sec)
                    (out_dir / f"shard_{si:02d}.log").write_text((r.stdout or "") + "\n--- STDERR ---\n" + (r.stderr or "")[-4000:])
                    got = []
                    if r.returncode == 0:
                        for suffix in ("meta.json", "tact_teacher.npz", "tact_all.npz"):
                            try:
                                fleet._scp_from(ip, f"{rr}/out/shard_{si:02d}_{suffix}", out_dir / f"shard_{si:02d}_{suffix}")
                                got.append(suffix)
                            except Exception:
                                pass
                    return {"shard": si, "vm": info["name"], "rc": r.returncode, "pulled": got}
                else:
                    # _scp_to(local_paths, ip, remote_dir): the file lands as {rr}/<basename>.
                    tj_local = Path(args.targets_json).resolve()
                    fleet._scp_to([tj_local], ip, rr)
                    cmd = (
                        f"cd {rr} && PYTHONPATH={rr}/scripts:{rr}/src python3 -u scripts/fc_h10_teacher_diagnostic.py "
                        f"--mode ladder-worker --targets-json {rr}/{tj_local.name} --horizons {args.horizons} "
                        f"--stoch-reps {args.stoch_reps} --binary {info['binary']} "
                        f"--checkpoint {rr}/weights/{ckpt.name} --db-path {fleet.DEFAULT_DB} --lua-root {fleet.DEFAULT_LUA} "
                        f"--shard-idx {si} --num-shards {n_sh} --workers {args.workers} --out-dir {rr}/out"
                    )
                    r = subprocess.run([*fleet._ssh_base(ip), cmd], capture_output=True, text=True, timeout=args.remote_timeout_sec)
                    (out_dir / f"ladder_shard_{si:02d}.log").write_text((r.stdout or "") + "\n--- STDERR ---\n" + (r.stderr or "")[-4000:])
                    got = []
                    if r.returncode == 0:
                        fleet._scp_from(ip, f"{rr}/out/ladder_shard_{si:02d}.json", out_dir / f"ladder_shard_{si:02d}.json")
                        got.append("json")
                    return {"shard": si, "vm": info["name"], "rc": r.returncode, "pulled": got}

            with fleet._claim_heartbeat(
                [(i["name"], i["zone"]) for i in usable], claims_dir=claims_dir, owner=owner, ttl_sec=3600.0, note=f"h10_{args.mode}"
            ):
                with concurrent.futures.ThreadPoolExecutor(max_workers=n_sh) as ex:
                    futs = [ex.submit(_run, (si, info)) for si, info in enumerate(usable)]
                    shard_res = []
                    for f in futs:
                        try:
                            shard_res.append(f.result())
                        except Exception as exc:  # noqa: BLE001
                            shard_res.append({"error": repr(exc)[:300]})

            if args.mode == "h10-combined":
                summary = summarize_h10(out_dir, stage1_dir=REPO_ROOT / "runs/stage1_tactical_ei_v1/phase1_search")
                summary["shards"] = shard_res
                (out_dir / "h10_summary.json").write_text(json.dumps(summary, indent=2))
                (out_dir / "ladder_targets.json").write_text(json.dumps(summary["w7_fullgame_loss_targets"], indent=2))
            else:
                summary = summarize_ladder(out_dir)
                summary["shards"] = shard_res
                (out_dir / "ladder_summary.json").write_text(json.dumps(summary, indent=2))
            _status(state="done", shards=shard_res)
            print(json.dumps(summary, indent=2), flush=True)
            return 0
        except BaseException as exc:  # noqa: BLE001
            _status(state="error", error=repr(exc)[:500])
            raise
        finally:
            if started:
                _ok, failed = fleet._stop_vms_checked(started)
                fleet.release_vm_claims(claimed, claims_dir=claims_dir, owner=owner)
                print(f"[h10-{args.mode}] teardown: stopped={len(_ok)} failed={failed}", flush=True)
                (out_dir / "teardown.json").write_text(json.dumps({"stopped": _ok, "failed": failed, "ts": time.time()}))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["h10-combined", "h10-worker", "multi-horizon-ladder", "ladder-worker", "summarize-h10", "summarize-ladder"])
    ap.add_argument("--bank-dir", default=str(ei.DEFAULT_BANK_DIR))
    ap.add_argument("--binary", default=ei.DEFAULT_BINARY)
    ap.add_argument("--checkpoint", default=ei.DEFAULT_W7_CKPT)
    ap.add_argument("--db-path", default=ei.DEFAULT_DB)
    ap.add_argument("--lua-root", default=ei.DEFAULT_LUA)
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--vms", type=int, default=12)
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--n-train", type=int, default=50)
    ap.add_argument("--fullgame-seed-base", type=int, default=DEFAULT_FULLGAME_SEED_BASE)
    ap.add_argument("--fullgame-per-map", type=int, default=12)
    ap.add_argument("--skip-fullgame", action="store_true")
    ap.add_argument("--skip-siege", action="store_true")
    ap.add_argument("--targets-json", default=str(DEFAULT_OUT_DIR / "ladder_targets.json"))
    ap.add_argument("--horizons", default="5,15,30,50,100")
    ap.add_argument("--stoch-reps", type=int, default=6)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--remote-timeout-sec", type=float, default=2400.0)
    args = ap.parse_args()

    if args.mode == "h10-worker":
        run_h10_worker(args)
        return 0
    if args.mode == "ladder-worker":
        run_ladder_worker(args)
        return 0
    if args.mode == "summarize-h10":
        print(json.dumps(summarize_h10(Path(args.out_dir), stage1_dir=REPO_ROOT / "runs/stage1_tactical_ei_v1/phase1_search"), indent=2))
        return 0
    if args.mode == "summarize-ladder":
        print(json.dumps(summarize_ladder(Path(args.out_dir)), indent=2))
        return 0
    return launch_fleet(args)


if __name__ == "__main__":
    raise SystemExit(main())
