#!/usr/bin/env python3
"""Track 2 Diagnostic: Short-Horizon Matched-RNG Counterfactual Action Search + -30T Subsystem Decomposition.

Uses zero-recompile hooks already compiled into the pinned Wave 13 binary (`6d7a0e5c88b5`):
  - Part A (`-30T` Pre-Siege Subsystem Decomposition on the 26 `h10_ladder_v2` loss seeds):
      Isolates which exact subsystem(s) account for `builtin_ai`'s -38.5pp (10/0, p=0.00195)
      capital rescue at `-30T` using `CIV5_FC_SUBSYSTEM_MASK` and `CIV5_FC_TACTICAL_SUBSTITUTE`.
  - Part B (Short-Horizon Matched-RNG Decision-Level Counterfactual Action Search on 50 King siege saves):
      Runs 1 baseline `w7_greedy` (`5T`, `cp_leak=0`) recording both `CIV5_FC_RECORD_BC_PATH` and
      `CIV5_FC_FCT1_PATH` (verified 1-to-1 aligned on `K >= 2`), then branches up to 6 diverse legal
      candidates per decision via `CIV5_FC_REPLAY_SCRIPT` under identical RNG & `w7_greedy` continuation.
      Outputs:
        - Exact matched-RNG replay parity rate
        - Action-sensitivity & strict-improvement rates by subsystem (`UNIT_ORDER`, `CITY_COMBAT`, `CITY_PROD/BUY`)
        - Reusable FoW-legal counterfactual expert dataset (`cf_improved.npz`) + matched-state control (`cf_ctrl.npz`)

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
import fc_h10_teacher_diagnostic as h10  # noqa: E402
import fc_online_actor_worker as worker_mod  # noqa: E402
import fc_tactical_ei_diagnostic as ei  # noqa: E402

DEFAULT_OUT_DIR = REPO_ROOT / "runs/track2_cf_search_v1"
DEFAULT_TARGETS_JSON = REPO_ROOT / "runs/h10_teacher_diagnostic_v3/ladder_targets.json"

SUBMASK_ALL_NEURAL = 0x7FFF
SUBMASK_NO_PROD_ONLY = 0x7FFF & ~(1 << 1)
SUBMASK_NO_BUY_ONLY = 0x7FFF & ~(1 << 3)
SUBMASK_NO_PROD_BUY = 0x7FFF & ~((1 << 1) | (1 << 3))
SUBMASK_NO_RESEARCH = 0x7FFF & ~(1 << 0)
SUBMASK_NO_DIPLO = 0x7FFF & ~(1 << 12)
SUBMASK_NO_CITIZENS = 0x7FFF & ~(1 << 2)


def is_disband_candidate_tag(tag: str) -> bool:
    """Detect unit-disband/delete candidate tags that exploit naive K/D by dodging deaths."""
    t = str(tag or "").upper()
    return any(w in t for w in ("DISBAND", "DELETE_UNIT", "SCRAP", "KILL_UNIT", "SUICIDE"))


def compute_cf_branch_score(res: Mapping[str, Any], *, cand_tag: str = "") -> float:
    """Strictly FoW-legal multi-horizon counterfactual branch score (higher is better).

    Eliminates 5T K/D disband reward hacking by:
      1. Scoring surviving army material (military units + military strength),
      2. Scoring economy/science/city preservation alongside survival and K/D, and
      3. Applying a hard anti-disband penalty so deleting a unit to avoid a loss never wins.
    """
    if not res.get("ok") or int(res.get("cp_leak", 1)) != 0:
        return -1e9
    surv = 20.0 if not bool(res.get("cap_lost", True)) else 0.0
    cities_lost = float(res.get("cities_lost", 0) or 0)
    kills = float(res.get("kills_total", 0) or 0)
    losses = float(res.get("losses_total", 0) or 0)
    mil_units = float(res.get("term_mil_units", 0) or 0)
    mil_str = float(res.get("term_mil_str", 0) or 0)
    term_sci = float(res.get("term_sci", 0) or 0)
    term_prod = float(res.get("term_prod", 0) or 0)
    term_pop = float(res.get("term_pop", 0) or 0)
    bkr = float(res.get("bankrupt_turns", 0) or 0)
    disband_pen = -5.0 if is_disband_candidate_tag(cand_tag) else 0.0
    return (
        surv
        - 5.0 * cities_lost
        + 1.0 * (kills - losses)
        + 0.15 * kills
        + 0.50 * mil_units
        + min(3.0, 0.002 * mil_str)
        + min(4.0, 0.015 * term_sci)
        + min(3.0, 0.03 * term_prod)
        + min(3.0, 0.04 * term_pop)
        - 0.10 * bkr
        + disband_pen
    )


def select_diverse_candidates(dec: Mapping[str, Any], *, max_k: int = 6) -> List[int]:
    """Always pick `chosen_idx` first, then up to `max_k - 1` diverse legal alternatives."""
    cands = dec.get("candidates") or []
    k = len(cands)
    if k == 0:
        return []
    ch = int(dec.get("chosen_idx", 0))
    if not (0 <= ch < k):
        ch = 0
    picked: List[int] = [ch]
    seen_tags = {str(cands[ch].get("tag", ""))}

    def _tag_prio(tag: str) -> int:
        t = tag.upper()
        if any(w in t for w in ("ATTACK", "RANGED", "BOMBARD", "CAPTURE", "PILLAGE")):
            return 0
        if any(w in t for w in ("WITHDRAW", "RETREAT", "HEAL", "FORTIFY", "GARRISON")):
            return 1
        if any(w in t for w in ("UNIT_", "BUILDING_WALLS", "BUILDING_CASTLE")):
            return 2
        return 3

    # Pass 1: distinct tags sorted by tactical priority
    rem = [
        i for i in range(k)
        if i != ch and not is_disband_candidate_tag(str(cands[i].get("tag", "")))
    ]
    rem.sort(key=lambda i: (_tag_prio(str(cands[i].get("tag", ""))), i))
    for i in rem:
        if len(picked) >= max_k:
            break
        tag = str(cands[i].get("tag", ""))
        if tag not in seen_tags:
            picked.append(i)
            seen_tags.add(tag)
    # Pass 2: fill remaining slots with highest-priority remaining indices (different targets/hexes)
    for i in rem:
        if len(picked) >= max_k:
            break
        if i not in picked:
            picked.append(i)
    return picked


def select_decisions_for_search(
    bc_k2: Sequence[Mapping[str, Any]],
    *,
    save_turn: int,
    max_turn_offset: int = 2,
    max_unit: int = 6,
    max_city_combat: int = 1,
    max_prod_buy: int = 1,
) -> List[int]:
    """Return indices into `bc_k2` of high-leverage early decisions for counterfactual branching."""
    unit_idxs: List[int] = []
    cc_idxs: List[int] = []
    pb_idxs: List[int] = []
    for idx, d in enumerate(bc_k2):
        t = int(d.get("turn", 9999))
        if t > save_turn + max_turn_offset:
            continue
        sub = int(d.get("sub_id", -1))
        if sub == 11 and len(unit_idxs) < max_unit:
            unit_idxs.append(idx)
        elif sub == 4 and len(cc_idxs) < max_city_combat:
            cc_idxs.append(idx)
        elif sub in (1, 3) and len(pb_idxs) < max_prod_buy:
            pb_idxs.append(idx)
    return unit_idxs + cc_idxs + pb_idxs


def build_replay_command_line(dec: Mapping[str, Any], cand_idx: int) -> str:
    """Serialize a 1-line `ScriptedReplayBrain` JSONL command matching exact candidate `cand_idx`."""
    c = dec["candidates"][int(cand_idx)]
    return json.dumps(
        {
            "turn": int(dec["turn"]),
            "seat": int(dec.get("seat", 0)),
            "sub_id": int(dec["sub_id"]),
            "actor_id": int(dec["actor_id"]),
            "tag": str(c.get("tag", "")),
            "id": int(c.get("id", -1)),
            "cand_sub_id": int(c.get("sub_id", -1)),
            "x": int(c.get("x", -1)),
            "y": int(c.get("y", -1)),
            "exact_turn": True,
            "consume_once": True,
        }
    )


def build_submask_arm_env(
    arm: str,
    *,
    engine_profile: str,
    db_path: str,
    lua_path: str,
    checkpoint: str,
    audit_path: str,
    seed: int,
) -> Dict[str, str]:
    """Env builder for the 6 `-30T` subsystem-decomposition arms (strict HANDICAP_PRINCE vs King AIs)."""
    base_arm = "builtin_ai" if arm == "builtin_ai" else ("tact_sub" if arm in ("builtin_tact", "builtin_war_pkg") else "w7_greedy")
    env = h10.build_arm_env(
        base_arm,
        engine_profile=engine_profile,
        db_path=db_path,
        lua_path=lua_path,
        checkpoint=checkpoint,
        audit_path=audit_path,
        seed=seed,
        temp=0.0,
        rep=0,
        opp_handicap="HANDICAP_KING",
    )
    if arm == "w7_greedy":
        env["CIV5_FC_SUBSYSTEM_MASK"] = hex(SUBMASK_ALL_NEURAL)
    elif arm == "builtin_prod_only":
        env["CIV5_FULL_CONTROL_STRICT"] = "0"
        env["CIV5_FC_SUBSYSTEM_MASK"] = hex(SUBMASK_NO_PROD_ONLY)
    elif arm == "builtin_buy_only":
        env["CIV5_FULL_CONTROL_STRICT"] = "0"
        env["CIV5_FC_SUBSYSTEM_MASK"] = hex(SUBMASK_NO_BUY_ONLY)
    elif arm == "builtin_prod_buy":
        env["CIV5_FULL_CONTROL_STRICT"] = "0"
        env["CIV5_FC_SUBSYSTEM_MASK"] = hex(SUBMASK_NO_PROD_BUY)
    elif arm == "builtin_research":
        env["CIV5_FULL_CONTROL_STRICT"] = "0"
        env["CIV5_FC_SUBSYSTEM_MASK"] = hex(SUBMASK_NO_RESEARCH)
    elif arm == "builtin_citizens":
        env["CIV5_FULL_CONTROL_STRICT"] = "0"
        env["CIV5_FC_SUBSYSTEM_MASK"] = hex(SUBMASK_NO_CITIZENS)
    elif arm == "builtin_diplo":
        env["CIV5_FULL_CONTROL_STRICT"] = "0"
        env["CIV5_FC_SUBSYSTEM_MASK"] = hex(SUBMASK_NO_DIPLO)
    elif arm == "builtin_tact":
        env["CIV5_FC_SUBSYSTEM_MASK"] = hex(SUBMASK_ALL_NEURAL)
    elif arm == "builtin_war_pkg":
        env["CIV5_FULL_CONTROL_STRICT"] = "0"
        env["CIV5_FC_SUBSYSTEM_MASK"] = hex(SUBMASK_NO_PROD_BUY)
    elif arm == "builtin_ai":
        pass
    else:
        raise ValueError(f"Unknown submask arm: {arm}")
    return env


def run_one_rollout_custom(
    *,
    env: Dict[str, str],
    seed: int,
    map_name: str,
    binary: str,
    db_path: str,
    lua_flags: Sequence[str],
    turns: int,
    load_save: Path,
    replay_line: Optional[str] = None,
    reference_prefix: Optional[Sequence[Mapping[str, Any]]] = None,
    reseed: bool = False,
    record_bc: bool = False,
    record_fct1: bool = False,
    timeout_sec: float = 180.0,
) -> Dict[str, Any]:
    t0 = time.monotonic()
    shm_root = Path("/dev/shm") if Path("/dev/shm").is_dir() else Path(tempfile.gettempdir())
    gdir = shm_root / f"fc_t2_{os.getpid()}_s{seed}_{uuid.uuid4().hex[:10]}"
    shutil.rmtree(gdir, ignore_errors=True)
    gdir.mkdir(parents=True, exist_ok=True)
    try:
        db_l = gdir / "equal.db"
        shutil.copyfile(db_path, db_l)
        sc = gdir / "summary.csv"
        ev = gdir / "events.csv"
        wars = gdir / "wars.csv"
        aud = gdir / "audit.json"
        bc_p = gdir / "bc.jsonl"
        fct1_p = gdir / "g.fct1"

        run_env = dict(env)
        run_env["CIV5_DB_PATH"] = str(db_l)
        run_env["CIV5_FC_AUDIT_PATH"] = str(aud)
        if record_bc or replay_line:
            run_env["CIV5_FC_RECORD_BC_PATH"] = str(bc_p)
        if record_fct1:
            run_env["CIV5_FC_FCT1_PATH"] = str(fct1_p)
        if replay_line:
            rp = gdir / "replay.jsonl"
            rp.write_text(replay_line + "\n")
            run_env["CIV5_FC_REPLAY_SCRIPT"] = str(rp)

        cmd = [
            binary,
            "--db", str(db_l),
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
            "--load-save", str(load_save),
        ]
        if reseed:
            cmd.append("--reseed")
        try:
            proc = subprocess.run(cmd, env=run_env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout_sec)
            rc = int(proc.returncode)
            stdout_text = proc.stdout or ""
        except subprocess.TimeoutExpired:
            rc = 124
            stdout_text = ""

        is_neural = run_env.get("CIV5_FULL_CONTROL_MASK", "1") != "0"
        aud_info = fc_eval.parse_audit_json(aud, stdout_text=stdout_text, seat=0)
        cp_leak = int(aud_info["cp_leak"]) if is_neural else 0
        s_info = fc_eval.parse_summary_csv(sc, seat=0) if sc.is_file() else {}
        e_info = fc_eval.parse_events_csv(ev, seat=0) if ev.is_file() else {}
        xr = e_info.get("xray") or {}
        kills = int(xr.get("units_killed_land", 0) or 0) + int(xr.get("units_killed_naval", 0) or 0) + int(xr.get("units_killed_embarked", 0) or 0)
        losses = int(xr.get("units_lost_land", 0) or 0) + int(xr.get("units_lost_naval", 0) or 0) + int(xr.get("units_lost_embarked", 0) or 0)
        mk = int(xr.get("major_combat_kills", 0) or 0)
        ml = int(xr.get("major_combat_losses", 0) or 0)
        cap_lost = bool(e_info.get("cap_lost", False))
        term_snap = (s_info.get("snapshots") or {}).get("terminal") or {}
        term_alive = bool(term_snap.get("alive", True))
        if not term_alive:
            cap_lost = True
        cities_lost = int(e_info.get("cities_lost", 0) or 0)
        end_turn = int(s_info.get("end_turn", 0) or 0)
        apollo, ss_added, t200_sci = h10.extract_space_and_science(s_info, e_info)
        cl_turn = h10.first_capital_loss_turn(ev, seat=0)
        official_win, _ = h10.seat_official_win(e_info, s_info, seat=0)
        victory_type = e_info.get("victory_type") if e_info.get("official_ended") else (
            "TIME" if end_turn >= 330 else "OFFICIAL"
        )

        bc_rows: List[Dict[str, Any]] = []
        if (record_bc or replay_line) and bc_p.is_file():
            bc_rows = [json.loads(ln) for ln in bc_p.read_text().splitlines() if ln.strip()]
        replay_matched = None
        if replay_line:
            command = json.loads(replay_line)
            forced = [i for i, row in enumerate(bc_rows) if row.get("origin") == "replay_script"]
            replay_matched = False
            if len(forced) == 1:
                pos = forced[0]
                row = bc_rows[pos]
                chosen = row.get("chosen_idx", -1)
                candidates = row.get("candidates", [])
                if 0 <= chosen < len(candidates):
                    candidate = candidates[chosen]
                    replay_matched = all(
                        key in command and row.get(key) == command[key]
                        for key in ("turn", "seat", "sub_id", "actor_id")
                    ) and all(
                        command_key in command and candidate.get(key) == command[command_key]
                        for key, command_key in (
                            ("tag", "tag"), ("id", "id"), ("sub_id", "cand_sub_id"), ("x", "x"), ("y", "y"),
                        )
                    )
                    if reference_prefix is not None:
                        # A unit can offer the same destination twice in a turn.
                        # The engine consumes a script at its first match. Compare
                        # all earlier rows (including singleton menus) and the
                        # current observation before allowing a different choice.
                        replay_matched = (
                            replay_matched
                            and pos + 1 == len(reference_prefix)
                            and bc_rows[:pos] == list(reference_prefix[:-1])
                            and all(
                                row.get(k) == reference_prefix[pos].get(k)
                                for k in ("turn", "seat", "sub_id", "actor_id", "state_summary", "candidates")
                            )
                        )

        recs: List[Dict[str, Any]] = []
        if record_fct1 and rc == 0 and fct1_p.is_file():
            recs = worker_mod.parse_fct1_with_returns(
                fct1_p,
                {0: 0.0, max(1, end_turn): 0.0},
                seed=int(seed),
                unit_order_keep_prob=1.0,
                micro_keep_prob=1.0,
                rng=np.random.default_rng(int(seed)),
                siege_keep_all=True,
            )

        return {
            "ok": bool(rc == 0 and sc.is_file() and cp_leak == 0 and replay_matched is not False),
            "rc": rc,
            "replay_matched": replay_matched,
            "cp_leak": cp_leak,
            "seed": int(seed),
            "map": str(map_name),
            "end_turn": end_turn,
            "official_win": official_win,
            "official_outcome": (1 if victory_type == "TIME" else 2) if official_win else (0 if term_alive else -1),
            "cap_lost": cap_lost,
            "cap_loss_turn": cl_turn,
            "cities_lost": cities_lost,
            "kills_total": kills,
            "losses_total": losses,
            "major_kills": mk,
            "major_losses": ml,
            "net_kd": kills - losses,
            "bankrupt_turns": int(s_info.get("bankrupt_turns", 0) or 0),
            "apollo": apollo,
            "ss_parts_added": ss_added,
            "t200_sci": t200_sci,
            "term_cities": int(term_snap.get("cities", 0) or 0),
            "term_pop": int(term_snap.get("pop", 0) or 0),
            "term_sci": int(term_snap.get("sci", 0) or 0),
            "term_prod": int(term_snap.get("prod", 0) or 0),
            "term_mil_units": int(term_snap.get("military_units", 0) or 0),
            "term_mil_str": int(term_snap.get("military", 0) or 0),
            "wall_s": round(time.monotonic() - t0, 2),
            "bc_rows": bc_rows if record_bc else [],
            "recs": recs,
        }
    finally:
        shutil.rmtree(gdir, ignore_errors=True)


def run_worker(args: argparse.Namespace) -> None:
    """CPU VM worker running both Part A (-30T submask ablation) and Part B (5T matched-RNG CF search)."""
    lua_flags = worker_mod._discover_lua_flags(Path(args.lua_root))
    si = int(args.shard_idx)
    n_sh = int(args.num_shards)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---------------- PART A: -30T Subsystem Decomposition ----------------
    targets = json.loads(Path(args.targets_json).read_text())
    my_targets = [t for i, t in enumerate(targets) if (i % n_sh) == si]
    submask_arms = (
        tuple(a.strip() for a in str(getattr(args, "submask_arms", "")).split(",") if a.strip())
        if getattr(args, "submask_arms", "")
        else (
            "w7_greedy",
            "builtin_prod_only",
            "builtin_buy_only",
            "builtin_prod_buy",
            "builtin_research",
            "builtin_diplo",
            "builtin_tact",
            "builtin_war_pkg",
            "builtin_ai",
        )
    )
    submask_rows: List[Dict[str, Any]] = []

    shm_root = Path("/dev/shm") if Path("/dev/shm").is_dir() else Path(tempfile.gettempdir())
    snap_dir = shm_root / f"fc_t2_snaps_{os.getpid()}_{si}"
    shutil.rmtree(snap_dir, ignore_errors=True)
    snap_dir.mkdir(parents=True, exist_ok=True)
    try:
        # 1) Generate -30T saves for my_targets in parallel
        snap_specs: List[Tuple[Dict[str, Any], int, Path]] = []
        for t in my_targets:
            st = max(5, int(t["cap_loss_turn"]) - 30)
            snap_specs.append((t, st, snap_dir / f"s{t['seed']}_t{st}.Civ5Save"))

        def _gen_snap(item: Tuple[Dict[str, Any], int, Path]) -> Tuple[Dict[str, Any], int, Path, bool]:
            t, st, sp = item
            r = h10.run_one_rollout(
                arm="w7_greedy",
                seed=int(t["seed"]),
                map_name=str(t["map"]),
                binary=(getattr(args, "snap_binary", "") or args.binary),
                checkpoint=args.checkpoint,
                db_path=args.db_path,
                lua_path=args.lua_root,
                lua_flags=lua_flags,
                turns=st + 1,
                save_turn_out=(st, sp),
                temp=0.0,
                rep=0,
                timeout_sec=360.0,
            )
            return t, st, sp, bool(r.get("ok") and sp.is_file())

        if snap_specs:
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(int(args.workers), len(snap_specs))) as ex:
                gen_out = list(ex.map(_gen_snap, snap_specs))
            jobs_a = [(t, st, sp, arm) for t, st, sp, ok in gen_out if ok for arm in submask_arms]

            def _run_a(item: Tuple[Dict[str, Any], int, Path, str]) -> Dict[str, Any]:
                t, st, sp, arm = item
                env = build_submask_arm_env(
                    arm,
                    engine_profile=ei.DEFAULT_ENGINE_PROFILE,
                    db_path=args.db_path,
                    lua_path=args.lua_root,
                    checkpoint=args.checkpoint,
                    audit_path="/dev/null",
                    seed=int(t["seed"]),
                )
                r = run_one_rollout_custom(
                    env=env,
                    seed=int(t["seed"]),
                    map_name=str(t["map"]),
                    binary=args.binary,
                    db_path=args.db_path,
                    lua_flags=lua_flags,
                    turns=50,
                    load_save=sp,
                    timeout_sec=240.0,
                )
                r.pop("bc_rows", None)
                r.pop("recs", None)
                r["arm"] = arm
                r["save_turn"] = st
                r["orig_cap_loss_turn"] = int(t["cap_loss_turn"])
                return r

            if jobs_a:
                with concurrent.futures.ThreadPoolExecutor(max_workers=min(int(args.workers), len(jobs_a))) as ex:
                    submask_rows = list(ex.map(_run_a, jobs_a))
        print(f"[track2-worker shard {si}] Part A DONE rows={len(submask_rows)}", flush=True)

        # ---------------- PART B: 5T Matched-RNG Counterfactual Search ----------------
        cf_decisions_meta: List[Dict[str, Any]] = []
        cf_improved_recs: List[Dict[str, Any]] = []
        cf_ctrl_recs: List[Dict[str, Any]] = []

        if getattr(args, "skip_part_b", False):
            my_saves = []
        else:
            bank_dir = Path(args.bank_dir)
            manifest = json.loads((bank_dir / "manifest.json").read_text())
            train_saves, _ = ei.split_king_siege_saves(manifest, difficulty="king", n_train=50)
            my_saves = [e for i, e in enumerate(train_saves) if (i % n_sh) == si]

        # Step B1: run baseline 5T with bc.jsonl + g.fct1 for all my_saves in parallel
        def _run_base_b(ent: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
            save_p = (bank_dir / str(ent["save_rel"])).resolve()
            env = h10.build_arm_env(
                "w7_greedy",
                engine_profile=ei.DEFAULT_ENGINE_PROFILE,
                db_path=args.db_path,
                lua_path=args.lua_root,
                checkpoint=args.checkpoint,
                audit_path="/dev/null",
                seed=int(ent["seed"]),
                temp=0.0,
                rep=0,
                opp_handicap="HANDICAP_KING",
            )
            res = run_one_rollout_custom(
                env=env,
                seed=int(ent["seed"]),
                map_name=str(ent["map"]),
                binary=args.binary,
                db_path=args.db_path,
                lua_flags=lua_flags,
                turns=int(args.cf_horizon),
                load_save=save_p,
                record_bc=True,
                record_fct1=True,
                timeout_sec=120.0,
            )
            return ent, res

        base_pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
        if my_saves:
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(int(args.workers), len(my_saves))) as ex:
                base_pairs = list(ex.map(_run_base_b, my_saves))

        # Step B2: build all candidate branch jobs across all selected decisions
        branch_jobs: List[Tuple[int, int, Dict[str, Any], Dict[str, Any], str]] = []
        dec_records: List[Dict[str, Any]] = []
        for ent, bres in base_pairs:
            if not bres.get("ok") or int(bres.get("cp_leak", 1)) != 0:
                continue
            rows = bres["bc_rows"]
            positions = [i for i, d in enumerate(rows) if len(d.get("candidates", [])) >= 2]
            bc_k2 = [rows[i] for i in positions]
            recs = bres["recs"]
            aligned = len(bc_k2) == len(recs)
            sel_idxs = select_decisions_for_search(
                bc_k2,
                save_turn=int(ent["save_turn"]),
                max_turn_offset=2,
                max_unit=int(args.cf_max_unit),
                max_city_combat=1,
                max_prod_buy=1,
            )
            for b_idx in sel_idxs:
                dec = bc_k2[b_idx]
                rec = recs[b_idx] if aligned else None
                if rec is not None:
                    if int(rec["turn"]) != int(dec["turn"]) or int(rec["sub_id"]) != int(dec["sub_id"]) or int(rec["chosen_idx"]) != int(dec["chosen_idx"]):
                        rec = None
                cand_idxs = select_diverse_candidates(dec, max_k=int(args.cf_max_k))
                d_slot = len(dec_records)
                dec_records.append(
                    {
                        "ent": ent,
                        "dec": dec,
                        "prefix": rows[:positions[b_idx] + 1],
                        "rec": rec,
                        "base_score": compute_cf_branch_score(bres),
                        "base_res": {k: bres[k] for k in ("cap_lost", "cities_lost", "kills_total", "losses_total", "net_kd")},
                        "cand_idxs": cand_idxs,
                        "branches": {},
                    }
                )
                for c_idx in cand_idxs:
                    rl = build_replay_command_line(dec, c_idx)
                    branch_jobs.append((d_slot, c_idx, ent, dec, rl))

        def _run_branch(item: Tuple[int, int, Dict[str, Any], Dict[str, Any], str]) -> Tuple[int, int, Dict[str, Any]]:
            d_slot, c_idx, ent, _dec, rl = item
            save_p = (bank_dir / str(ent["save_rel"])).resolve()
            env = h10.build_arm_env(
                "w7_greedy",
                engine_profile=ei.DEFAULT_ENGINE_PROFILE,
                db_path=args.db_path,
                lua_path=args.lua_root,
                checkpoint=args.checkpoint,
                audit_path="/dev/null",
                seed=int(ent["seed"]),
                temp=0.0,
                rep=0,
                opp_handicap="HANDICAP_KING",
            )
            r = run_one_rollout_custom(
                env=env,
                seed=int(ent["seed"]),
                map_name=str(ent["map"]),
                binary=args.binary,
                db_path=args.db_path,
                lua_flags=lua_flags,
                turns=int(args.cf_horizon),
                load_save=save_p,
                replay_line=rl,
                reference_prefix=dec_records[d_slot]["prefix"],
                timeout_sec=120.0,
            )
            r.pop("bc_rows", None)
            r.pop("recs", None)
            c_tag = str((_dec.get("candidates") or [{}])[c_idx].get("tag", "")) if 0 <= c_idx < len(_dec.get("candidates") or []) else ""
            r["cf_score"] = compute_cf_branch_score(r, cand_tag=c_tag)
            return d_slot, c_idx, r

        if branch_jobs:
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(int(args.workers), len(branch_jobs))) as ex:
                for d_slot, c_idx, r in ex.map(_run_branch, branch_jobs):
                    dec_records[d_slot]["branches"][c_idx] = r

        for d_slot, dr in enumerate(dec_records):
            dec = dr["dec"]
            ch = int(dec["chosen_idx"])
            branches = dr["branches"]
            ch_res = branches.get(ch)
            if not ch_res or not ch_res.get("ok"):
                continue
            replay_parity = (
                bool(ch_res["cap_lost"]) == bool(dr["base_res"]["cap_lost"])
                and int(ch_res["cities_lost"]) == int(dr["base_res"]["cities_lost"])
                and int(ch_res["kills_total"]) == int(dr["base_res"]["kills_total"])
                and int(ch_res["losses_total"]) == int(dr["base_res"]["losses_total"])
                and math.isclose(compute_cf_branch_score(ch_res), dr["base_score"], rel_tol=0.0, abs_tol=1e-9)
            )
            valid_br = [(ci, r) for ci, r in branches.items() if r.get("ok") and int(r.get("cp_leak", 1)) == 0]
            if not valid_br:
                continue
            best_ci, best_r = max(valid_br, key=lambda pair: (float(pair[1]["cf_score"]), -int(pair[0] != ch)))
            ch_score = float(ch_res["cf_score"])
            best_score = float(best_r["cf_score"])
            delta_score = best_score - ch_score
            delta_kd = int(best_r["net_kd"]) - int(ch_res["net_kd"])
            any_diff = any(abs(float(r["cf_score"]) - ch_score) > 1e-6 for _, r in valid_br)
            strict_improved = replay_parity and (best_ci != ch) and (delta_score >= 1.0)
            cand_scores_map = {
                str(ci): {
                    "tag": str(dec["candidates"][int(ci)].get("tag", "")),
                    "score": round(float(r["cf_score"]), 3),
                    "net_kd": int(r["net_kd"]),
                    "cap_lost": bool(r["cap_lost"]),
                    "term_mil_units": int(r.get("term_mil_units", 0)),
                }
                for ci, r in sorted(valid_br)
            }
            retest_confirmed = None
            retest_delta = None
            rt_deltas: List[float] = []
            retest_reps = int(getattr(args, "retest_rng_reps", 0) or 0)
            if strict_improved and retest_reps > 0:
                save_p = (bank_dir / str(dr["ent"]["save_rel"])).resolve()
                retest_turns = getattr(args, "retest_horizon", None) or args.cf_horizon
                for rep_i in range(1, retest_reps + 1):
                    rt_seed = int(dr["ent"]["seed"]) + 100003 * rep_i
                    rt_env = h10.build_arm_env(
                        "w7_greedy",
                        engine_profile=ei.DEFAULT_ENGINE_PROFILE,
                        db_path=args.db_path,
                        lua_path=args.lua_root,
                        checkpoint=args.checkpoint,
                        audit_path="/dev/null",
                        seed=rt_seed,
                        temp=0.0,
                        rep=rep_i,
                        opp_handicap="HANDICAP_KING",
                    )
                    rt_ch = run_one_rollout_custom(
                        env=rt_env, seed=rt_seed, map_name=str(dr["ent"]["map"]), binary=args.binary,
                        db_path=args.db_path, lua_flags=lua_flags, turns=retest_turns,
                        load_save=save_p, replay_line=build_replay_command_line(dec, ch),
                        reference_prefix=dr["prefix"],
                        reseed=True, timeout_sec=120.0,
                    )
                    rt_best = run_one_rollout_custom(
                        env=rt_env, seed=rt_seed, map_name=str(dr["ent"]["map"]), binary=args.binary,
                        db_path=args.db_path, lua_flags=lua_flags, turns=retest_turns,
                        load_save=save_p, replay_line=build_replay_command_line(dec, int(best_ci)),
                        reference_prefix=dr["prefix"],
                        reseed=True, timeout_sec=120.0,
                    )
                    if rt_ch.get("ok") and rt_best.get("ok") and int(rt_ch.get("cp_leak", 1)) == 0 and int(rt_best.get("cp_leak", 1)) == 0:
                        s_ch = compute_cf_branch_score(rt_ch, cand_tag=str(dec["candidates"][ch].get("tag", "")))
                        s_b = compute_cf_branch_score(rt_best, cand_tag=str(dec["candidates"][int(best_ci)].get("tag", "")))
                        rt_deltas.append(s_b - s_ch)
                retest_delta = round(float(np.mean(rt_deltas)), 3) if rt_deltas else None
                retest_confirmed = len(rt_deltas) == retest_reps and float(np.mean(rt_deltas)) >= 0.5
                if not retest_confirmed:
                    strict_improved = False

            cf_decisions_meta.append(
                {
                    "seed": int(dr["ent"]["seed"]),
                    "map": str(dr["ent"]["map"]),
                    "save_turn": int(dr["ent"]["save_turn"]),
                    "turn": int(dec["turn"]),
                    "sub_id": int(dec["sub_id"]),
                    "subsystem": str(dec.get("subsystem", "")),
                    "n_cands_total": len(dec["candidates"]),
                    "n_searched": len(valid_br),
                    "w7_idx": ch,
                    "w7_tag": str(dec["candidates"][ch].get("tag", "")),
                    "best_idx": int(best_ci),
                    "best_tag": str(dec["candidates"][int(best_ci)].get("tag", "")),
                    "replay_parity": replay_parity,
                    "any_diff": any_diff,
                    "strict_improved": strict_improved,
                    "retest_confirmed": retest_confirmed,
                    "retest_delta": retest_delta,
                    "valid_retest_pairs": len(rt_deltas),
                    "w7_score": round(ch_score, 3),
                    "best_score": round(best_score, 3),
                    "delta_score": round(delta_score, 3),
                    "delta_net_kd": delta_kd,
                    "w7_cap_lost": bool(ch_res["cap_lost"]),
                    "best_cap_lost": bool(best_r["cap_lost"]),
                    "cp_leak": sum(int(r.get("cp_leak", 0)) for _, r in valid_br),
                    "candidate_scores": cand_scores_map,
                }
            )
            if strict_improved and dr["rec"] is not None:
                sd = int(dr["ent"]["seed"])
                ep_id = sd * 1000 + d_slot
                rec_imp = dict(dr["rec"])
                rec_imp["chosen_idx"] = int(best_ci)
                rec_imp["old_logp"] = float(-math.log(max(2, len(dec["candidates"]))))
                rec_imp["turn_reward"] = 0.0
                rec_imp["done"] = False
                rec_imp["episode_id"] = int(ep_id)
                rec_imp["ret"] = 0.0
                rec_imp["diff_id"] = 1
                rec_imp["behavior_temp"] = 1.0
                rec_imp["cf_score"] = float(delta_score)
                rec_imp["cf_group_id"] = int(ep_id)
                rec_imp["decision_id"] = int(ep_id * 100 + 1)

                rec_ctrl = dict(rec_imp)
                rec_ctrl["chosen_idx"] = int(ch)
                rec_ctrl["cf_score"] = 0.0
                rec_ctrl["decision_id"] = int(ep_id * 100 + 2)
                for record, rollout in ((rec_imp, best_r), (rec_ctrl, ch_res)):
                    capture_turn = rollout["cap_loss_turn"]
                    observed_turn = int(rollout["end_turn"])
                    if capture_turn is None and rollout["cap_lost"]:
                        observed_turn = int(dec["turn"])
                    labels, valid = worker_mod.compute_capital_captured_within_20t_labels(
                        [int(dec["turn"])],
                        max_observed_turn=observed_turn,
                        capital_capture_turns=[capture_turn] if capture_turn is not None else [],
                    )
                    record["cap_risk_20t_label"] = float(labels[0])
                    record["cap_risk_20t_valid"] = bool(valid[0])
                    record["official_outcome"] = int(rollout["official_outcome"])
                cf_improved_recs.append(rec_imp)
                cf_ctrl_recs.append(rec_ctrl)

        if cf_improved_recs:
            worker_mod.pack_31key_batch_npz(cf_improved_recs, out_dir / f"shard_{si:02d}_cf_improved.npz", max_cands=64)
            worker_mod.pack_31key_batch_npz(cf_ctrl_recs, out_dir / f"shard_{si:02d}_cf_ctrl.npz", max_cands=64)

        (out_dir / f"track2_shard_{si:02d}.json").write_text(
            json.dumps(
                {
                    "shard_idx": si,
                    "submask_rows": submask_rows,
                    "cf_decisions": cf_decisions_meta,
                    "n_cf_improved_recs": len(cf_improved_recs),
                },
                indent=2,
            )
        )
        print(
            f"[track2-worker shard {si}] Part B DONE decs={len(cf_decisions_meta)} improved={len(cf_improved_recs)}",
            flush=True,
        )
    finally:
        shutil.rmtree(snap_dir, ignore_errors=True)


def summarize_track2(out_dir: Path) -> Dict[str, Any]:
    submask_rows: List[Dict[str, Any]] = []
    cf_decs: List[Dict[str, Any]] = []
    n_recs = 0
    for p in sorted(out_dir.glob("track2_shard_*.json")):
        d = json.loads(p.read_text())
        submask_rows.extend(d.get("submask_rows") or [])
        cf_decs.extend(d.get("cf_decisions") or [])
        n_recs += int(d.get("n_cf_improved_recs", 0) or 0)

    # Part A summary
    arms = sorted({str(r["arm"]) for r in submask_rows})
    by_arm = {a: [r for r in submask_rows if r["arm"] == a] for a in arms}
    part_a: Dict[str, Any] = {
        "n_rows": len(submask_rows),
        "arms": {a: h10.summarize_arm_rows(rs) for a, rs in by_arm.items()},
        "paired_vs_w7_greedy": {},
    }
    base_a = by_arm.get("w7_greedy", [])
    for a, rs in by_arm.items():
        if a != "w7_greedy" and base_a:
            part_a["paired_vs_w7_greedy"][a] = h10.summarize_paired_vs_base(base_a, rs)

    # Part B summary
    def _agg_cf(ds: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        n = len(ds)
        if n == 0:
            return {"n": 0}
        imp = [d for d in ds if d.get("strict_improved")]
        rt_tested = [d for d in ds if d.get("retest_confirmed") is not None]
        rt_conf = [d for d in rt_tested if d.get("retest_confirmed") is True]
        rt_rej = [d for d in rt_tested if d.get("retest_confirmed") is False]
        rt_eq = [
            d for d in rt_tested
            if d.get("retest_delta") is not None and abs(float(d["retest_delta"]) - float(d["delta_score"])) < 1e-6
        ]
        rt_deltas = [float(d["retest_delta"]) for d in rt_tested if d.get("retest_delta") is not None]
        disband_winners = sum(1 for d in imp if is_disband_candidate_tag(str(d.get("best_tag", ""))))
        return {
            "n_decisions": n,
            "n_seeds": len({int(d["seed"]) for d in ds}),
            "replay_parity_pct": round(100.0 * sum(1 for d in ds if d.get("replay_parity")) / n, 1),
            "action_sensitive_pct": round(100.0 * sum(1 for d in ds if d.get("any_diff")) / n, 1),
            "strict_improved_n": len(imp),
            "strict_improved_pct": round(100.0 * len(imp) / n, 1),
            "retest_tested_n": len(rt_tested),
            "retest_confirmed_n": len(rt_conf),
            "retest_rejected_n": len(rt_rej),
            "retest_exact_eq_n": len(rt_eq),
            "retest_mean_delta": round(float(np.mean(rt_deltas)), 3) if rt_deltas else None,
            "disband_winners_n": disband_winners,
            "mean_delta_score_all": round(float(np.mean([float(d["delta_score"]) for d in ds])), 3),
            "mean_delta_net_kd_all": round(float(np.mean([int(d["delta_net_kd"]) for d in ds])), 3),
            "mean_delta_net_kd_improved": round(float(np.mean([int(d["delta_net_kd"]) for d in imp])), 2) if imp else 0.0,
            "cap_rescued_5t": sum(1 for d in ds if d.get("w7_cap_lost") and not d.get("best_cap_lost")),
            "cp_leak_total": sum(int(d.get("cp_leak", 0)) for d in ds),
        }

    by_sub = {}
    for s in sorted({int(d["sub_id"]) for d in cf_decs}):
        by_sub[str(s)] = _agg_cf([d for d in cf_decs if int(d["sub_id"]) == s])

    return {
        "part_a_minus30t_submask": part_a,
        "part_b_cf_action_search": {
            "overall": _agg_cf(cf_decs),
            "by_sub_id": by_sub,
            "n_cf_improved_npz_recs": n_recs,
        },
    }


def launch_fleet(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_id = f"track2_{int(time.time())}"
    owner = f"fc_track2:{os.getpid()}"
    claims_dir = fleet.DEFAULT_CLAIMS_DIR
    ckpt = Path(args.checkpoint)
    bank = Path(args.bank_dir)
    targets_local = Path(args.targets_json).resolve()
    claimed: List[Tuple[str, str]] = []
    started: List[Tuple[str, str]] = []
    status: Dict[str, Any] = {"run_id": run_id, "state": "booting", "ts": time.time()}

    def _status(**kw: Any) -> None:
        status.update(kw, ts=time.time())
        (out_dir / "launch_status.json").write_text(json.dumps(status, indent=2))

    with fleet._termination_signal_guard("track2"):
        try:
            _t, claimed, owner = fleet.select_and_claim_vms(
                vms=int(args.vms) + 4,
                use_claims=True,
                claims_dir=claims_dir,
                claim_owner=owner,
                claim_ttl_sec=3600.0,
                note="track2_cf_search",
            )
            started = list(claimed)
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(claimed) or 1) as ex:
                infos = list(
                    ex.map(
                        lambda nz: fleet._start_and_prepare_vm(
                            nz[0], nz[1], binary=args.binary, checkpoint=ckpt, champion=None, run_id=run_id
                        ),
                        claimed,
                    )
                )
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
            print(f"[track2] {n_sh} VMs usable: {[i['name'] for i in usable]}", flush=True)

            manifest = json.loads((bank / "manifest.json").read_text())
            train_saves, _ = ei.split_king_siege_saves(manifest, difficulty="king", n_train=50)

            def _run(si_info: Tuple[int, Dict[str, Any]]) -> Dict[str, Any]:
                si, info = si_info
                ip, rr = info["ip"], info["remote_root"]
                ssh = " ".join(fleet._ssh_base(ip)).replace("ssh -n", "ssh", 1)
                code_cmd = f"set -o pipefail; tar -C {REPO_ROOT} --exclude=__pycache__ -cf - scripts src | {ssh} 'tar -C {rr} -xf -'"
                subprocess.run(["bash", "-c", code_cmd], check=True, timeout=600)
                fleet._scp_to([targets_local], ip, rr)
                if args.snap_binary:
                    # The fleet only stages --binary; push the snapshot binary when the VM lacks it.
                    has = subprocess.run(
                        [*fleet._ssh_base(ip), f"test -x {args.snap_binary}"], capture_output=True, timeout=60
                    )
                    if has.returncode != 0:
                        subprocess.run(
                            [*fleet._ssh_base(ip), f"mkdir -p {Path(args.snap_binary).parent}"], check=True, timeout=60
                        )
                        fleet._scp_to([Path(args.snap_binary)], ip, args.snap_binary)
                        subprocess.run([*fleet._ssh_base(ip), f"chmod +x {args.snap_binary}"], check=True, timeout=60)

                my_saves = [e for i, e in enumerate(train_saves) if (i % n_sh) == si]
                rel = ["manifest.json"] + [str(e["save_rel"]) for e in my_saves]
                bank_cmd = f"set -o pipefail; tar -C {bank} -cf - {' '.join(rel)} | {ssh} 'mkdir -p {rr}/bank && tar -C {rr}/bank -xf -'"
                subprocess.run(["bash", "-c", bank_cmd], check=True, timeout=600)

                cmd = (
                    f"cd {rr} && PYTHONPATH={rr}/scripts:{rr}/src python3 -u scripts/fc_track2_cf_search.py "
                    f"--mode worker --bank-dir {rr}/bank --targets-json {rr}/{targets_local.name} "
                    f"--binary {info['binary']} --checkpoint {rr}/weights/{ckpt.name} "
                    f"--db-path {fleet.DEFAULT_DB} --lua-root {fleet.DEFAULT_LUA} "
                    f"--cf-horizon {args.cf_horizon} --cf-max-unit {args.cf_max_unit} --cf-max-k {args.cf_max_k} "
                    f"--retest-rng-reps {args.retest_rng_reps} "
                    + (f"--retest-horizon {args.retest_horizon} " if args.retest_horizon else "")
                    + (f"--skip-part-b " if args.skip_part_b else "")
                    + (f"--snap-binary {args.snap_binary} " if args.snap_binary else "")
                    + (f"--submask-arms {args.submask_arms} " if args.submask_arms else "")
                    + f"--shard-idx {si} --num-shards {n_sh} --workers {args.workers} --out-dir {rr}/out"
                )
                r = subprocess.run([*fleet._ssh_base(ip), cmd], capture_output=True, text=True, timeout=1800)
                (out_dir / f"shard_{si:02d}.log").write_text((r.stdout or "") + "\n--- STDERR ---\n" + (r.stderr or "")[-4000:])
                pulled = []
                if r.returncode == 0:
                    fleet._scp_from(ip, f"{rr}/out/track2_shard_{si:02d}.json", out_dir / f"track2_shard_{si:02d}.json")
                    pulled.append("json")
                    for suf in ("cf_improved.npz", "cf_ctrl.npz"):
                        try:
                            fleet._scp_from(ip, f"{rr}/out/shard_{si:02d}_{suf}", out_dir / f"shard_{si:02d}_{suf}")
                            pulled.append(suf)
                        except Exception:
                            pass
                return {"shard": si, "vm": info["name"], "rc": r.returncode, "pulled": pulled}

            with fleet._claim_heartbeat(
                [(i["name"], i["zone"]) for i in usable], claims_dir=claims_dir, owner=owner, ttl_sec=3600.0, note="track2_cf_search"
            ):
                with concurrent.futures.ThreadPoolExecutor(max_workers=n_sh) as ex:
                    shard_res = [f.result() for f in [ex.submit(_run, (si, info)) for si, info in enumerate(usable)]]

            summary = summarize_track2(out_dir)
            summary["shards"] = shard_res
            (out_dir / "track2_summary.json").write_text(json.dumps(summary, indent=2))
            _status(state="done", shards=shard_res)
            print(json.dumps(summary, indent=2), flush=True)
            return 0
        except BaseException as exc:  # noqa: BLE001
            _status(state="error", error=repr(exc)[:500])
            raise
        finally:
            if started:
                ok, failed = fleet._stop_vms_checked(started)
                fleet.release_vm_claims(claimed, claims_dir=claims_dir, owner=owner)
                print(f"[track2] teardown: stopped={len(ok)} failed={failed}", flush=True)
                (out_dir / "teardown.json").write_text(json.dumps({"stopped": ok, "failed": failed, "ts": time.time()}))


def main() -> int:
    ap = argparse.ArgumentParser(description="Track 2: Matched-RNG Counterfactual Action Search + -30T Subsystem Ablation")
    ap.add_argument("--mode", choices=("launch", "worker", "summarize"), required=True)
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--bank-dir", default=str(ei.DEFAULT_BANK_DIR))
    ap.add_argument("--targets-json", default=str(DEFAULT_TARGETS_JSON))
    ap.add_argument("--binary", default=ei.DEFAULT_BINARY)
    ap.add_argument("--checkpoint", default=ei.DEFAULT_W7_CKPT)
    ap.add_argument("--db-path", default=ei.DEFAULT_DB)
    ap.add_argument("--lua-root", default=ei.DEFAULT_LUA)
    ap.add_argument("--vms", type=int, default=12)
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--cf-horizon", type=int, default=5)
    ap.add_argument("--cf-max-unit", type=int, default=6)
    ap.add_argument("--cf-max-k", type=int, default=6)
    ap.add_argument("--retest-rng-reps", type=int, default=1, help="Independent fresh-RNG retest count for winning CF actions")
    ap.add_argument("--retest-horizon", type=int, help="Turns per fresh-RNG replay pair (default: --cf-horizon)")
    ap.add_argument("--skip-part-b", action="store_true", help="Run Part A (-30T subsystem isolation) only")
    ap.add_argument(
        "--snap-binary",
        default="",
        help="Binary that replays Turn-0 -> -30T to write Part A snapshots (default: --binary). Use the binary the "
        "ladder targets' cap_loss_turn came from, so the snapshot really is 30T before that game's capital loss.",
    )
    ap.add_argument("--submask-arms", default="", help="Optional comma-separated Part A submask arms")
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    args = ap.parse_args()
    if args.retest_horizon is not None and args.retest_horizon < args.cf_horizon:
        ap.error("--retest-horizon must be at least --cf-horizon")

    if args.mode == "worker":
        run_worker(args)
        return 0
    if args.mode == "summarize":
        print(json.dumps(summarize_track2(Path(args.out_dir)), indent=2))
        return 0
    return launch_fleet(args)


if __name__ == "__main__":
    raise SystemExit(main())
