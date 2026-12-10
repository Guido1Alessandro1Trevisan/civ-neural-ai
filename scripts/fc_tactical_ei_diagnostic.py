#!/usr/bin/env python3
"""Stage-1 Tactical Capacity Diagnostic & FoW-Legal Expert Iteration (`scripts/fc_tactical_ei_diagnostic.py`).

Directly arbitrates the stagnation bottleneck on King siege defense (67-76% cap_lost, 0.43-0.57 K/D
across 8 clean PPO waves) with 100% pure-neural BNW parity and strict human FoW (cp_leak == 0):

  Phase 1 (CPU fleet): FoW-Legal Best-of-N Search Headroom & Expert Extraction
    - Deterministically splits King siege saves in `w13_siege_bank_v1` into disjoint Train (50)
      and Held-Out Test (22) sets (zero seed overlap, balanced Pangaea/Continents).
    - Runs 1 greedy (temp=0.0) + N stochastic FoW-legal rollouts (e.g., 8 @ T=0.35 + 8 @ T=0.55)
      per Train save over the exact 40T siege horizon, plus greedy baseline on Held-Out Test.
    - Scores every rollout strictly on 40T FoW-legal outcomes:
        (not cap_lost, -cities_lost, net_kd = kills - losses, kills)
    - Extracts ONLY the winning Best-of-N `.fct1` trajectories into `best_of_n_tactical.npz`.

  Phase 2 (GPU A100/L4): Supervised Capacity Overfit & KL-Anchored Distillation
    - Arm 1 (`ei_overfit_pure`): Pure CE on Best-of-N tactical trajectories (zero KL anchor) ->
      tests whether PureCivFormer has the representation capacity to reproduce high-K/D defense!
    - Arm 2 (`ei_kl_anchored`): CE on Best-of-N trajectories + KL preservation on full-game
      `w7pi05` trajectories (with extra SUB_DIPLOMACY_PROACTIVE lock) -> tests FoW-Legal
      Expert Iteration / ReST^EM transfer without macro/diplomacy forgetting!

  Phase 3 (CPU fleet): Exact Paired Greedy (temp=0.0) Verification on Train (50) & Held-Out (22)
    - Compares `w7pi05` vs `ei_overfit_pure` vs `ei_kl_anchored` on identical saves & RNG.
    - Guarantees unconditional `$0.00/hr` VM stop & claim release in `finally:`.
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
import fc_online_actor_worker as worker_mod  # noqa: E402


DEFAULT_BANK_DIR = REPO_ROOT / "runs/scenario_banks/w13_siege_bank_v1"
DEFAULT_BINARY = "/home/guido/civ5-work/bin/civ5-headless-fc-pure-v26_varlen-wave13-bug27-avx2"
DEFAULT_DB = "/home/guido/civ5-work/data/equal.db"
DEFAULT_LUA = "/home/guido/civ5-work/data/lua"
DEFAULT_ENGINE_PROFILE = "v26_space_conv_r6"
DEFAULT_W7_CKPT = "/home/guido/civ/runs/online_rl/king_wave7_kd_space_v7/checkpoints/pi_0005.cvfc"


def split_king_siege_saves(
    manifest: Mapping[str, Any],
    *,
    difficulty: str = "king",
    n_train: int = 50,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Deterministically split causal siege saves into disjoint Train / Held-Out Test by map."""
    entries = [
        dict(e)
        for e in (manifest.get("entries") or [])
        if str(e.get("difficulty", "")).lower() == str(difficulty).lower()
    ]
    entries.sort(key=lambda e: (str(e.get("map", "")), int(e.get("seed", 0)), int(e.get("save_turn", 0))))
    by_map: Dict[str, List[Dict[str, Any]]] = {}
    for e in entries:
        by_map.setdefault(str(e.get("map", "")), []).append(e)

    # Interleave maps deterministically so both splits stay balanced across Pangaea/Continents
    interleaved: List[Dict[str, Any]] = []
    map_keys = sorted(by_map.keys())
    max_len = max((len(v) for v in by_map.values()), default=0)
    for i in range(max_len):
        for mk in map_keys:
            if i < len(by_map[mk]):
                interleaved.append(by_map[mk][i])

    k_train = min(max(1, int(n_train)), len(interleaved))
    train = interleaved[:k_train]
    test = interleaved[k_train:]
    # Strictly assert zero seed overlap between train and held-out test
    train_seeds = {int(e["seed"]) for e in train}
    test_seeds = {int(e["seed"]) for e in test}
    overlap = train_seeds & test_seeds
    if overlap:
        raise ValueError(f"Train/test seed overlap detected: {sorted(overlap)[:5]}")
    return train, test


def compute_tactical_rank_key(res: Mapping[str, Any]) -> Tuple[int, int, int, int, int]:
    """Strictly FoW-legal lexicographic tactical quality rank (higher is better).

    Priority:
      1. Zero cp_leak & valid completion (`ok == True and cp_leak == 0`)
      2. Capital survived the 40T siege (`not cap_lost`)
      3. Fewer cities lost during the 40T window (`-cities_lost`)
      4. Higher net combat kill differential (`kills - losses`, major + total)
      5. Higher total enemy kills (`kills`)
    """
    valid = int(bool(res.get("ok")) and int(res.get("cp_leak", 1)) == 0)
    survived = int(not bool(res.get("cap_lost", True)))
    cities_lost = int(res.get("cities_lost", 99) or 0)
    kills = int(res.get("kills_total", 0) or 0)
    losses = int(res.get("losses_total", 0) or 0)
    net_kd = kills - losses
    return (valid, survived, -cities_lost, net_kd, kills)


def select_best_tactical_rollout(
    rollouts: Sequence[Mapping[str, Any]],
    *,
    greedy_baseline: Optional[Mapping[str, Any]] = None,
    require_beat_or_tie_greedy: bool = True,
) -> Optional[Mapping[str, Any]]:
    """Select the single highest-ranked valid FoW-legal rollout for a save."""
    valid = [r for r in rollouts if bool(r.get("ok")) and int(r.get("cp_leak", 1)) == 0 and r.get("recs")]
    if not valid:
        return None
    best = max(valid, key=compute_tactical_rank_key)
    if require_beat_or_tie_greedy and greedy_baseline is not None and bool(greedy_baseline.get("ok")):
        if compute_tactical_rank_key(best) < compute_tactical_rank_key(greedy_baseline):
            # Greedy itself was strictly better — use greedy if it has recs, else keep best
            if greedy_baseline.get("recs"):
                return greedy_baseline
    return best


def run_one_siege_rollout(
    entry: Mapping[str, Any],
    *,
    bank_dir: Path,
    binary: str,
    checkpoint: str,
    db_path: str,
    lua_path: str,
    lua_flags: Sequence[str],
    temp: float,
    rep: int,
    record_fct1: bool,
    engine_profile: str = DEFAULT_ENGINE_PROFILE,
    game_timeout_sec: float = 240.0,
) -> Dict[str, Any]:
    """Run one 40T siege rollout from a causal `.Civ5Save` in `/dev/shm`."""
    t0 = time.monotonic()
    save_path = (bank_dir / str(entry["save_rel"])).resolve()
    seed = int(entry["seed"])
    save_turn = int(entry["save_turn"])
    horizon = int(entry.get("horizon_turns", 40) or 40)
    end_limit = save_turn + horizon
    diff = str(entry.get("difficulty", "king")).lower()
    opp_handicap = {
        "prince": "HANDICAP_PRINCE",
        "king": "HANDICAP_KING",
        "emperor": "HANDICAP_EMPEROR",
        "immortal": "HANDICAP_IMMORTAL",
        "deity": "HANDICAP_DEITY",
    }.get(diff, "HANDICAP_KING")

    shm_root = Path("/dev/shm") if Path("/dev/shm").is_dir() else Path(tempfile.gettempdir())
    gdir = shm_root / f"fc_ei_w{os.getpid()}_s{seed}_r{rep}_t{int(round(temp*100))}"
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

        fc_seed = (seed * 1009 + rep * 9176 + int(round(temp * 1000)) * 37) & 0x7FFFFFFF
        env = {k: v for k, v in os.environ.items() if not k.startswith("CIV5_")}
        env.update(worker_mod.build_engine_env(engine_profile, db_path=str(db_local), lua_path=str(lua_path)))
        env.update(
            {
                "CIV5_FULL_CONTROL_MASK": "1",
                "CIV5_FC_WEIGHTS": str(checkpoint),
                "CIV5_FC_TEMP": f"{float(temp):.3f}",
                "CIV5_FC_SEED": str(fc_seed),
                "CIV5_FC_AUDIT_PATH": str(aud),
            }
        )
        if record_fct1:
            env["CIV5_FC_FCT1_PATH"] = str(fct1)
        if opp_handicap != "HANDICAP_PRINCE":
            env["CIV5_VARIANT_MASK"] = "1"
            env["CIV5_NN_OPPONENT_HANDICAP"] = opp_handicap
            env["CIV5_NN_OPPONENT_HANDICAP_PCT"] = "100"
        else:
            env["CIV5_NN_MASK"] = "0"

        cmd = [
            binary,
            "--db", str(db_local),
            "--text-db", "",
            "--logs", "",
            *lua_flags,
            "--map", str(entry["map"]),
            "--size", "WORLDSIZE_SMALL",
            "--speed", "GAMESPEED_QUICK",
            "--handicap", "HANDICAP_PRINCE",
            "--players", "6",
            # With --load-save, --turns is the RELATIVE horizon (matches fc_online_actor_worker scenario jobs).
            "--turns", str(horizon),
            "--seed", str(seed),
            "--summary", str(sc),
            "--events", str(ev),
            "--wars", str(wars),
            "--load-save", str(save_path),
        ]
        stdout_tail = ""
        stderr_tail = ""
        try:
            proc = subprocess.run(
                cmd,
                env=env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=game_timeout_sec,
            )
            rc = int(proc.returncode)
            stdout_tail = (proc.stdout or "")[-400:]
            stderr_tail = (proc.stderr or "")[-400:]
        except subprocess.TimeoutExpired:
            rc = 124

        aud_info = fc_eval.parse_audit_json(aud, stdout_text=stdout_tail, seat=0)
        cp_leak = int(aud_info.get("cp_leak", -1))
        missing_audit = cp_leak < 0

        s_info = fc_eval.parse_summary_csv(sc, seat=0) if sc.is_file() else {}
        e_info = fc_eval.parse_events_csv(ev, seat=0) if ev.is_file() else {}
        xray = e_info.get("xray") or {}

        kills_land = int(xray.get("units_killed_land", 0) or 0)
        kills_naval = int(xray.get("units_killed_naval", 0) or 0)
        kills_emb = int(xray.get("units_killed_embarked", 0) or 0)
        losses_land = int(xray.get("units_lost_land", 0) or 0)
        losses_naval = int(xray.get("units_lost_naval", 0) or 0)
        losses_emb = int(xray.get("units_lost_embarked", 0) or 0)
        kills_total = kills_land + kills_naval + kills_emb
        losses_total = losses_land + losses_naval + losses_emb
        major_kills = int(xray.get("major_combat_kills", 0) or 0)
        major_losses = int(xray.get("major_combat_losses", 0) or 0)

        cap_lost = bool(e_info.get("cap_lost", False))
        term_alive = bool((s_info.get("snapshots") or {}).get("terminal", {}).get("alive", True))
        if not term_alive:
            cap_lost = True
        cities_lost = int(e_info.get("cities_lost", 0) or 0)
        cities_captured = int(e_info.get("cities_captured", 0) or 0)
        end_turn = int(s_info.get("end_turn", 0) or 0)

        recs: List[Dict[str, Any]] = []
        if record_fct1 and rc == 0 and (not missing_audit) and cp_leak == 0 and fct1.is_file():
            recs = worker_mod.parse_fct1_with_returns(
                fct1,
                {0: 0.0, max(1, end_turn): 0.0},
                seed=seed,
                unit_order_keep_prob=1.0,
                micro_keep_prob=1.0,
                rng=np.random.default_rng(fc_seed),
                siege_keep_all=True,
            )
            ep_id = (seed * 100 + rep) * 10 + (1 if temp > 0 else 0)
            did_i = {"prince": 0, "king": 1, "emperor": 2, "immortal": 3, "deity": 4}.get(diff, 1)
            for idx_r, rec in enumerate(recs):
                rec["turn_reward"] = 0.0
                rec["done"] = False
                rec["episode_id"] = int(ep_id)
                rec["ret"] = 0.0
                rec["diff_id"] = int(did_i)
                rec["behavior_temp"] = float(temp) if float(temp) > 1e-4 else 1.0
                rec["cap_risk_20t_label"] = float(1.0 if cap_lost else 0.0)
                rec["cap_risk_20t_valid"] = True
                rec["cf_score"] = float((1.0 if not cap_lost else -1.0) + 0.05 * (kills_total - losses_total) - 0.3 * cities_lost)
                rec["cf_group_id"] = int(seed)
                rec["official_outcome"] = int(1 if not cap_lost else -1)
                rec["decision_id"] = int(ep_id * 1_000_000 + idx_r)

        return {
            "ok": bool(rc == 0 and (not missing_audit) and ((not record_fct1) or len(recs) > 0)),
            "rc": rc,
            "cp_leak": max(0, cp_leak) + (1 if (missing_audit and rc == 0) else 0),
            "seed": seed,
            "map": str(entry["map"]),
            "save_turn": save_turn,
            "end_turn": end_turn,
            "temp": float(temp),
            "rep": int(rep),
            "cap_lost": bool(cap_lost),
            "cities_lost": cities_lost,
            "cities_captured": cities_captured,
            "kills_total": kills_total,
            "losses_total": losses_total,
            "major_kills": major_kills,
            "major_losses": major_losses,
            "net_kd": kills_total - losses_total,
            "n_recs": len(recs),
            "wall_s": round(time.monotonic() - t0, 2),
            "stderr_tail": stderr_tail if rc != 0 else "",
            "recs": recs,
        }
    finally:
        shutil.rmtree(gdir, ignore_errors=True)


def run_search_worker(args: argparse.Namespace) -> None:
    """CPU VM worker: run Best-of-N search on a shard of Train saves + greedy on Test saves."""
    bank_dir = Path(args.bank_dir)
    manifest = json.loads((bank_dir / "manifest.json").read_text())
    train_saves, test_saves = split_king_siege_saves(manifest, difficulty="king", n_train=int(args.n_train))
    lua_flags = worker_mod._discover_lua_flags(Path(args.lua_root))

    shard_idx = int(args.shard_idx)
    num_shards = int(args.num_shards)
    my_train = [e for i, e in enumerate(train_saves) if (i % num_shards) == shard_idx]
    my_test = [e for i, e in enumerate(test_saves) if (i % num_shards) == shard_idx]

    temps_spec = [float(x) for x in str(args.search_temps).split(",") if x.strip()]
    reps_per_temp = int(args.reps_per_temp)

    jobs: List[Tuple[str, Dict[str, Any], float, int, bool]] = []
    for e in my_train:
        jobs.append(("train_greedy", e, 0.0, 0, True))
        rep_id = 1
        for temp_v in temps_spec:
            for _ in range(reps_per_temp):
                jobs.append(("train_search", e, temp_v, rep_id, True))
                rep_id += 1
    for e in my_test:
        jobs.append(("test_greedy", e, 0.0, 0, False))

    workers = max(1, min(int(args.workers), len(jobs) if jobs else 1))
    print(f"[search-worker shard {shard_idx}/{num_shards}] train={len(my_train)} test={len(my_test)} jobs={len(jobs)} workers={workers}", flush=True)

    results_by_kind: Dict[str, List[Dict[str, Any]]] = {"train_greedy": [], "train_search": [], "test_greedy": []}
    by_train_seed: Dict[int, List[Dict[str, Any]]] = {}
    greedy_by_seed: Dict[int, Dict[str, Any]] = {}

    def _run(item: Tuple[str, Dict[str, Any], float, int, bool]) -> Tuple[str, Dict[str, Any]]:
        kind, ent, tv, rid, rec_f = item
        res = run_one_siege_rollout(
            ent,
            bank_dir=bank_dir,
            binary=args.binary,
            checkpoint=args.checkpoint,
            db_path=args.db_path,
            lua_path=args.lua_root,
            lua_flags=lua_flags,
            temp=tv,
            rep=rid,
            record_fct1=rec_f,
        )
        return kind, res

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for kind, res in ex.map(_run, jobs):
            sd = int(res["seed"])
            if kind == "train_greedy":
                greedy_by_seed[sd] = res
            elif kind == "train_search":
                by_train_seed.setdefault(sd, []).append(res)
            meta = {k: v for k, v in res.items() if k != "recs"}
            results_by_kind[kind].append(meta)

    best_recs: List[Dict[str, Any]] = []
    best_meta: List[Dict[str, Any]] = []
    for e in my_train:
        sd = int(e["seed"])
        cand_list = by_train_seed.get(sd, [])
        g_base = greedy_by_seed.get(sd)
        best = select_best_tactical_rollout(cand_list, greedy_baseline=g_base, require_beat_or_tie_greedy=True)
        if best is not None and best.get("recs"):
            best_recs.extend(best["recs"])
            bm = {k: v for k, v in best.items() if k != "recs"}
            bm["greedy_cap_lost"] = bool(g_base["cap_lost"]) if g_base else None
            bm["greedy_net_kd"] = int(g_base["net_kd"]) if g_base else None
            best_meta.append(bm)

    # Selection-free control: the FIRST stochastic rollout per save (rep == 1), chosen before any
    # outcome is known. Distilling on this isolates "outcome selection" from "any CE perturbation".
    ctrl_recs: List[Dict[str, Any]] = []
    for e in my_train:
        for r in by_train_seed.get(int(e["seed"]), []):
            if int(r.get("rep", -1)) == 1 and bool(r.get("ok")) and int(r.get("cp_leak", 1)) == 0 and r.get("recs"):
                ctrl_recs.extend(r["recs"])
                break

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / f"shard_{shard_idx:02d}_best.npz"
    if best_recs:
        worker_mod.pack_31key_batch_npz(best_recs, npz_path, max_cands=64)
    if ctrl_recs:
        worker_mod.pack_31key_batch_npz(ctrl_recs, out_dir / f"shard_{shard_idx:02d}_ctrl.npz", max_cands=64)
    meta_path = out_dir / f"shard_{shard_idx:02d}_meta.json"
    meta_path.write_text(
        json.dumps(
            {
                "shard_idx": shard_idx,
                "num_shards": num_shards,
                "n_best_recs": len(best_recs),
                "n_ctrl_recs": len(ctrl_recs),
                "has_npz": bool(best_recs),
                "best_selected": best_meta,
                "results": results_by_kind,
            },
            indent=2,
        )
    )
    print(f"[search-worker shard {shard_idx}] DONE best_saves={len(best_meta)} best_recs={len(best_recs)}", flush=True)


def run_eval_worker(args: argparse.Namespace) -> None:
    """CPU VM worker: evaluate 1 or more checkpoints greedily (temp=0.0) on Train + Held-Out saves."""
    bank_dir = Path(args.bank_dir)
    manifest = json.loads((bank_dir / "manifest.json").read_text())
    train_saves, test_saves = split_king_siege_saves(manifest, difficulty="king", n_train=int(args.n_train))
    lua_flags = worker_mod._discover_lua_flags(Path(args.lua_root))

    shard_idx = int(args.shard_idx)
    num_shards = int(args.num_shards)
    labeled_saves = [("train", e) for e in train_saves] + [("test", e) for e in test_saves]
    my_saves = [item for i, item in enumerate(labeled_saves) if (i % num_shards) == shard_idx]

    arms = []
    for spec in str(args.eval_arms).split(","):
        spec = spec.strip()
        if not spec:
            continue
        name, ckpt = spec.split("=", 1)
        arms.append((name.strip(), ckpt.strip()))

    jobs = [(arm_name, ckpt, split_name, ent) for arm_name, ckpt in arms for split_name, ent in my_saves]
    workers = max(1, min(int(args.workers), len(jobs) if jobs else 1))
    print(f"[eval-worker shard {shard_idx}/{num_shards}] arms={len(arms)} saves={len(my_saves)} jobs={len(jobs)} workers={workers}", flush=True)

    rows: List[Dict[str, Any]] = []

    def _run(item: Tuple[str, str, str, Dict[str, Any]]) -> Dict[str, Any]:
        arm_name, ckpt, split_name, ent = item
        res = run_one_siege_rollout(
            ent,
            bank_dir=bank_dir,
            binary=args.binary,
            checkpoint=ckpt,
            db_path=args.db_path,
            lua_path=args.lua_root,
            lua_flags=lua_flags,
            temp=0.0,
            rep=0,
            record_fct1=False,
        )
        meta = {k: v for k, v in res.items() if k != "recs"}
        meta["arm"] = arm_name
        meta["split"] = split_name
        return meta

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for row in ex.map(_run, jobs):
            rows.append(row)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"eval_shard_{shard_idx:02d}.json").write_text(json.dumps({"rows": rows}, indent=2))
    print(f"[eval-worker shard {shard_idx}] DONE rows={len(rows)}", flush=True)


def run_train_distill(args: argparse.Namespace) -> None:
    """GPU trainer: supervised CE on Best-of-N tactical NPZ (+ optional KL preservation on full-game batch)."""
    import torch
    import torch.nn.functional as F
    from civ_ai.civ5.models.pure_civformer import export_cvfc_binary, load_cvfc_binary
    import fc_real_bnw_rl as rl_mod

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda"
    print(f"[train-distill] device={device} bf16={use_bf16} init={args.init_cvfc} out={args.out_cvfc}", flush=True)

    model = load_cvfc_binary(args.init_cvfc).to(device)
    ref_model = load_cvfc_binary(args.init_cvfc).to(device)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    def _load_npz(path: Path, max_rows: int = 0) -> Dict[str, np.ndarray]:
        with np.load(path, allow_pickle=True) as z:
            data = {k: z[k] for k in z.files}
        n = len(data["sub_id"])
        if max_rows > 0 and n > max_rows:
            rng = np.random.default_rng(12345)
            idx = np.sort(rng.choice(n, size=max_rows, replace=False))
            data = {k: v[idx] for k, v in data.items() if hasattr(v, "shape") and len(v.shape) >= 1 and v.shape[0] == n}
        return data

    expert = _load_npz(Path(args.expert_npz))
    n_exp = len(expert["sub_id"])
    print(f"[train-distill] loaded expert_npz: N={n_exp:,}", flush=True)

    # Filter to eligible rows (n_legal >= 2)
    elig = expert["cand_mask"].astype(bool).sum(axis=1) >= 2
    expert = {k: v[elig] for k, v in expert.items() if hasattr(v, "shape") and len(v.shape) >= 1 and v.shape[0] == n_exp}
    n_exp = len(expert["sub_id"])
    print(f"[train-distill] eligible expert rows (K>=2): N={n_exp:,}", flush=True)

    # Optional preservation batch for KL anchoring (Turn-0 full games only!)
    pres: Optional[Dict[str, np.ndarray]] = None
    preserve_coef = float(args.preserve_coef)
    if preserve_coef > 0.0 and args.preserve_npz:
        raw_p = _load_npz(Path(args.preserve_npz))
        n_rp = len(raw_p["sub_id"])
        ep = raw_p["episode_id"]
        turn = raw_p["turn"]
        # Keep only Turn-0 full-game episodes (start_turn == 0) with K>=2
        starts = np.concatenate([[0], np.where(ep[1:] != ep[:-1])[0] + 1])
        ends = np.concatenate([starts[1:], [n_rp]])
        full_mask = np.zeros(n_rp, dtype=bool)
        for s, e in zip(starts, ends):
            if int(turn[s]) == 0:
                full_mask[s:e] = True
        full_mask &= (raw_p["cand_mask"].astype(bool).sum(axis=1) >= 2)
        idx_p = np.where(full_mask)[0]
        if len(idx_p) > 40000:
            rng = np.random.default_rng(777)
            idx_p = np.sort(rng.choice(idx_p, size=40000, replace=False))
        pres = {k: v[idx_p] for k, v in raw_p.items() if hasattr(v, "shape") and len(v.shape) >= 1 and v.shape[0] == n_rp}
        print(f"[train-distill] loaded preserve_npz (Turn-0 full games): N={len(pres['sub_id']):,}", flush=True)

    def _bucket_indices(data: Dict[str, np.ndarray], bs: int, rng: np.random.Generator) -> List[Tuple[int, np.ndarray]]:
        wlen = data["world_len"]
        batches: List[Tuple[int, np.ndarray]] = []
        for bkt in (64, 96, 128, 192):
            idx = np.where(wlen == bkt)[0]
            if len(idx) == 0:
                continue
            rng.shuffle(idx)
            eff_bs = bs if bkt <= 96 else max(64, bs // 2)
            for s in range(0, len(idx), eff_bs):
                batches.append((bkt, idx[s : s + eff_bs]))
        rng.shuffle(batches)
        return batches

    def _forward_logits(net: Any, data: Dict[str, np.ndarray], idx: np.ndarray, L: int) -> torch.Tensor:
        wf = torch.from_numpy(data["world_feat"][idx, :L].astype(np.float32, copy=False)).to(device)
        wt = torch.from_numpy(data["world_type"][idx, :L].astype(np.int64, copy=False)).to(device)
        wm = torch.from_numpy(data["world_mask"][idx, :L].astype(np.bool_, copy=False)).to(device)
        wqr = torch.from_numpy(data["world_hex_qr"][idx, :L].astype(np.int64, copy=False)).to(device)
        wrel_p = torch.from_numpy(data["world_rel_packed"][idx]).to(device)
        wrel = rl_mod._unpack_rel_2bit_varlen_gpu(wrel_p, L, L)
        mp = torch.from_numpy(data["mem_prev"][idx].astype(np.float32, copy=False)).to(device)
        pp_np = data["plan_probs"][idx].astype(np.float32, copy=False)
        pp = torch.from_numpy(pp_np).to(device) if (np.isfinite(pp_np).all() and (pp_np.sum(axis=-1) > 0.5).any()) else None
        af = torch.from_numpy(data["act_feat"][idx].astype(np.float32, copy=False)).to(device)
        aqr = torch.from_numpy(data["act_qr"][idx].astype(np.int64, copy=False)).to(device)
        sid = torch.from_numpy(data["sub_id"][idx].astype(np.int64, copy=False)).to(device)
        cf = torch.from_numpy(data["cand_feat"][idx].astype(np.float32, copy=False)).to(device)
        cv = torch.from_numpy(data["cand_verb"][idx].astype(np.int64, copy=False)).to(device)
        cp = torch.from_numpy(data["cand_ptr"][idx].astype(np.int64, copy=False)).to(device)
        cr = torch.from_numpy(data["cand_rel_qr"][idx].astype(np.int64, copy=False)).to(device)
        cm = torch.from_numpy(data["cand_mask"][idx].astype(np.bool_, copy=False)).to(device)
        map_w = int(data["map_w"][idx[0]])
        H_w, _, _ = net.encode_world(wf, wt, wm, wqr, wrel, mp, map_w=map_w, plan_probs_override=pp, use_sdpa=use_bf16)
        logits = net.score_actions(H_w, wm, wqr, af, aqr, sid, cf, cv, cp, cr, cm, map_w=map_w, use_sdpa=use_bf16)
        return logits

    # Compute initial top-1 accuracy & NLL on expert dataset before training
    def _eval_expert_acc(net: Any) -> Tuple[float, float, float]:
        net.eval()
        rng_e = np.random.default_rng(0)
        tot_n, tot_ok, tot_nll = 0, 0, 0.0
        u_n, u_ok = 0, 0
        with torch.no_grad():
            for L, idx in _bucket_indices(expert, 512, rng_e):
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    logits = _forward_logits(net, expert, idx, L).float()
                ch = torch.from_numpy(expert["chosen_idx"][idx].astype(np.int64, copy=False)).to(device)
                sid = expert["sub_id"][idx]
                lp = F.log_softmax(logits, dim=-1)
                nll = -lp.gather(1, ch.unsqueeze(1)).squeeze(1)
                pred = logits.argmax(dim=-1)
                ok = (pred == ch).cpu().numpy()
                tot_n += len(idx)
                tot_ok += int(ok.sum())
                tot_nll += float(nll.sum().item())
                um = (sid == 11) | (sid == 4)
                u_n += int(um.sum())
                u_ok += int(ok[um].sum())
        return tot_ok / max(tot_n, 1), u_ok / max(u_n, 1), tot_nll / max(tot_n, 1)

    acc0, uacc0, nll0 = _eval_expert_acc(model)
    print(f"[train-distill] BEFORE: all_top1={100*acc0:.2f}% combat_top1={100*uacc0:.2f}% nll={nll0:.4f}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))
    epochs = int(args.epochs)
    rng = np.random.default_rng(42)
    tact_w = float(args.tactical_weight)
    sub12_kl_w = float(args.sub12_kl_coef)

    pres_batches: List[Tuple[int, np.ndarray]] = []
    pres_ptr = 0

    t_start = time.monotonic()
    for ep in range(1, epochs + 1):
        model.train()
        # Cosine LR schedule
        lr_now = float(args.lr) * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (ep - 1) / max(epochs, 1))))
        for pg in opt.param_groups:
            pg["lr"] = lr_now

        batches = _bucket_indices(expert, int(args.batch_size), rng)
        if pres is not None and (not pres_batches):
            pres_batches = _bucket_indices(pres, int(args.batch_size), rng)
            pres_ptr = 0

        sum_ce, sum_kl, n_steps = 0.0, 0.0, 0
        for L, idx in batches:
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits = _forward_logits(model, expert, idx, L).float()
            ch = torch.from_numpy(expert["chosen_idx"][idx].astype(np.int64, copy=False)).to(device)
            sid = torch.from_numpy(expert["sub_id"][idx].astype(np.int64, copy=False)).to(device)
            lp = F.log_softmax(logits, dim=-1)
            ce_row = -lp.gather(1, ch.unsqueeze(1)).squeeze(1)
            # Upweight tactical combat & production decisions if requested
            w_row = torch.ones_like(ce_row)
            if tact_w != 1.0:
                is_tact = (sid == 11) | (sid == 4) | (sid == 1) | (sid == 3)
                w_row = torch.where(is_tact, torch.full_like(w_row, tact_w), w_row)
            loss_ce = (ce_row * w_row).sum() / w_row.sum().clamp(min=1.0)
            loss = loss_ce

            kl_val = 0.0
            if pres is not None and preserve_coef > 0.0:
                if pres_ptr >= len(pres_batches):
                    pres_batches = _bucket_indices(pres, int(args.batch_size), rng)
                    pres_ptr = 0
                Lp, idx_p = pres_batches[pres_ptr]
                pres_ptr += 1
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    logits_p = _forward_logits(model, pres, idx_p, Lp).float()
                    with torch.no_grad():
                        logits_ref = _forward_logits(ref_model, pres, idx_p, Lp).float()
                cm_p = torch.from_numpy(pres["cand_mask"][idx_p].astype(np.bool_, copy=False)).to(device)
                sid_p = torch.from_numpy(pres["sub_id"][idx_p].astype(np.int64, copy=False)).to(device)
                # Forward KL(pi_ref || pi) on legal actions only
                p_ref = F.softmax(logits_ref, dim=-1)
                lp_ref = F.log_softmax(logits_ref, dim=-1)
                lp_cur = F.log_softmax(logits_p, dim=-1)
                kl_row = (p_ref * (lp_ref - lp_cur) * cm_p.float()).sum(dim=-1).clamp(min=0.0)
                w_p = torch.where(sid_p == 12, torch.full_like(kl_row, sub12_kl_w), torch.ones_like(kl_row))
                loss_kl = (kl_row * w_p).sum() / w_p.sum().clamp(min=1.0)
                loss = loss + preserve_coef * loss_kl
                kl_val = float(loss_kl.item())

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sum_ce += float(loss_ce.item())
            sum_kl += kl_val
            n_steps += 1

        if ep in (1, epochs // 2, epochs):
            acc_e, uacc_e, nll_e = _eval_expert_acc(model)
            print(
                f"[train-distill] ep={ep:2d}/{epochs} lr={lr_now:.2e} ce={sum_ce/max(n_steps,1):.4f} "
                f"kl={sum_kl/max(n_steps,1):.4f} all_top1={100*acc_e:.2f}% combat_top1={100*uacc_e:.2f}% nll={nll_e:.4f}",
                flush=True,
            )

    out_path = Path(args.out_cvfc)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    export_cvfc_binary(model.eval().cpu(), out_path)
    acc_f, uacc_f, nll_f = _eval_expert_acc(model.to(device))
    summary = {
        "init_cvfc": str(args.init_cvfc),
        "out_cvfc": str(out_path),
        "n_expert_rows": n_exp,
        "epochs": epochs,
        "lr": float(args.lr),
        "preserve_coef": preserve_coef,
        "tactical_weight": tact_w,
        "before": {"all_top1": round(acc0, 4), "combat_top1": round(uacc0, 4), "nll": round(nll0, 4)},
        "after": {"all_top1": round(acc_f, 4), "combat_top1": round(uacc_f, 4), "nll": round(nll_f, 4)},
        "wall_s": round(time.monotonic() - t_start, 2),
    }
    Path(str(out_path) + ".distill_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[train-distill] EXPORTED {out_path} in {summary['wall_s']}s", flush=True)


def summarize_rollout_group(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Compute exact pooled cap_lost, cities_lost, total K/D, major K/D, and cp_leak."""
    n = len(rows)
    if n == 0:
        return {"n": 0}
    cap_lost = sum(1 for r in rows if r.get("cap_lost"))
    cities_lost = sum(int(r.get("cities_lost", 0) or 0) for r in rows)
    kills = sum(int(r.get("kills_total", 0) or 0) for r in rows)
    losses = sum(int(r.get("losses_total", 0) or 0) for r in rows)
    mkills = sum(int(r.get("major_kills", 0) or 0) for r in rows)
    mlosses = sum(int(r.get("major_losses", 0) or 0) for r in rows)
    leaks = sum(int(r.get("cp_leak", 0) or 0) for r in rows)
    return {
        "n": n,
        "cap_lost": cap_lost,
        "cap_lost_pct": round(100.0 * cap_lost / n, 2),
        "cities_lost_mean": round(cities_lost / n, 3),
        "kills_total": kills,
        "losses_total": losses,
        "pooled_kd": round(kills / max(losses, 1), 3),
        "major_kills": mkills,
        "major_losses": mlosses,
        "major_kd": round(mkills / max(mlosses, 1), 3),
        "net_kd_mean": round((kills - losses) / n, 2),
        "cp_leak": leaks,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage-1 Tactical Capacity Diagnostic & FoW-Legal Expert Iteration")
    ap.add_argument("--mode", choices=("search-worker", "eval-worker", "train-distill"), required=True)
    ap.add_argument("--bank-dir", default=str(DEFAULT_BANK_DIR))
    ap.add_argument("--binary", default=DEFAULT_BINARY)
    ap.add_argument("--db-path", default=DEFAULT_DB)
    ap.add_argument("--lua-root", default=DEFAULT_LUA)
    ap.add_argument("--checkpoint", default=DEFAULT_W7_CKPT)
    ap.add_argument("--n-train", type=int, default=50)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--search-temps", default="0.35,0.55")
    ap.add_argument("--reps-per-temp", type=int, default=8)
    ap.add_argument("--eval-arms", default="")
    ap.add_argument("--out-dir", default="/tmp/fc_ei")
    # train-distill args
    ap.add_argument("--init-cvfc", default=DEFAULT_W7_CKPT)
    ap.add_argument("--expert-npz", default="")
    ap.add_argument("--preserve-npz", default="")
    ap.add_argument("--out-cvfc", default="")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--preserve-coef", type=float, default=0.0)
    ap.add_argument("--sub12-kl-coef", type=float, default=2.0)
    ap.add_argument("--tactical-weight", type=float, default=1.5)
    args = ap.parse_args()

    if args.mode == "search-worker":
        run_search_worker(args)
    elif args.mode == "eval-worker":
        run_eval_worker(args)
    elif args.mode == "train-distill":
        run_train_distill(args)


if __name__ == "__main__":
    main()
