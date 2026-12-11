#!/usr/bin/env python3
"""P1 Disjoint-Train -30T Multi-Subsystem Rescued-Takeover Dataset Generator (Pinned Wave 13).

Strictly uses pinned Wave 13 binary (`6d7a0e5c88b5`) on disjoint train seeds (default 8700001..8700054):
  1. Part A: Runs `w7_greedy` full games to identify capital-loss turn `T_loss` (if any), and saves a
     faithful FCST snapshot at `max(15, T_loss - 30)` turns.
  2. Part B: Reloads each `-30T` snapshot under whole-seat built-in AI takeover (`CIV5_FULL_CONTROL_MASK=0`,
     `CIV5_FC_TEACHER_MASK=1`, `CIV5_FC_TEACHER_STRICT_MATCH=1`, `CIV5_FC_TEACHER_BIN_PATH=...`) for
     `50T` (`-30T -> +20T`), recording ALL 9 core engine subsystems into `.fct1`.
  3. Filters to **rescued** episodes (`rc == 0` and capital intact at end of 50T window), packs all
     multi-subsystem teacher decisions into 31-key `.npz` shards, and merges into `minus30t_rescue_train.npz`.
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
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "scripts"), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fc_eval  # noqa: E402
import fc_eval_fleet as fleet  # noqa: E402
import fc_h10_teacher_diagnostic as h10  # noqa: E402
import fc_online_actor_worker as worker_mod  # noqa: E402
import fc_p0_teacher_ceiling as p0  # noqa: E402
import fc_tactical_ei_diagnostic as ei  # noqa: E402


def run_seed_minus30t_record(
    *,
    seed: int,
    map_name: str,
    binary: str,
    db_path: str,
    lua_root: str,
    lua_flags: Sequence[str],
    checkpoint: str,
    lead_turns: int = 30,
    horizon_turns: int = 50,
    known_cap_loss_turn: Optional[int] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Run w7_greedy -> save at T_loss - 30 -> record built-in takeover for 50T if capital lost."""
    t0 = time.monotonic()
    root_tmp = Path("/dev/shm") if Path("/dev/shm").is_dir() else Path(tempfile.gettempdir())
    wdir = Path(tempfile.mkdtemp(prefix=f"m30_s{seed}_", dir=str(root_tmp)))
    try:
        # Step 1: Full-game w7_greedy baseline to find T_loss (or reuse known_cap_loss_turn)
        env1 = h10.build_arm_env(
            "w7_greedy",
            engine_profile=ei.DEFAULT_ENGINE_PROFILE,
            db_path=db_path,
            lua_path=lua_root,
            checkpoint=checkpoint,
            audit_path=str(wdir / "a1.json"),
            seed=seed,
            temp=0.0,
            rep=0,
            opp_handicap="HANDICAP_KING",
        )
        if known_cap_loss_turn is not None:
            cap_loss_turn = int(known_cap_loss_turn)
        else:
            r1 = p0.run_segment_rollout(
                env=env1,
                seed=seed,
                map_name=map_name,
                binary=binary,
                db_path=db_path,
                lua_flags=lua_flags,
                turns=300,
                load_save=None,
                save_turn=-1,
                save_out=None,
                timeout_sec=360.0,
            )
            cap_loss_turn = r1.get("cap_loss_turn")
            if not r1.get("ok") or cap_loss_turn is None or int(cap_loss_turn) < 25:
                return {
                    "seed": seed,
                    "map": map_name,
                    "stage": "no_loss",
                    "ok": bool(r1.get("ok")),
                    "cp_leak": int(r1.get("cp_leak", 0)),
                    "cap_lost_base": bool(r1.get("cap_lost", False)),
                    "cap_loss_turn": cap_loss_turn,
                    "rescued": False,
                    "n_recs": 0,
                    "wall_s": round(time.monotonic() - t0, 2),
                }, []

        snap_turn = max(15, int(cap_loss_turn) - int(lead_turns))
        snap_save = wdir / f"s{seed}_t{snap_turn}.Civ5Save"

        # Step 2: Replay w7_greedy to snap_turn and emit FCST save
        r2 = p0.run_segment_rollout(
            env=env1,
            seed=seed,
            map_name=map_name,
            binary=binary,
            db_path=db_path,
            lua_flags=lua_flags,
            turns=snap_turn + 1,
            load_save=None,
            save_turn=snap_turn,
            save_out=snap_save,
            timeout_sec=300.0,
        )
        if (not r2.get("ok")) or (not snap_save.is_file()):
            return {
                "seed": seed,
                "map": map_name,
                "stage": "snap_fail",
                "ok": False,
                "cap_loss_turn": int(cap_loss_turn),
                "snap_turn": snap_turn,
                "rescued": False,
                "n_recs": 0,
                "wall_s": round(time.monotonic() - t0, 2),
            }, []

        # Step 3: Load snapshot under built-in AI whole-seat takeover with TEACHER_MASK=1
        fct1_path = wdir / "teacher.fct1"
        db3 = wdir / "equal3.db"
        shutil.copyfile(db_path, db3)
        sc3, ev3, w3, aud3 = wdir / "s3.csv", wdir / "e3.csv", wdir / "w3.csv", wdir / "a3.json"
        env3 = h10.build_arm_env(
            "builtin_ai",
            engine_profile=ei.DEFAULT_ENGINE_PROFILE,
            db_path=str(db3),
            lua_path=lua_root,
            checkpoint=checkpoint,
            audit_path=str(aud3),
            seed=seed,
            temp=0.0,
            rep=0,
            opp_handicap="HANDICAP_KING",
            fct1_path=str(fct1_path),
        )
        env3["CIV5_FC_TEACHER_TAG"] = "minus30t_builtin_whole_seat"
        cmd3 = [
            binary,
            "--db", str(db3),
            "--text-db", "",
            "--logs", "",
            *lua_flags,
            "--map", str(map_name),
            "--size", "WORLDSIZE_SMALL",
            "--speed", "GAMESPEED_QUICK",
            "--handicap", "HANDICAP_PRINCE",
            "--players", "6",
            "--turns", str(int(horizon_turns)),
            "--seed", str(int(seed)),
            "--load-save", str(snap_save),
            "--summary", str(sc3),
            "--events", str(ev3),
            "--wars", str(w3),
        ]
        try:
            proc3 = subprocess.run(cmd3, env=env3, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=240.0)
            rc3 = int(proc3.returncode)
        except subprocess.TimeoutExpired:
            rc3 = 124

        s_info = fc_eval.parse_summary_csv(sc3, seat=0) if sc3.is_file() else {}
        e_info = fc_eval.parse_events_csv(ev3, seat=0) if ev3.is_file() else {}
        end_turn = int(s_info.get("end_turn", snap_turn + horizon_turns) or (snap_turn + horizon_turns))
        term_alive = bool((s_info.get("snapshots") or {}).get("terminal", {}).get("alive", True))
        cap_lost_after = bool(e_info.get("cap_lost", False) or (h10.first_capital_loss_turn(ev3, seat=0) is not None) or (not term_alive))
        rescued = bool(rc3 == 0 and (not cap_lost_after))

        recs: List[Dict[str, Any]] = []
        sub_counts: Dict[str, int] = {}
        if rescued and fct1_path.is_file() and fct1_path.stat().st_size > 0:
            raw_recs = worker_mod.parse_fct1_with_returns(
                fct1_path,
                {0: 0.0, max(1, end_turn): 0.0},
                seed=int(seed),
                unit_order_keep_prob=1.0,
                micro_keep_prob=1.0,
                rng=np.random.default_rng((int(seed) * 131 + 7) & 0x7FFFFFFF),
                siege_keep_all=True,
            )
            ep_id = int(seed) * 1000 + 30
            for idx_r, rec in enumerate(raw_recs):
                sid = str(int(rec.get("sub_id", -1)))
                sub_counts[sid] = sub_counts.get(sid, 0) + 1
                rec["turn_reward"] = 0.0
                rec["done"] = False
                rec["episode_id"] = ep_id
                rec["ret"] = 1.0
                rec["diff_id"] = 1  # king
                rec["behavior_temp"] = 1.0
                rec["cap_risk_20t_label"] = 0.0
                rec["cap_risk_20t_valid"] = True
                rec["cf_score"] = 1.0
                rec["cf_group_id"] = int(seed)
                rec["official_outcome"] = 1
                rec["decision_id"] = int(ep_id * 1_000_000 + idx_r)
                recs.append(rec)

        return {
            "seed": seed,
            "map": map_name,
            "stage": "done",
            "ok": bool(rc3 == 0),
            "rc3": rc3,
            "cap_loss_turn": int(cap_loss_turn),
            "snap_turn": snap_turn,
            "end_turn": end_turn,
            "rescued": rescued,
            "n_recs": len(recs),
            "sub_counts": sub_counts,
            "wall_s": round(time.monotonic() - t0, 2),
        }, recs
    finally:
        shutil.rmtree(wdir, ignore_errors=True)


def run_worker(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lua_flags = worker_mod._discover_lua_flags(Path(args.lua_root))
    if getattr(args, "known_losses_json", ""):
        known_list = json.loads(Path(args.known_losses_json).read_text())
        all_items: List[Tuple[int, str, Optional[int]]] = [
            (int(x["seed"]), str(x["map"]), int(x["cap_loss_turn"])) for x in known_list
        ]
    else:
        all_items = [
            (s, m, None) for s, m in p0.make_matched_king_seeds(int(args.seeds_per_map), seed_base=int(args.seed_base))
        ]
    si, n_sh = int(args.shard_idx), int(args.num_shards)
    my_seeds = [j for i, j in enumerate(all_items) if (i % n_sh) == si]
    print(f"[m30-data shard {si}/{n_sh}] seeds={len(my_seeds)} (known_mode={bool(args.known_losses_json)})", flush=True)

    meta_rows: List[Dict[str, Any]] = []
    all_recs: List[Dict[str, Any]] = []

    def _job(sm: Tuple[int, str, Optional[int]]) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        return run_seed_minus30t_record(
            seed=sm[0],
            map_name=sm[1],
            binary=args.binary,
            db_path=args.db_path,
            lua_root=args.lua_root,
            lua_flags=lua_flags,
            checkpoint=args.checkpoint,
            lead_turns=int(args.lead_turns),
            horizon_turns=int(args.horizon_turns),
            known_cap_loss_turn=sm[2],
        )

    if my_seeds:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(int(args.workers), len(my_seeds))) as ex:
            for meta, recs in ex.map(_job, my_seeds):
                meta_rows.append(meta)
                if recs:
                    all_recs.extend(recs)

    npz_path = out_dir / f"m30_shard_{si:02d}.npz"
    n_packed = 0
    if all_recs:
        pack_recs = []
        for r in all_recs:
            rcopy = dict(r)
            if abs(float(rcopy.get("old_logp", 0.0))) < 1e-9:
                rcopy["old_logp"] = float(-math.log(max(2, int(rcopy.get("k", 2)))))
            pack_recs.append(rcopy)
        worker_mod.pack_31key_batch_npz(pack_recs, npz_path, max_cands=64)
        n_packed = len(pack_recs)
    (out_dir / f"m30_shard_{si:02d}.json").write_text(
        json.dumps({"shard_idx": si, "n_seeds": len(my_seeds), "n_packed": n_packed, "rows": meta_rows}, indent=2)
    )
    print(f"[m30-data shard {si}] DONE rescued={sum(1 for r in meta_rows if r.get('rescued'))}/{len(meta_rows)} recs={n_packed}", flush=True)


def launch_fleet(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_id = f"p1_m30_data_{int(time.time())}"
    owner = f"fc_m30data:{os.getpid()}"
    claims_dir = fleet.DEFAULT_CLAIMS_DIR
    ckpt = Path(args.checkpoint).resolve()
    binary_local = Path(args.binary).resolve()
    assert ckpt.is_file(), f"Missing checkpoint: {ckpt}"
    assert binary_local.is_file(), f"Missing binary: {binary_local}"

    claimed: List[Tuple[str, str]] = []
    started: List[Tuple[str, str]] = []
    status: Dict[str, Any] = {"run_id": run_id, "state": "booting", "ts": time.time()}

    def _ws(state: str, **extra: Any) -> None:
        status.update(state=state, ts=time.time(), **extra)
        (out_dir / "launch_status.json").write_text(json.dumps(status, indent=2))

    _ws("booting")
    with fleet._termination_signal_guard("p1_m30_data"):
        try:
            _t, claimed, owner = fleet.select_and_claim_vms(
                vms=int(args.vms) + 4,
                use_claims=True,
                claims_dir=claims_dir,
                claim_owner=owner,
                claim_ttl_sec=3600.0,
                note="p1_minus30t_rescue_train_data",
            )
            started = list(claimed)
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(claimed) or 1) as ex:
                infos = list(
                    ex.map(
                        lambda nz: fleet._start_and_prepare_vm(
                            nz[0], nz[1], binary=str(binary_local), checkpoint=ckpt, champion=None, run_id=run_id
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
                started = fleet.without_released_vms(started, spare)
                claimed = fleet.without_released_vms(claimed, spare)
            if not usable:
                _ws("failed_no_vms")
                return 3

            n_sh = len(usable)
            _ws("running", vms=[i["name"] for i in usable], num_shards=n_sh)
            print(f"[m30-data] {n_sh} VMs usable: {[i['name'] for i in usable]}", flush=True)

            def _run_sh(si_info: Tuple[int, Dict[str, Any]]) -> Dict[str, Any]:
                si, info = si_info
                ip, rr = info["ip"], info["remote_root"]
                ssh = " ".join(fleet._ssh_base(ip)).replace("ssh -n", "ssh", 1)
                code_cmd = f"set -o pipefail; tar -C {REPO_ROOT} --exclude=__pycache__ -cf - scripts src | {ssh} 'tar -C {rr} -xf -'"
                subprocess.run(["bash", "-c", code_cmd], check=True, timeout=600)
                known_flag = ""
                if getattr(args, "known_losses_json", ""):
                    kp = Path(args.known_losses_json).resolve()
                    fleet._scp_to([kp], ip, f"{rr}/out")
                    known_flag = f"--known-losses-json {rr}/out/{kp.name} "
                remote_cmd = (
                    f"cd {rr} && PYTHONPATH={rr}/scripts:{rr}/src "
                    f"LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libmimalloc.so.2 "
                    f"python3 -u scripts/fc_p1_minus30t_dataset.py --mode worker "
                    f"--shard-idx {si} --num-shards {n_sh} --out-dir {rr}/out "
                    f"--binary {info['binary']} --checkpoint {rr}/weights/{ckpt.name} "
                    f"--db-path {fleet.DEFAULT_DB} --lua-root {fleet.DEFAULT_LUA} "
                    f"--seed-base {int(args.seed_base)} --seeds-per-map {int(args.seeds_per_map)} "
                    f"{known_flag}"
                    f"--lead-turns {int(args.lead_turns)} --horizon-turns {int(args.horizon_turns)} "
                    f"--workers {int(args.workers)}"
                )
                r = subprocess.run([*fleet._ssh_base(ip), remote_cmd], capture_output=True, text=True, timeout=2400)
                (out_dir / f"shard_{si:02d}.log").write_text((r.stdout or "") + "\n--- STDERR ---\n" + (r.stderr or ""))
                pulled_json, pulled_npz = False, False
                try:
                    fleet._scp_from(ip, f"{rr}/out/m30_shard_{si:02d}.json", out_dir / f"m30_shard_{si:02d}.json")
                    pulled_json = True
                except Exception as exc:
                    print(f"[m30-data] shard {si} json pull failed: {exc}", flush=True)
                try:
                    fleet._scp_from(ip, f"{rr}/out/m30_shard_{si:02d}.npz", out_dir / f"m30_shard_{si:02d}.npz")
                    pulled_npz = True
                except Exception:
                    pass
                return {"shard": si, "vm": info["name"], "rc": r.returncode, "pulled_json": pulled_json, "pulled_npz": pulled_npz}

            with concurrent.futures.ThreadPoolExecutor(max_workers=n_sh) as ex:
                sh_res = list(ex.map(_run_sh, list(enumerate(usable))))

            npz_files = sorted(out_dir.glob("m30_shard_*.npz"))
            merged_rows = 0
            merged_path = out_dir / "minus30t_rescue_train.npz"
            if npz_files:
                merged_rows = ei.merge_npz_files(npz_files, merged_path)
            all_meta: List[Dict[str, Any]] = []
            sub_totals: Dict[str, int] = {}
            for jf in sorted(out_dir.glob("m30_shard_*.json")):
                d = json.loads(jf.read_text())
                for row in d.get("rows") or []:
                    all_meta.append(row)
                    for sk, sv in (row.get("sub_counts") or {}).items():
                        sub_totals[sk] = sub_totals.get(sk, 0) + int(sv)
            summary = {
                "n_seeds": len(all_meta),
                "n_cap_losses": sum(1 for r in all_meta if r.get("cap_loss_turn") is not None),
                "n_rescued": sum(1 for r in all_meta if r.get("rescued")),
                "merged_rows": merged_rows,
                "merged_path": str(merged_path) if merged_rows > 0 else "",
                "sub_counts": dict(sorted(sub_totals.items(), key=lambda kv: int(kv[0]))),
                "shards": sh_res,
            }
            (out_dir / "m30_summary.json").write_text(json.dumps(summary, indent=2))
            _ws("done", merged_rows=merged_rows, n_rescued=summary["n_rescued"], shards=sh_res)
            print(json.dumps(summary, indent=2), flush=True)
            return 0 if all(s["rc"] == 0 and s["pulled_json"] for s in sh_res) else 1
        finally:
            td = {}
            if started:
                td["stop"] = fleet._stop_vms_checked(started)
            if claimed:
                td["release"] = fleet.release_vm_claims(claimed, claims_dir=claims_dir, owner=owner)
            (out_dir / "teardown.json").write_text(json.dumps(td, indent=2))


def main() -> int:
    ap = argparse.ArgumentParser(description="P1 Disjoint-Train -30T Multi-Subsystem Rescue Dataset Generator")
    ap.add_argument("--mode", choices=["worker", "launch"], default="launch")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--binary", default=str(REPO_ROOT / "runs/bin/civ5-headless-fc-pure-v26_varlen-wave13-bug27-avx2"))
    ap.add_argument("--checkpoint", default=ei.DEFAULT_W7_CKPT)
    ap.add_argument("--db-path", default=str(fleet.DEFAULT_DB))
    ap.add_argument("--lua-root", default=str(fleet.DEFAULT_LUA))
    ap.add_argument("--seed-base", type=int, default=8700001)
    ap.add_argument("--seeds-per-map", type=int, default=18)  # 54 disjoint train seeds
    ap.add_argument("--known-losses-json", default="")
    ap.add_argument("--lead-turns", type=int, default=30)
    ap.add_argument("--horizon-turns", type=int, default=50)
    ap.add_argument("--vms", type=int, default=16)
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    args = ap.parse_args()
    if args.mode == "worker":
        run_worker(args)
        return 0
    return launch_fleet(args)


if __name__ == "__main__":
    raise SystemExit(main())
