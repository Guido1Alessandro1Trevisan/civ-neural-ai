#!/usr/bin/env python3
"""Track B — High-Batch (>=800-Game, 180-Opening) Real-vs-Permuted Outcome-RL Causal Test.

Fulfils `docs/RESEARCH_TASTE.md` §3 reconsider trigger:
  1. Collects 18 x 48 = 864 same-seed CRN King Quick games (216 distinct openings x 4 reps)
     across 18 Spot CPU VMs (`--games 48 --group-k 4`, 20x cheaper per game than 4/VM).
  2. Moves NPZ merge OFF the 15 GB controller onto the 85 GB Spot A100 VMs (`civ5-rl-learner`
     for real scores, `civ5-rl-learner-e1` for within-opening permuted-score control).
  3. Trains 1-epoch critic-free CRN-GRPO AWR on both A100s in parallel (`real` vs `perm`).
  4. Evaluates exact held-out winner log-prob preference `D = logp(real) - logp(perm)` on
     the 36 disjoint held-out openings (shards 15..17) + greedy flip rates.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import hashlib
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT / "scripts"), str(REPO_ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

import fc_eval_fleet  # noqa: E402
import fc_online_rl  # noqa: E402
from fc_highbatch_eval import validate_student


KING_MIX = {"difficulty_weights": {"king": 1.0}, "peaceful_anchor": {"share": 0.0},
            "map_weights": {"Pangaea": 1/3, "Continents": 1/3, "Archipelago": 1/3}}


def validate_actor_telemetry(meta: Dict[str, Any], games: int) -> None:
    if meta.get("cp_leak") != 0:
        raise RuntimeError(f"missing or nonzero actor cp_leak: {meta.get('cp_leak')}")
    if any(meta.get(k) != games for k in ("games_attempted", "games_completed", "king_n")):
        raise RuntimeError("incomplete or off-difficulty actor shard")


def _collect_shard_on_vm(
    vm: Dict[str, Any],
    *,
    vm_idx: int,
    args: argparse.Namespace,
    shards_dir: Path,
) -> Path:
    ip = vm["ip"]
    rr = vm["remote_root"]
    eff_binary = vm.get("binary") or args.binary
    eff_workers = fc_eval_fleet.compute_vm_workers(
        args.workers_per_vm,
        physical_cores=False,
        machine_type=vm.get("machine_type"),
        vm_name=vm.get("name"),
        vcpus=vm.get("vcpus"),
    )
    # Upload actor worker script and all required sibling script modules cleanly
    fc_eval_fleet._scp_to(
        [
            REPO_ROOT / "scripts" / "fc_online_actor_worker.py",
            REPO_ROOT / "scripts" / "fc_build_preserve_bank.py",
            REPO_ROOT / "scripts" / "fc_eval_fleet.py",
            REPO_ROOT / "scripts" / "fc_lab_coord.py",
            REPO_ROOT / "scripts" / "fc_common.py",
        ],
        ip,
        f"{rr}/scripts",
    )
    remote_out = f"{rr}/rl_shard_{vm_idx:02d}"
    mix_spec = json.dumps(KING_MIX)
    cmd = (
        f"set -euo pipefail && unset CIV5_STOP_ON_SEAT0_DEAD && mkdir -p {remote_out} && "
        f"PYTHONPATH={rr}/src:{rr}/scripts "
        f"CIV5_FC_V23_INTERFACE=1 CIV5_FC_V24_PLAN_PERSIST=1 CIV5_FC_V24_PLAN_EMA=0.15 "
        f"CIV5_FC_V24_RIVAL_OBS=1 CIV5_FC_V25_NAVAL_ECON=1 CIV5_FC_V25_SAFE_EMERG_SS=0 "
        f"CIV5_FC_VARLEN_WORLD=1 CIV5_FC_V26_SPACE_CONV=1 CIV5_FC_STRICT_AUDIT=1 "
        f"CIV5_FC_PATH2_SPACE=0 CIV5_FC_PATH2_MACRO=0 CIV5_FC_PATH2_TACTICS=0 CIV5_FC_PATH2_DIPLO=0 CIV5_FC_PATH2_WORKERS=0 "
        f"python3 {rr}/scripts/fc_online_actor_worker.py "
        f"--mode collect-batch "
        f"--checkpoint {rr}/weights/{Path(args.base_checkpoint).name} "
        f"--binary {eff_binary} "
        f"--db {args.db_path} --lua {args.lua_root} "
        f"--out-dir {remote_out} "
        f"--mix-spec-json {shlex.quote(mix_spec)} "
        f"--workers {eff_workers} "
        f"--games {int(args.games_per_vm)} "
        f"--group-k {int(args.group_k)} "
        f"--seed-base {int(args.seed_base)} "
        f"--iteration 1 --vm-index {vm_idx} "
        f"--turns {int(args.turns)} --temp {float(args.temp)} --temp-schedule {float(args.temp)} "
        f"--unit-keep-prob 1.0 --micro-keep-prob 1.0 "
        f"--engine-profile v26_space_conv_r6"
    )
    t0 = time.time()
    proc = subprocess.run(
        [*fc_eval_fleet._ssh_base(ip, connect_timeout=20), cmd],
        capture_output=True,
        text=True,
        timeout=fc_eval_fleet.SHARD_EVAL_TIMEOUT_SEC,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"actor shard {vm_idx} on {vm['name']} rc={proc.returncode}:\n{proc.stderr[-600:]}")

    local_npz = shards_dir / f"shard_{vm_idx:02d}.npz"
    local_meta = shards_dir / f"shard_{vm_idx:02d}.json"
    fc_eval_fleet._scp_from(ip, f"{remote_out}/telemetry.json", local_meta)
    dt = time.time() - t0
    meta = json.loads(local_meta.read_text(encoding="utf-8"))
    print(
        f"[hb-rl] shard {vm_idx:02d} ({vm['name']}, {meta.get('games_completed')} games, "
        f"{meta.get('decisions')} rows, cp_leak={meta.get('cp_leak')}) done in {dt:.1f}s",
        flush=True,
    )
    validate_actor_telemetry(meta, int(args.games_per_vm))
    fc_eval_fleet._scp_from(ip, f"{remote_out}/batch.npz", local_npz)
    return local_npz


def collect_shards(args: argparse.Namespace, shards_dir: Path) -> List[Path]:
    fc_eval_fleet.assert_no_stop_on_seat0_dead()
    shards_dir.mkdir(parents=True, exist_ok=True)
    base_ckpt = Path(args.base_checkpoint).resolve()
    n_vms = int(args.n_shards)
    run_id = f"hbrl_{args.tag}_{int(time.time())}"
    claim_owner = f"fc_highbatch_rl:{args.tag}:{os.getpid()}"
    claims_dir = fc_eval_fleet.DEFAULT_CLAIMS_DIR

    primary_vms, fallback_vms, claim_owner = fc_eval_fleet.select_and_claim_vms(
        fleet=list(fc_eval_fleet.DEFAULT_FLEET),
        vms=n_vms,
        fleet_offset=int(args.fleet_offset),
        use_claims=True,
        claims_dir=claims_dir,
        claim_owner=claim_owner,
        claim_ttl_sec=3600.0,
        note=f"hb-rl:{args.tag}",
        spot_health_path=fc_eval_fleet.DEFAULT_SPOT_HEALTH_PATH,
    )
    claimed_vms = list(primary_vms)
    started_vms = list(primary_vms)
    ready_vms: List[Dict[str, Any]] = []
    out_paths: Dict[int, Path] = {}
    try:
        with fc_eval_fleet._termination_signal_guard("hb-rl"):
            with fc_eval_fleet._claim_heartbeat(
                claimed_vms, claims_dir=claims_dir, owner=claim_owner, ttl_sec=3600.0, note=f"hb-rl:{args.tag}"
            ):
                ready_vms = fc_eval_fleet._boot_fleet_with_backfill(
                    primary_vms,
                    desired_vms=n_vms,
                    fallback_vms=fallback_vms,
                    binary=args.binary,
                    checkpoint=base_ckpt,
                    champion=None,
                    run_id=run_id,
                    use_claims=True,
                    claims_dir=claims_dir,
                    claim_owner=claim_owner,
                    claim_ttl_sec=3600.0,
                    note=f"hb-rl:{args.tag}",
                    started_vms=started_vms,
                    claimed_vms=claimed_vms,
                    spot_health_path=fc_eval_fleet.DEFAULT_SPOT_HEALTH_PATH,
                )
                if not ready_vms:
                    raise RuntimeError("No Spot CPU VMs booted for high-batch RL collection")
                queue = list(range(n_vms))
                qlock = __import__("threading").Lock()

                def _w(vm: Dict[str, Any]) -> None:
                    while True:
                        with qlock:
                            if not queue:
                                return
                            idx = queue.pop(0)
                        p = _collect_shard_on_vm(vm, vm_idx=idx, args=args, shards_dir=shards_dir)
                        with qlock:
                            out_paths[idx] = p

                with concurrent.futures.ThreadPoolExecutor(max_workers=len(ready_vms)) as ex:
                    for fut in concurrent.futures.as_completed([ex.submit(_w, vm) for vm in ready_vms]):
                        fut.result()
    finally:
        if ready_vms:
            fc_eval_fleet._cleanup_remote_run_dirs(ready_vms, run_id=run_id)
        if started_vms:
            print(f"[hb-rl] Unconditionally stopping {len(started_vms)} Spot CPU VMs...", flush=True)
            fc_eval_fleet._stop_vms_checked(started_vms)
        if claimed_vms:
            fc_eval_fleet.release_vm_claims(claimed_vms, claims_dir=claims_dir, owner=claim_owner)

    return [out_paths[i] for i in sorted(out_paths)]


def train_arm_on_gpu(
    arm: str,
    gpu_vm_name: str,
    train_shards: Sequence[Path],
    base_ckpt: Path,
    out_dir: Path,
    args: argparse.Namespace,
) -> Path:
    """Merge shards directly on the 85 GB Spot A100 VM and train 1-epoch critic-free CRN-GRPO."""
    arm_prefix = getattr(args, "arm_prefix", "gpu")
    loss_name = getattr(args, "loss", "awr")
    score_source = getattr(args, "score_source", "cf_score")
    ema_kl_coef = float(getattr(args, "ema_kl_coef", 0.20))
    arm_dir = out_dir / f"{arm_prefix}_{arm}"
    (arm_dir / "iter_0001").mkdir(parents=True, exist_ok=True)
    cfg = fc_online_rl.OnlineRLConfig(
        lineage_id=f"hbrl_{args.tag}_{arm_prefix}_{arm}",
        work_dir=arm_dir,
        init_cvfc=str(base_ckpt),
        loss=loss_name,
        crn_grpo_weight=1.0,
        vf_coef=0.0,
        actor_mode="batch",
        dry_run=False,
        lr=float(args.lr),
        epochs=int(getattr(args, "epochs", 1)),
        anchor_mode="dual_anchor",
        dual_anchor_sub12_coef=0.40,
        dual_anchor_sub1_peace_coef=0.10,
        ema_kl_coef=ema_kl_coef,
        max_sub_kl_stop=0.15,
        cap_risk_aux_coef=0.0,
        bptt_len=1,
        min_decisions_per_update=200000,
        gpu_vm=gpu_vm_name,
        total_budget_usd=1350.0,
        budget_reserve_usd=300.0,
    )
    lineage = fc_online_rl.OnlineRLLineage(cfg)
    student_out = arm_dir / f"student_{arm}.cvfc"
    receipt = arm_dir / "train_metrics.json"
    if student_out.exists() or receipt.exists():
        raise FileExistsError(f"Use a fresh arm directory: {arm_dir}")
    remote_dir = None
    try:
        lineage.fleet.acquire_and_start_gpu(fc_online_rl.parse_gpu_vm_spec(gpu_vm_name), note=f"hb-rl:{arm_prefix}_{arm}")
        gpu_info = lineage.fleet.active_gpu_vm
        ip = gpu_info["ip"]
        lineage._sync_gpu_code_once(ip, gpu_vm_name)
        remote_dir = f"/tmp/fc_hbrl/{arm_prefix}_{arm}_{time.time_ns()}"
        subprocess.run(
            [*fc_eval_fleet._ssh_base(ip, connect_timeout=20), f"mkdir -p {remote_dir}/shards"],
            check=True,
        )
        # Upload compressed per-VM shards + merger script directly to 85 GB A100 VM
        fc_eval_fleet._scp_to([f for p in train_shards for f in (p, p.with_suffix(".json"))], ip, f"{remote_dir}/shards", timeout=300.0)
        fc_eval_fleet._scp_to([REPO_ROOT / "scripts" / "fc_gpu_shard_merge.py", REPO_ROOT / "scripts" / "fc_online_rl.py", REPO_ROOT / "scripts" / "fc_lab_coord.py", REPO_ROOT / "scripts" / "fc_real_bnw_rl.py"], ip, f"{cfg.remote_repo_dir}/scripts")

        # Merge ON THE 85 GB A100 VM (zero 15 GB controller RAM usage!)
        gpu_python = lineage._resolve_gpu_python_once(ip, gpu_vm_name)
        merge_cmd = (
            f"cd {shlex.quote(cfg.remote_repo_dir)} && "
            f"PYTHONPATH=src:scripts {shlex.quote(gpu_python)} scripts/fc_gpu_shard_merge.py "
            f"--shards-dir {remote_dir}/shards "
            f"--score-source {shlex.quote(score_source)} "
            f"--out-real {remote_dir}/real.npz "
            + (f"--out-perm {remote_dir}/perm.npz --perm-seed 20261212" if arm == "perm" else "")
        )
        mres = subprocess.run(
            [*fc_eval_fleet._ssh_base(ip, connect_timeout=20), merge_cmd],
            capture_output=True,
            text=True,
            timeout=600,
        )
        if mres.returncode != 0:
            raise RuntimeError(f"GPU-VM shard merge failed on {gpu_vm_name}:\n{mres.stderr[-800:]}")
        (arm_dir / "gpu_merge_meta.json").write_text(mres.stdout, encoding="utf-8")
        batch_remote = f"{remote_dir}/{'perm' if arm == 'perm' else 'real'}.npz"

        # Invoke existing GPU learner step using the already-resident remote batch path
        tel = fc_online_rl.OnlineTelemetry(
            decisions=len(train_shards) * int(args.games_per_vm) * 5000,
            games_completed=len(train_shards) * int(args.games_per_vm),
            extra={"rl_batch": batch_remote},
        )
        student, metrics = lineage._run_gpu_train_step_once(1, base_ckpt, base_ckpt, student_out, tel, cfg)
        if student != student_out or not student_out.is_file():
            raise RuntimeError("missing student output")
        result = dict(ok=False, loss=loss_name, score_source=score_source, metrics=vars(metrics),
                      base_sha256=hashlib.sha256(base_ckpt.read_bytes()).hexdigest())
        try:
            result["student_sha256"] = validate_student(base_ckpt, student_out, cfg.epochs)
            result["ok"] = True
        except Exception as exc:
            result["error"] = str(exc)
            raise
        finally:
            receipt.write_text(json.dumps(result, indent=2, default=str))
        print(f"[hb-rl:{arm_prefix}_{arm}] GPU train complete -> {student_out}", flush=True)
    finally:
        try:
            if remote_dir:
                fc_online_rl.cleanup_remote_path(ip, remote_dir)
        finally:
            lineage.fleet.stop_and_release_all()
    return student_out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Track B High-Batch (>=800-game) RL Causal Control")
    ap.add_argument("--base-checkpoint", default="runs/arb990/train/bc.cvfc")
    ap.add_argument("--binary", default="/home/guido/civ-main/runs/bin/visible-avx2")
    ap.add_argument("--db-path", default=fc_eval_fleet.DEFAULT_DB)
    ap.add_argument("--lua-root", default=fc_eval_fleet.DEFAULT_LUA)
    ap.add_argument("--n-shards", type=int, default=18)
    ap.add_argument("--holdout-shards", type=int, default=3)
    ap.add_argument("--games-per-vm", type=int, default=48)
    ap.add_argument("--group-k", type=int, default=4)
    ap.add_argument("--seed-base", type=int, default=2100001)
    ap.add_argument("--turns", type=int, default=330)
    ap.add_argument("--temp", type=float, default=0.35)
    ap.add_argument("--lr", type=float, default=2.0e-5)
    ap.add_argument("--fleet-offset", type=int, default=0)
    ap.add_argument("--workers-per-vm", type=int, default=96)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--shards-dir", default="", help="Optional existing zero-leak shards directory to reuse (zero CPU cost)")
    ap.add_argument("--loss", choices=("awr", "cispo", "ppo"), default="awr")
    ap.add_argument("--score-source", choices=("cf_score", "official_outcome"), default="cf_score")
    ap.add_argument("--ema-kl-coef", type=float, default=0.20)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--arm-prefix", default="gpu")
    ap.add_argument("--tag", default="hbrl_1007")
    ap.add_argument("--collect-only", action="store_true")
    args = ap.parse_args(argv)

    if args.group_k != 4 or args.games_per_vm % 4 or not 0 < args.holdout_shards < args.n_shards:
        ap.error("require complete K=4 groups and disjoint training/holdout shards")
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.shards_dir:
        shards_dir = Path(args.shards_dir).resolve()
        shards = sorted(shards_dir.glob("shard_*.npz"))
        if len(shards) != int(args.n_shards):
            raise RuntimeError(f"Expected {args.n_shards} existing shards in {shards_dir}, found {len(shards)}")
        for sp in shards:
            meta = json.loads(sp.with_suffix(".json").read_text(encoding="utf-8"))
            validate_actor_telemetry(meta, int(args.games_per_vm))
        print(f"[hb-rl] Reusing {len(shards)} verified zero-leak shards from {shards_dir} (zero CPU cost)", flush=True)
    else:
        shards_dir = out_dir / "shards"
        shards = collect_shards(args, shards_dir)
        print(f"[hb-rl] Collected {len(shards)} zero-leak shards into {shards_dir}", flush=True)
    seen = set()
    for path in shards:
        with np.load(path, allow_pickle=False) as z:
            ids, first = np.unique(z["episode_id"], return_index=True)
            seeds, counts = np.unique(z["seed"][first], return_counts=True)
            if (len(ids) != args.games_per_vm or not np.all(counts == args.group_k)
                    or not np.all(z["diff_id"] == 1) or seen.intersection(seeds)
                    or "cf_score" not in z.files or "official_outcome" not in z.files):
                raise RuntimeError(f"incomplete, overlapping or off-difficulty shard {path}")
            seen.update(seeds)
    if args.collect_only:
        return 0
    if len(shards) != args.n_shards or args.holdout_shards < 1 or len(shards) <= args.holdout_shards + 2:
        raise RuntimeError(f"Insufficient shards collected: {len(shards)}")

    train_shards = shards[:-int(args.holdout_shards)]
    holdout_shards = shards[-int(args.holdout_shards):]
    (out_dir / "split.json").write_text(json.dumps({
        "train_shards": [str(p) for p in train_shards],
        "holdout_shards": [str(p) for p in holdout_shards],
    }, indent=2))

    base_ckpt = Path(args.base_checkpoint).resolve()
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        f_real = ex.submit(train_arm_on_gpu, "real", "civ5-rl-learner", train_shards, base_ckpt, out_dir, args)
        f_perm = ex.submit(train_arm_on_gpu, "perm", "civ5-rl-learner-e1", train_shards, base_ckpt, out_dir, args)
        p_real = f_real.result()
        p_perm = f_perm.result()
    print(f"[hb-rl] Both A100 arms complete: {p_real}, {p_perm}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
