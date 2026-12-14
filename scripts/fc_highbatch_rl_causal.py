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
import zipfile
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


DIFF_TO_ID = {"prince": 0, "king": 1, "emperor": 2, "immortal": 3, "deity": 4}
KING_MIX = {"difficulty_weights": {"king": 1.0}, "peaceful_anchor": {"share": 0.0},
            "map_weights": {"Pangaea": 1/3, "Continents": 1/3, "Archipelago": 1/3}}


def build_difficulty_mix(difficulty: str = "king") -> Dict[str, Any]:
    diff = str(difficulty or "king").strip().lower()
    if diff not in DIFF_TO_ID:
        raise ValueError(f"Unsupported difficulty {difficulty!r}; expected one of {sorted(DIFF_TO_ID)}")
    return {
        "difficulty_weights": {diff: 1.0},
        "peaceful_anchor": {"share": 0.0},
        "map_weights": {"Pangaea": 1 / 3, "Continents": 1 / 3, "Archipelago": 1 / 3},
    }


def validate_actor_telemetry(
    meta: Dict[str, Any],
    games: int,
    difficulty: str = "king",
    *,
    expect_ensemble: bool = False,
) -> None:
    if meta.get("cp_leak") != 0:
        raise RuntimeError(f"missing or nonzero actor cp_leak: {meta.get('cp_leak')}")
    diff = str(difficulty or "king").strip().lower()
    diff_key = f"{diff}_n"
    required = ("games_attempted", "games_completed") + (
        (diff_key,) if diff_key in meta or diff in ("king", "emperor", "immortal", "deity") else ()
    )
    if any(meta.get(k) != games for k in required):
        raise RuntimeError(f"incomplete or off-difficulty actor shard (diff={diff}, required={required})")
    if expect_ensemble and meta.get("ensemble_weights_active") is not True:
        raise RuntimeError(
            "expected ensemble_weights_active=True in actor telemetry, got "
            f"{meta.get('ensemble_weights_active')!r} (ensemble env was stripped or inactive)"
        )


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
    diff = str(getattr(args, "difficulty", "king") or "king").strip().lower()
    mix_spec = json.dumps(build_difficulty_mix(diff))
    ens_env = ""
    ens_path_raw = str(getattr(args, "ensemble_weights", "") or "").strip()
    if ens_path_raw:
        ens_local = Path(ens_path_raw).resolve()
        ens_remote = f"{rr}/weights/ens_member_{ens_local.name}"
        fc_eval_fleet._scp_to([ens_local], ip, ens_remote)
        ens_mode = str(getattr(args, "ensemble_mode", "prob") or "prob").strip()
        ens_env = f"CIV5_FC_ENSEMBLE_WEIGHTS={shlex.quote(ens_remote)} CIV5_FC_ENSEMBLE_MODE={shlex.quote(ens_mode)} "
    cmd = (
        f"set -euo pipefail && unset CIV5_STOP_ON_SEAT0_DEAD && mkdir -p {remote_out} && "
        f"PYTHONPATH={rr}/src:{rr}/scripts "
        f"CIV5_FC_V23_INTERFACE=1 CIV5_FC_V24_PLAN_PERSIST=1 CIV5_FC_V24_PLAN_EMA=0.15 "
        f"CIV5_FC_V24_RIVAL_OBS=1 CIV5_FC_V25_NAVAL_ECON=1 CIV5_FC_V25_SAFE_EMERG_SS=0 "
        f"CIV5_FC_VARLEN_WORLD=1 CIV5_FC_V26_SPACE_CONV=1 CIV5_FC_STRICT_AUDIT=1 "
        f"CIV5_FC_PATH2_SPACE=0 CIV5_FC_PATH2_MACRO=0 CIV5_FC_PATH2_TACTICS=0 CIV5_FC_PATH2_DIPLO=0 CIV5_FC_PATH2_WORKERS=0 CIV5_FC_PATH2_WAR_PORTFOLIO=off "
        f"{ens_env}"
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
    validate_actor_telemetry(meta, int(args.games_per_vm), difficulty=diff, expect_ensemble=bool(ens_path_raw))
    fc_eval_fleet._scp_from(ip, f"{remote_out}/batch.npz", local_npz)
    return local_npz


def filter_started_vms_to_stop(
    started_vms: Sequence[Any],
    warm_keep_names: Sequence[str] | set[str],
) -> List[Tuple[str, str]]:
    """Return `(name, zone)` pairs from `started_vms` that should be stopped (Bug #237 fix).

    `started_vms` is a list of `(name, zone)` tuples from `select_and_claim_vms` /
    `_boot_fleet_with_backfill` (though dict entries with `name`/`zone` are also accepted).
    """
    keep = set(warm_keep_names)
    out: List[Tuple[str, str]] = []
    for item in started_vms:
        if isinstance(item, dict):
            name, zone = str(item["name"]), str(item["zone"])
        else:
            name, zone = str(item[0]), str(item[1])
        if name not in keep:
            out.append((name, zone))
    return out


def find_valid_existing_shards(
    shards_dir: Path,
    *,
    n_shards: int,
    games_per_vm: int,
    difficulty: str,
    expect_ensemble: bool = False,
) -> Dict[int, Path]:
    """Return `{idx: path}` for already-downloaded shards whose telemetry passes strict validation."""
    valid: Dict[int, Path] = {}
    for idx in range(int(n_shards)):
        npz_path = shards_dir / f"shard_{idx:02d}.npz"
        meta_path = shards_dir / f"shard_{idx:02d}.json"
        if not (npz_path.is_file() and meta_path.is_file() and npz_path.stat().st_size > 0):
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            validate_actor_telemetry(meta, int(games_per_vm), difficulty=difficulty, expect_ensemble=expect_ensemble)
            valid[idx] = npz_path
        except Exception:
            continue
    return valid


def collect_shards(args: argparse.Namespace, shards_dir: Path) -> List[Path]:
    fc_eval_fleet.assert_no_stop_on_seat0_dead()
    shards_dir.mkdir(parents=True, exist_ok=True)
    base_ckpt = Path(args.base_checkpoint).resolve()
    n_vms = int(args.n_shards)
    diff = str(getattr(args, "difficulty", "king") or "king").strip().lower()
    expect_ens = bool(str(getattr(args, "ensemble_weights", "") or "").strip())
    out_paths: Dict[int, Path] = {}
    if bool(getattr(args, "resume_shards", False)):
        out_paths = find_valid_existing_shards(
            shards_dir,
            n_shards=n_vms,
            games_per_vm=int(args.games_per_vm),
            difficulty=diff,
            expect_ensemble=expect_ens,
        )
        if out_paths:
            print(
                f"[hb-rl] --resume-shards: reusing {len(out_paths)}/{n_vms} verified shards in {shards_dir}",
                flush=True,
            )
    missing_indices = [i for i in range(n_vms) if i not in out_paths]
    if not missing_indices:
        return [out_paths[i] for i in range(n_vms)]
    desired_vms = len(missing_indices)
    run_id = f"hbrl_{args.tag}_{int(time.time())}"
    claim_owner = f"fc_highbatch_rl:{args.tag}:{os.getpid()}"
    claims_dir = fc_eval_fleet.DEFAULT_CLAIMS_DIR

    primary_vms, fallback_vms, claim_owner = fc_eval_fleet.select_and_claim_vms(
        fleet=list(fc_eval_fleet.DEFAULT_FLEET),
        vms=desired_vms,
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
    run_succeeded = False
    eff_keep_warm_sec = max(0.0, min(float(getattr(args, "keep_warm_sec", 0.0) or 0.0), fc_eval_fleet.MAX_KEEP_WARM_SEC))
    try:
        with fc_eval_fleet._termination_signal_guard("hb-rl"):
            with fc_eval_fleet._claim_heartbeat(
                claimed_vms, claims_dir=claims_dir, owner=claim_owner, ttl_sec=3600.0, note=f"hb-rl:{args.tag}"
            ):
                ready_vms = fc_eval_fleet._boot_fleet_with_backfill(
                    primary_vms,
                    desired_vms=desired_vms,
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
                queue = list(missing_indices)
                shard_attempts: Dict[int, int] = {i: 0 for i in missing_indices}
                shard_errors: List[str] = []
                max_shard_retries = max(0, int(getattr(args, "max_shard_retries", 2)))
                qlock = __import__("threading").Lock()

                def _w(vm: Dict[str, Any]) -> None:
                    while True:
                        with qlock:
                            if not queue:
                                return
                            idx = queue.pop(0)
                            shard_attempts[idx] = shard_attempts.get(idx, 0) + 1
                            attempt = shard_attempts[idx]
                        try:
                            p = _collect_shard_on_vm(vm, vm_idx=idx, args=args, shards_dir=shards_dir)
                        except Exception as exc:
                            with qlock:
                                shard_errors.append(f"shard {idx:02d} on {vm['name']} (attempt {attempt}): {exc}")
                                if attempt <= max_shard_retries:
                                    print(
                                        f"[hb-rl] WARN shard {idx:02d} failed on {vm['name']} "
                                        f"(attempt {attempt}/{max_shard_retries + 1}); re-queuing onto healthy VMs: {exc}",
                                        flush=True,
                                    )
                                    queue.append(idx)
                            return
                        with qlock:
                            out_paths[idx] = p

                with concurrent.futures.ThreadPoolExecutor(max_workers=len(ready_vms)) as ex:
                    for fut in concurrent.futures.as_completed([ex.submit(_w, vm) for vm in ready_vms]):
                        fut.result()
                run_succeeded = len(out_paths) == n_vms
                if not run_succeeded:
                    still_missing = [i for i in range(n_vms) if i not in out_paths]
                    raise RuntimeError(
                        f"Incomplete shard collection ({len(out_paths)}/{n_vms}; missing={still_missing}); "
                        f"errors={shard_errors[-3:]}"
                    )
    finally:
        try:
            if ready_vms:
                fc_eval_fleet._cleanup_remote_run_dirs(ready_vms, run_id=run_id)
            if started_vms:
                warm_keep_names: set[str] = set()
                if run_succeeded and eff_keep_warm_sec > 0.0 and ready_vms:
                    warm_keep_pairs = [(v["name"], v["zone"]) for v in ready_vms]
                    warm_keep_names = {n for n, _z in warm_keep_pairs}
                    fc_eval_fleet.mark_vms_warm(
                        warm_keep_pairs,
                        keep_warm_sec=eff_keep_warm_sec,
                        ips={v["name"]: str(v.get("ip", "")) for v in ready_vms},
                        machine_types={v["name"]: str(v.get("machine_type", "")) for v in ready_vms},
                    )
                    print(
                        f"[hb-rl] Keeping {len(warm_keep_pairs)} healthy Spot CPU VMs warm for "
                        f"{eff_keep_warm_sec:.0f}s for back-to-back handoff.",
                        flush=True,
                    )
                vms_to_stop = filter_started_vms_to_stop(started_vms, warm_keep_names)
                if vms_to_stop:
                    print(f"[hb-rl] Unconditionally stopping {len(vms_to_stop)} Spot CPU VMs...", flush=True)
                    stopped_ok, _failed = fc_eval_fleet._stop_vms_checked(vms_to_stop)
                    fc_eval_fleet.clear_warm_vms([n for n, _z in stopped_ok])
        finally:
            if claimed_vms:
                fc_eval_fleet.release_vm_claims(claimed_vms, claims_dir=claims_dir, owner=claim_owner)

    return [out_paths[i] for i in sorted(out_paths)]


def partition_shards_by_uncompressed_gb(
    shards: Sequence[Path],
    *,
    max_uncomp_gb: float = 56.0,
) -> List[List[Path]]:
    """Partition complete `.npz` shards into RAM-safe chunks bounded by uncompressed payload size (Bug #222).

    Reads only `.npz` zip headers (zero array allocation) so long-game `L=192` policies (e.g. `g3_perm`,
    ~6.8 GB uncompressed per 48-game shard -> >100 GB across 15 shards) never OOM an 85 GB A100 VM.
    Preserves every complete shard and exact ordering.
    """
    budget_bytes = int(max(1e-6, float(max_uncomp_gb)) * 1e9)
    chunks: List[List[Path]] = []
    cur: List[Path] = []
    cur_bytes = 0
    for sp in shards:
        with zipfile.ZipFile(sp) as zf:
            sz = sum(info.file_size for info in zf.infolist())
        if cur and cur_bytes + sz > budget_bytes:
            chunks.append(cur)
            cur = [Path(sp)]
            cur_bytes = sz
        else:
            cur.append(Path(sp))
            cur_bytes += sz
    if cur:
        chunks.append(cur)
    return chunks


def _is_spot_preemption_error(exc: BaseException) -> bool:
    """Detect transient Spot A100 preemption / SSH disconnect errors safe to retry."""
    msg = f"{type(exc).__name__}: {exc}".lower()
    markers = (
        "rc=255",
        "exit status 255",
        "system is going down",
        "connection closed by",
        "connection reset by peer",
        "broken pipe",
        "ssh_exchange_identification",
        "resource_pool_exhausted",
        "zone_resource_pool_exhausted",
    )
    return any(m in msg for m in markers)


def find_resumable_chunk_state(
    arm_dir: Path,
    arm: str,
    base_ckpt: Path,
    n_chunks: int,
) -> tuple[int, Path, List[Dict[str, Any]]]:
    """Return (start_ci, cur_init, prior_chunk_metrics) for verified completed chunks."""
    base_sha = hashlib.sha256(base_ckpt.read_bytes()).hexdigest()
    cur_init = base_ckpt
    chunk_metrics: List[Dict[str, Any]] = []
    start_ci = 1
    for ci in range(1, int(n_chunks)):
        ck = arm_dir / f"chunk_{ci:02d}_{arm}.cvfc"
        mp = arm_dir / f"iter_{ci:04d}" / "metrics.json"
        if not ck.is_file() or ck.stat().st_size <= 0 or not mp.is_file():
            break
        ck_sha = hashlib.sha256(ck.read_bytes()).hexdigest()
        if ck_sha == base_sha:
            break
        try:
            m = json.loads(mp.read_text(encoding="utf-8"))
        except Exception:
            break
        chunk_metrics.append({"chunk": ci, "resumed": True, "metrics": m})
        cur_init = ck
        start_ci = ci + 1
    return start_ci, cur_init, chunk_metrics


def train_arm_on_gpu(
    arm: str,
    gpu_vm_name: str,
    train_shards: Sequence[Path],
    base_ckpt: Path,
    out_dir: Path,
    args: argparse.Namespace,
) -> Path:
    """Merge shards directly on the 85 GB Spot A100 VM and train critic-free CRN-GRPO in RAM-safe chunks."""
    arm_prefix = getattr(args, "arm_prefix", "gpu")
    loss_name = getattr(args, "loss", "awr")
    score_source = getattr(args, "score_source", "cf_score")
    ema_kl_coef = float(getattr(args, "ema_kl_coef", 0.20))
    max_chunk_gb = float(getattr(args, "max_chunk_uncomp_gb", 56.0))
    resume_chunks = bool(getattr(args, "resume_chunks", False))
    max_spot_retries = max(0, int(getattr(args, "max_spot_retries", 2)))
    arm_dir = out_dir / f"{arm_prefix}_{arm}"
    chunks = partition_shards_by_uncompressed_gb(train_shards, max_uncomp_gb=max_chunk_gb)
    for ci in range(1, len(chunks) + 1):
        (arm_dir / f"iter_{ci:04d}").mkdir(parents=True, exist_ok=True)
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
        plan_aux_coef=float(getattr(args, "plan_aux_coef", 0.08)),
        cap_risk_aux_coef=0.0,
        bptt_len=int(getattr(args, "bptt_len", 1) or 1),
        bptt_burn_in=int(getattr(args, "bptt_burn_in", 0) or 0),
        minibatch_size=int(getattr(args, "minibatch_size", 1024) or 1024),
        min_decisions_per_update=200000,
        gpu_vm=gpu_vm_name,
        total_budget_usd=1550.0,
        budget_reserve_usd=300.0,
    )
    lineage = fc_online_rl.OnlineRLLineage(cfg)
    student_out = arm_dir / f"student_{arm}.cvfc"
    receipt = arm_dir / "train_metrics.json"
    if student_out.exists() or receipt.exists():
        if resume_chunks and student_out.is_file() and receipt.is_file():
            try:
                prev = json.loads(receipt.read_text(encoding="utf-8"))
                if prev.get("ok"):
                    print(f"[hb-rl:{arm_prefix}_{arm}] Resumed already-completed arm -> {student_out}", flush=True)
                    return student_out
            except Exception:
                pass
        raise FileExistsError(f"Use a fresh arm directory: {arm_dir}")

    start_ci = 1
    cur_init = base_ckpt
    chunk_metrics: List[Dict[str, Any]] = []
    if resume_chunks:
        start_ci, cur_init, chunk_metrics = find_resumable_chunk_state(arm_dir, arm, base_ckpt, len(chunks))
        if start_ci > 1:
            print(
                f"[hb-rl:{arm_prefix}_{arm}] Resuming from chunk {start_ci}/{len(chunks)} using {cur_init.name}",
                flush=True,
            )

    def _connect_gpu() -> tuple[str, str]:
        lineage.fleet.acquire_and_start_gpu(fc_online_rl.parse_gpu_vm_spec(gpu_vm_name), note=f"hb-rl:{arm_prefix}_{arm}")
        gpu_info = lineage.fleet.active_gpu_vm
        ip_addr = gpu_info["ip"]
        lineage._sync_gpu_code_once(ip_addr, gpu_vm_name)
        fc_eval_fleet._scp_to(
            [
                REPO_ROOT / "scripts" / "fc_gpu_shard_merge.py",
                REPO_ROOT / "scripts" / "fc_online_rl.py",
                REPO_ROOT / "scripts" / "fc_lab_coord.py",
                REPO_ROOT / "scripts" / "fc_real_bnw_rl.py",
            ],
            ip_addr,
            f"{cfg.remote_repo_dir}/scripts",
        )
        gpy = lineage._resolve_gpu_python_once(ip_addr, gpu_vm_name)
        return ip_addr, gpy

    remote_dir = None
    ip = ""
    gpu_python = ""
    try:
        ip, gpu_python = _connect_gpu()
        last_metrics = None
        for ci in range(start_ci, len(chunks) + 1):
            chunk_shards = chunks[ci - 1]
            attempt = 0
            while True:
                attempt += 1
                try:
                    remote_dir = f"/tmp/fc_hbrl/{arm_prefix}_{arm}_c{ci}_{time.time_ns()}"
                    subprocess.run(
                        [*fc_eval_fleet._ssh_base(ip, connect_timeout=20), f"mkdir -p {remote_dir}/shards"],
                        check=True,
                    )
                    fc_eval_fleet._scp_to(
                        [f for p in chunk_shards for f in (p, p.with_suffix(".json"))],
                        ip,
                        f"{remote_dir}/shards",
                        timeout=300.0,
                    )
                    if arm == "perm":
                        batch_remote = f"{remote_dir}/perm.npz"
                        merge_cmd = (
                            f"cd {shlex.quote(cfg.remote_repo_dir)} && "
                            f"PYTHONPATH=src:scripts {shlex.quote(gpu_python)} scripts/fc_gpu_shard_merge.py "
                            f"--shards-dir {remote_dir}/shards "
                            f"--score-source {shlex.quote(score_source)} "
                            f"--only-perm --out-perm {batch_remote} --perm-seed {20261212 + ci - 1}"
                        )
                    else:
                        batch_remote = f"{remote_dir}/real.npz"
                        merge_cmd = (
                            f"cd {shlex.quote(cfg.remote_repo_dir)} && "
                            f"PYTHONPATH=src:scripts {shlex.quote(gpu_python)} scripts/fc_gpu_shard_merge.py "
                            f"--shards-dir {remote_dir}/shards "
                            f"--score-source {shlex.quote(score_source)} "
                            f"--out-real {batch_remote}"
                        )
                    print(
                        f"[hb-rl:{arm_prefix}_{arm}] chunk {ci}/{len(chunks)} ({len(chunk_shards)} shards, attempt {attempt}): merging on {gpu_vm_name}",
                        flush=True,
                    )
                    mres = subprocess.run(
                        [*fc_eval_fleet._ssh_base(ip, connect_timeout=20), merge_cmd],
                        capture_output=True,
                        text=True,
                        timeout=900,
                    )
                    if mres.returncode != 0:
                        raise RuntimeError(
                            f"GPU-VM shard merge failed on {gpu_vm_name} chunk {ci} (rc={mres.returncode}):\n{mres.stderr[-800:]}"
                        )
                    (arm_dir / f"gpu_merge_meta_c{ci}.json").write_text(mres.stdout, encoding="utf-8")
                    if ci == len(chunks):
                        (arm_dir / "gpu_merge_meta.json").write_text(mres.stdout, encoding="utf-8")

                    chunk_out = student_out if ci == len(chunks) else (arm_dir / f"chunk_{ci:02d}_{arm}.cvfc")
                    tel = fc_online_rl.OnlineTelemetry(
                        decisions=len(chunk_shards) * int(args.games_per_vm) * 5000,
                        games_completed=len(chunk_shards) * int(args.games_per_vm),
                        extra={"rl_batch": batch_remote},
                    )
                    student, metrics = lineage._run_gpu_train_step_once(ci, cur_init, base_ckpt, chunk_out, tel, cfg)
                    if student != chunk_out or not chunk_out.is_file():
                        raise RuntimeError(f"missing student output on chunk {ci}")
                    cur_init = chunk_out
                    last_metrics = metrics
                    chunk_metrics.append({"chunk": ci, "n_shards": len(chunk_shards), "metrics": vars(metrics)})
                    fc_online_rl.cleanup_remote_path(ip, remote_dir)
                    remote_dir = None
                    break
                except Exception as exc:
                    if attempt <= max_spot_retries and _is_spot_preemption_error(exc):
                        print(
                            f"[hb-rl:{arm_prefix}_{arm}] Spot preemption on chunk {ci} (attempt {attempt}/{max_spot_retries + 1}): {exc}; restarting {gpu_vm_name}...",
                            flush=True,
                        )
                        remote_dir = None
                        ip = ""
                        lineage._staged_gpu_banks.clear()
                        lineage.fleet.stop_and_release_all()
                        time.sleep(20.0)
                        ip, gpu_python = _connect_gpu()
                        continue
                    print(
                        f"[hb-rl:{arm_prefix}_{arm}] FAILED on chunk {ci} (attempt {attempt}/{max_spot_retries + 1}): "
                        f"{type(exc).__name__}: {exc}",
                        flush=True,
                    )
                    try:
                        (arm_dir / "error.txt").write_text(
                            f"chunk={ci} attempt={attempt} {type(exc).__name__}: {exc}\n",
                            encoding="utf-8",
                        )
                    except Exception:
                        pass
                    raise

        result = dict(
            ok=False,
            loss=loss_name,
            score_source=score_source,
            n_chunks=len(chunks),
            metrics=vars(last_metrics) if last_metrics is not None else {},
            chunk_metrics=chunk_metrics,
            base_sha256=hashlib.sha256(base_ckpt.read_bytes()).hexdigest(),
        )
        try:
            result["student_sha256"] = validate_student(base_ckpt, student_out, cfg.epochs)
            result["ok"] = True
        except Exception as exc:
            result["error"] = str(exc)
            raise
        finally:
            receipt.write_text(json.dumps(result, indent=2, default=str))
        print(f"[hb-rl:{arm_prefix}_{arm}] GPU train complete ({len(chunks)} chunks) -> {student_out}", flush=True)
    finally:
        try:
            if remote_dir and ip:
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
    ap.add_argument("--plan-aux-coef", type=float, default=0.08,
                    help="Auxiliary plan_fc loss weight (default 0.08; set 0.0 for pure-outcome causal control)")
    ap.add_argument("--bptt-len", type=int, default=1,
                    help="Recurrent BPTT chunk length for mem_gru/plan_fc training (default 1)")
    ap.add_argument("--bptt-burn-in", type=int, default=0,
                    help="Recurrent BPTT burn-in steps (default 0)")
    ap.add_argument("--minibatch-size", type=int, default=1024,
                    help="PPO minibatch decision target (default 1024; use 3072 on 40GB A100 for fast BPTT=8)")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--arm-prefix", default="gpu")
    ap.add_argument("--max-chunk-uncomp-gb", type=float, default=56.0,
                    help="Max uncompressed GB per GPU-VM shard merge/train chunk (Bug #222: 85 GB A100 RAM guard)")
    ap.add_argument("--resume-chunks", action="store_true",
                    help="Resume from verified completed chunk_XX checkpoints (Bug #225: Spot A100 preemption recovery)")
    ap.add_argument("--max-spot-retries", type=int, default=2,
                    help="Max automatic Spot A100 preemption retries per chunk")
    ap.add_argument("--tag", default="hbrl_1007")
    ap.add_argument("--difficulty", choices=("prince", "king", "emperor", "immortal", "deity"), default="king",
                    help="Difficulty for shard collection & validation (default: king)")
    ap.add_argument("--ensemble-weights", default="",
                    help="Optional second .cvfc path for prob-mode ensemble collection (sets CIV5_FC_ENSEMBLE_WEIGHTS)")
    ap.add_argument("--ensemble-mode", default="prob", choices=("prob", "logit"),
                    help="Ensemble combination mode when --ensemble-weights is set (default: prob)")
    ap.add_argument("--keep-warm-sec", type=float, default=0.0,
                    help="Keep healthy Spot CPU VMs warm for back-to-back handoff after successful collection")
    ap.add_argument("--resume-shards", action="store_true",
                    help="Reuse already-downloaded valid shard_XX.{npz,json} files in out-dir/shards and collect only missing shards")
    ap.add_argument("--max-shard-retries", type=int, default=2,
                    help="Max automatic work-stealing retries onto healthy Spot CPU VMs when a shard VM is preempted")
    ap.add_argument("--collect-only", action="store_true")
    args = ap.parse_args(argv)

    if args.group_k != 4 or args.games_per_vm % 4 or not 0 < args.holdout_shards < args.n_shards:
        ap.error("require complete K=4 groups and disjoint training/holdout shards")
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    diff = str(args.difficulty or "king").strip().lower()
    expected_diff_id = DIFF_TO_ID[diff]
    ens_path_raw = str(getattr(args, "ensemble_weights", "") or "").strip()
    if args.shards_dir:
        shards_dir = Path(args.shards_dir).resolve()
        shards = sorted(shards_dir.glob("shard_*.npz"))
        if len(shards) != int(args.n_shards):
            raise RuntimeError(f"Expected {args.n_shards} existing shards in {shards_dir}, found {len(shards)}")
        for sp in shards:
            meta = json.loads(sp.with_suffix(".json").read_text(encoding="utf-8"))
            validate_actor_telemetry(meta, int(args.games_per_vm), difficulty=diff, expect_ensemble=bool(ens_path_raw))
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
                    or not np.all(z["diff_id"] == expected_diff_id) or seen.intersection(seeds)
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
        errs: List[Tuple[str, BaseException]] = []
        results: Dict[str, Path] = {}
        for name, fut in (("real", f_real), ("perm", f_perm)):
            try:
                results[name] = fut.result()
            except BaseException as exc:
                print(f"[hb-rl] Arm {name} failed: {type(exc).__name__}: {exc}", flush=True)
                errs.append((name, exc))
        if errs:
            raise RuntimeError(
                "One or more GPU arms failed: "
                + "; ".join(f"{n}: {type(e).__name__}: {e}" for n, e in errs)
            ) from errs[0][1]
        p_real = results["real"]
        p_perm = results["perm"]
    print(f"[hb-rl] Both A100 arms complete: {p_real}, {p_perm}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
