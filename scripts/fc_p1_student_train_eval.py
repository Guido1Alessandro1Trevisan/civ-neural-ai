#!/usr/bin/env python3
"""P1 Immediate Multi-Subsystem Student Training & Search-Free Unseen King Eval (Pinned Wave 13).

Trains controlled KL-anchored pure-neural `.cvfc v1` student checkpoints on 1 Spot GPU VM from
strictly disjoint train-seed `.npz` datasets (all starting from `w7pi05`, equal optimizer steps,
equal KL anchor `--preserve-coef 0.25` + `--sub12-kl-coef 2.0`), then evaluates ALL students +
unmodified `w7pi05` **search-free** (`temp=0.0`, `strict=1`, `cp_leak=0`) on fresh unseen Turn-0
King seeds (default `8800001..8800036`) using the **pinned Wave 13 binary** (`6d7a0e5c88b5`).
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
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "scripts"), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fc_eval_fleet as fleet  # noqa: E402
import fc_h10_teacher_diagnostic as h10  # noqa: E402
import fc_online_actor_worker as worker_mod  # noqa: E402
import fc_p0_teacher_ceiling as p0  # noqa: E402
import fc_tactical_ei_diagnostic as ei  # noqa: E402
import fc_track14_diagnostic as t14  # noqa: E402

DEFAULT_PINNED_BINARY = "/home/guido/civ5-work/bin/civ5-headless-fc-pure-v26_varlen-wave13-bug27-avx2"


def _parse_arm_specs(arm_items: Sequence[str]) -> List[Tuple[str, Path]]:
    out: List[Tuple[str, Path]] = []
    for item in arm_items:
        if "=" not in item:
            raise ValueError(f"Expected --arm NAME=PATH, got: {item}")
        name, p_str = item.split("=", 1)
        p = Path(p_str).resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Missing dataset for arm {name}: {p}")
        out.append((name.strip(), p))
    return out


def run_gpu_distill(
    out_dir: Path,
    arm_datasets: Sequence[Tuple[str, Path]],
    *,
    preserve_npz: Path,
    init_cvfc: Path,
    max_steps: int,
    lr: float,
    preserve_coef: float,
    sub12_kl_coef: float,
    disagree_only_ce: bool = False,
    warmup_steps: int = 0,
    owner: str,
    claims_dir: Path,
) -> Dict[str, Any]:
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    vm_name, zone, ip = t14._start_gpu_vm_first_available(owner, claims_dir)
    print(f"[p1-stu-gpu] booted {vm_name} ({zone}, {ip})", flush=True)
    try:
        gpu_py = t14._resolve_remote_cuda_python(ip)
        rr = f"/dev/shm/p1stu_{int(time.time())}"
        subprocess.run([*fleet._ssh_base(ip), f"mkdir -p {rr}/data {rr}/ckpts"], check=True, timeout=30)
        ssh = " ".join(fleet._ssh_base(ip)).replace("ssh -n", "ssh", 1)
        code_cmd = f"set -o pipefail; tar -C {REPO_ROOT} --exclude=__pycache__ -cf - scripts src | {ssh} 'tar -C {rr} -xf -'"
        subprocess.run(["bash", "-c", code_cmd], check=True, timeout=300)

        upload_files = list({p for _, p in arm_datasets} | {preserve_npz.resolve()})
        fleet._scp_to(upload_files, ip, f"{rr}/data")
        fleet._scp_to([init_cvfc.resolve()], ip, f"{rr}/ckpts")

        gpu_results: Dict[str, Any] = {}
        with fleet._claim_heartbeat([(vm_name, zone)], claims_dir=claims_dir, owner=owner, ttl_sec=3600.0, note="p1_stu_gpu"):
            for name, ds_path in arm_datasets:
                out_remote = f"{rr}/ckpts/{name}.cvfc"
                cmd = (
                    f"cd {rr} && PYTHONPATH={rr}/scripts:{rr}/src {gpu_py} -u scripts/fc_tactical_ei_diagnostic.py "
                    f"--mode train-distill "
                    f"--init-cvfc {rr}/ckpts/{init_cvfc.name} "
                    f"--expert-npz {rr}/data/{ds_path.name} "
                    f"--preserve-npz {rr}/data/{preserve_npz.name} "
                    f"--out-cvfc {out_remote} "
                    f"--val-frac 0.15 --max-steps {int(max_steps)} --batch-size 256 "
                    f"--lr {lr:g} --preserve-coef {preserve_coef:g} --sub12-kl-coef {sub12_kl_coef:g} "
                    f"--tactical-weight 1.0 --warmup-steps {int(warmup_steps)}"
                    + (" --disagree-only-ce" if disagree_only_ce else "")
                )
                print(f"[p1-stu-gpu] training {name} ({ds_path.name})...", flush=True)
                r = subprocess.run([*fleet._ssh_base(ip), cmd], capture_output=True, text=True, timeout=900)
                (ckpt_dir / f"{name}.train.log").write_text((r.stdout or "") + "\n--- STDERR ---\n" + (r.stderr or "")[-4000:])
                if r.returncode != 0:
                    raise RuntimeError(f"GPU arm {name} failed (rc={r.returncode}): {(r.stderr or r.stdout)[-600:]}")
                local_cvfc = ckpt_dir / f"{name}.cvfc"
                local_json = ckpt_dir / f"{name}.cvfc.distill_summary.json"
                fleet._scp_from(ip, out_remote, local_cvfc)
                fleet._scp_from(ip, out_remote + ".distill_summary.json", local_json)
                summary = json.loads(local_json.read_text())
                gpu_results[name] = summary
                print(
                    f"[p1-stu-gpu] {name} DONE in {summary['wall_s']}s: "
                    f"tr {summary['before_train']['all_top1']*100:.1f}%->{summary['after_train']['all_top1']*100:.1f}%"
                    + (
                        f" | val {summary['before_val']['all_top1']*100:.1f}%->{summary['after_val']['all_top1']*100:.1f}%"
                        if summary.get("after_val")
                        else ""
                    ),
                    flush=True,
                )
        (out_dir / "gpu_summary.json").write_text(json.dumps(gpu_results, indent=2))
        return gpu_results
    finally:
        ok, failed = fleet._stop_vms_checked([(vm_name, zone)])
        fleet.release_vm_claims([(vm_name, zone)], claims_dir=claims_dir, owner=owner)
        print(f"[p1-stu-gpu] teardown: stopped={ok} failed={failed}", flush=True)


def run_eval_worker(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lua_flags = worker_mod._discover_lua_flags(Path(args.lua_root))
    arm_ckpts = json.loads(Path(args.arms_json).read_text())
    seeds = p0.make_matched_king_seeds(int(args.seeds_per_map), seed_base=int(args.seed_base))
    jobs: List[Tuple[str, str, int, str]] = []
    for arm_name, ckpt_path in arm_ckpts:
        for s, m in seeds:
            jobs.append((arm_name, ckpt_path, s, m))
    si, n_sh = int(args.shard_idx), int(args.num_shards)
    my_jobs = [j for i, j in enumerate(jobs) if (i % n_sh) == si]
    print(f"[p1-stu-eval shard {si}/{n_sh}] jobs={len(my_jobs)} (seed_base={args.seed_base})", flush=True)

    def _run_one(job: Tuple[str, str, int, str]) -> Dict[str, Any]:
        arm_name, ckpt_path, seed, map_name = job
        env = h10.build_arm_env(
            "w7_greedy",
            engine_profile=ei.DEFAULT_ENGINE_PROFILE,
            db_path=args.db_path,
            lua_path=args.lua_root,
            checkpoint=ckpt_path,
            audit_path="/dev/null",
            seed=seed,
            temp=0.0,
            rep=0,
            opp_handicap="HANDICAP_KING",
        )
        env["CIV5_FC_PLAN_BIAS"] = "none"
        r = p0.run_segment_rollout(
            env=env,
            seed=seed,
            map_name=map_name,
            binary=args.binary,
            db_path=args.db_path,
            lua_flags=lua_flags,
            turns=330,
            load_save=None,
            save_turn=-1,
            save_out=None,
            timeout_sec=420.0,
        )
        r["arm"] = arm_name
        r["seed"] = int(seed)
        r["map"] = str(map_name)
        return r

    rows: List[Dict[str, Any]] = []
    if my_jobs:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(int(args.workers), len(my_jobs))) as ex:
            rows = list(ex.map(_run_one, my_jobs))
    (out_dir / f"eval_shard_{si:02d}.json").write_text(json.dumps({"shard_idx": si, "rows": rows}, indent=2))
    print(f"[p1-stu-eval shard {si}] DONE rows={len(rows)}", flush=True)


def summarize_eval(out_dir: Path, gpu_results: Mapping[str, Any], *, ctrl_arm: str = "stu_ctrl_self_kl") -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    for p in sorted(out_dir.glob("eval_shard_*.json")):
        rows.extend(json.loads(p.read_text()).get("rows") or [])
    arms = sorted({str(r["arm"]) for r in rows})
    by_arm = {a: [r for r in rows if r["arm"] == a] for a in arms}
    out: Dict[str, Any] = {
        "n_rows": len(rows),
        "gpu_distill": dict(gpu_results),
        "arms": {a: h10.summarize_arm_rows(rs) for a, rs in by_arm.items()},
        "paired_vs_w7pi05": {},
        "paired_vs_ctrl": {},
        "macro_curves": {},
    }
    base = by_arm.get("w7pi05", [])
    ctrl = by_arm.get(ctrl_arm, [])
    for a, rs in by_arm.items():
        if a != "w7pi05" and base:
            out["paired_vs_w7pi05"][a] = h10.summarize_paired_vs_base(base, rs)
        if a != ctrl_arm and ctrl:
            out["paired_vs_ctrl"][a] = h10.summarize_paired_vs_base(ctrl, rs)
        mc: Dict[str, Any] = {}
        for col in ("t100_cities", "t200_cities", "t100_sci", "t150_sci", "t200_sci", "t200_wonders", "true_bankrupt_turns", "unhappy_turns"):
            vals = [float(r[col]) for r in rs if r.get("ok") and r.get(col) is not None]
            if vals:
                mc[col] = round(float(np.mean(vals)), 2)
        out["macro_curves"][a] = mc
    return out


def run_cpu_eval(
    out_dir: Path,
    arm_ckpts: Sequence[Tuple[str, Path]],
    *,
    binary: Path,
    seed_base: int,
    seeds_per_map: int,
    vms: int,
    workers: int,
    owner: str,
    claims_dir: Path,
) -> List[Dict[str, Any]]:
    run_id = f"p1_stueval_{int(time.time())}"
    claimed: List[Tuple[str, str]] = []
    started: List[Tuple[str, str]] = []
    all_ckpts = list({p.resolve() for _, p in arm_ckpts})
    with fleet._termination_signal_guard("p1_stu_eval"):
        try:
            _t, claimed, owner = fleet.select_and_claim_vms(
                vms=int(vms) + 4,
                use_claims=True,
                claims_dir=claims_dir,
                claim_owner=owner,
                claim_ttl_sec=3600.0,
                note="p1_student_searchfree_eval",
            )
            started = list(claimed)
            def _safe_start_vm(nz: Tuple[str, str]) -> Dict[str, Any]:
                try:
                    return fleet._start_and_prepare_vm(
                        nz[0], nz[1], binary=str(binary), checkpoint=all_ckpts[0], champion=None, run_id=run_id
                    )
                except Exception as exc:
                    print(f"[p1-stu-eval] VM {nz[0]} prep failed ({exc}); skipping.", flush=True)
                    return {"name": nz[0], "zone": nz[1], "usable": False, "error": str(exc)}

            with concurrent.futures.ThreadPoolExecutor(max_workers=len(claimed) or 1) as ex:
                infos = list(ex.map(_safe_start_vm, claimed))
            usable = [i for i in infos if i and i.get("usable")][: int(vms)]
            use_names = {i["name"] for i in usable}
            spare = [nz for nz in claimed if nz[0] not in use_names]
            if spare:
                fleet._stop_vms_checked(spare)
                fleet.release_vm_claims(spare, claims_dir=claims_dir, owner=owner)
                started = fleet.without_released_vms(started, spare)
                claimed = fleet.without_released_vms(claimed, spare)
            if not usable:
                raise RuntimeError("No usable CPU VMs for student eval")

            n_sh = len(usable)
            print(f"[p1-stu-eval] {n_sh} VMs usable: {[i['name'] for i in usable]}", flush=True)

            def _run_sh(si_info: Tuple[int, Dict[str, Any]]) -> Dict[str, Any]:
                si, info = si_info
                ip, rr = info["ip"], info["remote_root"]
                ssh = " ".join(fleet._ssh_base(ip)).replace("ssh -n", "ssh", 1)
                code_cmd = f"set -o pipefail; tar -C {REPO_ROOT} --exclude=__pycache__ -cf - scripts src | {ssh} 'tar -C {rr} -xf -'"
                subprocess.run(["bash", "-c", code_cmd], check=True, timeout=600)
                fleet._scp_to(all_ckpts, ip, f"{rr}/weights")
                remote_arms = [[a, f"{rr}/weights/{p.name}"] for a, p in arm_ckpts]
                arms_local = out_dir / f"remote_arms_{si:02d}.json"
                arms_local.write_text(json.dumps(remote_arms))
                fleet._scp_to([arms_local], ip, f"{rr}/out")
                remote_cmd = (
                    f"cd {rr} && PYTHONPATH={rr}/scripts:{rr}/src "
                    f"LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libmimalloc.so.2 "
                    f"python3 -u scripts/fc_p1_student_train_eval.py --mode eval-worker "
                    f"--shard-idx {si} --num-shards {n_sh} --out-dir {rr}/out "
                    f"--binary {info['binary']} --arms-json {rr}/out/{arms_local.name} "
                    f"--db-path {fleet.DEFAULT_DB} --lua-root {fleet.DEFAULT_LUA} "
                    f"--seed-base {int(seed_base)} --seeds-per-map {int(seeds_per_map)} "
                    f"--workers {int(workers)}"
                )
                r = subprocess.run([*fleet._ssh_base(ip), remote_cmd], capture_output=True, text=True, timeout=2400)
                (out_dir / f"eval_shard_{si:02d}.log").write_text((r.stdout or "") + "\n--- STDERR ---\n" + (r.stderr or ""))
                pulled = False
                try:
                    fleet._scp_from(ip, f"{rr}/out/eval_shard_{si:02d}.json", out_dir / f"eval_shard_{si:02d}.json")
                    pulled = True
                except Exception as exc:
                    print(f"[p1-stu-eval] shard {si} pull failed: {exc}", flush=True)
                return {"shard": si, "vm": info["name"], "rc": r.returncode, "pulled": pulled}

            with concurrent.futures.ThreadPoolExecutor(max_workers=n_sh) as ex:
                return list(ex.map(_run_sh, list(enumerate(usable))))
        finally:
            td = {}
            if started:
                td["stop"] = fleet._stop_vms_checked(started)
            if claimed:
                td["release"] = fleet.release_vm_claims(claimed, claims_dir=claims_dir, owner=owner)
            (out_dir / "eval_teardown.json").write_text(json.dumps(td, indent=2))


def main() -> int:
    ap = argparse.ArgumentParser(description="P1 Student GPU Distillation + Search-Free Unseen King Eval")
    ap.add_argument("--mode", choices=["run", "eval-worker"], default="run")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--binary", default=DEFAULT_PINNED_BINARY)
    ap.add_argument("--init-cvfc", default=ei.DEFAULT_W7_CKPT)
    ap.add_argument("--preserve-npz", default=str(REPO_ROOT / "runs/track14_distill_v1/data/preserve_turn0_40k.npz"))
    ap.add_argument("--arm", action="append", default=[], help="NAME=PATH_TO_NPZ (repeatable)")
    ap.add_argument("--max-steps", type=int, default=600)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--preserve-coef", type=float, default=0.25)
    ap.add_argument("--sub12-kl-coef", type=float, default=2.0)
    ap.add_argument("--disagree-only-ce", action="store_true")
    ap.add_argument("--warmup-steps", type=int, default=100)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--seed-base", type=int, default=8800001)
    ap.add_argument("--seeds-per-map", type=int, default=12)
    ap.add_argument("--vms", type=int, default=20)
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--arms-json", default="")
    ap.add_argument("--db-path", default=str(fleet.DEFAULT_DB))
    ap.add_argument("--lua-root", default=str(fleet.DEFAULT_LUA))
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    args = ap.parse_args()

    if args.mode == "eval-worker":
        run_eval_worker(args)
        return 0

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    arm_datasets = _parse_arm_specs(args.arm)
    preserve_npz = Path(args.preserve_npz).resolve()
    if not preserve_npz.is_file():
        t14.build_compact_preserve_npz(t14.DEFAULT_PRESERVE_SRC, preserve_npz, max_rows=40000)
    init_cvfc = Path(args.init_cvfc).resolve()
    binary = Path(args.binary).resolve()
    owner = f"fc_p1stu:{os.getpid()}"
    claims_dir = fleet.DEFAULT_CLAIMS_DIR

    if args.eval_only:
        gpu_path = out_dir / "gpu_summary.json"
        gpu_results = json.loads(gpu_path.read_text()) if gpu_path.is_file() else {}
    else:
        gpu_results = run_gpu_distill(
            out_dir,
            arm_datasets,
            preserve_npz=preserve_npz,
            init_cvfc=init_cvfc,
            max_steps=args.max_steps,
            lr=args.lr,
            preserve_coef=args.preserve_coef,
            sub12_kl_coef=args.sub12_kl_coef,
            disagree_only_ce=bool(args.disagree_only_ce),
            warmup_steps=int(args.warmup_steps),
            owner=owner,
            claims_dir=claims_dir,
        )
    arm_ckpts: List[Tuple[str, Path]] = [("w7pi05", init_cvfc)] + [
        (name, out_dir / "checkpoints" / f"{name}.cvfc") for name, _ in arm_datasets
    ]
    sh_res = run_cpu_eval(
        out_dir,
        arm_ckpts,
        binary=binary,
        seed_base=args.seed_base,
        seeds_per_map=args.seeds_per_map,
        vms=args.vms,
        workers=args.workers,
        owner=owner,
        claims_dir=claims_dir,
    )
    summary = summarize_eval(out_dir, gpu_results)
    summary["shards"] = sh_res
    summary["binary"] = str(binary)
    summary["seed_base"] = int(args.seed_base)
    (out_dir / "student_eval_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)
    return 0 if all(s["rc"] == 0 and s["pulled"] for s in sh_res) else 1


if __name__ == "__main__":
    raise SystemExit(main())
