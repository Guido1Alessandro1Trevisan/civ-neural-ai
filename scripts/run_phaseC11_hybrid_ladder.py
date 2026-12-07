#!/usr/bin/env python3
"""Phase C-11: Hybrid Backward Informative-Save (Adaptive 2->4 Branch) + Fixed-Anchor R-NaD RL Ladder.

Synthesizes every causal discovery from Steering 2026-12-07:
  1. Starts from our 2x2 Factorial Arm D winner (`cf_trade_plus_sci_safe_c6.cvfc`, +113.6 H2H, cp_leak=0).
  2. Collects Adaptive 2->4 Branch CRN GRPO trajectories on 78 live King/Emperor/Deity/Prince
     informative saves (`scripts/fc_informative_save_rl.py collect-branches`).
  3. Mixes 50% Informative-Save branches + 50% clean Turn-0 CRN batch (`cf_k4_outcome_var` / fresh Turn-0)
     so early openings (T0-T65) AND mid/endgame defense/closing improve together!
  4. Trains with **Fixed-Anchor `preserve_kl = 0.25`** anchored to `anchor_cvfc` (causally proven to prevent
     post-Iter-6 drift!) + Moving R-NaD (`0.05`) + V-Trace IS (`--use-behavior-logp`) + Space CE (`0.12`).
  5. Unconditionally stops all Spot CPU VMs and `civ5-rl-learner` between every step!
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
SSH_KEY = str(Path.home() / ".ssh" / "civ5_gcp_ed25519")
GPU_VM = "civ5-rl-learner"
GPU_ZONE = "us-central1-a"
GPU_IP = "10.128.0.6"
GCP_PROJECT = "reinforcenow"


def _run(cmd: Sequence[str], *, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(list(cmd), check=check)


def _train_hybrid_iter_on_gpu(
    *,
    iter_idx: int,
    init_cvfc: Path,
    anchor_cvfc: Path,
    branch_batch: Path,
    turn0_batch: Optional[Path],
    out_cvfc: Path,
    metrics_json: Path,
    preserve_coef: float,
    ema_kl_coef: float,
    space_coef: float,
    lr: float,
    epochs: int,
    target_kl: float,
    seed: int,
) -> Dict[str, Any]:
    """Boot `civ5-rl-learner` (auto 1g->2g->4g), train 1 fixed-anchor R-NaD iteration, and UNCONDITIONALLY stop GPU VM."""
    try:
        print(f"\n[c11 iter {iter_idx}] Starting {GPU_VM} (auto 1g->2g->4g)...", flush=True)
        started = False
        for mtype in ("a2-highgpu-1g", "a2-highgpu-2g", "a2-highgpu-4g"):
            subprocess.run(
                ["gcloud", "compute", "instances", "set-machine-type", GPU_VM, f"--zone={GPU_ZONE}", f"--machine-type={mtype}", f"--project={GCP_PROJECT}", "--quiet"],
                capture_output=True, text=True,
            )
            r = subprocess.run(
                ["gcloud", "compute", "instances", "start", GPU_VM, f"--zone={GPU_ZONE}", f"--project={GCP_PROJECT}", "--quiet"],
                capture_output=True, text=True,
            )
            if r.returncode == 0:
                print(f"[c11 iter {iter_idx}] Started {GPU_VM} as {mtype}", flush=True)
                started = True
                break
        if not started:
            raise RuntimeError(f"All A100 types stocked out in {GPU_ZONE}")

        for _ in range(40):
            chk = subprocess.run(
                ["ssh", "-i", SSH_KEY, "-o", "StrictHostKeyChecking=no", "-o", "ConnectTimeout=5", f"guido@{GPU_IP}", "nvidia-smi -L"],
                capture_output=True, text=True,
            )
            if chk.returncode == 0:
                break
            time.sleep(3)
        else:
            raise RuntimeError("SSH timeout on civ5-rl-learner")

        remote_dir = f"/home/guido/civ/runs/c11_ladder/iter_{iter_idx:02d}"
        _run(["ssh", "-i", SSH_KEY, "-o", "StrictHostKeyChecking=no", f"guido@{GPU_IP}", f"mkdir -p {remote_dir}"])
        _run(["scp", "-q", "-i", SSH_KEY, "-o", "StrictHostKeyChecking=no", str(REPO_ROOT / "scripts" / "fc_real_bnw_rl.py"), f"guido@{GPU_IP}:/home/guido/civ/scripts/fc_real_bnw_rl.py"])
        _run(["scp", "-q", "-i", SSH_KEY, "-o", "StrictHostKeyChecking=no", str(init_cvfc), f"guido@{GPU_IP}:{remote_dir}/init.cvfc"])
        _run(["scp", "-q", "-i", SSH_KEY, "-o", "StrictHostKeyChecking=no", str(anchor_cvfc), f"guido@{GPU_IP}:{remote_dir}/anchor.cvfc"])
        _run(["scp", "-q", "-i", SSH_KEY, "-o", "StrictHostKeyChecking=no", str(branch_batch), f"guido@{GPU_IP}:{remote_dir}/branch_batch.npz"])

        batches_arg = f"{remote_dir}/branch_batch.npz"
        if turn0_batch is not None and turn0_batch.is_file():
            # Upload Turn-0 batch once into shared cache dir
            remote_t0 = f"/home/guido/civ/runs/c11_ladder/{turn0_batch.name}"
            chk_t0 = subprocess.run(
                ["ssh", "-i", SSH_KEY, "-o", "StrictHostKeyChecking=no", f"guido@{GPU_IP}", f"test -f {remote_t0}"],
                capture_output=True,
            )
            if chk_t0.returncode != 0:
                _run(["scp", "-q", "-i", SSH_KEY, "-o", "StrictHostKeyChecking=no", str(turn0_batch), f"guido@{GPU_IP}:{remote_t0}"])
            batches_arg = f"{remote_dir}/branch_batch.npz,{remote_t0}"

        train_cmd = (
            f"set -euo pipefail && cd /home/guido/civ && "
            f"export CUDA_HOME=$(ls -d /usr/local/cuda /usr/local/cuda-* 2>/dev/null | head -n 1) && "
            f"export PATH=\"$HOME/.local/bin:$CUDA_HOME/bin:$PATH\" && "
            f"CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src:scripts python3 scripts/fc_real_bnw_rl.py train "
            f"--init-cvfc {remote_dir}/init.cvfc --ref-cvfc {remote_dir}/anchor.cvfc "
            f"--rl-batch {batches_arg} "
            f"--preserve-bank /home/guido/civ/data/real_bnw_v20_bank/preserve_bank_820001_820012.npz "
            f"--preserve-coef {preserve_coef} --preserve-batch 512 "
            f"--ema-kl-coef {ema_kl_coef} --use-behavior-logp "
            f"--space-bank /home/guido/civ/data/space_closing_demos_v2/space_v2_train.npz "
            f"--space-coef {space_coef} --space-turn-aug "
            f"--loss ppo --crn-grpo --epochs {epochs} --minibatch-size 1024 "
            f"--lr {lr} --clip-eps 0.15 --ent-coef 0.005 --target-kl {target_kl} --seed {seed} "
            f"--out-cvfc {remote_dir}/out.cvfc --metrics-json {remote_dir}/metrics.json"
        )
        _run(["ssh", "-i", SSH_KEY, "-o", "StrictHostKeyChecking=no", f"guido@{GPU_IP}", train_cmd])

        out_cvfc.parent.mkdir(parents=True, exist_ok=True)
        _run(["scp", "-q", "-i", SSH_KEY, "-o", "StrictHostKeyChecking=no", f"guido@{GPU_IP}:{remote_dir}/out.cvfc", str(out_cvfc)])
        _run(["scp", "-q", "-i", SSH_KEY, "-o", "StrictHostKeyChecking=no", f"guido@{GPU_IP}:{remote_dir}/metrics.json", str(metrics_json)])
        return json.loads(metrics_json.read_text(encoding="utf-8"))
    finally:
        print(f"[c11 iter {iter_idx}] Unconditionally stopping {GPU_VM}...", flush=True)
        subprocess.run(
            ["gcloud", "compute", "instances", "stop", GPU_VM, f"--zone={GPU_ZONE}", f"--project={GCP_PROJECT}", "--quiet"],
            capture_output=True, text=True,
        )
        print(f"[c11 iter {iter_idx}] {GPU_VM} STOPPED ($0.00/hr).", flush=True)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Phase C-11 Hybrid Informative-Save + Fixed-Anchor R-NaD Ladder")
    ap.add_argument("--init-cvfc", required=True)
    ap.add_argument("--anchor-cvfc", required=True)
    ap.add_argument("--save-manifest", required=True)
    ap.add_argument("--turn0-batch", default="")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--iters", type=int, default=4)
    ap.add_argument("--start-iter", type=int, default=1)
    ap.add_argument("--preserve-coef", type=float, default=0.25)
    ap.add_argument("--ema-kl-coef", type=float, default=0.05)
    ap.add_argument("--space-coef", type=float, default=0.12)
    ap.add_argument("--lr", type=float, default=2.0e-5)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--target-kl", type=float, default=0.025)
    ap.add_argument("--vms", type=int, default=6)
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hist_p = out_dir / "c11_ladder_history.json"
    history: List[Dict[str, Any]] = json.loads(hist_p.read_text(encoding="utf-8")) if hist_p.is_file() else []
    cur_ckpt = Path(args.init_cvfc)
    anchor_ckpt = Path(args.anchor_cvfc)
    t0_batch = Path(args.turn0_batch) if args.turn0_batch else None

    for it in range(args.start_iter, args.start_iter + args.iters):
        t0 = time.monotonic()
        it_dir = out_dir / f"iter_{it:02d}"
        next_ckpt = it_dir / f"c11_hybrid_iter{it:02d}.cvfc"
        if next_ckpt.is_file():
            print(f"[c11 iter {it}] Already completed ({next_ckpt.name}); advancing.", flush=True)
            cur_ckpt = next_ckpt
            continue

        br_dir = it_dir / "branches"
        br_npz = br_dir / "save_branches_rl_batch.npz"
        br_man = br_dir / "branches_manifest.json"
        if br_npz.is_file() and br_man.is_file():
            print(f"[c11 iter {it}] Reusing already-collected branch batch: {br_npz}", flush=True)
        else:
            env = os.environ.copy()
            env["PYTHONPATH"] = str(REPO_ROOT / "src")
            _run([
                sys.executable, str(REPO_ROOT / "scripts" / "fc_informative_save_rl.py"), "collect-branches",
                "--checkpoint", str(cur_ckpt),
                "--save-manifest", str(args.save_manifest),
                "--out-dir", str(br_dir),
                "--conseq-thresh", "0.18",
                "--iter-salt", str(it),
                "--gamma-turn", "0.996",
                "--unit-keep-prob", "0.22",
                "--micro-keep-prob", "0.14",
                "--max-samples", "140000",
                "--vms", str(args.vms),
                "--fleet-offset", "0",
            ])

        manifest = json.loads(br_man.read_text(encoding="utf-8"))
        metrics = _train_hybrid_iter_on_gpu(
            iter_idx=it,
            init_cvfc=cur_ckpt,
            anchor_cvfc=anchor_ckpt,
            branch_batch=br_npz,
            turn0_batch=t0_batch,
            out_cvfc=next_ckpt,
            metrics_json=it_dir / "train_metrics.json",
            preserve_coef=args.preserve_coef,
            ema_kl_coef=args.ema_kl_coef,
            space_coef=args.space_coef,
            lr=args.lr,
            epochs=args.epochs,
            target_kl=args.target_kl,
            seed=1100 + it,
        )

        # Clean up bulky raw .fct1.gz after training
        shutil.rmtree(br_dir / "raw", ignore_errors=True)
        if br_npz.exists():
            br_npz.unlink()

        rec = {
            "iter": it,
            "wall_s": round(time.monotonic() - t0, 1),
            "init_ckpt": str(cur_ckpt),
            "out_ckpt": str(next_ckpt),
            "branches": {k: v for k, v in manifest.items() if k != "batch"},
            "train": metrics,
        }
        history.append(rec)
        hist_p.write_text(json.dumps(history, indent=2), encoding="utf-8")
        print(f"[c11 iter {it} DONE in {rec['wall_s']}s] branches={rec['branches']} train={metrics.get('last_epoch')}", flush=True)
        cur_ckpt = next_ckpt

    print(f"\n=== PHASE C-11 HYBRID LADDER COMPLETE -> {cur_ckpt} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
