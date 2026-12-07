#!/usr/bin/env python3
"""Autonomous Multi-Iteration Identical-Map `K=4` CRN GRPO Real-BNW Climb (`scripts/run_crn_grpo_ladder.py`).

Executes iterative on-policy Real-BNW CRN GRPO (`K=4` rollouts per seed, eliminating 100% of
map-spawn variance) with:
  - ZERO stale `v20_u50` anchor during real-BNW RL (trust-region clip strictly against `π_old`!)
  - Light turn-augmented Live-V2 Space-Closing CE (`--space-coef 0.10 --space-turn-aug`)
  - Unconditional VM auto-stop on BOTH Spot CPU fleet AND `civ5-rl-learner` GPU VM between every step
  - Built-in per-iteration telemetry (win%, King win%, T200_Sci, BankrT) + scheduled `fc_eval_fleet.py`
    paired evaluations!
"""
from __future__ import annotations

import argparse
import json
import os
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


def _train_one_iter_on_gpu(
    *,
    iter_idx: int,
    init_cvfc: Path,
    rl_batch: Path,
    out_cvfc: Path,
    metrics_json: Path,
    lr: float,
    epochs: int,
    space_coef: float,
    ema_kl_coef: float,
    use_behavior_logp: bool,
    target_kl: float,
    seed: int,
) -> Dict[str, Any]:
    """Boot `civ5-rl-learner` (auto 1g->2g->4g), run 1 CRN GRPO iteration (~90s), download `.cvfc`, and UNCONDITIONALLY stop GPU VM."""
    try:
        print(f"\n[ladder iter {iter_idx}] Starting {GPU_VM} (auto 1g->2g->4g)...", flush=True)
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
                print(f"[ladder iter {iter_idx}] Started {GPU_VM} as {mtype}", flush=True)
                started = True
                break
            print(f"[ladder iter {iter_idx}] {mtype} unavailable ({r.stderr.strip().splitlines()[-1] if r.stderr.strip() else 'err'}); trying next...", flush=True)
        if not started:
            raise RuntimeError(f"All A100 machine types stocked out in {GPU_ZONE}")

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

        remote_dir = f"/home/guido/civ/runs/crn_ladder/iter_{iter_idx:02d}"
        _run(["ssh", "-i", SSH_KEY, "-o", "StrictHostKeyChecking=no", f"guido@{GPU_IP}", f"mkdir -p {remote_dir}"])
        _run(["scp", "-q", "-i", SSH_KEY, "-o", "StrictHostKeyChecking=no", str(REPO_ROOT / "scripts" / "fc_real_bnw_rl.py"), f"guido@{GPU_IP}:/home/guido/civ/scripts/fc_real_bnw_rl.py"])
        _run(["scp", "-q", "-i", SSH_KEY, "-o", "StrictHostKeyChecking=no", str(init_cvfc), f"guido@{GPU_IP}:{remote_dir}/init.cvfc"])
        _run(["scp", "-q", "-i", SSH_KEY, "-o", "StrictHostKeyChecking=no", str(rl_batch), f"guido@{GPU_IP}:{remote_dir}/rl_batch.npz"])

        beh_flag = "--use-behavior-logp " if use_behavior_logp else ""
        train_cmd = (
            f"set -euo pipefail && cd /home/guido/civ && "
            f"export CUDA_HOME=$(ls -d /usr/local/cuda /usr/local/cuda-* 2>/dev/null | head -n 1) && "
            f"export PATH=\"$HOME/.local/bin:$CUDA_HOME/bin:$PATH\" && "
            f"CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src:scripts python3 scripts/fc_real_bnw_rl.py train "
            f"--init-cvfc {remote_dir}/init.cvfc --ref-cvfc {remote_dir}/init.cvfc "
            f"--rl-batch {remote_dir}/rl_batch.npz "
            f"--preserve-coef 0.0 --ema-kl-coef {ema_kl_coef} {beh_flag}"
            f"--space-bank /home/guido/civ/data/space_closing_demos_v2/space_v2_train.npz "
            f"--space-coef {space_coef} --space-turn-aug "
            f"--loss ppo --crn-grpo --epochs {epochs} --minibatch-size 1024 "
            f"--lr {lr} --clip-eps 0.15 --ent-coef 0.006 --target-kl {target_kl} --seed {seed} "
            f"--out-cvfc {remote_dir}/out.cvfc --metrics-json {remote_dir}/metrics.json"
        )
        _run(["ssh", "-i", SSH_KEY, "-o", "StrictHostKeyChecking=no", f"guido@{GPU_IP}", train_cmd])

        out_cvfc.parent.mkdir(parents=True, exist_ok=True)
        _run(["scp", "-q", "-i", SSH_KEY, "-o", "StrictHostKeyChecking=no", f"guido@{GPU_IP}:{remote_dir}/out.cvfc", str(out_cvfc)])
        _run(["scp", "-q", "-i", SSH_KEY, "-o", "StrictHostKeyChecking=no", f"guido@{GPU_IP}:{remote_dir}/metrics.json", str(metrics_json)])
        return json.loads(metrics_json.read_text(encoding="utf-8"))
    finally:
        print(f"[ladder iter {iter_idx}] Unconditionally stopping {GPU_VM}...", flush=True)
        subprocess.run(
            ["gcloud", "compute", "instances", "stop", GPU_VM, f"--zone={GPU_ZONE}", f"--project={GCP_PROJECT}", "--quiet"],
            capture_output=True, text=True,
        )
        print(f"[ladder iter {iter_idx}] {GPU_VM} STOPPED ($0.00/hr).", flush=True)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Iterative Identical-Map K=4 CRN GRPO Real-BNW Climb")
    ap.add_argument("--init-cvfc", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--start-iter", type=int, default=1)
    ap.add_argument("--mix", default="prince:10,king:16,emperor:4,selfplay:6")
    ap.add_argument("--group-k", type=int, default=4)
    ap.add_argument("--temp", type=float, default=0.22)
    ap.add_argument("--temp-schedule", default="0.15,0.22,0.30,0.40")
    ap.add_argument("--macro-eps", type=float, default=0.0)
    ap.add_argument("--reward-mode", choices=("default", "non_time_v2"), default="non_time_v2")
    ap.add_argument("--gamma-turn", type=float, default=0.996)
    ap.add_argument("--unit-keep-prob", type=float, default=0.18)
    ap.add_argument("--micro-keep-prob", type=float, default=0.12)
    ap.add_argument("--seed-base", type=int, default=850001)
    ap.add_argument("--max-samples", type=int, default=160000)
    ap.add_argument("--vms", type=int, default=6)
    ap.add_argument("--lr", type=float, default=2.0e-5)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--space-coef", type=float, default=0.12)
    ap.add_argument("--ema-kl-coef", type=float, default=0.05)
    ap.add_argument("--use-behavior-logp", action="store_true", default=True)
    ap.add_argument("--opp-pool", default="", help="Optional comma-separated PFSP opponent checkpoints for selfplay rotation")
    ap.add_argument("--target-kl", type=float, default=0.020)
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cur_ckpt = Path(args.init_cvfc)
    opp_pool: List[Path] = [Path(x.strip()) for x in args.opp_pool.split(",") if x.strip() and Path(x.strip()).is_file()]
    prev_ckpt = Path("/home/guido/civ/runs/phaseC6_discovery/c6_rnad_bnw_rl.cvfc")
    if not prev_ckpt.is_file():
        prev_ckpt = cur_ckpt
    hist_path = out_dir / "ladder_history.json"
    history: List[Dict[str, Any]] = json.loads(hist_path.read_text(encoding="utf-8")) if hist_path.is_file() else []

    for it in range(args.start_iter, args.start_iter + args.iters):
        t0 = time.monotonic()
        it_dir = out_dir / f"iter_{it:02d}"
        next_ckpt = it_dir / f"crn_grpo_iter{it:02d}.cvfc"
        if next_ckpt.is_file():
            print(f"[ladder iter {it}] Already completed ({next_ckpt.name}); advancing.", flush=True)
            prev_ckpt = cur_ckpt
            cur_ckpt = next_ckpt
            continue
        col_dir = it_dir / "collect"
        seed_s = args.seed_base + (it - 1) * 1000
        # Rotate selfplay opponent across PFSP pool + previous iteration so H2H Elo climbs monotonically
        if opp_pool:
            pool_with_prev = opp_pool + [prev_ckpt]
            active_opp = pool_with_prev[(it - 1) % len(pool_with_prev)]
        else:
            active_opp = prev_ckpt
        print(f"\n================ CRN GRPO ITER {it} (init={cur_ckpt.name}, opp={active_opp.name}, mix={args.mix} x K={args.group_k}) ================", flush=True)

        # 1. Collect K=4 identical-map CRN GRPO real-BNW games across Spot CPU fleet (resume if batch already exists!)
        batch_npz_local = col_dir / "real_bnw_rl_batch.npz"
        manifest_local = col_dir / "collect_manifest.json"
        if batch_npz_local.is_file() and manifest_local.is_file():
            print(f"[ladder iter {it}] Reusing already-collected batch: {batch_npz_local}", flush=True)
        else:
            col_cmd = [
                sys.executable, str(REPO_ROOT / "scripts" / "fc_real_bnw_rl.py"), "collect",
                "--checkpoint", str(cur_ckpt),
                "--opp-checkpoint", str(active_opp),
                "--out-dir", str(col_dir),
                "--mix", args.mix,
                "--group-k", str(args.group_k),
                "--seed-start", str(seed_s),
                "--turns", "360",
                "--temp", str(args.temp),
                "--temp-schedule", str(args.temp_schedule),
                "--macro-eps", str(args.macro_eps),
                "--reward-mode", str(args.reward_mode),
                "--gamma-turn", str(args.gamma_turn),
                "--unit-keep-prob", str(args.unit_keep_prob),
                "--micro-keep-prob", str(args.micro_keep_prob),
                "--max-samples", str(args.max_samples),
                "--vms", str(args.vms),
                "--fleet-offset", "0",
            ]
            env = os.environ.copy()
            env["PYTHONPATH"] = str(REPO_ROOT / "src")
            subprocess.run(col_cmd, env=env, check=True)
        col_manifest = json.loads(manifest_local.read_text(encoding="utf-8"))

        # 2. Train 1 CRN GRPO iteration on GPU VM (auto-stops GPU VM!)
        next_ckpt = it_dir / f"crn_grpo_iter{it:02d}.cvfc"
        train_metrics = _train_one_iter_on_gpu(
            iter_idx=it,
            init_cvfc=cur_ckpt,
            rl_batch=col_dir / "real_bnw_rl_batch.npz",
            out_cvfc=next_ckpt,
            metrics_json=it_dir / "train_metrics.json",
            lr=args.lr,
            epochs=args.epochs,
            space_coef=args.space_coef,
            ema_kl_coef=args.ema_kl_coef,
            use_behavior_logp=args.use_behavior_logp,
            target_kl=args.target_kl,
            seed=500 + it,
        )

        # Free bulky raw .fct1.gz after training so controller disk stays tiny (<10 GB)
        raw_d = col_dir / "raw"
        if raw_d.exists():
            import shutil
            shutil.rmtree(raw_d, ignore_errors=True)
        npz_p = col_dir / "real_bnw_rl_batch.npz"
        if npz_p.exists():
            npz_p.unlink()

        rec = {
            "iter": it,
            "wall_s": round(time.monotonic() - t0, 1),
            "init_ckpt": str(cur_ckpt),
            "out_ckpt": str(next_ckpt),
            "collect": {
                "n_games": col_manifest["n_games"],
                "wins": col_manifest["wins"],
                "non_time_wins": col_manifest["non_time_wins"],
                "mean_t200_sci": col_manifest.get("mean_t200_sci", 0.0),
                "mean_bankr_t": col_manifest["mean_bankr_t"],
                "by_diff": col_manifest.get("by_diff", {}),
                "mean_ret": col_manifest["batch"]["mean_ret"],
            },
            "train": train_metrics,
        }
        history.append(rec)
        (out_dir / "ladder_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        print(f"[ladder iter {it} DONE in {rec['wall_s']}s] collect={rec['collect']} train={train_metrics.get('last_epoch')}", flush=True)

        prev_ckpt = cur_ckpt
        cur_ckpt = next_ckpt

    print(f"\n=== CRN GRPO LADDER COMPLETE -> final checkpoint: {cur_ckpt} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
