#!/usr/bin/env python3
"""Phase C-12 Controlled Pure-Neural Discovery Factorial (`scripts/run_phaseC12_discovery_factorial.py`).

Tests the 3 newly diagnosed macro bottlenecks (discovered via pure CPU forensics on Arm D):
  - Arm P (`prod_solvency_sci_only`): SUB 1 ONLY — eliminate 37-42% World-Wonder addiction,
    boost National Wonders (NC/Oxford), Non-WW Science/Food/Prod buildings, Trade units,
    and add solvency brake on non-threat unit spam (`unitCostRatio > 0.65`).
  - Arm R (`policy_rationalism_only`): SUB 6 ONLY — Tradition -> Rationalism (17.5% -> 90%+)
    -> Order/Freedom Ideology + Science/Happiness tenets; kill Tradition+Liberty branch sprawl.
  - Arm B (`purchase_smart_only`): SUB 3 ONLY — break 94.4% passive cHold; Faith-buy Great
    Scientists (3.9% -> 85%+), emergency defenders/walls under threat, Spaceship parts, Sci bldgs.
  - Arm ALL (`deity_sci_solvency_combo`): SUB 1 + SUB 3 + SUB 6 combined on top of our
    verified `SUB 2 + SUB 8` champion, tightly KL-anchored on all untouched subsystems.

Trains all 4 pure-neural `.cvfc v1` arms in ONE GPU boot (~5.5 min, ~$0.35), unconditionally
stops `civ5-rl-learner` in `finally:`, and prints PRE/POST subsystem audit metrics.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

GCP_PROJECT = os.environ.get("CIV5_GCP_PROJECT", "reinforcenow")
SSH_KEY = str(Path.home() / ".ssh" / "civ5_gcp_ed25519")
LEARNER_VM = "civ5-rl-learner"
LEARNER_ZONE = "us-central1-a"

ARMS: Tuple[Tuple[str, str], ...] = (
    ("armP_prod_solvency_sci", "prod_solvency_sci_only"),
    ("armR_policy_rationalism", "policy_rationalism_only"),
    ("armB_purchase_smart", "purchase_smart_only"),
    ("armALL_deity_sci_solvency", "deity_sci_solvency_combo"),
)


def _run(cmd: Sequence[str], check: bool = True, capture: bool = False) -> subprocess.CompletedProcess:
    return subprocess.run(
        list(cmd),
        check=check,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.PIPE if capture else None,
        text=True,
    )


def _ssh_opts() -> List[str]:
    return [
        "-i", SSH_KEY,
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null",
        "-o", "ConnectTimeout=15",
        "-o", "ServerAliveInterval=30",
    ]


def _start_learner() -> str:
    """Start civ5-rl-learner with 1g->2g->4g auto-fallback, return external/internal IP."""
    for mtype in ("a2-highgpu-1g", "a2-highgpu-2g", "a2-highgpu-4g"):
        r = _run([
            "gcloud", "compute", "instances", "start", LEARNER_VM,
            "--zone", LEARNER_ZONE, "--project", GCP_PROJECT,
        ], check=False, capture=True)
        if r.returncode == 0:
            break
        err = (r.stderr or "") + (r.stdout or "")
        if "ZONE_RESOURCE_POOL_EXHAUST" in err or "does not have enough resources" in err:
            next_idx = ("a2-highgpu-1g", "a2-highgpu-2g", "a2-highgpu-4g").index(mtype) + 1
            if next_idx < 3:
                nxt = ("a2-highgpu-1g", "a2-highgpu-2g", "a2-highgpu-4g")[next_idx]
                print(f"[c12-train] {mtype} stocked out; switching to {nxt}...", flush=True)
                _run([
                    "gcloud", "compute", "instances", "set-machine-type", LEARNER_VM,
                    "--zone", LEARNER_ZONE, "--project", GCP_PROJECT,
                    "--machine-type", nxt,
                ], check=True)
                continue
        raise RuntimeError(f"Failed to start {LEARNER_VM}: {err[:500]}")

    ip = _run([
        "gcloud", "compute", "instances", "describe", LEARNER_VM,
        "--zone", LEARNER_ZONE, "--project", GCP_PROJECT,
        "--format=value(networkInterfaces[0].networkIP)",
    ], check=True, capture=True).stdout.strip()
    for _ in range(40):
        probe = _run(["ssh", *_ssh_opts(), f"guido@{ip}", "echo ok"], check=False, capture=True)
        if probe.returncode == 0:
            print(f"[c12-train] {LEARNER_VM} online at {ip}", flush=True)
            return ip
        time.sleep(3)
    raise RuntimeError(f"{LEARNER_VM} at {ip} did not become SSH-ready")


def _stop_learner() -> None:
    print(f"[c12-train] Unconditionally stopping {LEARNER_VM}...", flush=True)
    _run([
        "gcloud", "compute", "instances", "stop", LEARNER_VM,
        "--zone", LEARNER_ZONE, "--project", GCP_PROJECT, "--quiet",
    ], check=False)
    # Reset back to 1g if it fell back to 2g/4g so future runs stay cheap
    _run([
        "gcloud", "compute", "instances", "set-machine-type", LEARNER_VM,
        "--zone", LEARNER_ZONE, "--project", GCP_PROJECT,
        "--machine-type", "a2-highgpu-1g",
    ], check=False, capture=True)
    print(f"[c12-train] {LEARNER_VM} STOPPED ($0.00/hr).", flush=True)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Train Phase C-12 Discovery Factorial arms on single A100 boot")
    ap.add_argument("--init-cvfc", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--steps", type=int, default=650)
    ap.add_argument("--lr", type=float, default=4.0e-5)
    ap.add_argument("--preserve-weight", type=float, default=2.2)
    ap.add_argument("--space-coef", type=float, default=0.25)
    ap.add_argument("--extra-bank", default="", help="Optional local .npz bank to upload & include")
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    init_cvfc = Path(args.init_cvfc).resolve()
    if not init_cvfc.exists():
        raise FileNotFoundError(init_cvfc)

    t0 = time.monotonic()
    ip = _start_learner()
    try:
        rem_dir = "/home/guido/civ/runs/c12_discovery"
        _run(["ssh", *_ssh_opts(), f"guido@{ip}", f"mkdir -p {rem_dir}"], check=True)
        # Sync updated script + init checkpoint
        _run(["scp", *_ssh_opts(), "/home/guido/civ/scripts/fc_macro_explore_distill.py",
              f"guido@{ip}:/home/guido/civ/scripts/fc_macro_explore_distill.py"], check=True)
        rem_init = f"{rem_dir}/init.cvfc"
        _run(["scp", *_ssh_opts(), str(init_cvfc), f"guido@{ip}:{rem_init}"], check=True)

        # Build remote banks list from existing high-coverage V2 banks on learner + optional fresh bank
        bank_probe = _run([
            "ssh", *_ssh_opts(), f"guido@{ip}",
            "ls /home/guido/civ/data/real_bnw_v20_bank/preserve_bank_820001_820012.npz "
            "/home/guido/civ/runs/c11_ladder/iter_04/branch_batch.npz "
            "/home/guido/civ/runs/c11_ladder/turn0_batch.npz 2>/dev/null || true",
        ], check=True, capture=True).stdout.strip().splitlines()
        rem_banks = [b.strip() for b in bank_probe if b.strip()]
        if args.extra_bank and Path(args.extra_bank).exists():
            rem_extra = f"{rem_dir}/extra_bank.npz"
            _run(["scp", *_ssh_opts(), str(Path(args.extra_bank).resolve()), f"guido@{ip}:{rem_extra}"], check=True)
            rem_banks.append(rem_extra)
        if not rem_banks:
            raise RuntimeError("No real-BNW V2 .npz banks found on learner!")
        banks_arg = ",".join(rem_banks)
        print(f"[c12-train] Using remote V2 banks: {rem_banks}", flush=True)

        # Auto-resolve space train/val paths on learner
        sp_tr = "/home/guido/civ/data/space_closing_demos_v2/space_v2_train.npz"
        sp_va = "/home/guido/civ/data/space_closing_demos_v2/space_v2_val.npz"

        results = {}
        for arm_name, preset in ARMS:
            rem_out = f"{rem_dir}/{arm_name}.cvfc"
            rem_json = f"{rem_dir}/{arm_name}.json"
            rem_log = f"{rem_dir}/{arm_name}.log"
            cmd = (
                f"cd /home/guido/civ && PYTHONPATH=src:scripts python3 scripts/fc_macro_explore_distill.py "
                f"--init-cvfc {rem_init} "
                f"--banks '{banks_arg}' "
                f"--space-train {sp_tr} "
                f"--space-val {sp_va} "
                f"--preset {preset} --steps {args.steps} --lr {args.lr} "
                f"--preserve-weight {args.preserve_weight} --space-coef {args.space_coef} "
                f"--out-cvfc {rem_out} --metrics-json {rem_json} 2>&1 | tee {rem_log}"
            )
            print(f"\n[c12-train] === Training {arm_name} ({preset}) ===", flush=True)
            _run(["ssh", *_ssh_opts(), f"guido@{ip}", cmd], check=True)
            _run(["scp", *_ssh_opts(), f"guido@{ip}:{rem_out}", str(out_dir / f"{arm_name}.cvfc")], check=True)
            _run(["scp", *_ssh_opts(), f"guido@{ip}:{rem_json}", str(out_dir / f"{arm_name}.json")], check=True)
            _run(["scp", *_ssh_opts(), f"guido@{ip}:{rem_log}", str(out_dir / f"{arm_name}.log")], check=True)
            results[arm_name] = json.loads((out_dir / f"{arm_name}.json").read_text())

        summary = {
            "init_cvfc": str(init_cvfc),
            "elapsed_s": round(time.monotonic() - t0, 1),
            "arms": results,
        }
        (out_dir / "c12_train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\n[c12-train] ALL 4 ARMS DONE in {summary['elapsed_s']}s!", flush=True)
    finally:
        _stop_learner()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
