#!/usr/bin/env python3
"""Track 1 (Phase-2 Best-of-16 & Built-in Tactical Distillation) + Track 4 (Tactical Capacity Test).

Runs the disciplined ~$1.50 GPU + CPU diagnostic cycle from `docs/LAB_BOOK.md` §4:
  1. Prepare merged compact `.npz` datasets on controller (0 cloud cost):
       - `best_of_16.npz` (40,429 rows from `runs/stage1_tactical_ei_v1/phase1_search`)
       - `ctrl_first_rollout.npz` (36,779 rows, selection-free control)
       - `tact_teacher.npz` (18,061 strict-matched built-in tactical rows from `h10_teacher_diagnostic_v2`)
       - `preserve_turn0_40k.npz` (40,000 Turn-0 full-game rows from `king_wave13a_bptt8_clean_control/iter_0014/batch.npz`)
  2. Boot 1 Spot GPU VM (`civ5-rl-learner` -> `civ5-rl-learner-e1` -> `civ5-rl-gpu-v2`), run 6 controlled
     distillation/capacity arms (~4 min = ~$0.10), download `.cvfc` + summaries, and IMMEDIATELY stop GPU VM.
  3. Boot 12 Spot CPU VMs (~3 min = ~$0.75) for search-free (`temp=0.0`, `strict=1`, `cp_leak=0`) paired eval:
       - 72 King siege saves (50 train + 22 held-out unseen) x 6 arms = 432 x 40T rollouts
       - 36 Turn-0 King full games (`8600001..8600036`) x 5 arms = 180 full games (Space/economy retention)
     Unconditionally stop all VMs & release claims in `finally:`.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import glob
import json
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
SRC_ROOT = REPO_ROOT / "src"
for _p in (str(SCRIPTS_DIR), str(SRC_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fc_eval_fleet as fleet  # noqa: E402
import fc_h10_teacher_diagnostic as h10  # noqa: E402
import fc_lab_coord as coord  # noqa: E402
import fc_tactical_ei_diagnostic as ei  # noqa: E402

DEFAULT_OUT_DIR = REPO_ROOT / "runs/track14_distill_v1"
DEFAULT_PRESERVE_SRC = REPO_ROOT / "runs/online_rl/king_wave13a_bptt8_clean_control/iter_0014/batch.npz"
GPU_CANDIDATES: Tuple[Tuple[str, str], ...] = (
    ("civ5-rl-learner", "us-central1-a"),
    ("civ5-rl-learner-e1", "us-central1-b"),
    ("civ5-rl-gpu-v2", "us-central1-b"),
)


def build_compact_preserve_npz(src_path: Path, out_path: Path, *, max_rows: int = 40000, seed: int = 777) -> int:
    """Extract up to `max_rows` Turn-0 full-game eligible rows (`K>=2`) into a compact compressed `.npz`."""
    with np.load(src_path, allow_pickle=True) as z:
        n_rp = len(z["sub_id"])
        ep = z["episode_id"]
        turn = z["turn"]
        starts = np.concatenate([[0], np.where(ep[1:] != ep[:-1])[0] + 1])
        ends = np.concatenate([starts[1:], [n_rp]])
        full_mask = np.zeros(n_rp, dtype=bool)
        for s, e in zip(starts, ends):
            if int(turn[s]) == 0:
                full_mask[s:e] = True
        full_mask &= z["cand_mask"].astype(bool).sum(axis=1) >= 2
        idx = np.where(full_mask)[0]
        if len(idx) == 0:
            raise ValueError(f"No Turn-0 eligible rows found in {src_path}")
        if len(idx) > max_rows:
            rng = np.random.default_rng(seed)
            idx = np.sort(rng.choice(idx, size=max_rows, replace=False))
        sub = {k: z[k][idx] for k in z.files if hasattr(z[k], "shape") and len(z[k].shape) >= 1 and z[k].shape[0] == n_rp}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp.npz")
    with zipfile.ZipFile(tmp_path, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
        for k, arr in sub.items():
            with zf.open(f"{k}.npy", mode="w", force_zip64=True) as fp:
                np.lib.format.write_array(fp, np.ascontiguousarray(arr), allow_pickle=False)
    os.replace(tmp_path, out_path)
    return len(idx)


def prepare_datasets(out_dir: Path, *, preserve_src: Path = DEFAULT_PRESERVE_SRC) -> Dict[str, Path]:
    data_dir = out_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    specs = {
        "best_of_16": sorted(Path(p) for p in glob.glob(str(REPO_ROOT / "runs/stage1_tactical_ei_v1/phase1_search/shard_*_best.npz"))),
        "ctrl_first_rollout": sorted(Path(p) for p in glob.glob(str(REPO_ROOT / "runs/stage1_tactical_ei_v1/phase1_search/shard_*_ctrl.npz"))),
        "tact_teacher": sorted(Path(p) for p in glob.glob(str(REPO_ROOT / "runs/h10_teacher_diagnostic_v2/shard_*_tact_teacher.npz"))),
    }
    out_paths: Dict[str, Path] = {}
    for name, files in specs.items():
        if not files:
            raise FileNotFoundError(f"Missing shards for {name}")
        dst = data_dir / f"{name}.npz"
        if not dst.is_file():
            n = ei.merge_npz_files(files, dst)
            print(f"[track14] merged {name}: {n:,} rows -> {dst.name} ({dst.stat().st_size/1e6:.1f} MB)", flush=True)
        out_paths[name] = dst
    pres_dst = data_dir / "preserve_turn0_40k.npz"
    if not pres_dst.is_file():
        n_p = build_compact_preserve_npz(preserve_src, pres_dst, max_rows=40000)
        print(f"[track14] built preserve_turn0_40k: {n_p:,} rows -> {pres_dst.name} ({pres_dst.stat().st_size/1e6:.1f} MB)", flush=True)
    out_paths["preserve"] = pres_dst
    return out_paths


def build_gpu_arm_specs() -> List[Dict[str, Any]]:
    """6 controlled Track 1 + Track 4 GPU jobs with exact matched steps across Track 1 arms."""
    return [
        {
            "name": "track4_tiny100",
            "dataset": "tact_teacher",
            "preserve": False,
            "extra_args": [
                "--only-sub-ids", "11",
                "--tiny-overfit-n", "100",
                "--val-frac", "0.0",
                "--max-steps", "250",
                "--batch-size", "64",
                "--lr", "3e-4",
                "--preserve-coef", "0.0",
                "--tactical-weight", "1.0",
            ],
            "eval_siege": False,
            "eval_fullgame": False,
        },
        {
            "name": "track4_tact_overfit",
            "dataset": "tact_teacher",
            "preserve": False,
            "extra_args": [
                "--val-frac", "0.20",
                "--max-steps", "1000",
                "--batch-size", "256",
                "--lr", "3e-4",
                "--preserve-coef", "0.0",
                "--tactical-weight", "1.0",
            ],
            "eval_siege": True,
            "eval_fullgame": True,
        },
        {
            "name": "arm_ctrl_kl",
            "dataset": "ctrl_first_rollout",
            "preserve": True,
            "extra_args": [
                "--val-frac", "0.0",
                "--max-steps", "600",
                "--batch-size", "256",
                "--lr", "5e-5",
                "--preserve-coef", "0.25",
                "--sub12-kl-coef", "2.0",
                "--tactical-weight", "1.5",
            ],
            "eval_siege": True,
            "eval_fullgame": True,
        },
        {
            "name": "arm_best16_kl",
            "dataset": "best_of_16",
            "preserve": True,
            "extra_args": [
                "--val-frac", "0.0",
                "--max-steps", "600",
                "--batch-size", "256",
                "--lr", "5e-5",
                "--preserve-coef", "0.25",
                "--sub12-kl-coef", "2.0",
                "--tactical-weight", "1.5",
            ],
            "eval_siege": True,
            "eval_fullgame": True,
        },
        {
            "name": "arm_best16_pure",
            "dataset": "best_of_16",
            "preserve": False,
            "extra_args": [
                "--val-frac", "0.0",
                "--max-steps", "600",
                "--batch-size", "256",
                "--lr", "5e-5",
                "--preserve-coef", "0.0",
                "--tactical-weight", "1.5",
            ],
            "eval_siege": True,
            "eval_fullgame": False,
        },
        {
            "name": "arm_tact_kl",
            "dataset": "tact_teacher",
            "preserve": True,
            "extra_args": [
                "--val-frac", "0.0",
                "--max-steps", "600",
                "--batch-size", "256",
                "--lr", "1e-4",
                "--preserve-coef", "0.25",
                "--sub12-kl-coef", "2.0",
                "--tactical-weight", "1.0",
            ],
            "eval_siege": True,
            "eval_fullgame": True,
        },
    ]


def _start_gpu_vm_first_available(
    owner: str,
    claims_dir: Path,
) -> Tuple[str, str, str]:
    """Claim and boot the first available Spot GPU VM; returns `(name, zone, ip)`."""
    last_err = ""
    for vm_name, zone in GPU_CANDIDATES:
        ok = bool(
            coord.claim_resource(
                claims_dir,
                vm_name,
                owner=owner,
                ttl_sec=3600.0,
                note="track14_gpu_distill",
            )
        )
        if not ok:
            last_err = f"{vm_name} already claimed"
            continue
        try:
            r = subprocess.run(
                ["gcloud", "compute", "instances", "start", vm_name, f"--zone={zone}", f"--project={fleet.GCP_PROJECT}", "--quiet"],
                capture_output=True,
                text=True,
                timeout=180,
            )
            if r.returncode != 0:
                last_err = f"{vm_name} start failed: {(r.stderr or r.stdout)[-300:]}"
                fleet.release_vm_claims([(vm_name, zone)], claims_dir=claims_dir, owner=owner)
                continue
            # Poll for IP & SSH readiness
            ip = ""
            for _ in range(36):
                ip_r = subprocess.run(
                    [
                        "gcloud", "compute", "instances", "describe", vm_name,
                        f"--zone={zone}", f"--project={fleet.GCP_PROJECT}",
                        "--format=get(networkInterfaces[0].networkIP)",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                cand_ip = (ip_r.stdout or "").strip()
                if cand_ip:
                    chk = subprocess.run([*fleet._ssh_base(cand_ip), "echo ready"], capture_output=True, text=True, timeout=20)
                    if chk.returncode == 0 and "ready" in (chk.stdout or ""):
                        ip = cand_ip
                        break
                time.sleep(5)
            if ip:
                return vm_name, zone, ip
            last_err = f"{vm_name} SSH timeout"
            fleet._stop_vms_checked([(vm_name, zone)])
            fleet.release_vm_claims([(vm_name, zone)], claims_dir=claims_dir, owner=owner)
        except Exception as exc:  # noqa: BLE001
            last_err = f"{vm_name} error: {exc!r}"
            try:
                fleet._stop_vms_checked([(vm_name, zone)])
            except Exception:
                pass
            fleet.release_vm_claims([(vm_name, zone)], claims_dir=claims_dir, owner=owner)
    raise RuntimeError(f"Could not start any GPU VM: {last_err}")


def _resolve_remote_cuda_python(ip: str) -> str:
    cmd = (
        'for p in /opt/conda/bin/python3 /home/guido/civ/.venv/bin/python /usr/bin/python3 "$(command -v python3 2>/dev/null)"; do '
        'if [ -x "$p" ] && "$p" -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then echo "$p"; exit 0; fi; '
        'done; exit 1'
    )
    r = subprocess.run([*fleet._ssh_base(ip), cmd], capture_output=True, text=True, timeout=60)
    if r.returncode != 0 or not (r.stdout or "").strip():
        raise RuntimeError(f"No CUDA python found on {ip}: {(r.stderr or r.stdout)[-300:]}")
    return r.stdout.strip().splitlines()[-1].strip()


def run_gpu_stage(
    out_dir: Path,
    datasets: Mapping[str, Path],
    *,
    init_cvfc: Path,
    owner: str,
    claims_dir: Path,
    status_cb: Any,
) -> Dict[str, Any]:
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    arm_specs = build_gpu_arm_specs()
    vm_name, zone, ip = _start_gpu_vm_first_available(owner, claims_dir)
    status_cb(state="gpu_running", gpu_vm=vm_name, gpu_zone=zone, gpu_ip=ip)
    print(f"[track14-gpu] booted {vm_name} ({zone}, {ip})", flush=True)
    try:
        gpu_py = _resolve_remote_cuda_python(ip)
        print(f"[track14-gpu] CUDA python: {gpu_py}", flush=True)
        rr = f"/dev/shm/track14_{int(time.time())}"
        subprocess.run([*fleet._ssh_base(ip), f"mkdir -p {rr}/data {rr}/ckpts"], check=True, timeout=30)
        ssh = " ".join(fleet._ssh_base(ip)).replace("ssh -n", "ssh", 1)
        code_cmd = (
            f"set -o pipefail; tar -C {REPO_ROOT} --exclude=__pycache__ -cf - "
            f"scripts src "
            f"| {ssh} 'tar -C {rr} -xf -'"
        )
        subprocess.run(["bash", "-c", code_cmd], check=True, timeout=300)
        fleet._scp_to(list(datasets.values()), ip, f"{rr}/data")
        fleet._scp_to([init_cvfc], ip, f"{rr}/ckpts")

        gpu_results: Dict[str, Any] = {}
        with fleet._claim_heartbeat([(vm_name, zone)], claims_dir=claims_dir, owner=owner, ttl_sec=3600.0, note="track14_gpu"):
            for spec in arm_specs:
                name = spec["name"]
                exp_remote = f"{rr}/data/{datasets[spec['dataset']].name}"
                out_remote = f"{rr}/ckpts/{name}.cvfc"
                cmd_parts = [
                    f"cd {rr} && PYTHONPATH={rr}/scripts:{rr}/src {gpu_py} -u scripts/fc_tactical_ei_diagnostic.py",
                    "--mode train-distill",
                    f"--init-cvfc {rr}/ckpts/{init_cvfc.name}",
                    f"--expert-npz {exp_remote}",
                    f"--out-cvfc {out_remote}",
                ]
                if spec["preserve"]:
                    cmd_parts.append(f"--preserve-npz {rr}/data/{datasets['preserve'].name}")
                cmd_parts.extend(spec["extra_args"])
                full_cmd = " ".join(cmd_parts)
                print(f"[track14-gpu] running {name}...", flush=True)
                r = subprocess.run([*fleet._ssh_base(ip), full_cmd], capture_output=True, text=True, timeout=900)
                (ckpt_dir / f"{name}.train.log").write_text((r.stdout or "") + "\n--- STDERR ---\n" + (r.stderr or "")[-4000:])
                if r.returncode != 0:
                    raise RuntimeError(f"GPU arm {name} failed (rc={r.returncode}): {(r.stderr or r.stdout)[-500:]}")
                local_cvfc = ckpt_dir / f"{name}.cvfc"
                local_json = ckpt_dir / f"{name}.cvfc.distill_summary.json"
                fleet._scp_from(ip, out_remote, local_cvfc)
                fleet._scp_from(ip, out_remote + ".distill_summary.json", local_json)
                summary = json.loads(local_json.read_text())
                gpu_results[name] = summary
                print(
                    f"[track14-gpu] {name} DONE in {summary['wall_s']}s: "
                    f"tr {summary['before_train']['all_top1']*100:.1f}%->{summary['after_train']['all_top1']*100:.1f}% "
                    f"(combat {summary['before_train']['combat_top1']*100:.1f}%->{summary['after_train']['combat_top1']*100:.1f}%)"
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
        print(f"[track14-gpu] teardown: stopped={ok} failed={failed}", flush=True)


def summarize_track14_eval(out_dir: Path, gpu_results: Mapping[str, Any]) -> Dict[str, Any]:
    siege_rows: List[Dict[str, Any]] = []
    for p in sorted(out_dir.glob("eval_shard_*.json")):
        siege_rows.extend(json.loads(p.read_text()).get("rows") or [])
    fg_rows: List[Dict[str, Any]] = []
    for p in sorted(out_dir.glob("fullgame_shard_*.json")):
        fg_rows.extend(json.loads(p.read_text()).get("rows") or [])

    def _group_summary(rows: Sequence[Mapping[str, Any]], *, baseline_arm: str = "w7pi05") -> Dict[str, Any]:
        arms = sorted({str(r["arm"]) for r in rows})
        by_arm = {a: [r for r in rows if r["arm"] == a] for a in arms}
        out: Dict[str, Any] = {
            "arms": {a: h10.summarize_arm_rows(rs) for a, rs in by_arm.items()},
            "paired_vs_w7pi05": {},
        }
        base = by_arm.get(baseline_arm, [])
        for a, rs in by_arm.items():
            if a != baseline_arm and base:
                out["paired_vs_w7pi05"][a] = h10.summarize_paired_vs_base(base, rs)
        if "arm_ctrl_kl" in by_arm and "arm_best16_kl" in by_arm:
            out["paired_best16_kl_vs_ctrl_kl"] = h10.summarize_paired_vs_base(by_arm["arm_ctrl_kl"], by_arm["arm_best16_kl"])
        return out

    return {
        "gpu_distill": dict(gpu_results),
        "siege_all_72": _group_summary(siege_rows),
        "siege_train_50": _group_summary([r for r in siege_rows if r.get("split") == "train"]),
        "siege_test_22": _group_summary([r for r in siege_rows if r.get("split") == "test"]),
        "fullgame_36": _group_summary(fg_rows),
    }


def run_cpu_eval_stage(
    out_dir: Path,
    *,
    init_cvfc: Path,
    binary: str,
    bank_dir: Path,
    vms: int,
    workers: int,
    owner: str,
    claims_dir: Path,
    status_cb: Any,
    only_shards: Optional[Sequence[int]] = None,
    total_shards: int = 0,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    ckpt_dir = out_dir / "checkpoints"
    arm_specs = build_gpu_arm_specs()
    siege_arms = [("w7pi05", init_cvfc)] + [(s["name"], ckpt_dir / f"{s['name']}.cvfc") for s in arm_specs if s["eval_siege"]]
    fg_arms = [("w7pi05", init_cvfc)] + [(s["name"], ckpt_dir / f"{s['name']}.cvfc") for s in arm_specs if s["eval_fullgame"]]
    all_ckpts = list({p.resolve() for _, p in siege_arms + fg_arms})

    manifest = json.loads((bank_dir / "manifest.json").read_text())
    train_saves, test_saves = ei.split_king_siege_saves(manifest, difficulty="king", n_train=50)
    labeled_saves = [("train", e) for e in train_saves] + [("test", e) for e in test_saves]

    claimed: List[Tuple[str, str]] = []
    started: List[Tuple[str, str]] = []
    run_id = f"track14_eval_{int(time.time())}"
    try:
        _t, claimed, owner = fleet.select_and_claim_vms(
            vms=int(vms) + 4,
            use_claims=True,
            claims_dir=claims_dir,
            claim_owner=owner,
            claim_ttl_sec=3600.0,
            note="track14_cpu_eval",
        )
        started = list(claimed)
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(claimed) or 1) as ex:
            infos = list(
                ex.map(
                    lambda nz: fleet._start_and_prepare_vm(
                        nz[0], nz[1], binary=binary, checkpoint=init_cvfc, champion=None, run_id=run_id
                    ),
                    claimed,
                )
            )
        want = len(only_shards) if only_shards else int(vms)
        usable = [i for i in infos if i and i.get("usable")][:want]
        use_names = {i["name"] for i in usable}
        spare = [nz for nz in claimed if nz[0] not in use_names]
        if spare:
            fleet._stop_vms_checked(spare)
            fleet.release_vm_claims(spare, claims_dir=claims_dir, owner=owner)
            # Released spares may be re-claimed by another job; never stop them at teardown (Bug #49).
            started = fleet.without_released_vms(started, spare)
            claimed = fleet.without_released_vms(claimed, spare)
        if not usable:
            raise RuntimeError("No usable CPU VMs booted for Track 1+4 eval")
        # Re-running lost shards keeps the original partition (`total_shards`) so saves/seeds line up.
        shard_ids = list(only_shards)[: len(usable)] if only_shards else list(range(len(usable)))
        n_sh = int(total_shards) if only_shards else len(usable)
        status_cb(state="cpu_eval_running", cpu_vms=[i["name"] for i in usable], num_shards=n_sh)
        print(f"[track14-cpu] {n_sh} VMs usable: {[i['name'] for i in usable]}", flush=True)

        def _run_shard(si_info: Tuple[int, Dict[str, Any]]) -> Dict[str, Any]:
            si, info = si_info
            ip, rr = info["ip"], info["remote_root"]
            ssh = " ".join(fleet._ssh_base(ip)).replace("ssh -n", "ssh", 1)
            code_cmd = (
                f"set -o pipefail; tar -C {REPO_ROOT} --exclude=__pycache__ -cf - "
                f"scripts src "
                f"| {ssh} 'tar -C {rr} -xf -'"
            )
            subprocess.run(["bash", "-c", code_cmd], check=True, timeout=600)
            fleet._scp_to(all_ckpts, ip, f"{rr}/weights")

            my_saves = [ent for i, (_, ent) in enumerate(labeled_saves) if (i % n_sh) == si]
            rel = ["manifest.json"] + [str(e["save_rel"]) for e in my_saves]
            bank_cmd = f"set -o pipefail; tar -C {bank_dir} -cf - {' '.join(rel)} | {ssh} 'mkdir -p {rr}/bank && tar -C {rr}/bank -xf -'"
            subprocess.run(["bash", "-c", bank_cmd], check=True, timeout=600)

            siege_spec = ",".join(f"{name}={rr}/weights/{p.name}" for name, p in siege_arms)
            fg_spec = ",".join(f"{name}={rr}/weights/{p.name}" for name, p in fg_arms)

            cmd1 = (
                f"cd {rr} && PYTHONPATH={rr}/scripts:{rr}/src python3 -u scripts/fc_tactical_ei_diagnostic.py "
                f"--mode eval-worker --bank-dir {rr}/bank --binary {info['binary']} "
                f"--db-path {fleet.DEFAULT_DB} --lua-root {fleet.DEFAULT_LUA} --n-train 50 "
                f"--eval-arms {siege_spec} --shard-idx {si} --num-shards {n_sh} --workers {workers} --out-dir {rr}/out"
            )
            r1 = subprocess.run([*fleet._ssh_base(ip), cmd1], capture_output=True, text=True, timeout=1800)
            cmd2 = (
                f"cd {rr} && PYTHONPATH={rr}/scripts:{rr}/src python3 -u scripts/fc_tactical_ei_diagnostic.py "
                f"--mode eval-fullgame-worker --binary {info['binary']} "
                f"--db-path {fleet.DEFAULT_DB} --lua-root {fleet.DEFAULT_LUA} "
                f"--fullgame-seed-base 8600001 --fullgame-n-per-map 12 --fullgame-turns 330 "
                f"--eval-arms {fg_spec} --shard-idx {si} --num-shards {n_sh} --workers {workers} --out-dir {rr}/out"
            )
            r2 = subprocess.run([*fleet._ssh_base(ip), cmd2], capture_output=True, text=True, timeout=1800)
            (out_dir / f"cpu_shard_{si:02d}.log").write_text(
                "=== SIEGE ===\n" + (r1.stdout or "") + "\n" + (r1.stderr or "")[-2000:]
                + "\n=== FULLGAME ===\n" + (r2.stdout or "") + "\n" + (r2.stderr or "")[-2000:]
            )
            pulled = []
            if r1.returncode == 0:
                fleet._scp_from(ip, f"{rr}/out/eval_shard_{si:02d}.json", out_dir / f"eval_shard_{si:02d}.json")
                pulled.append("siege")
            if r2.returncode == 0:
                fleet._scp_from(ip, f"{rr}/out/fullgame_shard_{si:02d}.json", out_dir / f"fullgame_shard_{si:02d}.json")
                pulled.append("fullgame")
            return {"shard": si, "vm": info["name"], "rc_siege": r1.returncode, "rc_fg": r2.returncode, "pulled": pulled}

        with fleet._claim_heartbeat(
            [(i["name"], i["zone"]) for i in usable], claims_dir=claims_dir, owner=owner, ttl_sec=3600.0, note="track14_cpu_eval"
        ):
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(usable)) as ex:
                futs = [ex.submit(_run_shard, (si, info)) for si, info in zip(shard_ids, usable)]
                shard_res = []
                for f in futs:
                    try:
                        shard_res.append(f.result())
                    except Exception as exc:  # noqa: BLE001
                        shard_res.append({"error": repr(exc)[:300]})
        return shard_res, {"num_shards": n_sh}
    finally:
        if started:
            ok, failed = fleet._stop_vms_checked(started)
            fleet.release_vm_claims(claimed, claims_dir=claims_dir, owner=owner)
            print(f"[track14-cpu] teardown: stopped={len(ok)} failed={failed}", flush=True)
            (out_dir / "teardown.json").write_text(json.dumps({"stopped": ok, "failed": failed, "ts": time.time()}))


def main() -> int:
    ap = argparse.ArgumentParser(description="Track 1 + Track 4 GPU Distillation & Paired CPU Eval Orchestrator")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--init-cvfc", default=ei.DEFAULT_W7_CKPT)
    ap.add_argument("--binary", default=ei.DEFAULT_BINARY)
    ap.add_argument("--bank-dir", default=str(ei.DEFAULT_BANK_DIR))
    ap.add_argument("--preserve-src", default=str(DEFAULT_PRESERVE_SRC))
    ap.add_argument("--vms", type=int, default=12)
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--skip-gpu", action="store_true")
    ap.add_argument("--skip-cpu", action="store_true")
    ap.add_argument("--only-shards", default="", help="Comma list of shard indices to re-run (requires --total-shards)")
    ap.add_argument("--total-shards", type=int, default=0)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    owner = f"fc_track14:{os.getpid()}"
    claims_dir = fleet.DEFAULT_CLAIMS_DIR
    status: Dict[str, Any] = {"run_id": f"track14_{int(time.time())}", "state": "preparing", "ts": time.time()}

    def _status(**kw: Any) -> None:
        status.update(kw, ts=time.time())
        (out_dir / "launch_status.json").write_text(json.dumps(status, indent=2))

    with fleet._termination_signal_guard("track14"):
        try:
            datasets = prepare_datasets(out_dir, preserve_src=Path(args.preserve_src))
            if args.skip_gpu and (out_dir / "gpu_summary.json").is_file():
                gpu_results = json.loads((out_dir / "gpu_summary.json").read_text())
            else:
                gpu_results = run_gpu_stage(
                    out_dir,
                    datasets,
                    init_cvfc=Path(args.init_cvfc),
                    owner=owner,
                    claims_dir=claims_dir,
                    status_cb=_status,
                )
            if not args.skip_cpu:
                shard_res, _ = run_cpu_eval_stage(
                    out_dir,
                    init_cvfc=Path(args.init_cvfc),
                    binary=args.binary,
                    bank_dir=Path(args.bank_dir),
                    vms=int(args.vms),
                    workers=int(args.workers),
                    owner=owner,
                    claims_dir=claims_dir,
                    status_cb=_status,
                    only_shards=[int(x) for x in str(args.only_shards).split(",") if x.strip()] or None,
                    total_shards=int(args.total_shards),
                )
                summary = summarize_track14_eval(out_dir, gpu_results)
                summary["cpu_shards"] = shard_res
                (out_dir / "track14_summary.json").write_text(json.dumps(summary, indent=2))
                _status(state="done", cpu_shards=shard_res)
                print(json.dumps(summary, indent=2), flush=True)
            else:
                _status(state="gpu_done")
            return 0
        except BaseException as exc:  # noqa: BLE001
            _status(state="error", error=repr(exc)[:500])
            raise


if __name__ == "__main__":
    raise SystemExit(main())
