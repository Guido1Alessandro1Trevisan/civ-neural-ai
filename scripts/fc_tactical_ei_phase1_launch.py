#!/usr/bin/env python3
"""Detached Phase-1 launcher for `fc_tactical_ei_diagnostic.py --mode search-worker`.

Claims N Spot CPU VMs, ships scripts + the shard's King siege saves, runs the FoW-legal
Best-of-N search, pulls `shard_XX_{best,ctrl}.npz` + meta, writes `phase1_summary.json`
(greedy vs mean-stochastic vs best-of-N headroom, with within-save vs between-save variance),
and ALWAYS stops VMs + releases claims in `finally:`. Run under `setsid nohup` so it survives
the launching director's timeout.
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
from typing import Any, Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "src"))

import fc_eval_fleet as fleet  # noqa: E402
import fc_tactical_ei_diagnostic as ei  # noqa: E402


def summarize_phase1(out_dir: Path) -> Dict[str, Any]:
    """Merge shard metas into a selection-bias-aware headroom readout."""
    greedy: List[Dict[str, Any]] = []
    search: List[Dict[str, Any]] = []
    test: List[Dict[str, Any]] = []
    best: List[Dict[str, Any]] = []
    for mp in sorted(out_dir.glob("shard_*_meta.json")):
        m = json.loads(mp.read_text())
        greedy += m["results"]["train_greedy"]
        search += m["results"]["train_search"]
        test += m["results"]["test_greedy"]
        best += m["best_selected"]
    ok = lambda rows: [r for r in rows if r.get("ok") and int(r.get("cp_leak", 1)) == 0]  # noqa: E731
    by_seed: Dict[int, List[Dict[str, Any]]] = {}
    for r in ok(search):
        by_seed.setdefault(int(r["seed"]), []).append(r)
    surv = {s: sum(1 for r in v if not r["cap_lost"]) / len(v) for s, v in by_seed.items() if v}
    n_s = max(len(surv), 1)
    return {
        "n_rollouts": {"train_greedy": len(greedy), "train_search": len(search), "test_greedy": len(test)},
        "n_failed": {
            "train_greedy": len(greedy) - len(ok(greedy)),
            "train_search": len(search) - len(ok(search)),
            "test_greedy": len(test) - len(ok(test)),
        },
        "cp_leak_total": sum(max(0, int(r.get("cp_leak", 0))) for r in greedy + search + test),
        "train_greedy": ei.summarize_rollout_group(ok(greedy)),
        "train_search_all_mean": ei.summarize_rollout_group(ok(search)),
        "train_best_of_n": ei.summarize_rollout_group(best),
        "test_greedy": ei.summarize_rollout_group(ok(test)),
        # Selection-bias diagnostics: if saves are all-or-nothing, best-of-N "headroom" is
        # save-determined; if mixed, actions (or action-induced RNG luck) change the outcome.
        "per_save_survival_frac": {
            "n_saves": len(surv),
            "always_lost": sum(1 for p in surv.values() if p == 0.0),
            "always_survived": sum(1 for p in surv.values() if p == 1.0),
            "mixed": sum(1 for p in surv.values() if 0.0 < p < 1.0),
            "mean": round(sum(surv.values()) / n_s, 4),
            "any_survived_frac": round(sum(1 for p in surv.values() if p > 0.0) / n_s, 4),
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vms", type=int, default=8)
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "runs/stage1_tactical_ei_v1/phase1_search"))
    ap.add_argument("--n-train", type=int, default=50)
    ap.add_argument("--search-temps", default="0.35,0.55")
    ap.add_argument("--reps-per-temp", type=int, default=8)
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--remote-timeout-sec", type=float, default=2400.0)
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.summarize_only:
        print(json.dumps(summarize_phase1(out_dir), indent=2))
        return 0

    bank = Path(ei.DEFAULT_BANK_DIR)
    manifest = json.loads((bank / "manifest.json").read_text())
    train, test = ei.split_king_siege_saves(manifest, difficulty="king", n_train=args.n_train)
    run_id = f"ei_p1_{int(time.time())}"
    owner = f"stage1_ei_phase1:{os.getpid()}"
    claims_dir = fleet.DEFAULT_CLAIMS_DIR
    ckpt = Path(ei.DEFAULT_W7_CKPT)
    claimed: List[Tuple[str, str]] = []
    started: List[Tuple[str, str]] = []
    status: Dict[str, Any] = {"run_id": run_id, "state": "booting", "ts": time.time()}

    def _status(**kw: Any) -> None:
        status.update(kw, ts=time.time())
        (out_dir / "launch_status.json").write_text(json.dumps(status, indent=2))

    with fleet._termination_signal_guard("ei-phase1"):
        try:
            # Over-claim so Spot stockouts do not shrink the shard count.
            _t, claimed, owner = fleet.select_and_claim_vms(
                vms=args.vms + 4, use_claims=True, claims_dir=claims_dir, claim_owner=owner,
                claim_ttl_sec=3600.0, note="stage1_ei_phase1",
            )
            started = list(claimed)
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(claimed) or 1) as ex:
                infos = list(ex.map(
                    lambda nz: fleet._start_and_prepare_vm(
                        nz[0], nz[1], binary=ei.DEFAULT_BINARY, checkpoint=ckpt, champion=None, run_id=run_id
                    ),
                    claimed,
                ))
            usable = [i for i in infos if i and i.get("usable")][: args.vms]
            use_names = {i["name"] for i in usable}
            spare = [nz for nz in claimed if nz[0] not in use_names]
            if spare:
                fleet._stop_vms_checked(spare)
                fleet.release_vm_claims(spare, claims_dir=claims_dir, owner=owner)
            if not usable:
                _status(state="failed_no_vms")
                return 3
            n_sh = len(usable)
            _status(state="running", vms=[i["name"] for i in usable], num_shards=n_sh)
            print(f"[ei-phase1] {n_sh} VMs usable: {[i['name'] for i in usable]}", flush=True)

            def _run(si_info: Tuple[int, Dict[str, Any]]) -> Dict[str, Any]:
                si, info = si_info
                ip, rr = info["ip"], info["remote_root"]
                saves = [e for i, e in enumerate(train) if i % n_sh == si] + [e for i, e in enumerate(test) if i % n_sh == si]
                rel = ["manifest.json"] + [str(e["save_rel"]) for e in saves]
                ssh = " ".join(fleet._ssh_base(ip)).replace("ssh -n", "ssh", 1)
                code = (
                    f"set -o pipefail; tar -C {REPO_ROOT} --exclude=__pycache__ -cf - scripts/fc_tactical_ei_diagnostic.py "
                    f"scripts/fc_online_actor_worker.py scripts/fc_build_preserve_bank.py scripts/fc_eval_fleet.py "
                    f"scripts/fc_lab_coord.py scripts/fc_eval.py src | {ssh} 'tar -C {rr} -xf -' && "
                    f"tar -C {bank} -cf - {' '.join(rel)} | {ssh} 'mkdir -p {rr}/bank && tar -C {rr}/bank -xf -'"
                )
                subprocess.run(["bash", "-c", code], check=True, timeout=900)
                cmd = (
                    f"cd {rr} && PYTHONPATH={rr}/scripts:{rr}/src python3 -u scripts/fc_tactical_ei_diagnostic.py "
                    f"--mode search-worker --bank-dir {rr}/bank --binary {info['binary']} "
                    f"--checkpoint {rr}/weights/{ckpt.name} --db-path {fleet.DEFAULT_DB} --lua-root {fleet.DEFAULT_LUA} "
                    f"--n-train {args.n_train} --shard-idx {si} --num-shards {n_sh} --workers {args.workers} "
                    f"--search-temps {args.search_temps} --reps-per-temp {args.reps_per_temp} --out-dir {rr}/out"
                )
                r = subprocess.run([*fleet._ssh_base(ip), cmd], capture_output=True, text=True, timeout=args.remote_timeout_sec)
                (out_dir / f"shard_{si:02d}.log").write_text((r.stdout or "") + "\n--- STDERR ---\n" + (r.stderr or "")[-4000:])
                got = []
                if r.returncode == 0:
                    for suffix in ("meta.json", "best.npz", "ctrl.npz"):
                        try:
                            fleet._scp_from(ip, f"{rr}/out/shard_{si:02d}_{suffix}", out_dir / f"shard_{si:02d}_{suffix}")
                            got.append(suffix)
                        except Exception as exc:  # noqa: BLE001
                            print(f"[ei-phase1] shard {si} pull {suffix} failed: {exc}", flush=True)
                return {"shard": si, "vm": info["name"], "rc": r.returncode, "pulled": got}

            with fleet._claim_heartbeat([(i["name"], i["zone"]) for i in usable], claims_dir=claims_dir, owner=owner, ttl_sec=3600.0, note="stage1_ei_phase1"):
                with concurrent.futures.ThreadPoolExecutor(max_workers=n_sh) as ex:
                    futs = [ex.submit(_run, (si, info)) for si, info in enumerate(usable)]
                    shard_res = []
                    for f in futs:
                        try:
                            shard_res.append(f.result())
                        except Exception as exc:  # noqa: BLE001
                            shard_res.append({"error": repr(exc)[:300]})
            summary = summarize_phase1(out_dir)
            summary["shards"] = shard_res
            (out_dir / "phase1_summary.json").write_text(json.dumps(summary, indent=2))
            _status(state="done", shards=shard_res)
            print(json.dumps(summary, indent=2), flush=True)
            return 0
        except BaseException as exc:  # noqa: BLE001
            _status(state="error", error=repr(exc)[:500])
            raise
        finally:
            if started:
                _ok, failed = fleet._stop_vms_checked(started)
                fleet.release_vm_claims(claimed, claims_dir=claims_dir, owner=owner)
                print(f"[ei-phase1] teardown: stopped={len(_ok)} failed={failed}", flush=True)
                (out_dir / "teardown.json").write_text(json.dumps({"stopped": _ok, "failed": failed, "ts": time.time()}))


if __name__ == "__main__":
    raise SystemExit(main())
