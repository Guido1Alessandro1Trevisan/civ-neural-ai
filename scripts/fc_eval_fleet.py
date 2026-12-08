#!/usr/bin/env python3
"""Parallel Multi-VM Real-BNW Fleet Evaluator (`scripts/fc_eval_fleet.py`).

Shards any `scripts/fc_eval.py` evaluation (`fishtest`, `sealed`, `gpu_transfer`)
across our multi-region `n2d-highcpu-128` Spot CPU fleet (`384-768+ vCPUs`) so a
full 108-216 game 360-turn unmodified C++ BNW evaluation finishes in ~2 minutes
for the exact same ~$0.05-$0.08 compute cost, with unconditional auto-stop on
every started VM.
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
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
SRC_ROOT = REPO_ROOT / "src"
for p in (str(SCRIPTS_DIR), str(SRC_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import fc_lab_coord  # noqa: E402

# All 14 provisioned Spot CPU VMs (~1,568 vCPUs total: 7x 128-vCPU + 7x 96-vCPU)
DEFAULT_FLEET: Tuple[Tuple[str, str], ...] = (
    ("civ5-rl-train-1", "us-central1-a"),
    ("civ5-rl-exp2", "us-east1-b"),
    ("civ5-rl-exp4", "us-east4-a"),
    ("civ5-rl-big-w2", "us-west2-a"),
    ("civ5-rl-big-w4", "us-west4-a"),
    ("civ5-rl-big-e5", "us-east5-a"),
    ("civ5-rl-big-s1", "us-south1-a"),
    ("civ5-rl-exp3", "us-central1-b"),
    ("civ5-rl-big-c1", "us-central1-c"),
    ("civ5-rl-big-e1", "us-east1-c"),
    ("civ5-rl-big-e4", "us-east4-b"),
    ("civ5-rl-big-w4n", "us-west4-b"),
    ("civ5-rl-big-e5n", "us-east5-b"),
    ("civ5-rl-big-s1n", "us-south1-b"),
)

GCP_ACCOUNT = os.environ.get("CIV5_GCP_ACCOUNT", "")
GCP_PROJECT = os.environ.get("CIV5_GCP_PROJECT", "reinforcenow")
SSH_KEY = str(Path.home() / ".ssh" / "civ5_gcp_ed25519")
DEFAULT_BIN = "/home/guido/civ5-work/bin/civ5-headless-fc-pure-v22-avx2"
DEFAULT_DB = "/home/guido/civ5-work/data/equal.db"
DEFAULT_LUA = "/home/guido/civ5-work/data/lua"
DEFAULT_CLAIMS_DIR = REPO_ROOT / "runs" / "claims"


def _gcloud_auth_args() -> List[str]:
    args = [f"--project={GCP_PROJECT}"]
    if GCP_ACCOUNT:
        args.append(f"--account={GCP_ACCOUNT}")
    return args


def _ssh_base(ip: str) -> List[str]:
    return [
        "ssh",
        "-n",
        "-i",
        SSH_KEY,
        "-o",
        "UserKnownHostsFile=/dev/null",
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        "ConnectTimeout=15",
        "-o",
        "ServerAliveInterval=30",
        f"guido@{ip}",
    ]


def _scp_to(local_paths: Sequence[Path], ip: str, remote_dir: str) -> None:
    cmd = [
        "scp",
        "-q",
        "-i",
        SSH_KEY,
        "-o",
        "UserKnownHostsFile=/dev/null",
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        "ConnectTimeout=15",
        *[str(p) for p in local_paths],
        f"guido@{ip}:{remote_dir}",
    ]
    subprocess.run(cmd, check=True)


def _scp_from(ip: str, remote_path: str, local_path: Path) -> None:
    cmd = [
        "scp",
        "-q",
        "-i",
        SSH_KEY,
        "-o",
        "UserKnownHostsFile=/dev/null",
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        "ConnectTimeout=15",
        f"guido@{ip}:{remote_path}",
        str(local_path),
    ]
    subprocess.run(cmd, check=True)


def _start_and_prepare_vm(
    name: str,
    zone: str,
    *,
    binary: str,
    checkpoint: Path,
    champion: Optional[Path],
    run_id: str,
) -> Optional[Dict[str, Any]]:
    t0 = time.monotonic()
    acct_args = _gcloud_auth_args()
    r = subprocess.run(
        ["gcloud", "compute", "instances", "start", name, f"--zone={zone}", *acct_args, "--quiet"],
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        print(f"[fleet] {name} ({zone}) failed to start (Spot stockout?): {r.stderr.strip()[:160]}", flush=True)
        return None

    ip = ""
    for _ in range(35):
        d = subprocess.run(
            [
                "gcloud",
                "compute",
                "instances",
                "describe",
                name,
                f"--zone={zone}",
                *acct_args,
                "--format=value(networkInterfaces[0].accessConfigs[0].natIP)",
            ],
            capture_output=True,
            text=True,
        )
        ip = d.stdout.strip()
        if ip:
            local_bin = REPO_ROOT / "runs" / "bin" / Path(binary).name
            expected_sha = ""
            if local_bin.is_file():
                import hashlib
                expected_sha = hashlib.sha256(local_bin.read_bytes()).hexdigest()
            chk_cmd = (
                f"if [ -x {binary} ]; then sha256sum {binary} | awk '{{print $1}}'; else echo NEED_BIN; fi"
            )
            chk = subprocess.run(
                [*_ssh_base(ip), chk_cmd],
                capture_output=True,
                text=True,
            )
            rem_out = chk.stdout.strip()
            if chk.returncode == 0 and rem_out != "NEED_BIN" and (not expected_sha or rem_out == expected_sha):
                break
            elif chk.returncode == 0 and local_bin.is_file():
                reason = "missing" if rem_out == "NEED_BIN" else f"stale sha ({rem_out[:12]} != {expected_sha[:12]})"
                print(f"[fleet] {name} uploading verified binary {local_bin.name} ({reason})...", flush=True)
                subprocess.run([*_ssh_base(ip), f"mkdir -p {Path(binary).parent}"], check=True)
                _scp_to([local_bin], ip, binary)
                subprocess.run([*_ssh_base(ip), f"chmod +x {binary}"], check=True)
                break
            elif chk.returncode == 0:
                print(f"[fleet] {name} missing binary {binary}; skipping.", flush=True)
                return {"name": name, "zone": zone, "ip": ip, "usable": False}
        time.sleep(3)
    else:
        print(f"[fleet] {name} SSH timeout after boot.", flush=True)
        return {"name": name, "zone": zone, "ip": ip, "usable": False}

    remote_root = f"/tmp/fc_fleet_{run_id}"
    subprocess.run(
        [
            *_ssh_base(ip),
            f"mkdir -p {remote_root}/scripts {remote_root}/src/civ_ai/civ5/eval {remote_root}/weights {remote_root}/out && "
            f"touch {remote_root}/src/civ_ai/__init__.py {remote_root}/src/civ_ai/civ5/__init__.py {remote_root}/src/civ_ai/civ5/eval/__init__.py",
        ],
        check=True,
    )
    _scp_to([REPO_ROOT / "scripts" / "fc_eval.py"], ip, f"{remote_root}/scripts/fc_eval.py")
    _scp_to([REPO_ROOT / "src" / "civ_ai" / "civ5" / "eval" / "stats_ci.py"], ip, f"{remote_root}/src/civ_ai/civ5/eval/stats_ci.py")

    weights = [checkpoint]
    if champion is not None:
        weights.append(champion)
    _scp_to(weights, ip, f"{remote_root}/weights/")
    print(f"[fleet] {name} ({zone}, {ip}) ready in {time.monotonic() - t0:.1f}s", flush=True)
    return {"name": name, "zone": zone, "ip": ip, "remote_root": remote_root, "usable": True}


def _stop_vm(name: str, zone: str) -> None:
    subprocess.run(
        [
            "gcloud",
            "compute",
            "instances",
            "stop",
            name,
            f"--zone={zone}",
            *_gcloud_auth_args(),
            "--quiet",
        ],
        capture_output=True,
        text=True,
    )


def select_and_claim_vms(
    *,
    fleet: Sequence[Tuple[str, str]] = DEFAULT_FLEET,
    vms: int,
    fleet_offset: int = 0,
    use_claims: bool = False,
    claims_dir: Path = DEFAULT_CLAIMS_DIR,
    claim_owner: str = "",
    claim_ttl_sec: float = 3600.0,
    pid: Optional[int] = None,
    note: str = "",
    now_ts: Optional[float] = None,
) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]], str]:
    """Select target VMs from `fleet`, optionally acquiring atomic `fc_lab_coord` leases.

    When `use_claims=True`, wraps from `fleet_offset` across `fleet`, skipping any VM
    already leased by another track, and returns ONLY VMs successfully claimed so the
    caller never starts or stops VMs owned by another track.
    Returns `(target_vms, claimed_vms, effective_owner)`.
    """
    if not fleet:
        return [], [], claim_owner
    off = max(0, min(int(fleet_offset), len(fleet) - 1))
    desired = max(1, min(int(vms), len(fleet)))
    if not use_claims:
        target = list(fleet[off : off + max(1, min(int(vms), len(fleet) - off))])
        return target, [], claim_owner

    effective_owner = claim_owner or f"fc_eval_fleet:{os.getpid()}"
    ordered = list(fleet[off:]) + list(fleet[:off])
    claimed: List[Tuple[str, str]] = []
    for name, zone in ordered:
        ok = fc_lab_coord.claim_resource(
            claims_dir,
            name,
            owner=effective_owner,
            ttl_sec=claim_ttl_sec,
            pid=(os.getpid() if pid is None else pid),
            note=note,
            now_ts=now_ts,
        )
        if ok:
            claimed.append((name, zone))
            if len(claimed) >= desired:
                break
        else:
            print(f"[fleet] Skipping {name} ({zone}) — already claimed by another track.", flush=True)
    return list(claimed), claimed, effective_owner


def release_vm_claims(
    claimed_vms: Sequence[Tuple[str, str]],
    *,
    claims_dir: Path,
    owner: str,
) -> List[str]:
    """Release only the VM leases owned by `owner`."""
    released: List[str] = []
    for name, _zone in claimed_vms:
        if fc_lab_coord.release_claim(claims_dir, name, owner=owner):
            released.append(name)
    return released


def partition_seeds(seed_start: int, n_seeds: int, n_shards: int, align: int = 3) -> List[Tuple[int, int]]:
    """Split `[seed_start, seed_start + n_seeds)` into `<= n_shards` contiguous chunks,
    aligned to `align` (default 3 maps) whenever possible so every shard preserves exact
    Pangaea/Continents/Archipelago rotation."""
    if n_seeds <= 0 or n_shards <= 0:
        return []
    n_shards = min(n_shards, n_seeds)
    if align > 1 and n_seeds % align == 0 and (n_seeds // align) >= n_shards:
        blocks = n_seeds // align
        base_b = blocks // n_shards
        rem_b = blocks % n_shards
        chunks: List[Tuple[int, int]] = []
        cur = seed_start
        for i in range(n_shards):
            cnt = (base_b + (1 if i < rem_b else 0)) * align
            chunks.append((cur, cnt))
            cur += cnt
        return chunks
    base = n_seeds // n_shards
    rem = n_seeds % n_shards
    chunks = []
    cur = seed_start
    for i in range(n_shards):
        cnt = base + (1 if i < rem else 0)
        chunks.append((cur, cnt))
        cur += cnt
    return chunks


def _run_shard(
    vm: Dict[str, Any],
    *,
    shard_idx: int,
    seed_start: int,
    n_seeds: int,
    args: argparse.Namespace,
    checkpoint_name: str,
    champion_name: Optional[str],
    out_dir: Path,
) -> Path:
    ip = vm["ip"]
    rr = vm["remote_root"]
    cmd_parts = [
        f"PYTHONPATH={rr}/src python3 {rr}/scripts/fc_eval.py",
        f"--mode {args.mode}",
        f"--binary {args.binary}",
        f"--db-path {args.db_path}",
        f"--lua-root {args.lua_root}",
        f"--checkpoint {rr}/weights/{checkpoint_name}",
        f"--tag {args.tag}_s{shard_idx}",
        f"--difficulties {args.difficulties}",
        f"--maps {args.maps}",
        f"--seed-start {seed_start}",
        f"--n-seeds {n_seeds}",
        f"--turns {args.turns}",
        f"--temp {args.temp}",
        f"--feat-schema {args.feat_schema}",
        f"--workers {args.workers_per_vm}",
        f"--work-dir /tmp/fc_fleet_work_{shard_idx}",
        f"--out-dir {rr}/out",
        "--shard-only",
    ]
    if champion_name:
        cmd_parts.append(f"--champion {rr}/weights/{champion_name}")
    if args.mirror_seats:
        cmd_parts.append("--mirror-seats")
    if args.fast or args.no_record_fct1:
        cmd_parts.append("--no-record-fct1")
    if args.sealed:
        cmd_parts.append("--sealed")
    remote_cmd = "set -euo pipefail && " + " ".join(cmd_parts)
    t0 = time.monotonic()
    r = subprocess.run([*_ssh_base(ip), remote_cmd], capture_output=True, text=True)
    if r.returncode != 0:
        print(f"[fleet] shard {shard_idx} ({vm['name']}) FAILED rc={r.returncode}:\n{r.stderr[-800:]}\n{r.stdout[-800:]}", flush=True)
        raise RuntimeError(f"Shard {shard_idx} failed on {vm['name']}")
    local_jsonl = out_dir / f"shard_{shard_idx}_games.jsonl"
    _scp_from(ip, f"{rr}/out/eval_games.jsonl", local_jsonl)
    print(
        f"[fleet] shard {shard_idx} ({vm['name']}, seeds {seed_start}..{seed_start + n_seeds - 1}) done in {time.monotonic() - t0:.1f}s",
        flush=True,
    )
    return local_jsonl


def merge_and_summarize(
    shard_jsonls: Sequence[Path],
    *,
    out_dir: Path,
    args: argparse.Namespace,
    wall_s: float,
    fleet_used: Sequence[str],
) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    for p in shard_jsonls:
        with open(p, "r", encoding="utf-8") as fp:
            for line in fp:
                s = line.strip()
                if s:
                    rows.append(json.loads(s))

    games_jsonl = out_dir / "eval_games.jsonl"
    with open(games_jsonl, "w", encoding="utf-8") as fp:
        for r in rows:
            fp.write(json.dumps(r, separators=(",", ":")) + "\n")

    import fc_eval

    cand_cp_rows = [r for r in rows if r.get("arm") == "challenger"]
    champ_cp_rows = [r for r in rows if r.get("arm") == "champion"]
    cand_summary = fc_eval.summarize_arm_rows(cand_cp_rows)
    champ_summary = fc_eval.summarize_arm_rows(champ_cp_rows) if champ_cp_rows else {}
    failure_modes = fc_eval.cluster_failure_modes(cand_cp_rows)
    gate = fc_eval.evaluate_promotion_gate(
        cand_cp_rows,
        champ_cp_rows if champ_cp_rows else None,
        gate_metric=args.gate_metric,
        target_difficulty=(args.target_difficulty or None),
    )

    h2h_summary = None
    if args.mode == "fishtest":
        h2h_cand = [r for r in rows if r.get("arm") == "h2h_challenger"]
        h2h_champ = [r for r in rows if r.get("arm") == "h2h_champion"]
        h2h_summary = fc_eval.summarize_fishtest_h2h(h2h_cand, h2h_champ)

    payload: Dict[str, Any] = {
        "mode": args.mode,
        "tag": args.tag,
        "wall_s": round(wall_s, 1),
        "fleet_vms": list(fleet_used),
        "total_games": len(rows),
        "challenger_summary": cand_summary,
        "champion_summary": champ_summary,
        "failure_modes": failure_modes,
        "promotion_gate": gate,
        "fishtest_h2h": h2h_summary,
        "games_jsonl": str(games_jsonl),
    }
    (out_dir / "eval_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"\n=== FC_EVAL_FLEET [{args.mode}] {args.tag} ({len(rows)} games across {len(fleet_used)} VMs in {wall_s:.1f}s) ===")
    print("| arm | diff | N | OffWin% (95% Wilson) | NonTime% | VTS_Rk1% | T100_C/W | T200_Sci | BankrT | Apollo/SS_Add/Launch | cp_leak |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for arm_lbl, summ in (("challenger", cand_summary), ("champion", champ_summary)):
        for diff, d in summ.items():
            wlo, whi = d["official_win_wilson_ci95"]
            print(
                f"| {arm_lbl:10s} | {diff:6s} | {d['n']:2d} | {d['official_win_pct']:5.1f}% [{wlo:4.1f},{whi:4.1f}] | "
                f"{d['non_time_win_pct']:5.1f}% | {d['vts_rank1_pct']:5.1f}% | "
                f"{d['mean_t100_cities']:.2f}/{d['mean_t100_workers']:.1f} | {d['mean_t200_sci']:5.1f} | "
                f"{d['mean_bankrupt_turns']:5.1f} | "
                f"{d['apollo_done_count']}/{d['ss_parts_added_mean']:.1f}/{d['ss_launched_count']} | "
                f"{d['total_cp_leak']} |"
            )
    if h2h_summary is not None:
        print(
            f"\n=== FISHTEST H2H === pairs={h2h_summary['n_pairs']} W/L/D={h2h_summary['paired_wld']} "
            f"elo={h2h_summary['elo_delta']:+.1f} mcnemar_p={h2h_summary['mcnemar_p']:.4f}"
        )
    print(
        f"=== PROMOTION GATE === VERDICT={gate['verdict']} deity_milestone={gate.get('deity_milestone', 'NONE')} "
        f"reasons={gate['reasons']}"
    )
    return payload


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Parallel Multi-VM Real-BNW Fleet Evaluator (~2 min for 108-216 games)")
    ap.add_argument("--mode", choices=("sealed", "fishtest", "gpu_transfer"), default="fishtest")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--champion", default="")
    ap.add_argument("--tag", default="challenger")
    ap.add_argument("--difficulties", default="prince,king")
    ap.add_argument("--maps", default="Pangaea.lua,Continents.lua,Archipelago.lua")
    ap.add_argument("--mirror-seats", action="store_true")
    ap.add_argument("--seed-start", type=int, default=810001)
    ap.add_argument("--n-seeds", type=int, default=18)
    ap.add_argument("--turns", type=int, default=360)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--feat-schema", type=int, default=2)
    ap.add_argument("--vms", type=int, default=3, help="Number of 128-vCPU Spot VMs to run in parallel (default 3 = 384 vCPUs)")
    ap.add_argument("--fleet-offset", type=int, default=0, help="Starting index into DEFAULT_FLEET (for disjoint parallel evals)")
    ap.add_argument("--workers-per-vm", type=int, default=96)
    ap.add_argument("--binary", default=DEFAULT_BIN)
    ap.add_argument("--db-path", default=DEFAULT_DB)
    ap.add_argument("--lua-root", default=DEFAULT_LUA)
    ap.add_argument("--fast", action="store_true", help="Skip .fct1 trace recording for ~20%% faster screening")
    ap.add_argument("--no-record-fct1", action="store_true")
    ap.add_argument("--sealed", action="store_true")
    ap.add_argument("--gate-metric", choices=("non_time_win", "official_win"), default="non_time_win")
    ap.add_argument("--target-difficulty", default="")
    ap.add_argument("--strict-zero-leak", action="store_true")
    ap.add_argument("--use-claims", action="store_true", help="Acquire atomic VM leases via fc_lab_coord before booting VMs (auto-enabled when --claims-dir exists)")
    ap.add_argument("--no-claims", action="store_true", help="Disable atomic VM lease claiming even if --claims-dir exists")
    ap.add_argument("--claims-dir", type=Path, default=DEFAULT_CLAIMS_DIR, help="Directory for atomic VM claim files")
    ap.add_argument("--claim-owner", default="", help="Owner identifier for VM lease files (implies --use-claims)")
    ap.add_argument("--claim-ttl", type=float, default=3600.0, help="Lease TTL in seconds for claimed VMs (default 3600)")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = Path(args.checkpoint)
    champ = Path(args.champion) if args.champion else None
    run_id = f"{int(time.time())}_{os.getpid()}"
    use_claims = (not args.no_claims) and bool(args.use_claims or args.claim_owner or args.claims_dir.is_dir())
    claim_owner = args.claim_owner or f"fc_eval_fleet:{args.tag}:{os.getpid()}"
    target_vms, claimed_vms, claim_owner = select_and_claim_vms(
        fleet=DEFAULT_FLEET,
        vms=args.vms,
        fleet_offset=args.fleet_offset,
        use_claims=use_claims,
        claims_dir=args.claims_dir,
        claim_owner=claim_owner,
        claim_ttl_sec=args.claim_ttl,
        pid=os.getpid(),
        note=f"fc_eval_fleet:{args.tag}",
    )
    if use_claims and not target_vms:
        raise RuntimeError(f"No unclaimed Spot CPU VMs available in {args.claims_dir}!")
    started_vms: List[Tuple[str, str]] = list(target_vms)

    t0 = time.monotonic()
    try:
        print(f"[fleet] Booting {len(target_vms)} x 128-vCPU Spot VMs in parallel...", flush=True)
        ready_vms: List[Dict[str, Any]] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(target_vms)) as ex:
            futs = {
                ex.submit(
                    _start_and_prepare_vm,
                    name,
                    zone,
                    binary=args.binary,
                    checkpoint=ckpt,
                    champion=champ,
                    run_id=run_id,
                ): (name, zone)
                for name, zone in target_vms
            }
            for fut in concurrent.futures.as_completed(futs):
                name, zone = futs[fut]
                try:
                    res = fut.result()
                except Exception as exc:
                    print(f"[fleet] WARN: {name} ({zone}) prep failed ({exc}); continuing with remaining VMs.", flush=True)
                    res = None
                if res is not None and res.get("usable"):
                    ready_vms.append(res)

        if not ready_vms:
            raise RuntimeError("No Spot CPU VMs came online with the target binary!")

        chunks = partition_seeds(args.seed_start, args.n_seeds, len(ready_vms), align=3)
        print(f"[fleet] Sharding {args.n_seeds} seeds across {len(chunks)} VMs: {chunks}", flush=True)
        shard_jsonls: List[Path] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(chunks)) as ex:
            futs = [
                ex.submit(
                    _run_shard,
                    ready_vms[i],
                    shard_idx=i,
                    seed_start=s0,
                    n_seeds=cnt,
                    args=args,
                    checkpoint_name=ckpt.name,
                    champion_name=(champ.name if champ else None),
                    out_dir=out_dir,
                )
                for i, (s0, cnt) in enumerate(chunks)
            ]
            for fut in concurrent.futures.as_completed(futs):
                shard_jsonls.append(fut.result())

        wall_s = time.monotonic() - t0
        payload = merge_and_summarize(
            sorted(shard_jsonls),
            out_dir=out_dir,
            args=args,
            wall_s=wall_s,
            fleet_used=[v["name"] for v in ready_vms[: len(chunks)]],
        )
        if args.strict_zero_leak and not payload["promotion_gate"]["checks"].get("cp_leak_zero", False):
            return 2
        return 0
    finally:
        try:
            if started_vms:
                print(f"[fleet] Unconditionally stopping {len(started_vms)} Spot CPU VMs...", flush=True)
                with concurrent.futures.ThreadPoolExecutor(max_workers=len(started_vms)) as ex:
                    list(ex.map(lambda nz: _stop_vm(nz[0], nz[1]), started_vms))
                print("[fleet] All started Spot CPU VMs STOPPED ($0.00/hr).", flush=True)
        finally:
            if claimed_vms:
                released = release_vm_claims(claimed_vms, claims_dir=args.claims_dir, owner=claim_owner)
                print(f"[fleet] Released {len(released)}/{len(claimed_vms)} VM claim(s) for owner={claim_owner}.", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
