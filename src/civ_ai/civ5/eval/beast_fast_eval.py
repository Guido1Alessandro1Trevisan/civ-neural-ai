#!/usr/bin/env python3
"""Single-Wave Beast Fleet Parallel Evaluator (~25-35s for 1,000+ Full Sealed Games).

Zero-regression, bit-exact mirror-pair evaluator that flattens ALL requested
suites (Fair, H2H, Handicap Ladder, beta/EMA-Soup sweeps, sample trajectories)
into one flat job list, balances them by (vCPUs * arch_speed) across all
available GCP Beast Fleet VMs (n4d Zen 5, c4n Emerald Rapids, n2d Milan),
runs every game simultaneously in /dev/shm with libmimalloc.so.2, parses
results in-RAM on each VM (zero 1,000-file SCP storms), auto-retries any
Spot-preempted VM's slice on surviving VMs, and aggregates using the exact
canonical functions in `eval_chains.py`.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


_THIS_DIR = Path(__file__).resolve().parent
try:
    from civ_ai.civ5.eval import eval_chains as ec  # noqa: E402
except ImportError:
    if str(_THIS_DIR) not in sys.path:
        sys.path.insert(0, str(_THIS_DIR))
    import eval_chains as ec  # type: ignore[no-redef]  # noqa: E402


# Relative per-vCPU throughput weights measured live on Civ 5 v3-SimBa AVX2:
#   n4d (AMD Zen 5 Turin): 8.01s/150t -> ~1.32x per vCPU vs c4n (10.59s/150t)
#   c4n (Intel Emerald Rapids): 1.00x baseline (192 vCPUs)
#   n4  (Intel Emerald Rapids): 1.00x
#   n2d (AMD Milan): ~0.82x
ARCH_SPEED_WEIGHTS: Tuple[Tuple[str, float], ...] = (
    ("n4d-", 1.32),
    ("c4n-", 1.00),
    ("n4-", 1.00),
    ("c3d-", 1.10),
    ("n2d-", 0.82),
)


def estimate_vm_weight(machine_type: str, vcpus: int) -> float:
    mt = machine_type.lower()
    mult = 1.0
    for prefix, w in ARCH_SPEED_WEIGHTS:
        if prefix in mt:
            mult = w
            break
    return max(1.0, float(vcpus) * mult)


def build_suite_jobs(suite: Dict[str, Any], default_binary: str) -> List[Dict[str, Any]]:
    """Expand one suite spec from a manifest into canonical mirror-pair jobs."""
    suite_name = str(suite["name"])
    maps_raw = suite.get("maps", "pangaea,continents,archipelago")
    if isinstance(maps_raw, str):
        maps = [ec.normalize_map_name(m) for m in maps_raw.split(",") if m.strip()]
    else:
        maps = [ec.normalize_map_name(m) for m in maps_raw]

    pairs = int(suite.get("pairs", 36))
    seed0 = int(suite.get("seed0", 1000))
    turns = int(suite.get("turns", 200))
    cand = Path(suite["candidate"])
    opp = Path(suite["opponent"]) if suite.get("opponent") else None
    opp_handicap = suite.get("opp_handicap")
    handicap_pct = suite.get("handicap_pct")
    if handicap_pct is not None:
        handicap_pct = int(handicap_pct)

    tact = Path(suite["tactical_weights"]) if suite.get("tactical_weights") else None
    diplo = Path(suite["diplo_weights"]) if suite.get("diplo_weights") else None
    civics = Path(suite["civics_weights"]) if suite.get("civics_weights") else None
    cs = Path(suite["cs_weights"]) if suite.get("cs_weights") else None
    barb = Path(suite["barb_weights"]) if suite.get("barb_weights") else None
    econ = Path(suite["econ_weights"]) if suite.get("econ_weights") else None
    specialists_all = bool(suite.get("specialists_all_seats", opp is not None))
    extra_env = dict(suite.get("extra_env") or {})
    record_trajs = bool(suite.get("record_trajs", False))
    keep_autopsy = bool(suite.get("keep_autopsy", False))

    player_a = str(suite.get("player_a") or cand.stem)
    if opp is not None:
        player_b = str(suite.get("player_b") or opp.stem)
    elif opp_handicap:
        h_slug = ec.normalize_handicap(opp_handicap).replace("HANDICAP_", "").lower()
        pct_s = f"_{handicap_pct}pct" if handicap_pct is not None else ""
        player_b = str(suite.get("player_b") or f"r3_{h_slug}{pct_s}")
    else:
        player_b = str(suite.get("player_b") or "r3_baseline")

    jobs = ec.build_mirror_pair_jobs(
        pairs=pairs,
        seed0=seed0,
        turns=turns,
        maps=maps,
        player_a=player_a,
        player_b=player_b,
        weights_a=cand,
        weights_b=opp,
        opp_handicap=opp_handicap,
        handicap_pct=handicap_pct,
        binary=str(suite.get("binary") or default_binary),
        tactical_weights=tact,
        diplo_weights=diplo,
        civics_weights=civics,
        cs_weights=cs,
        barb_weights=barb,
        econ_weights=econ,
        specialists_all_seats=specialists_all,
        extra_env=extra_env or None,
    )
    if suite.get("solo_1v5"):
        # Rotate the single NN seat across seats 0..5 (0x01..0x20) per-map so every map
        # covers seats 0..5 evenly (each pair gets two distinct seats for the same seed/map).
        n_maps = max(1, len(maps))
        for idx, j in enumerate(jobs):
            rep = (idx // 2) // n_maps
            seat = (2 * rep + (idx % 2)) % 6
            smask = f"0x{1 << seat:02x}"
            j["env"]["CIV5_NN_MASK"] = smask
            j["env"]["CIV5_VARIANT_MASK"] = smask
            if not specialists_all:
                for mk in ("CIV5_TACTICAL_NN_MASK", "CIV5_DIPLO_NN_MASK", "CIV5_CIVICS_NN_MASK", "CIV5_ECON_NN_MASK"):
                    if mk in j["env"]:
                        j["env"][mk] = smask
            j["side"] = f"p{seat}"
            j["dir"] = f"{j['pair_key']}_p{seat}"
    h_key = str(opp_handicap or "").lower()
    if "deity" in h_key:
        h_mult = 1.50
    elif "immortal" in h_key:
        h_mult = 1.35
    elif "emperor" in h_key:
        h_mult = 1.20
    elif "king" in h_key:
        h_mult = 1.10
    else:
        h_mult = 1.00
    for j in jobs:
        j["suite"] = suite_name
        j["job_id"] = f"{suite_name}__{j['dir']}"
        j["record_trajs"] = record_trajs
        j["keep_autopsy"] = keep_autopsy
        # Superlinear LPT cost: launch 250t & Deity/Immortal games first to cut straggler tail
        m_low = str(j["map"]).lower()
        map_mult = 1.10 if ("pangaea" in m_low or "continents" in m_low) else 1.05
        j["est_cost"] = ((float(turns) / 200.0) ** 1.6) * 200.0 * h_mult * map_mult
    return jobs


def shard_jobs_across_vms(
    jobs: Sequence[Dict[str, Any]],
    vms: Sequence[Dict[str, Any]],
) -> Dict[str, List[Dict[str, Any]]]:
    """LPT (Longest Processing Time first) weighted bin-packing across VMs.

    Assigns every job to the VM with the lowest projected wall-clock finish
    time (`assigned_cost / vm_weight`), guaranteeing balanced waves with minimal
    straggler tail and zero cross-VM duplication.
    """
    if not vms:
        raise ValueError("No VMs provided for sharding")
    sorted_jobs = sorted(jobs, key=lambda j: (-float(j.get("est_cost", 200.0)), j["job_id"]))
    shards: Dict[str, List[Dict[str, Any]]] = {v["name"]: [] for v in vms}
    load: Dict[str, float] = {v["name"]: 0.0 for v in vms}
    weights: Dict[str, float] = {
        v["name"]: estimate_vm_weight(str(v.get("machine_type", "")), int(v.get("vcpus", 64)))
        for v in vms
    }

    for j in sorted_jobs:
        est = float(j.get("est_cost", 200.0))
        best_vm = min(vms, key=lambda v: ((load[v["name"]] + est) / weights[v["name"]], len(shards[v["name"]])))
        vn = best_vm["name"]
        shards[vn].append(j)
        load[vn] += est
    return shards


def run_worker_shard(
    shard_json: Path,
    out_json: Path,
    binary: str,
    db_path: str,
    size: str,
    speed: str,
    workers: int,
    shm_root: Path,
    mimalloc: Optional[str],
    game_cwd: Optional[str],
    timeout: int,
    autopsy_tar: Optional[Path] = None,
    trajs_tar: Optional[Path] = None,
) -> Dict[str, Any]:
    """Execute a shard of jobs on one machine in /dev/shm and return parsed compact results."""
    jobs: List[Dict[str, Any]] = json.loads(shard_json.read_text(encoding="utf-8"))
    shm_root.mkdir(parents=True, exist_ok=True)
    mimalloc_path = ec._resolve_mimalloc(mimalloc)
    t_start = time.monotonic()

    # Stage SQLite DB once into /dev/shm to avoid 192-way concurrent disk reads
    staged_db = db_path
    try:
        src_db = Path(db_path)
        if src_db.exists() and not str(src_db).startswith("/dev/shm/"):
            dst_db = shm_root / src_db.name
            if not dst_db.exists() or dst_db.stat().st_size != src_db.stat().st_size:
                shutil.copy2(src_db, dst_db)
            staged_db = str(dst_db)
    except OSError:
        staged_db = db_path

    def _run_one(j: Dict[str, Any]) -> Dict[str, Any]:
        gdir = shm_root / j["job_id"]
        gdir.mkdir(parents=True, exist_ok=True)
        env = dict(j.get("env") or {})
        if j.get("record_trajs"):
            env["CIV5_NN_LOG"] = str(gdir / "traj.cvtraj")
            if env.get("CIV5_TACTICAL_NN_MODE", "off") != "off":
                env["CIV5_TACTICAL_NN_LOG"] = str(gdir / "tact.cvtraj")
            if env.get("CIV5_DIPLO_NN_MODE", "off") != "off":
                env["CIV5_DIPLO_NN_LOG"] = str(gdir / "diplo.cvtraj")
            if env.get("CIV5_CIVICS_NN_MODE", "off") != "off":
                env["CIV5_CIVICS_NN_LOG"] = str(gdir / "civics.cvtraj")
            if env.get("CIV5_ECON_NN_MODE", "off") != "off":
                env["CIV5_ECON_NN_LOG"] = str(gdir / "econ.cvtraj")
        job_copy = dict(j)
        job_copy["env"] = env
        task = {
            "out_dir": str(gdir),
            "job": job_copy,
            "binary": j.get("binary") or binary,
            "db_path": staged_db,
            "size": size,
            "speed": speed,
            "mimalloc": mimalloc_path,
            "game_cwd": game_cwd,
            "timeout": timeout,
        }
        _, rc, dt = ec._run_game_worker(task)
        parsed = ec.parse_game_result(gdir) if rc == 0 else None
        if parsed is not None:
            parsed["suite"] = j["suite"]
            parsed["job_id"] = j["job_id"]
            parsed["elapsed_s"] = round(dt, 2)
        # Immediately drop heavy raw files unless autopsy or trajs explicitly requested!
        if not j.get("keep_autopsy") and not j.get("record_trajs"):
            shutil.rmtree(gdir, ignore_errors=True)
        elif not j.get("keep_autopsy") and j.get("record_trajs"):
            for fn in ("stderr.txt", "rc"):
                p = gdir / fn
                if p.exists():
                    p.unlink(missing_ok=True)
        return {
            "job_id": j["job_id"],
            "suite": j["suite"],
            "rc": int(rc),
            "elapsed_s": round(dt, 2),
            "parsed": parsed,
        }

    results: List[Dict[str, Any]] = []
    ok = 0
    fail = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futs = [ex.submit(_run_one, j) for j in jobs]
        for fut in concurrent.futures.as_completed(futs):
            r = fut.result()
            results.append(r)
            if r["rc"] == 0 and r["parsed"] is not None:
                ok += 1
            else:
                fail += 1

    # Optionally archive autopsy CSVs or recorded trajectories into compact tar.gz
    if autopsy_tar is not None:
        autopsy_dirs = [shm_root / j["job_id"] for j in jobs if j.get("keep_autopsy") and (shm_root / j["job_id"]).exists()]
        if autopsy_dirs:
            rel_names = [d.name for d in autopsy_dirs]
            subprocess.run(
                ["tar", "-czf", str(autopsy_tar), "-C", str(shm_root), *rel_names],
                check=False,
            )
    if trajs_tar is not None:
        traj_dirs = [shm_root / j["job_id"] for j in jobs if j.get("record_trajs") and (shm_root / j["job_id"] / "traj.cvtraj").exists()]
        if traj_dirs:
            rel_names = [d.name for d in traj_dirs]
            subprocess.run(
                ["tar", "-czf", str(trajs_tar), "-C", str(shm_root), *rel_names],
                check=False,
            )

    # Always clean /dev/shm after archiving
    shutil.rmtree(shm_root, ignore_errors=True)

    payload = {
        "total": len(jobs),
        "ok": ok,
        "fail": fail,
        "wall_s": round(time.monotonic() - t_start, 2),
        "results": results,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload), encoding="utf-8")
    return payload


def aggregate_manifest_results(
    suite_names: Sequence[str],
    all_results: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Aggregate flat worker results per suite using canonical `eval_chains.aggregate_h2h_bucket`."""
    by_suite: Dict[str, List[Dict[str, Any]]] = {s: [] for s in suite_names}
    failures: Dict[str, int] = {s: 0 for s in suite_names}
    for r in all_results:
        s = r["suite"]
        if r.get("rc") == 0 and r.get("parsed") is not None:
            by_suite.setdefault(s, []).append(r["parsed"])
        else:
            failures[s] = failures.get(s, 0) + 1

    suites_out: Dict[str, Any] = {}
    for s in suite_names:
        games = by_suite.get(s, [])
        by_map_games: Dict[str, List[Dict[str, Any]]] = {}
        for g in games:
            by_map_games.setdefault(g["map"], []).append(g)
        suites_out[s] = {
            "overall": ec.aggregate_h2h_bucket(games),
            "by_map": {m: ec.aggregate_h2h_bucket(gs) for m, gs in sorted(by_map_games.items())},
            "failed_games": failures.get(s, 0),
        }
    return {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "suites": suites_out,
    }


def render_fast_markdown(report: Dict[str, Any], wall_s: float, total_games: int) -> str:
    lines = [
        "# Civ 5 Beast Fleet Single-Wave Sealed Eval Report",
        "",
        f"- **Generated:** {report.get('timestamp', '')}",
        f"- **Total Games:** {total_games} completed in **{wall_s:.1f}s** (`{total_games / max(wall_s, 0.1):.1f} games/sec`)",
        "",
        "| Suite | Games | Fail | W-L | Win% | VTS% | Elo Delta | T100 Cit | Pangaea | Continents | Archipelago | GSPRT | Cap/G |",
        "| --- | ---: | ---: | :---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | :---: | ---: |",
    ]
    for s_name, s_data in report.get("suites", {}).items():
        ov = s_data["overall"]
        bm = s_data.get("by_map", {})
        def _m(k: str) -> str:
            d = bm.get(k)
            return f"{d['win_rate'] * 100:.1f}%" if d and d["games"] > 0 else "-"
        vts_wr = float(ov.get("vts_win_rate", ov["win_rate"]))
        c_nn = float(ov.get("t100_cities_nn", 0.0))
        c_opp = float(ov.get("t100_cities_opp", 0.0))
        lines.append(
            f"| {s_name} | {ov['games']} | {s_data.get('failed_games', 0)} | "
            f"{ov['nn_wins']}-{ov['opp_wins']} | **{ov['win_rate'] * 100:.1f}%** | "
            f"**{vts_wr * 100:.1f}%** | {ov['elo_delta']:+.1f} | {c_nn:.1f}/{c_opp:.1f} | "
            f"{_m('Pangaea')} | {_m('Continents')} | {_m('Archipelago')} | "
            f"{ov['gsprt']['decision']} | {ov['captures_per_game']:.2f} |"
        )
    lines.append("")
    return "\n".join(lines)


def _ssh_cmd(host: str, ssh_user: str, ssh_key: Optional[str]) -> List[str]:
    cmd = ["ssh", "-o", "StrictHostKeyChecking=no", "-o", "ConnectTimeout=15", "-o", "BatchMode=yes"]
    if ssh_key:
        cmd += ["-i", ssh_key]
    cmd.append(f"{ssh_user}@{host}")
    return cmd


def _scp_cmd(ssh_key: Optional[str]) -> List[str]:
    cmd = ["scp", "-O", "-o", "IPQoS=none", "-o", "StrictHostKeyChecking=no", "-o", "ConnectTimeout=15", "-o", "BatchMode=yes"]
    if ssh_key:
        cmd += ["-i", ssh_key]
    return cmd


def run_fleet_orchestrator(args: argparse.Namespace) -> int:
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    vms: List[Dict[str, Any]] = manifest.get("vms") or []
    if args.vms_json:
        vms = json.loads(Path(args.vms_json).read_text(encoding="utf-8"))
    if not vms:
        raise SystemExit("ERROR: manifest must contain 'vms' or pass --vms-json")

    default_binary = str(manifest.get("binary") or args.binary)
    db_path = str(manifest.get("db_path") or args.db)
    size = str(manifest.get("size") or args.size)
    speed = str(manifest.get("speed") or args.speed)
    game_cwd = manifest.get("game_cwd") or args.game_cwd
    remote_repo = str(manifest.get("remote_eval_dir") or args.remote_eval_dir)

    suites = manifest.get("suites") or []
    suite_names = [str(s["name"]) for s in suites]
    all_jobs: List[Dict[str, Any]] = []
    for s in suites:
        all_jobs.extend(build_suite_jobs(s, default_binary=default_binary))

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_tag = f"be_{int(time.time())}"
    t0 = time.monotonic()

    print(
        f"[beast_fast_eval] Expanding {len(suites)} suites -> {len(all_jobs)} games "
        f"across {len(vms)} VMs ({sum(int(v.get('vcpus', 0)) for v in vms)} vCPUs)..."
    )

    pending_jobs = list(all_jobs)
    alive_vms = list(vms)
    completed_by_id: Dict[str, Dict[str, Any]] = {}

    # Up to 2 attempts: Wave 1 runs everything simultaneously; Wave 2 retries any Spot-preempted VM's slice
    for attempt in (1, 2):
        if not pending_jobs or not alive_vms:
            break
        shards = shard_jobs_across_vms(pending_jobs, alive_vms)
        active_vms = [v for v in alive_vms if shards.get(v["name"])]
        if attempt == 2:
            print(f"[beast_fast_eval] Retry wave: {len(pending_jobs)} games on {len(active_vms)} surviving VMs...")

        def _dispatch_vm(vm: Dict[str, Any]) -> Tuple[str, Optional[Dict[str, Any]]]:
            vn = vm["name"]
            host = vm.get("host") or vn
            vcpus = int(vm.get("vcpus", 64))
            shard_jobs = shards[vn]
            local_shard = out_dir / f"shard_{vn}_a{attempt}.json"
            local_res = out_dir / f"res_{vn}_a{attempt}.json"
            local_shard.write_text(json.dumps(shard_jobs), encoding="utf-8")

            remote_base = f"/dev/shm/{run_tag}_{attempt}"
            remote_shard = f"{remote_base}/shard.json"
            remote_res = f"{remote_base}/res.json"
            remote_autopsy = f"{remote_base}/autopsy.tar.gz"
            remote_trajs = f"{remote_base}/trajs.tar.gz"
            need_autopsy = any(j.get("keep_autopsy") for j in shard_jobs)
            need_trajs = any(j.get("record_trajs") for j in shard_jobs)

            try:
                subprocess.run(
                    _ssh_cmd(host, args.ssh_user, args.ssh_key)
                    + [f"mkdir -p {shlex.quote(remote_base)} {shlex.quote(remote_repo)}"],
                    check=True,
                    capture_output=True,
                    timeout=30,
                )
                # Copy shard + eval_chains.py + beast_fast_eval.py (tiny <80KB total!)
                subprocess.run(
                    _scp_cmd(args.ssh_key)
                    + [
                        str(local_shard),
                        str(_THIS_DIR / "eval_chains.py"),
                        str(Path(__file__).resolve()),
                        f"{args.ssh_user}@{host}:{remote_base}/",
                    ],
                    check=True,
                    capture_output=True,
                    timeout=45,
                )
                # Rename shard file to shard.json and execute worker
                worker_count = max(1, vcpus - 2) if vcpus >= 32 else max(1, vcpus)
                worker_cmd_parts = [
                    "python3", "-u", f"{remote_base}/beast_fast_eval.py",
                    "--worker-shard", f"{remote_base}/{local_shard.name}",
                    "--worker-out", remote_res,
                    "--binary", default_binary,
                    "--db", db_path,
                    "--size", size,
                    "--speed", speed,
                    "--workers", str(worker_count),
                    "--shm-root", f"{remote_base}/games",
                    "--mimalloc", args.mimalloc,
                    "--timeout", str(args.timeout),
                ]
                if game_cwd:
                    worker_cmd_parts += ["--game-cwd", str(game_cwd)]
                if need_autopsy:
                    worker_cmd_parts += ["--autopsy-tar", remote_autopsy]
                if need_trajs:
                    worker_cmd_parts += ["--trajs-tar", remote_trajs]

                cmd_str = " ".join(shlex.quote(p) for p in worker_cmd_parts)
                n_waves = max(1, (len(shard_jobs) + max(1, vcpus) - 1) // max(1, vcpus))
                proc = subprocess.run(
                    _ssh_cmd(host, args.ssh_user, args.ssh_key) + [cmd_str],
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=max(args.timeout * n_waves + 120, 600),
                )
                if proc.returncode != 0:
                    print(f"[beast_fast_eval] VM {vn} failed (rc={proc.returncode}): {proc.stderr[-300:]}")
                    return vn, None

                subprocess.run(
                    _scp_cmd(args.ssh_key) + [f"{args.ssh_user}@{host}:{remote_res}", str(local_res)],
                    check=True,
                    capture_output=True,
                    timeout=60,
                )
                if need_autopsy:
                    subprocess.run(
                        _scp_cmd(args.ssh_key)
                        + [f"{args.ssh_user}@{host}:{remote_autopsy}", str(out_dir / f"autopsy_{vn}_a{attempt}.tar.gz")],
                        check=False,
                        capture_output=True,
                        timeout=120,
                    )
                if need_trajs:
                    subprocess.run(
                        _scp_cmd(args.ssh_key)
                        + [f"{args.ssh_user}@{host}:{remote_trajs}", str(out_dir / f"trajs_{vn}_a{attempt}.tar.gz")],
                        check=False,
                        capture_output=True,
                        timeout=120,
                    )
                subprocess.run(
                    _ssh_cmd(host, args.ssh_user, args.ssh_key) + [f"rm -rf {shlex.quote(remote_base)}"],
                    check=False,
                    capture_output=True,
                    timeout=30,
                )
                data = json.loads(local_res.read_text(encoding="utf-8"))
                print(
                    f"[beast_fast_eval] {vn}: {data['ok']}/{data['total']} ok "
                    f"(fail={data['fail']}) in {data['wall_s']:.1f}s"
                )
                return vn, data
            except Exception as exc:
                print(f"[beast_fast_eval] VM {vn} exception: {exc}")
                return vn, None

        failed_vms: set = set()
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(active_vms)) as ex:
            futs = [ex.submit(_dispatch_vm, vm) for vm in active_vms]
            for fut in concurrent.futures.as_completed(futs):
                vn, data = fut.result()
                if data is None:
                    failed_vms.add(vn)
                    continue
                for r in data.get("results", []):
                    completed_by_id[r["job_id"]] = r

        alive_vms = [v for v in alive_vms if v["name"] not in failed_vms]
        pending_jobs = [j for j in all_jobs if j["job_id"] not in completed_by_id]

    wall_s = time.monotonic() - t0
    all_results = list(completed_by_id.values())
    report = aggregate_manifest_results(suite_names, all_results)
    report["wall_s"] = round(wall_s, 2)
    report["expected_games"] = len(all_jobs)
    report["completed_games"] = len(all_results)
    report["missing_games"] = len(all_jobs) - len(all_results)

    (out_dir / "eval_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    md = render_fast_markdown(report, wall_s=wall_s, total_games=len(all_results))
    (out_dir / "eval_report.md").write_text(md, encoding="utf-8")
    print(f"\n{md}")
    print(f"[beast_fast_eval] Wrote {out_dir / 'eval_report.md'} and eval_report.json in {wall_s:.1f}s")
    return 0 if report["missing_games"] == 0 else 2


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Single-Wave Beast Fleet Parallel Evaluator")
    ap.add_argument("--manifest", type=str, default=None, help="JSON manifest of suites & VMs")
    ap.add_argument("--vms-json", type=str, default=None, help="Optional separate JSON list of VMs")
    ap.add_argument("--out", type=str, default=None, help="Output directory for reports")
    ap.add_argument("--binary", type=str, default=os.environ.get("CIV5_HEADLESS_BIN", os.path.expanduser("~/civ5-work/bin/civ5-headless-v3-pgo-avx2")))
    ap.add_argument("--db", type=str, default="data/equal.db")
    ap.add_argument("--size", type=str, default="WORLDSIZE_SMALL")
    ap.add_argument("--speed", type=str, default="GAMESPEED_STANDARD")
    ap.add_argument("--game-cwd", type=str, default=os.environ.get("CIV5_GAME_CWD", os.path.expanduser("~/civ5-work")))
    ap.add_argument("--remote-eval-dir", type=str, default="/dev/shm/beast_eval")
    ap.add_argument("--ssh-user", type=str, default=os.environ.get("CIV5_SSH_USER", "ubuntu"))
    ap.add_argument("--ssh-key", type=str, default=None)
    ap.add_argument("--mimalloc", type=str, default="auto")
    ap.add_argument("--timeout", type=int, default=360)

    # Worker-mode flags (invoked remotely on each Beast VM)
    ap.add_argument("--worker-shard", type=str, default=None)
    ap.add_argument("--worker-out", type=str, default=None)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 8)
    ap.add_argument("--shm-root", type=str, default=None)
    ap.add_argument("--autopsy-tar", type=str, default=None)
    ap.add_argument("--trajs-tar", type=str, default=None)
    args = ap.parse_args(argv)

    if args.worker_shard:
        if not args.worker_out:
            ap.error("--worker-out is required with --worker-shard")
        shm = Path(args.shm_root) if args.shm_root else Path(tempfile.mkdtemp(prefix="beast_eval_"))
        run_worker_shard(
            shard_json=Path(args.worker_shard),
            out_json=Path(args.worker_out),
            binary=args.binary,
            db_path=args.db,
            size=args.size,
            speed=args.speed,
            workers=args.workers,
            shm_root=shm,
            mimalloc=args.mimalloc,
            game_cwd=args.game_cwd,
            timeout=args.timeout,
            autopsy_tar=Path(args.autopsy_tar) if args.autopsy_tar else None,
            trajs_tar=Path(args.trajs_tar) if args.trajs_tar else None,
        )
        return 0

    if not args.manifest or not args.out:
        ap.error("--manifest and --out are required in orchestrator mode")
    return run_fleet_orchestrator(args)


if __name__ == "__main__":
    raise SystemExit(main())
