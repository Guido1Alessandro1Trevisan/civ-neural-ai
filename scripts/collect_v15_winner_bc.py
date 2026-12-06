#!/usr/bin/env python3
"""Zero-dependency Spot Worker Collector + Learner Shard Packer for v15 Strict-Prince Winner BC.

Mode 1 (`--worker`): 100% pure Python stdlib (zero numpy/torch required on Spot workers!).
  - Runs 6-civ FFA strict-Prince games (`CIV5_FC_TEACHER_MASK=63`, `CIV5_FC_TEACHER_STRICT_MATCH=1`)
    in `/dev/shm` with `libmimalloc2.0` + `/dev/shm/_base_equal.db`.
  - Streams the raw 6-seat `.fct1` in `/dev/shm`, extracts ONLY the official winning seat
    (`won_flag == 1`, keeping only that seat's WORLD/DECISION/OUTCOME frames), writes a tiny
    `~0.8-1.5 MB` `.fct1.gz`, appends winner metrics to `manifest_vmXX.jsonl`, and deletes raw files.

Mode 2 (`--pack-shards`): Runs on learner (`10.128.0.6` with numpy/torch) in parallel across CPUs.
  - Reads all `manifest_vm*.jsonl`, filters to high-quality official winners (non-bankrupt,
    wonder-hygienic), converts `.fct1.gz` -> `PureCivFormerBCDataset` via `cpp_fct1_files_to_bc_dataset`,
    and writes compact `shard_NNNN.fct1` files ready for `scripts/train_p1_bc.py`.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import gzip
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

DEFAULT_MAPS: Tuple[str, ...] = ("Pangaea.lua", "Continents.lua", "Archipelago.lua")

# Exact C++ FCT1 binary struct formats (matching cpp/policy/CivFullControlNet.h)
_HDR_ST = struct.Struct("<6I")         # 24B: magic, ver, d_w, d_cand, feat_dtype, res
_FT_ST = struct.Struct("<I")           # 4B: frame_type (1=WORLD, 2=DEC, 3=OUTCOME)
_WM_ST = struct.Struct("<Iii2h4B")     # 20B: eid, turn, seat, mw, mh, wx, n_active, has_mp, res
_DM_ST = struct.Struct("<2i4BI4h2f")   # 32B: turn, seat, sub, is_t, oc, nc, eid, aq, ar, cidx, res, lp, ve
_OC_ST = struct.Struct("<2i4Bf")       # 16B: seat, final_turn, final_rank, won_flag, vtype, res, real_vts


def _log(*args: Any) -> None:
    print(time.strftime("[%H:%M:%S]"), "[v15-bc]", *args, flush=True)


def extract_winner_seat_fct1(raw_fct1: Path, out_gz: Path) -> Dict[str, Any]:
    """Pure-stdlib streaming filter: finds official winner seat and writes ONLY that seat's FCT1 frames."""
    data = raw_fct1.read_bytes()
    n_bytes = len(data)
    if n_bytes < 24:
        return {"ok": False, "reason": "too_small"}

    mv = memoryview(data)
    magic, ver, d_w, d_cand, feat_dtype, _res = _HDR_ST.unpack_from(mv, 0)
    if magic != 0x31544346 or ver != 1:
        return {"ok": False, "reason": f"bad_hdr_{hex(magic)}_v{ver}"}
    elem_bytes = 2 if feat_dtype == 1 else 4

    # Pass 1: index all frames & find official winner seat
    pos = 24
    outcomes: Dict[int, Tuple[int, int, bool, int, float]] = {}
    frames: List[Tuple[int, int, int, int]] = []  # (ftype, seat, start, end)
    while pos + 4 <= n_bytes:
        f_start = pos
        (ftype,) = _FT_ST.unpack_from(mv, pos)
        pos += 4
        if ftype == 1:  # WORLD
            if pos + 20 + 64 + 64 + 256 + 1024 > n_bytes:
                break
            _eid, _turn, seat, _mw, _mh, _wx, _n_active_meta, has_mp, _r = _WM_ST.unpack_from(mv, pos)
            pos += 20
            # Count exact nonzero mask bytes (matches fct1_stream_reader.py line 347)
            mask_slice = mv[pos + 64 : pos + 128]
            n_active = sum(1 for b in mask_slice if b != 0)
            pos += 64 + 64 + 256 + 1024 + n_active * int(d_w) * elem_bytes
            if has_mp:
                pos += (64 + 10) * elem_bytes
            if pos > n_bytes:
                break
            frames.append((1, int(seat), f_start, pos))
        elif ftype == 2:  # DECISION
            if pos + 32 > n_bytes:
                break
            _turn, seat, _sub, _it, _oc, nc, _eid, _aq, _ar, _cidx, _r, _lp, _ve = _DM_ST.unpack_from(mv, pos)
            k = int(nc)
            pos += 32 + 16 * elem_bytes + k + k + k * 4 + k * int(d_cand) * elem_bytes
            if pos > n_bytes:
                break
            frames.append((2, int(seat), f_start, pos))
        elif ftype == 3:  # OUTCOME
            if pos + 16 > n_bytes:
                break
            seat, fturn, frank, won, vtype, _r, rvts = _OC_ST.unpack_from(mv, pos)
            pos += 16
            outcomes[int(seat)] = (int(fturn), int(frank), bool(won != 0), int(vtype), float(rvts))
            frames.append((3, int(seat), f_start, pos))
        else:
            break

    if not outcomes:
        return {"ok": False, "reason": "no_outcomes"}

    winners = [s for s, oc in outcomes.items() if oc[2]]
    if not winners:
        return {"ok": False, "reason": "no_winner"}
    win_seat = winners[0]
    fturn, frank, _won, vtype, rvts = outcomes[win_seat]

    # Pass 2: write ONLY win_seat frames to compact gzipped FCT1
    n_worlds = 0
    n_decs = 0
    out_gz.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out_gz, "wb", compresslevel=3) as gz:
        gz.write(mv[0:24])
        for ftype, seat, fs, fe in frames:
            if seat == win_seat:
                gz.write(mv[fs:fe])
                if ftype == 1:
                    n_worlds += 1
                elif ftype == 2:
                    n_decs += 1

    return {
        "ok": True,
        "win_seat": win_seat,
        "final_turn": fturn,
        "final_rank": frank,
        "victory_type": vtype,
        "real_vts": rvts,
        "n_worlds": n_worlds,
        "n_decs": n_decs,
        "gz_bytes": out_gz.stat().st_size,
    }


def parse_winner_summary(summary_csv: Path, seat: int) -> Dict[str, float]:
    out = {
        "t100_cities": 0.0,
        "t100_imp": 0.0,
        "t150_wonders": 0.0,
        "t200_cities": 0.0,
        "t200_pop": 0.0,
        "t200_sci": 0.0,
        "t200_prod": 0.0,
        "t200_gpt": 0.0,
        "t200_mil": 0.0,
        "t200_imp": 0.0,
        "final_gpt": 0.0,
        "final_sci": 0.0,
        "final_wonders": 0.0,
    }
    if not summary_csv.exists():
        return out
    try:
        with summary_csv.open("r", encoding="utf-8", errors="replace") as fp:
            for row in csv.DictReader(fp):
                pid_raw = row.get("player") or row.get("player_id")
                if pid_raw is None or int(float(pid_raw)) != seat:
                    continue
                t = int(float(row.get("turn", 0) or 0))
                cities = float(row.get("cities", 0) or 0)
                pop = float(row.get("population", 0) or 0)
                sci = float(row.get("science", 0) or 0)
                prod = float(row.get("production", 0) or 0)
                gpt = float(row.get("gold_per_turn", 0) or 0)
                mil = float(row.get("military_might", 0) or 0)
                imp = float(row.get("improved_plots", 0) or 0)
                wnd = float(row.get("wonders", 0) or 0)
                if t <= 100:
                    out["t100_cities"] = cities
                    out["t100_imp"] = imp
                if t <= 150:
                    out["t150_wonders"] = wnd
                if t <= 200:
                    out["t200_cities"] = cities
                    out["t200_pop"] = pop
                    out["t200_sci"] = sci
                    out["t200_prod"] = prod
                    out["t200_gpt"] = gpt
                    out["t200_mil"] = mil
                    out["t200_imp"] = imp
                out["final_gpt"] = gpt
                out["final_sci"] = sci
                out["final_wonders"] = wnd
    except Exception:
        pass
    return out


def run_worker_game(
    *,
    vm_id: int,
    job_idx: int,
    seed: int,
    map_script: str,
    binary: Path,
    db_path: Path,
    lua_root: Path,
    out_dir: Path,
    shm_root: Path,
    turns: int,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    work_dir = Path(tempfile.mkdtemp(prefix=f"v15bc_{job_idx}_{seed}_", dir=str(shm_root)))
    fct1_raw = work_dir / "game.fct1"
    meta_json = work_dir / "meta.json"
    summary_csv = work_dir / "summary.csv"
    out_gz = out_dir / f"win_vm{vm_id:02d}_s{seed}.fct1.gz"

    try:
        cmd: List[str] = [
            str(binary),
            "--db", str(db_path),
            "--text-db", "",
            "--logs", "",
        ]
        for sub in ("1-base", "2-expansion1", "3-expansion2", "4-maps", "5-community-patch"):
            sd = lua_root / sub
            if sd.exists():
                cmd.extend(["--scripts", str(sd)])
        cmd.extend([
            "--map", map_script,
            "--size", "WORLDSIZE_SMALL",
            "--speed", "GAMESPEED_QUICK",
            "--handicap", "HANDICAP_PRINCE",
            "--players", "6",
            "--minors", "12",
            "--seed", str(seed),
            "--turns", str(turns),
            "--summary", str(summary_csv),
        ])

        env = {k: v for k, v in os.environ.items() if not k.startswith("CIV5_")}
        env["CIV5_FULL_CONTROL_MASK"] = "0"
        env["CIV5_NN_MASK"] = "0"
        env["CIV5_FC_TEACHER_MASK"] = "63"
        env["CIV5_FC_TEACHER_STRICT_MATCH"] = "1"
        env["CIV5_FC_TEACHER_TAG"] = "prince_cp"
        env["CIV5_FC_FCT1_PATH"] = str(fct1_raw)
        env["CIV5_FC_TEACHER_META_PATH"] = str(meta_json)
        if Path("/usr/lib/x86_64-linux-gnu/libmimalloc.so.2").exists():
            env["LD_PRELOAD"] = "/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"
            env["MIMALLOC_ALLOW_LARGE_OS_PAGES"] = "1"

        proc = subprocess.run(
            cmd,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=600,
            check=False,
        )
        elapsed = time.perf_counter() - t0
        if proc.returncode != 0 or not fct1_raw.exists():
            return {"ok": False, "seed": seed, "reason": f"rc={proc.returncode}", "elapsed_s": round(elapsed, 1)}

        ext = extract_winner_seat_fct1(fct1_raw, out_gz)
        if not ext.get("ok"):
            return {"ok": False, "seed": seed, "reason": ext.get("reason", "extract_fail"), "elapsed_s": round(elapsed, 1)}

        metrics = parse_winner_summary(summary_csv, int(ext["win_seat"]))
        return {
            "ok": True,
            "vm_id": vm_id,
            "seed": seed,
            "map": map_script,
            "file": out_gz.name,
            **ext,
            "metrics": metrics,
            "elapsed_s": round(elapsed, 1),
        }
    except subprocess.TimeoutExpired:
        return {"ok": False, "seed": seed, "reason": "timeout", "elapsed_s": round(time.perf_counter() - t0, 1)}
    except Exception as exc:
        return {"ok": False, "seed": seed, "reason": f"exc:{exc}", "elapsed_s": round(time.perf_counter() - t0, 1)}
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def run_worker_mode(args: argparse.Namespace) -> int:
    args.out_dir.mkdir(parents=True, exist_ok=True)
    shm_root = Path("/dev/shm/v15_bc_work")
    shm_root.mkdir(parents=True, exist_ok=True)
    shm_db = Path("/dev/shm/_base_equal.db")
    if not shm_db.exists():
        shutil.copy2(args.db, shm_db)

    jobs = [
        (i, args.seed_base + args.vm_id * 100_000 + i, DEFAULT_MAPS[i % len(DEFAULT_MAPS)])
        for i in range(args.games)
    ]
    _log(f"worker vm={args.vm_id} games={len(jobs)} threads={args.workers} turns={args.turns} out={args.out_dir}")
    t0 = time.perf_counter()
    ok_n = 0
    fail_n = 0
    tot_bytes = 0
    manifest_path = args.out_dir / f"manifest_vm{args.vm_id:02d}.jsonl"

    with manifest_path.open("w", encoding="utf-8") as mf:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [
                ex.submit(
                    run_worker_game,
                    vm_id=args.vm_id,
                    job_idx=i,
                    seed=s,
                    map_script=m,
                    binary=args.binary,
                    db_path=shm_db,
                    lua_root=args.lua_root,
                    out_dir=args.out_dir,
                    shm_root=shm_root,
                    turns=args.turns,
                )
                for (i, s, m) in jobs
            ]
            done_n = 0
            for fut in concurrent.futures.as_completed(futs):
                res = fut.result()
                done_n += 1
                mf.write(json.dumps(res) + "\n")
                mf.flush()
                if res.get("ok"):
                    ok_n += 1
                    tot_bytes += int(res.get("gz_bytes", 0))
                else:
                    fail_n += 1
                if done_n % 25 == 0 or done_n == len(jobs):
                    dt = time.perf_counter() - t0
                    _log(
                        f"vm={args.vm_id} {done_n}/{len(jobs)} ({dt:.1f}s) | "
                        f"ok={ok_n} fail={fail_n} size={tot_bytes / (1024*1024):.1f} MiB"
                    )
    _log(f"vm={args.vm_id} DONE in {time.perf_counter() - t0:.1f}s: ok={ok_n} fail={fail_n}")
    return 0


def _pack_one_shard_worker(task: Tuple[int, List[Tuple[str, Dict[str, Any]]], str, float]) -> Dict[str, Any]:
    shard_idx, items, out_dir_str, micro_keep_rate = task
    repo_root = Path(__file__).resolve().parents[1]
    src_root = repo_root / "src"
    if str(src_root) not in sys.path:
        sys.path.insert(0, str(src_root))

    import numpy as np
    from civ_ai.civ5.training.fct1_stream_reader import cpp_fct1_files_to_bc_dataset
    from civ_ai.civ5.training.pure_civformer_bc import write_fct1_shard

    paths: List[Path] = []
    meta_by_path: Dict[str, Dict[str, Any]] = {}
    for p_str, rec in items:
        p = Path(p_str)
        if not p.exists():
            continue
        paths.append(p)
        m = rec.get("metrics", {})
        meta_by_path[str(p)] = {
            "seat": int(rec["win_seat"]),
            "won": True,
            "final_turn": int(rec.get("final_turn", 330)),
            "final_rank": int(rec.get("final_rank", 1)),
            "final_victory_id": int(rec.get("victory_type", 0)),
            "T150_wonders": int(m.get("t150_wonders", 0)),
            "final_wonders": int(m.get("final_wonders", 0)),
        }

    ds = cpp_fct1_files_to_bc_dataset(
        paths,
        filter_meta_by_path=meta_by_path,
        micro_keep_rate=micro_keep_rate,
        scrub_wonders=False,
        seed=42 + shard_idx,
        allow_truncated=True,
    )
    sp = Path(out_dir_str) / f"shard_{shard_idx:04d}.fct1"
    nbytes = write_fct1_shard(sp, ds.epochs, ds.decisions)
    return {
        "shard": sp.name,
        "games": len(paths),
        "epochs": len(ds.epochs),
        "decs": len(ds.decisions),
        "bytes": nbytes,
        "domains": ds.domain_counts(),
    }


def run_pack_mode(args: argparse.Namespace) -> int:
    args.out_dir.mkdir(parents=True, exist_ok=True)
    records: List[Tuple[str, Dict[str, Any]]] = []
    dropped: Dict[str, int] = {}

    for mf in sorted(args.raw_dir.glob("manifest_vm*.jsonl")):
        with mf.open("r", encoding="utf-8") as fp:
            for line in fp:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if not rec.get("ok"):
                    dropped["failed"] = dropped.get("failed", 0) + 1
                    continue
                m = rec.get("metrics", {})
                if args.max_t150_wonders >= 0 and int(m.get("t150_wonders", 0)) > args.max_t150_wonders:
                    dropped["wonder_cap"] = dropped.get("wonder_cap", 0) + 1
                    continue
                if args.min_t200_gpt is not None and float(m.get("t200_gpt", 0.0)) < args.min_t200_gpt:
                    dropped["neg_gpt"] = dropped.get("neg_gpt", 0) + 1
                    continue
                if args.min_t200_sci > 0 and float(m.get("t200_sci", 0.0)) < args.min_t200_sci:
                    dropped["low_sci"] = dropped.get("low_sci", 0) + 1
                    continue
                fpath = args.raw_dir / rec["file"]
                if not fpath.exists():
                    dropped["missing_file"] = dropped.get("missing_file", 0) + 1
                    continue
                records.append((str(fpath), rec))

    # Deterministic sort by seed so shard partitioning is 100% reproducible
    records.sort(key=lambda kv: int(kv[1]["seed"]))
    _log(f"packing {len(records)} official winning games (dropped={dropped}) into shards of {args.games_per_shard}")

    chunks: List[Tuple[int, List[Tuple[str, Dict[str, Any]]], str, float]] = []
    for idx, start in enumerate(range(0, len(records), args.games_per_shard)):
        chunks.append((idx, records[start : start + args.games_per_shard], str(args.out_dir), args.micro_keep_rate))

    t0 = time.perf_counter()
    tot_decs = 0
    tot_eps = 0
    tot_bytes = 0
    dom_tot: Dict[int, int] = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(_pack_one_shard_worker, chunks):
            tot_decs += res["decs"]
            tot_eps += res["epochs"]
            tot_bytes += res["bytes"]
            for d, c in res["domains"].items():
                dom_tot[int(d)] = dom_tot.get(int(d), 0) + int(c)
            _log(
                f"packed {res['shard']}: games={res['games']} epochs={res['epochs']:,} "
                f"decs={res['decs']:,} ({res['bytes']/(1024*1024):.1f} MiB)"
            )

    def _avg_m(k: str) -> float:
        vals = [float(r.get("metrics", {}).get(k, 0.0)) for _, r in records]
        return round(sum(vals) / max(1, len(vals)), 2)

    report = {
        "kept_games": len(records),
        "dropped": dropped,
        "shards": len(chunks),
        "epochs": tot_eps,
        "decisions": tot_decs,
        "total_mb": round(tot_bytes / (1024 * 1024), 1),
        "domains": {str(k): v for k, v in sorted(dom_tot.items())},
        "winner_avg": {
            "t100_cities": _avg_m("t100_cities"),
            "t100_imp": _avg_m("t100_imp"),
            "t150_wonders": _avg_m("t150_wonders"),
            "t200_cities": _avg_m("t200_cities"),
            "t200_pop": _avg_m("t200_pop"),
            "t200_sci": _avg_m("t200_sci"),
            "t200_prod": _avg_m("t200_prod"),
            "t200_gpt": _avg_m("t200_gpt"),
            "t200_mil": _avg_m("t200_mil"),
            "t200_imp": _avg_m("t200_imp"),
        },
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    (args.out_dir / "pack_report.json").write_text(json.dumps(report, indent=2))
    _log(f"PACK DONE: {json.dumps(report)}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="v15 Strict-Prince Winner BC Collector & Shard Packer")
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--pack-shards", action="store_true")
    ap.add_argument("--binary", type=Path, default=None)
    ap.add_argument("--db", type=Path, default=None)
    ap.add_argument("--lua-root", type=Path, default=None)
    ap.add_argument("--raw-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--vm-id", type=int, default=0)
    ap.add_argument("--games", type=int, default=120)
    ap.add_argument("--workers", type=int, default=96)
    ap.add_argument("--seed-base", type=int, default=2_000_000)
    ap.add_argument("--turns", type=int, default=360)
    ap.add_argument("--micro-keep-rate", type=float, default=0.15)
    ap.add_argument("--games-per-shard", type=int, default=40)
    ap.add_argument("--max-t150-wonders", type=int, default=3)
    ap.add_argument("--min-t200-gpt", type=float, default=-5.0)
    ap.add_argument("--min-t200-sci", type=float, default=100.0)
    args = ap.parse_args()

    if args.worker:
        return run_worker_mode(args)
    if args.pack_shards:
        return run_pack_mode(args)
    raise SystemExit("Pass --worker or --pack-shards")


if __name__ == "__main__":
    raise SystemExit(main())
