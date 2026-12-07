#!/usr/bin/env python3
"""Build Real-BNW Policy Preservation Bank & Disjoint Held-Out Forgetting Probe.

Step 1 of the Cloud Handoff:
  1. Optionally records real-BNW `v20_u50.cvfc` games WITH `.fct1` enabled (NO `--fast`)
     on `seeds 820001..820018` (`prince,king`) across 3 x 128-vCPU Spot CPU VMs with
     unconditional auto-stop in `finally:`.
  2. Parses `.fct1` binary streams with pure NumPy (zero PyTorch dependency on controller),
     tracking exact per-seat `mem_prev` across world epochs, and splits STRICTLY by seed
     (ZERO seed overlap!):
       - Preservation Bank (`820001..820012`): ~50K stratified decisions across ALL 15 subsystems
       - Held-Out Forgetting Probe (`820013..820018`): ~10K stratified decisions across ALL 15 subsystems

Every sample stores exact 1:1 `PureCivFormer` tensors (`world_feat[64,24]` fp16, `world_type[64]` u8,
`world_mask[64]` bool, `world_hex_qr[64,2]` i16, `world_rel_packed[1024]` u8, `mem_prev[64]` fp16,
`act_feat[16]` fp16, `act_qr[2]` i16, `sub_id` u8, `cand_feat[64,16]` fp16, `cand_verb[64]` u8,
`cand_ptr[64]` i8, `cand_rel_qr[64,2]` i16, `cand_mask[64]` bool, `chosen_idx` i16, `map_w` i16, `seed` i32).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import json
import os
import re
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import fc_eval_fleet as fleet  # noqa: E402

# Exact C++ FCT1 binary constants (matching cpp/policy/CivFullControlNet.h & fct1_stream_reader.py)
FCT1_MAGIC = 0x31544346
FCT1_VERSION = 1
FCT1_DTYPE_FP16 = 1
FCT1_FRAME_WORLD = 1
FCT1_FRAME_DECISION = 2
FCT1_FRAME_OUTCOME = 3

L_WORLD = 64
D_WORLD_IN = 24
D_ACT_IN = 16
D_CAND_IN = 16
D_MEM = 64
N_PLANS = 10
N_SUBSYSTEMS = 15
MAX_CANDS = 64

_HDR = struct.Struct("<6I")
_FTYPE = struct.Struct("<I")
_WMETA = struct.Struct("<Iii2h4B")
_DMETA = struct.Struct("<2i4BI4h2f")
_OUTCOME = struct.Struct("<2i4Bf")
_REL_PACKED_BYTES = (L_WORLD * L_WORLD) // 4  # 1024
_HEX_QR_BYTES = L_WORLD * 4                   # 256
_WORLD_FIXED_TAIL = L_WORLD + L_WORLD + _HEX_QR_BYTES + _REL_PACKED_BYTES  # 1408


def parse_fct1_seat0_decisions(
    path: Path,
    *,
    seed: int,
    max_cands: int = 64,
    only_nontrivial: bool = True,
) -> List[Dict[str, Any]]:
    """Pure-NumPy parser extracting Seat-0 decisions paired with exact world epoch & `mem_prev`."""
    raw = gzip.open(path, "rb").read() if str(path).endswith(".gz") else path.read_bytes()
    mv = memoryview(raw)
    n_bytes = len(mv)
    if n_bytes < _HDR.size:
        return []
    magic, ver, dw, dc, fdtype, _ = _HDR.unpack_from(mv, 0)
    if magic != FCT1_MAGIC or ver != FCT1_VERSION or dw != D_WORLD_IN or dc != D_CAND_IN:
        return []
    is_fp16 = fdtype == FCT1_DTYPE_FP16
    f_dt = np.dtype("<f2") if is_fp16 else np.dtype("<f4")
    f_sz = 2 if is_fp16 else 4
    mem_plan_bytes = (D_MEM + N_PLANS) * f_sz
    act_feat_bytes = D_ACT_IN * f_sz

    pos = _HDR.size
    worlds: Dict[int, Dict[str, Any]] = {}
    prev_mem = np.zeros((D_MEM,), dtype=np.float16)
    records: List[Dict[str, Any]] = []

    while pos + 4 <= n_bytes:
        (ftype,) = _FTYPE.unpack_from(mv, pos)
        pos += 4
        if ftype == FCT1_FRAME_WORLD:
            if pos + _WMETA.size + _WORLD_FIXED_TAIL > n_bytes:
                break
            w_epoch, turn, seat, map_w, map_h, wrap_x, _n_act, has_mp, _ = _WMETA.unpack_from(mv, pos)
            pos += _WMETA.size
            mask_u8 = np.frombuffer(mv, dtype=np.uint8, count=L_WORLD, offset=pos + L_WORLD)
            n_active = int(np.count_nonzero(mask_u8))
            feat_bytes = n_active * D_WORLD_IN * f_sz
            extra = mem_plan_bytes if has_mp != 0 else 0
            if pos + _WORLD_FIXED_TAIL + feat_bytes + extra > n_bytes:
                break
            if int(seat) != 0:
                pos += _WORLD_FIXED_TAIL + feat_bytes + extra
                continue

            type_id = np.frombuffer(mv, dtype=np.uint8, count=L_WORLD, offset=pos).copy()
            pos += L_WORLD
            mask = (np.frombuffer(mv, dtype=np.uint8, count=L_WORLD, offset=pos) != 0).copy()
            pos += L_WORLD
            hex_qr = np.frombuffer(mv, dtype="<i2", count=L_WORLD * 2, offset=pos).reshape(L_WORLD, 2).copy()
            pos += _HEX_QR_BYTES
            rel_packed = np.frombuffer(mv, dtype=np.uint8, count=_REL_PACKED_BYTES, offset=pos).copy()
            pos += _REL_PACKED_BYTES

            feat = np.zeros((L_WORLD, D_WORLD_IN), dtype=np.float16)
            if n_active > 0:
                av = np.frombuffer(mv, dtype=f_dt, count=n_active * D_WORLD_IN, offset=pos)
                feat[mask] = av.astype(np.float16, copy=False).reshape(n_active, D_WORLD_IN)
                pos += feat_bytes

            mem_prev_this = prev_mem.copy()
            if has_mp != 0:
                mem_after = np.frombuffer(mv, dtype=f_dt, count=D_MEM, offset=pos).astype(np.float16).copy()
                pos += extra
                prev_mem = mem_after

            eff_map_w = int(map_w) if (wrap_x != 0 and map_w > 0) else 0
            worlds[int(w_epoch)] = {
                "world_feat": feat,
                "world_type": type_id,
                "world_mask": mask,
                "world_hex_qr": hex_qr,
                "world_rel_packed": rel_packed,
                "mem_prev": mem_prev_this,
                "map_w": eff_map_w,
            }

        elif ftype == FCT1_FRAME_DECISION:
            if pos + _DMETA.size + act_feat_bytes > n_bytes:
                break
            (
                turn, seat, sub_id, _is_t, _orig, num_cands, w_epoch,
                act_q, act_r, chosen_idx, _res, _lp, _ve,
            ) = _DMETA.unpack_from(mv, pos)
            pos += _DMETA.size
            k = int(num_cands)
            cands_bytes = k * (1 + 1 + 4 + D_CAND_IN * f_sz)
            if pos + act_feat_bytes + cands_bytes > n_bytes:
                break
            if int(seat) != 0 or k == 0 or (only_nontrivial and k < 2) or k > max_cands:
                pos += act_feat_bytes + cands_bytes
                continue
            w = worlds.get(int(w_epoch))
            if w is None:
                pos += act_feat_bytes + cands_bytes
                continue

            act_feat = np.frombuffer(mv, dtype=f_dt, count=D_ACT_IN, offset=pos).astype(np.float16).copy()
            pos += act_feat_bytes
            cv = np.frombuffer(mv, dtype=np.uint8, count=k, offset=pos).copy()
            pos += k
            cp = np.frombuffer(mv, dtype=np.int8, count=k, offset=pos).copy()
            pos += k
            cr = np.frombuffer(mv, dtype="<i2", count=k * 2, offset=pos).reshape(k, 2).copy()
            pos += k * 4
            cf = np.frombuffer(mv, dtype=f_dt, count=k * D_CAND_IN, offset=pos).astype(np.float16).reshape(k, D_CAND_IN).copy()
            pos += k * D_CAND_IN * f_sz

            records.append(
                {
                    "w": w,
                    "sub_id": int(sub_id),
                    "turn": int(turn),
                    "seed": int(seed),
                    "act_feat": act_feat,
                    "act_qr": np.array([act_q, act_r], dtype=np.int16),
                    "k": k,
                    "cand_verb": cv,
                    "cand_ptr": cp,
                    "cand_rel_qr": cr,
                    "cand_feat": cf,
                    "chosen_idx": int(chosen_idx),
                }
            )
        elif ftype == FCT1_FRAME_OUTCOME:
            pos += _OUTCOME.size
        else:
            break
    return records


def stratified_sample(records: List[Dict[str, Any]], target_n: int, rng: np.random.Generator) -> List[Dict[str, Any]]:
    """Stratified sample guaranteeing every present subsystem gets rich coverage instead of being drowned out by UNIT_ORDER."""
    by_sub: Dict[int, List[Dict[str, Any]]] = {s: [] for s in range(N_SUBSYSTEMS)}
    for r in records:
        sid = int(r["sub_id"])
        if 0 <= sid < N_SUBSYSTEMS:
            by_sub[sid].append(r)

    present = [s for s in range(N_SUBSYSTEMS) if by_sub[s]]
    if not present:
        return []

    # Water-filling allocation: give every subsystem up to equal share, redistribute unused quota to larger subsystems
    quota: Dict[int, int] = {}
    remaining = int(target_n)
    active = list(present)
    while active and remaining > 0:
        share = max(1, remaining // len(active))
        next_active = []
        used_any = False
        for s in active:
            avail = len(by_sub[s]) - quota.get(s, 0)
            take = min(avail, share)
            if take > 0:
                quota[s] = quota.get(s, 0) + take
                remaining -= take
                used_any = True
            if len(by_sub[s]) > quota.get(s, 0):
                next_active.append(s)
        if not used_any:
            break
        active = next_active

    out: List[Dict[str, Any]] = []
    for s in present:
        pool = by_sub[s]
        q = min(len(pool), quota.get(s, 0))
        if q == len(pool):
            out.extend(pool)
        elif q > 0:
            idx = rng.choice(len(pool), size=q, replace=False)
            out.extend(pool[int(i)] for i in idx)
    rng.shuffle(out)
    return out


def pack_bank_npz(samples: List[Dict[str, Any]], out_path: Path, max_cands: int = 64) -> Dict[str, Any]:
    N = len(samples)
    K = max(2, min(max_cands, max((s["k"] for s in samples), default=2)))
    wf = np.zeros((N, L_WORLD, D_WORLD_IN), dtype=np.float16)
    wt = np.zeros((N, L_WORLD), dtype=np.uint8)
    wm = np.zeros((N, L_WORLD), dtype=np.bool_)
    wqr = np.zeros((N, L_WORLD, 2), dtype=np.int16)
    wrel_p = np.zeros((N, _REL_PACKED_BYTES), dtype=np.uint8)
    mp = np.zeros((N, D_MEM), dtype=np.float16)
    af = np.zeros((N, D_ACT_IN), dtype=np.float16)
    aqr = np.zeros((N, 2), dtype=np.int16)
    sid = np.zeros((N,), dtype=np.uint8)
    cf = np.zeros((N, K, D_CAND_IN), dtype=np.float16)
    cv = np.zeros((N, K), dtype=np.uint8)
    cp = np.full((N, K), -1, dtype=np.int8)
    cr = np.zeros((N, K, 2), dtype=np.int16)
    cm = np.zeros((N, K), dtype=np.bool_)
    chosen = np.zeros((N,), dtype=np.int16)
    map_w = np.zeros((N,), dtype=np.int16)
    seeds = np.zeros((N,), dtype=np.int32)
    turns = np.zeros((N,), dtype=np.int16)

    sub_counts: Dict[int, int] = {i: 0 for i in range(N_SUBSYSTEMS)}
    for i, s in enumerate(samples):
        w = s["w"]
        wf[i] = w["world_feat"]
        wt[i] = w["world_type"]
        wm[i] = w["world_mask"]
        wqr[i] = w["world_hex_qr"]
        wrel_p[i] = w["world_rel_packed"]
        mp[i] = w["mem_prev"]
        af[i] = s["act_feat"]
        aqr[i] = s["act_qr"]
        sid[i] = s["sub_id"]
        sub_counts[int(s["sub_id"])] += 1
        k = s["k"]
        cf[i, :k] = s["cand_feat"]
        cv[i, :k] = s["cand_verb"]
        cp[i, :k] = s["cand_ptr"]
        cr[i, :k] = s["cand_rel_qr"]
        cm[i, :k] = True
        chosen[i] = s["chosen_idx"]
        map_w[i] = w["map_w"]
        seeds[i] = s["seed"]
        turns[i] = s["turn"]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        world_feat=wf,
        world_type=wt,
        world_mask=wm,
        world_hex_qr=wqr,
        world_rel_packed=wrel_p,
        mem_prev=mp,
        act_feat=af,
        act_qr=aqr,
        sub_id=sid,
        cand_feat=cf,
        cand_verb=cv,
        cand_ptr=cp,
        cand_rel_qr=cr,
        cand_mask=cm,
        chosen_idx=chosen,
        map_w=map_w,
        seed=seeds,
        turn=turns,
    )
    sz_mb = out_path.stat().st_size / (1024 * 1024)
    return {
        "path": str(out_path),
        "n_samples": N,
        "max_k": K,
        "size_mb": round(sz_mb, 2),
        "unique_seeds": sorted(int(x) for x in np.unique(seeds)),
        "sub_counts": sub_counts,
    }


def _record_shard_on_vm(
    vm: Dict[str, Any],
    *,
    shard_idx: int,
    seed_start: int,
    n_seeds: int,
    difficulties: str,
    turns: int,
    ckpt_name: str,
    binary: str,
    db_path: str,
    lua_root: str,
    local_raw_dir: Path,
) -> List[Path]:
    ip = vm["ip"]
    rr = vm["remote_root"]
    maps = ["Pangaea.lua", "Continents.lua", "Archipelago.lua"]
    diffs = [d.strip().lower() for d in difficulties.split(",") if d.strip()]
    diff_handicap = {
        "prince": "HANDICAP_PRINCE",
        "king": "HANDICAP_KING",
        "emperor": "HANDICAP_EMPEROR",
        "immortal": "HANDICAP_IMMORTAL",
        "deity": "HANDICAP_DEITY",
    }

    # Generate small inline runner script on the VM matching scripts/fc_eval.py 1:1
    jobs = []
    for s in range(seed_start, seed_start + n_seeds):
        m = maps[(s - seed_start) % len(maps)]
        for d in diffs:
            jobs.append((s, d, diff_handicap[d], m))

    runner_py = f"""
import concurrent.futures, gzip, os, shutil, subprocess
from pathlib import Path

jobs = {jobs!r}
out_dir = Path("{rr}/fct1_out")
out_dir.mkdir(parents=True, exist_ok=True)
work_root = Path("/dev/shm/fc_bank_{shard_idx}")
work_root.mkdir(parents=True, exist_ok=True)

lua_root = Path("{lua_root}")
lua_flags = []
for sub in ("1-base", "2-expansion1", "3-expansion2", "4-maps", "5-community-patch"):
    sd = lua_root / sub
    if sd.is_dir():
        lua_flags.extend(["--scripts", str(sd)])
if not lua_flags and lua_root.exists():
    lua_flags.extend(["--scripts", str(lua_root)])

def run_one(job):
    seed, diff, oh, map_name = job
    gdir = work_root / f"{{diff}}_{{seed}}"
    if gdir.exists():
        shutil.rmtree(gdir)
    gdir.mkdir(parents=True, exist_ok=True)
    db = gdir / "equal.db"
    shutil.copyfile("{db_path}", db)
    fct1 = gdir / "g.fct1"
    env = {{k: v for k, v in os.environ.items() if not k.startswith("CIV5_")}}
    if os.path.exists("/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"):
        env["LD_PRELOAD"] = "/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"
        env["MIMALLOC_ALLOW_LARGE_OS_PAGES"] = "1"
        env["MIMALLOC_PURGE_DELAY"] = "-1"
    env["CIV5_FULL_CONTROL_MASK"] = "1"
    env["CIV5_FC_WEIGHTS"] = "{rr}/weights/{ckpt_name}"
    env["CIV5_FC_FEAT_SCHEMA"] = "2"
    env["CIV5_FC_TEMP"] = "0.000"
    env["CIV5_FC_SEED"] = str((seed * 2654435761 + len(diff) * 97) & 0xFFFFFFFFFFFFFFFF)
    env["CIV5_FC_FCT1_PATH"] = str(fct1)
    env["CIV5_FC_RECORD_SEAT0_ONLY"] = "1"
    if oh != "HANDICAP_PRINCE":
        env["CIV5_VARIANT_MASK"] = "1"
        env["CIV5_NN_OPPONENT_HANDICAP"] = oh
        env["CIV5_NN_OPPONENT_HANDICAP_PCT"] = "100"
    else:
        env["CIV5_NN_MASK"] = "0"
    cmd = [
        "{binary}",
        "--db", str(db),
        "--text-db", "",
        "--logs", "",
        *lua_flags,
        "--map", map_name,
        "--size", "WORLDSIZE_SMALL",
        "--speed", "GAMESPEED_QUICK",
        "--handicap", "HANDICAP_PRINCE",
        "--players", "6",
        "--turns", "{turns}",
        "--seed", str(seed),
        "--summary", str(gdir / "summary.csv"),
        "--events", str(gdir / "events.csv"),
        "--wars", str(gdir / "wars.csv"),
    ]
    r = subprocess.run(cmd, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=900)
    if r.returncode != 0 or not fct1.exists() or fct1.stat().st_size < 100:
        raise RuntimeError(f"seed={{seed}} diff={{diff}} failed rc={{r.returncode}}: {{r.stderr[-400:]}} {{r.stdout[-400:]}}")
    gz_out = out_dir / f"s{{seed}}_{{diff}}.fct1.gz"
    with open(fct1, "rb") as fin, gzip.open(gz_out, "wb", compresslevel=1) as fout:
        shutil.copyfileobj(fin, fout, length=1024*1024)
    shutil.rmtree(gdir, ignore_errors=True)
    return str(gz_out)

with concurrent.futures.ThreadPoolExecutor(max_workers=min(36, len(jobs))) as ex:
    res = list(ex.map(run_one, jobs))
print(f"DONE {{len(res)}} files")
"""
    t0 = time.monotonic()
    r = subprocess.run(
        [*fleet._ssh_base(ip), f"python3 - <<'PY'\n{runner_py}\nPY"],
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        raise RuntimeError(f"Record shard {shard_idx} ({vm['name']}) failed:\n{r.stderr[-800:]}\n{r.stdout[-800:]}")
    local_raw_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "scp",
            "-q",
            "-i",
            fleet.SSH_KEY,
            "-o",
            "UserKnownHostsFile=/dev/null",
            "-o",
            "StrictHostKeyChecking=no",
            f"guido@{ip}:{rr}/fct1_out/*.fct1.gz",
            str(local_raw_dir) + "/",
        ],
        check=True,
    )
    print(f"[bank] shard {shard_idx} ({vm['name']}, seeds {seed_start}..{seed_start + n_seeds - 1}) done in {time.monotonic() - t0:.1f}s", flush=True)
    return sorted(local_raw_dir.glob("*.fct1.gz"))


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Record & Build Real-BNW Preservation Bank + Disjoint Forgetting Probe")
    ap.add_argument("--checkpoint", default="/home/guido/civ/weights/milestones/pure_civformer_v20_u50/v20_u50.cvfc")
    ap.add_argument("--out-dir", default="/home/guido/civ/data/real_bnw_v20_bank")
    ap.add_argument("--seed-start", type=int, default=820001)
    ap.add_argument("--n-seeds", type=int, default=18)
    ap.add_argument("--train-seeds", type=int, default=12, help="First N seeds -> Preservation Bank; remainder -> Held-Out Probe")
    ap.add_argument("--difficulties", default="prince,king")
    ap.add_argument("--turns", type=int, default=360)
    ap.add_argument("--vms", type=int, default=3)
    ap.add_argument("--fleet-offset", type=int, default=0)
    ap.add_argument("--preserve-size", type=int, default=50000)
    ap.add_argument("--probe-size", type=int, default=10000)
    ap.add_argument("--skip-record", action="store_true", help="Only parse existing .fct1/.fct1.gz files in --out-dir/raw_fct1")
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir)
    raw_dir = out_dir / "raw_fct1"
    raw_dir.mkdir(parents=True, exist_ok=True)
    ckpt = Path(args.checkpoint)

    if not args.skip_record:
        run_id = f"bank_{int(time.time())}_{os.getpid()}"
        off = max(0, min(int(args.fleet_offset), len(fleet.DEFAULT_FLEET) - 1))
        target_vms = list(fleet.DEFAULT_FLEET[off : off + max(1, min(args.vms, len(fleet.DEFAULT_FLEET) - off))])
        started_vms: List[Tuple[str, str]] = []
        try:
            print(f"[bank] Booting {len(target_vms)} Spot CPU VMs to record {args.n_seeds} seeds ({args.difficulties})...", flush=True)
            ready_vms: List[Dict[str, Any]] = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(target_vms)) as ex:
                futs = {
                    ex.submit(
                        fleet._start_and_prepare_vm,
                        name, zone,
                        binary=fleet.DEFAULT_BIN,
                        checkpoint=ckpt,
                        champion=None,
                        run_id=run_id,
                    ): (name, zone)
                    for name, zone in target_vms
                }
                for fut in concurrent.futures.as_completed(futs):
                    name, zone = futs[fut]
                    res = fut.result()
                    if res is not None:
                        started_vms.append((name, zone))
                        if res.get("usable"):
                            ready_vms.append(res)
            if not ready_vms:
                raise RuntimeError("No Spot CPU VMs came online!")

            chunks = fleet.partition_seeds(args.seed_start, args.n_seeds, len(ready_vms), align=3)
            print(f"[bank] Recording shards: {chunks}", flush=True)
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(chunks)) as ex:
                futs = [
                    ex.submit(
                        _record_shard_on_vm,
                        ready_vms[i],
                        shard_idx=i,
                        seed_start=s0,
                        n_seeds=cnt,
                        difficulties=args.difficulties,
                        turns=args.turns,
                        ckpt_name=ckpt.name,
                        binary=fleet.DEFAULT_BIN,
                        db_path=fleet.DEFAULT_DB,
                        lua_root=fleet.DEFAULT_LUA,
                        local_raw_dir=raw_dir,
                    )
                    for i, (s0, cnt) in enumerate(chunks)
                ]
                for fut in concurrent.futures.as_completed(futs):
                    fut.result()
        finally:
            if started_vms:
                print(f"[bank] Unconditionally stopping {len(started_vms)} Spot CPU VMs...", flush=True)
                with concurrent.futures.ThreadPoolExecutor(max_workers=len(started_vms)) as ex:
                    list(ex.map(lambda nz: fleet._stop_vm(nz[0], nz[1]), started_vms))
                print("[bank] All Spot CPU VMs STOPPED ($0.00/hr).", flush=True)

    # Parse all recorded .fct1 / .fct1.gz files split strictly by seed!
    train_seed_max = args.seed_start + args.train_seeds - 1
    train_recs: List[Dict[str, Any]] = []
    probe_recs: List[Dict[str, Any]] = []
    files = sorted(list(raw_dir.glob("*.fct1.gz")) + list(raw_dir.glob("*.fct1")))
    if not files:
        raise RuntimeError(f"No .fct1(.gz) files found in {raw_dir}")

    seed_re = re.compile(r"s(\d+)_")
    for f in files:
        m = seed_re.search(f.name)
        if not m:
            continue
        s_num = int(m.group(1))
        recs = parse_fct1_seat0_decisions(f, seed=s_num, only_nontrivial=True)
        if args.seed_start <= s_num <= train_seed_max:
            train_recs.extend(recs)
        elif s_num > train_seed_max:
            probe_recs.extend(recs)

    print(f"[bank] Parsed {len(files)} streams -> train_pool={len(train_recs)} decisions, probe_pool={len(probe_recs)} decisions", flush=True)
    rng = np.random.default_rng(20261206)
    preserve_samples = stratified_sample(train_recs, args.preserve_size, rng)
    probe_samples = stratified_sample(probe_recs, args.probe_size, rng)

    s_end_train = train_seed_max
    s_start_probe = train_seed_max + 1
    s_end_probe = args.seed_start + args.n_seeds - 1
    preserve_path = out_dir / f"preserve_bank_{args.seed_start}_{s_end_train}.npz"
    probe_path = out_dir / f"forgetting_probe_{s_start_probe}_{s_end_probe}.npz"

    meta_preserve = pack_bank_npz(preserve_samples, preserve_path)
    meta_probe = pack_bank_npz(probe_samples, probe_path)

    # Strict disjointness assertion!
    overlap = set(meta_preserve["unique_seeds"]) & set(meta_probe["unique_seeds"])
    assert not overlap, f"Seed overlap detected: {overlap}"

    manifest = {
        "checkpoint": str(ckpt),
        "difficulties": args.difficulties,
        "preserve_bank": meta_preserve,
        "forgetting_probe": meta_probe,
    }
    (out_dir / "bank_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
