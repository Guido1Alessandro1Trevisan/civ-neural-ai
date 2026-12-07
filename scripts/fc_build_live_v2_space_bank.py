#!/usr/bin/env python3
"""Build 100% On-Distribution Live `FEAT_SCHEMA_V2` Spaceship-Closing Bank (`scripts/fc_build_live_v2_space_bank.py`).

Why this fixes the V1/V2 teacher schema gap:
  `CivFullControlTeacher.h` in the frozen binary logged V1 `cand_feat[0]=3.0` for SS parts,
  whereas live neural `CIV5_FC_FEAT_SCHEMA=2` passes pure factual `[turnsNorm, costLog,
  unitCostRatio, roleFact=1.5, existFact=0.0, nearCap, ..., isSpaceship=1.0]` + live `mem_prev`.

Running our own neural policy (`CIV5_FULL_CONTROL_MASK=63`, `CIV5_FC_FEAT_SCHEMA=2`) on 24
`ERA_FUTURE` games records 144 live V2 trajectories with exact live `world_feat`, live `mem_prev`,
and exact V2 `cand_feat[0..15]`, then relabels the exact target candidate whenever:
  1. `sub_id == 1` offers Apollo Program (`verb == 6, cand_feat[:, 12] > 0.75`)
  2. `sub_id == 1` offers any Spaceship Part (`verb == 4, cand_feat[:, 12] > 0.75`) -> fastest SS part
  3. `sub_id == 14` offers SS Part Delivery / Launch (`cand_feat[:, 12] > 0.75`) -> highest `cand_feat[:, 0]`
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import re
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

import fc_build_preserve_bank as bm  # noqa: E402
import fc_eval_fleet as fleet  # noqa: E402


def parse_live_v2_space_fct1(path: Path, *, seed: int) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    raw = gzip.open(path, "rb").read() if str(path).endswith(".gz") else path.read_bytes()
    mv = memoryview(raw)
    n_bytes = len(mv)
    stats = {"apollo": 0, "ss_part": 0, "ss_gp": 0, "total_dec": 0}
    if n_bytes < bm._HDR.size:
        return [], stats

    magic, ver, dw, dc, fdtype, _ = bm._HDR.unpack_from(mv, 0)
    if magic != bm.FCT1_MAGIC or ver != bm.FCT1_VERSION:
        return [], stats
    is_fp16 = fdtype == bm.FCT1_DTYPE_FP16
    f_dt = np.dtype("<f2") if is_fp16 else np.dtype("<f4")
    f_sz = 2 if is_fp16 else 4
    mem_plan_bytes = (bm.D_MEM + bm.N_PLANS) * f_sz
    act_feat_bytes = bm.D_ACT_IN * f_sz

    pos = bm._HDR.size
    worlds: Dict[Tuple[int, int], Dict[str, Any]] = {}
    records: List[Dict[str, Any]] = []

    while pos + 4 <= n_bytes:
        (ftype,) = bm._FTYPE.unpack_from(mv, pos)
        pos += 4
        if ftype == bm.FCT1_FRAME_WORLD:
            if pos + bm._WMETA.size + bm._WORLD_FIXED_TAIL > n_bytes:
                break
            w_epoch, turn, seat, map_w, map_h, wrap_x, _na, has_mp, _ = bm._WMETA.unpack_from(mv, pos)
            pos += bm._WMETA.size
            mask_u8 = np.frombuffer(mv, dtype=np.uint8, count=bm.L_WORLD, offset=pos + bm.L_WORLD)
            n_active = int(np.count_nonzero(mask_u8))
            feat_bytes = n_active * bm.D_WORLD_IN * f_sz
            extra = mem_plan_bytes if has_mp != 0 else 0
            if pos + bm._WORLD_FIXED_TAIL + feat_bytes + extra > n_bytes:
                break

            type_id = np.frombuffer(mv, dtype=np.uint8, count=bm.L_WORLD, offset=pos).copy()
            pos += bm.L_WORLD
            mask = (np.frombuffer(mv, dtype=np.uint8, count=bm.L_WORLD, offset=pos) != 0).copy()
            pos += bm.L_WORLD
            hex_qr = np.frombuffer(mv, dtype="<i2", count=bm.L_WORLD * 2, offset=pos).reshape(bm.L_WORLD, 2).copy()
            pos += bm._HEX_QR_BYTES
            rel_packed = np.frombuffer(mv, dtype=np.uint8, count=bm._REL_PACKED_BYTES, offset=pos).copy()
            pos += bm._REL_PACKED_BYTES

            feat = np.zeros((bm.L_WORLD, bm.D_WORLD_IN), dtype=np.float16)
            if n_active > 0:
                av = np.frombuffer(mv, dtype=f_dt, count=n_active * bm.D_WORLD_IN, offset=pos)
                feat[mask] = av.astype(np.float16, copy=False).reshape(n_active, bm.D_WORLD_IN)
                pos += feat_bytes

            mem_prev = np.zeros((bm.D_MEM,), dtype=np.float16)
            if has_mp != 0:
                mem_prev = np.frombuffer(mv, dtype=f_dt, count=bm.D_MEM, offset=pos).astype(np.float16).copy()
                pos += extra

            eff_map_w = int(map_w) if (wrap_x != 0 and map_w > 0) else 0
            worlds[(int(seat), int(w_epoch))] = {
                "world_feat": feat,
                "world_type": type_id,
                "world_mask": mask,
                "world_hex_qr": hex_qr,
                "world_rel_packed": rel_packed,
                "mem_prev": mem_prev,
                "map_w": eff_map_w,
            }

        elif ftype == bm.FCT1_FRAME_DECISION:
            if pos + bm._DMETA.size + act_feat_bytes > n_bytes:
                break
            (
                turn, seat, sub_id, _is_t, _orig, num_cands, w_epoch,
                act_q, act_r, chosen_idx, _res, _lp, _ve,
            ) = bm._DMETA.unpack_from(mv, pos)
            pos += bm._DMETA.size
            k = int(num_cands)
            cands_bytes = k * (1 + 1 + 4 + bm.D_CAND_IN * f_sz)
            if pos + act_feat_bytes + cands_bytes > n_bytes:
                break
            stats["total_dec"] += 1
            if k < 2 or k > bm.MAX_CANDS or int(sub_id) not in (1, 14):
                pos += act_feat_bytes + cands_bytes
                continue

            act_feat = np.frombuffer(mv, dtype=f_dt, count=bm.D_ACT_IN, offset=pos).astype(np.float16).copy()
            pos += act_feat_bytes
            cv = np.frombuffer(mv, dtype=np.uint8, count=k, offset=pos).copy()
            pos += k
            cp = np.frombuffer(mv, dtype=np.int8, count=k, offset=pos).copy()
            pos += k
            cr = np.frombuffer(mv, dtype="<i2", count=k * 2, offset=pos).reshape(k, 2).copy()
            pos += k * 4
            cf = np.frombuffer(mv, dtype=f_dt, count=k * bm.D_CAND_IN, offset=pos).astype(np.float16).reshape(k, bm.D_CAND_IN).copy()
            pos += k * bm.D_CAND_IN * f_sz

            target_idx = -1
            if int(sub_id) == 1:
                ap_cands = [i for i in range(k) if int(cv[i]) == 6 and float(cf[i, 12]) > 0.75]
                ss_cands = [i for i in range(k) if int(cv[i]) == 4 and float(cf[i, 12]) > 0.75]
                if ap_cands:
                    target_idx = ap_cands[0]
                    stats["apollo"] += 1
                elif ss_cands:
                    # Pick fastest-to-build SS part (lowest turnsNorm = cf[i, 0])
                    target_idx = min(ss_cands, key=lambda i: float(cf[i, 0]))
                    stats["ss_part"] += 1
            elif int(sub_id) == 14:
                ss_gp = [i for i in range(k) if float(cf[i, 12]) > 0.75]
                if ss_gp:
                    # Prefer ADD_SS_PART (highest feat[0] >= 3.5) or move-to-capital
                    target_idx = max(ss_gp, key=lambda i: (float(cf[i, 0]), float(cf[i, 2])))
                    stats["ss_gp"] += 1

            if target_idx < 0:
                continue
            w = worlds.get((int(seat), int(w_epoch)))
            if w is None:
                continue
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
                    "chosen_idx": int(target_idx),
                }
            )
        elif ftype == bm.FCT1_FRAME_OUTCOME:
            pos += bm._OUTCOME.size
        else:
            break
    return records, stats


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Build 100% On-Distribution Live V2 Spaceship-Closing Bank")
    ap.add_argument("--checkpoint", default="/home/guido/civ/runs/phaseC1_discovery/c1_priv_gpu_space.cvfc")
    ap.add_argument("--out-dir", default="/home/guido/civ/data/space_closing_demos_v2")
    ap.add_argument("--seed-start", type=int, default=836001)
    ap.add_argument("--n-seeds", type=int, default=24)
    ap.add_argument("--train-seeds", type=int, default=20)
    ap.add_argument("--turns", type=int, default=75)
    ap.add_argument("--fleet-offset", type=int, default=2)
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir)
    raw_dir = out_dir / "raw_fct1"
    raw_dir.mkdir(parents=True, exist_ok=True)
    ckpt = Path(args.checkpoint)

    name, zone = fleet.DEFAULT_FLEET[int(args.fleet_offset) % len(fleet.DEFAULT_FLEET)]
    run_id = f"spv2_{int(time.time())}_{os.getpid()}"
    started = False
    try:
        vm = fleet._start_and_prepare_vm(
            name, zone, binary=fleet.DEFAULT_BIN, checkpoint=ckpt, champion=None, run_id=run_id
        )
        if vm is None or not vm.get("usable"):
            raise RuntimeError(f"VM {name} failed to boot")
        started = True
        ip = vm["ip"]
        rr = vm["remote_root"]
        seeds = list(range(args.seed_start, args.seed_start + args.n_seeds))
        maps = ["Pangaea.lua", "Continents.lua", "Archipelago.lua"]
        jobs = [(s, maps[(s - args.seed_start) % 3]) for s in seeds]

        runner_py = f"""
import concurrent.futures, gzip, os, shutil, subprocess, sys
from pathlib import Path
sys.path.insert(0, "{rr}/scripts")
import fc_eval

jobs = {jobs!r}
out_dir = Path("{rr}/v2_fct1")
out_dir.mkdir(parents=True, exist_ok=True)
work_root = Path("/dev/shm/fc_spv2")
work_root.mkdir(parents=True, exist_ok=True)
lua_flags = fc_eval._discover_lua_flags(Path("{fleet.DEFAULT_LUA}"))

def run_one(job):
    seed, m = job
    gdir = work_root / f"s{{seed}}"
    if gdir.exists(): shutil.rmtree(gdir)
    gdir.mkdir(parents=True, exist_ok=True)
    db = gdir / "equal.db"
    shutil.copyfile("{fleet.DEFAULT_DB}", db)
    fct1 = gdir / "g.fct1"
    env = {{k: v for k, v in os.environ.items() if not k.startswith("CIV5_")}}
    if os.path.exists("/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"):
        env["LD_PRELOAD"] = "/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"
    env["CIV5_FULL_CONTROL_MASK"] = "63"
    env["CIV5_NN_MASK"] = "0"
    env["CIV5_FC_WEIGHTS"] = "{rr}/weights/{ckpt.name}"
    env["CIV5_FC_FEAT_SCHEMA"] = "2"
    env["CIV5_FC_TEMP"] = "0.100"
    env["CIV5_FC_SEED"] = str((seed * 2654435761) & 0xFFFFFFFFFFFFFFFF)
    env["CIV5_FC_FCT1_PATH"] = str(fct1)
    cmd = [
        "{fleet.DEFAULT_BIN}", "--db", str(db), "--text-db", "", "--logs", "",
        *lua_flags, "--map", m, "--size", "WORLDSIZE_SMALL", "--speed", "GAMESPEED_QUICK",
        "--handicap", "HANDICAP_PRINCE", "--players", "6", "--era", "ERA_FUTURE",
        "--turns", "{args.turns}", "--seed", str(seed),
        "--summary", str(gdir / "summary.csv"), "--events", str(gdir / "events.csv"),
        "--wars", str(gdir / "wars.csv"),
    ]
    r = subprocess.run(cmd, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=300)
    if r.returncode != 0 or not fct1.exists() or fct1.stat().st_size < 100:
        raise RuntimeError(f"seed={{seed}} failed rc={{r.returncode}}")
    gz_out = out_dir / f"s{{seed}}_v2.fct1.gz"
    with open(fct1, "rb") as fin, gzip.open(gz_out, "wb", compresslevel=1) as fout:
        shutil.copyfileobj(fin, fout, length=1024*1024)
    shutil.rmtree(gdir, ignore_errors=True)
    return str(gz_out)

with concurrent.futures.ThreadPoolExecutor(max_workers=min(48, len(jobs))) as ex:
    res = list(ex.map(run_one, jobs))
print(f"DONE {{len(res)}} live V2 space streams")
"""
        t0 = time.monotonic()
        r = subprocess.run([*fleet._ssh_base(ip), f"python3 - <<'PY'\n{runner_py}\nPY"], capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"Live V2 space record failed:\n{r.stderr[-600:]}\n{r.stdout[-600:]}")
        subprocess.run(
            [
                "scp", "-q", "-i", fleet.SSH_KEY,
                "-o", "UserKnownHostsFile=/dev/null", "-o", "StrictHostKeyChecking=no",
                f"guido@{ip}:{rr}/v2_fct1/*.fct1.gz",
                str(raw_dir) + "/",
            ],
            check=True,
        )
        print(f"[sp-v2] Recorded 24 live V2 6-seat ERA_FUTURE games in {time.monotonic() - t0:.1f}s", flush=True)
    finally:
        if started:
            print(f"[sp-v2] Unconditionally stopping {name}...", flush=True)
            fleet._stop_vm(name, zone)
            print(f"[sp-v2] {name} STOPPED ($0.00/hr).", flush=True)

    train_max = args.seed_start + args.train_seeds - 1
    tr_recs: List[Dict[str, Any]] = []
    va_recs: List[Dict[str, Any]] = []
    agg = {"apollo": 0, "ss_part": 0, "ss_gp": 0, "total_dec": 0}
    seed_re = re.compile(r"s(\d+)_")
    for f in sorted(raw_dir.glob("*.fct1.gz")):
        m = seed_re.search(f.name)
        if not m:
            continue
        s_num = int(m.group(1))
        recs, st = parse_live_v2_space_fct1(f, seed=s_num)
        for k, v in st.items():
            agg[k] += v
        if args.seed_start <= s_num <= train_max:
            tr_recs.extend(recs)
        else:
            va_recs.extend(recs)

    # Cap huge duplicate Apollo/SS frames cleanly so Apollo, SS_part, and SS_gp are balanced
    rng = np.random.default_rng(20261207)
    def balance(recs: List[Dict[str, Any]], max_per_bucket: int) -> List[Dict[str, Any]]:
        buckets: Dict[str, List[Dict[str, Any]]] = {"ap": [], "ss": [], "gp": []}
        for r in recs:
            ch = r["chosen_idx"]
            if r["sub_id"] == 14:
                buckets["gp"].append(r)
            elif int(r["cand_verb"][ch]) == 6:
                buckets["ap"].append(r)
            else:
                buckets["ss"].append(r)
        out = []
        for bname, arr in buckets.items():
            if len(arr) > max_per_bucket:
                idx = rng.choice(len(arr), size=max_per_bucket, replace=False)
                out.extend(arr[int(i)] for i in idx)
            else:
                out.extend(arr)
        rng.shuffle(out)
        return out

    tr_bal = balance(tr_recs, 2000)
    va_bal = balance(va_recs, 500)
    m_tr = bm.pack_bank_npz(tr_bal, out_dir / "space_v2_train.npz")
    m_va = bm.pack_bank_npz(va_bal, out_dir / "space_v2_val.npz")
    manifest = {"stats": agg, "train": m_tr, "val": m_va}
    (out_dir / "space_v2_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
