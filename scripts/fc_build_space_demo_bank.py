#!/usr/bin/env python3
"""Record & Extract Real-BNW Spaceship-Closing Expert Demonstrations (`ERA_FUTURE`, Prince).

Uses `CIV5_FULL_CONTROL_MASK=0` + `CIV5_FC_TEACHER_MASK=63` + `CIV5_FC_FEAT_SCHEMA=2` +
`CIV5_FC_RECORD_V2_FEAT=1` on `--era ERA_FUTURE --turns 65` across Spot CPU VMs (~45s total,
unconditional auto-stop) to capture genuine unmodified-BNW decisions for:
  1. Building Apollo Program (`sub_id == 1, verb[ch] == 6, feat[ch, 12] > 0.75`)
  2. Building all 6 Spaceship Parts (`sub_id == 1, verb[ch] == 4, feat[ch, 12] > 0.75`)
  3. Delivering & Adding SS Parts to Capital (`sub_id == 14, feat[ch, 12] > 0.75`)
  4. Moving SS Parts toward Capital (`sub_id == 11` with `act_feat` / SS-part carrier)

Splits strictly by seed into train (`830001..830030`) and held-out validation (`830031..830036`)
`.npz` banks ready for KL-anchored Space-closing imitation (`scripts/fc_space_imitation_train.py`).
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

import fc_build_preserve_bank as bank_mod  # noqa: E402
import fc_eval_fleet as fleet  # noqa: E402


def parse_space_teacher_fct1(path: Path, *, seed: int) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Extract all teacher Space-closing decisions (all 6 seats) from an ERA_FUTURE `.fct1.gz`."""
    raw = gzip.open(path, "rb").read() if str(path).endswith(".gz") else path.read_bytes()
    mv = memoryview(raw)
    n_bytes = len(mv)
    stats = {"apollo": 0, "ss_part": 0, "ss_add_gp": 0, "ss_tech": 0, "total_dec": 0}
    if n_bytes < bank_mod._HDR.size:
        return [], stats

    magic, ver, dw, dc, fdtype, _ = bank_mod._HDR.unpack_from(mv, 0)
    if magic != bank_mod.FCT1_MAGIC or ver != bank_mod.FCT1_VERSION:
        return [], stats
    is_fp16 = fdtype == bank_mod.FCT1_DTYPE_FP16
    f_dt = np.dtype("<f2") if is_fp16 else np.dtype("<f4")
    f_sz = 2 if is_fp16 else 4
    mem_plan_bytes = (bank_mod.D_MEM + bank_mod.N_PLANS) * f_sz
    act_feat_bytes = bank_mod.D_ACT_IN * f_sz

    pos = bank_mod._HDR.size
    worlds: Dict[Tuple[int, int], Dict[str, Any]] = {}
    records: List[Dict[str, Any]] = []

    while pos + 4 <= n_bytes:
        (ftype,) = bank_mod._FTYPE.unpack_from(mv, pos)
        pos += 4
        if ftype == bank_mod.FCT1_FRAME_WORLD:
            if pos + bank_mod._WMETA.size + bank_mod._WORLD_FIXED_TAIL > n_bytes:
                break
            w_epoch, turn, seat, map_w, map_h, wrap_x, _na, has_mp, _ = bank_mod._WMETA.unpack_from(mv, pos)
            pos += bank_mod._WMETA.size
            mask_u8 = np.frombuffer(mv, dtype=np.uint8, count=bank_mod.L_WORLD, offset=pos + bank_mod.L_WORLD)
            n_active = int(np.count_nonzero(mask_u8))
            feat_bytes = n_active * bank_mod.D_WORLD_IN * f_sz
            extra = mem_plan_bytes if has_mp != 0 else 0
            if pos + bank_mod._WORLD_FIXED_TAIL + feat_bytes + extra > n_bytes:
                break

            type_id = np.frombuffer(mv, dtype=np.uint8, count=bank_mod.L_WORLD, offset=pos).copy()
            pos += bank_mod.L_WORLD
            mask = (np.frombuffer(mv, dtype=np.uint8, count=bank_mod.L_WORLD, offset=pos) != 0).copy()
            pos += bank_mod.L_WORLD
            hex_qr = np.frombuffer(mv, dtype="<i2", count=bank_mod.L_WORLD * 2, offset=pos).reshape(bank_mod.L_WORLD, 2).copy()
            pos += bank_mod._HEX_QR_BYTES
            rel_packed = np.frombuffer(mv, dtype=np.uint8, count=bank_mod._REL_PACKED_BYTES, offset=pos).copy()
            pos += bank_mod._REL_PACKED_BYTES

            feat = np.zeros((bank_mod.L_WORLD, bank_mod.D_WORLD_IN), dtype=np.float16)
            if n_active > 0:
                av = np.frombuffer(mv, dtype=f_dt, count=n_active * bank_mod.D_WORLD_IN, offset=pos)
                feat[mask] = av.astype(np.float16, copy=False).reshape(n_active, bank_mod.D_WORLD_IN)
                pos += feat_bytes

            mem_prev = np.zeros((bank_mod.D_MEM,), dtype=np.float16)
            if has_mp != 0:
                mem_prev = np.frombuffer(mv, dtype=f_dt, count=bank_mod.D_MEM, offset=pos).astype(np.float16).copy()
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

        elif ftype == bank_mod.FCT1_FRAME_DECISION:
            if pos + bank_mod._DMETA.size + act_feat_bytes > n_bytes:
                break
            (
                turn, seat, sub_id, _is_t, _orig, num_cands, w_epoch,
                act_q, act_r, chosen_idx, _res, _lp, _ve,
            ) = bank_mod._DMETA.unpack_from(mv, pos)
            pos += bank_mod._DMETA.size
            k = int(num_cands)
            cands_bytes = k * (1 + 1 + 4 + bank_mod.D_CAND_IN * f_sz)
            if pos + act_feat_bytes + cands_bytes > n_bytes:
                break
            stats["total_dec"] += 1
            if k < 2 or k > bank_mod.MAX_CANDS or chosen_idx < 0 or chosen_idx >= k or int(sub_id) not in (0, 1, 14):
                pos += act_feat_bytes + cands_bytes
                continue

            act_feat = np.frombuffer(mv, dtype=f_dt, count=bank_mod.D_ACT_IN, offset=pos).astype(np.float16).copy()
            pos += act_feat_bytes
            cv = np.frombuffer(mv, dtype=np.uint8, count=k, offset=pos).copy()
            pos += k
            cp = np.frombuffer(mv, dtype=np.int8, count=k, offset=pos).copy()
            pos += k
            cr = np.frombuffer(mv, dtype="<i2", count=k * 2, offset=pos).reshape(k, 2).copy()
            pos += k * 4
            cf = np.frombuffer(mv, dtype=f_dt, count=k * bank_mod.D_CAND_IN, offset=pos).astype(np.float16).reshape(k, bank_mod.D_CAND_IN).copy()
            pos += k * bank_mod.D_CAND_IN * f_sz

            keep = False
            ch = int(chosen_idx)
            if int(sub_id) == 1:
                # Keep Apollo Program OR Spaceship Part production choices
                v_ch = int(cv[ch])
                f12 = float(cf[ch, 12])
                if v_ch == 6 and f12 > 0.75:
                    keep = True
                    stats["apollo"] += 1
                elif v_ch == 4 and f12 > 0.75:
                    keep = True
                    stats["ss_part"] += 1
            elif int(sub_id) == 14:
                # Keep Great Person / Spaceship Part delivery & launch choices (add part / move to cap)
                has_ss_cand = any(float(cf[i, 12]) > 0.75 for i in range(k))
                if has_ss_cand:
                    keep = True
                    stats["ss_add_gp"] += 1
            elif int(sub_id) == 0:
                # Keep late-game Space-tech research choices (f12 > 0.5 marks Space prerequisite techs if present)
                if float(cf[ch, 12]) > 0.75:
                    keep = True
                    stats["ss_tech"] += 1

            if not keep:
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
                    "chosen_idx": ch,
                }
            )
        elif ftype == bank_mod.FCT1_FRAME_OUTCOME:
            pos += bank_mod._OUTCOME.size
        else:
            break
    return records, stats


def _record_space_shard(
    vm: Dict[str, Any],
    *,
    shard_idx: int,
    seed_start: int,
    n_seeds: int,
    turns: int,
    binary: str,
    db_path: str,
    lua_root: str,
    local_raw_dir: Path,
) -> None:
    ip = vm["ip"]
    rr = vm["remote_root"]
    maps = ["Pangaea.lua", "Continents.lua", "Archipelago.lua"]
    jobs = [(s, maps[(s - seed_start) % len(maps)]) for s in range(seed_start, seed_start + n_seeds)]

    runner_py = f"""
import concurrent.futures, gzip, os, shutil, subprocess
from pathlib import Path

jobs = {jobs!r}
out_dir = Path("{rr}/space_fct1")
out_dir.mkdir(parents=True, exist_ok=True)
work_root = Path("/dev/shm/fc_space_demo_{shard_idx}")
work_root.mkdir(parents=True, exist_ok=True)

lua_root = Path("{lua_root}")
lua_flags = []
for sub in ("1-base", "2-expansion1", "3-expansion2", "4-maps", "5-community-patch"):
    sd = lua_root / sub
    if sd.is_dir():
        lua_flags.extend(["--scripts", str(sd)])

def run_one(job):
    seed, map_name = job
    gdir = work_root / f"s{{seed}}"
    if gdir.exists():
        shutil.rmtree(gdir)
    gdir.mkdir(parents=True, exist_ok=True)
    db = gdir / "equal.db"
    shutil.copyfile("{db_path}", db)
    fct1 = gdir / "teacher.fct1"
    env = {{k: v for k, v in os.environ.items() if not k.startswith("CIV5_")}}
    if os.path.exists("/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"):
        env["LD_PRELOAD"] = "/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"
    env["CIV5_FULL_CONTROL_MASK"] = "0"
    env["CIV5_FC_TEACHER_MASK"] = "63"
    env["CIV5_FC_TEACHER_BIN_PATH"] = str(fct1)
    env["CIV5_FC_FCT1_PATH"] = str(fct1)
    env["CIV5_FC_FEAT_SCHEMA"] = "2"
    env["CIV5_FC_RECORD_V2_FEAT"] = "1"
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
        "--era", "ERA_FUTURE",
        "--turns", "{turns}",
        "--seed", str(seed),
        "--summary", str(gdir / "summary.csv"),
        "--events", str(gdir / "events.csv"),
        "--wars", str(gdir / "wars.csv"),
    ]
    r = subprocess.run(cmd, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=300)
    if r.returncode != 0 or not fct1.exists() or fct1.stat().st_size < 100:
        raise RuntimeError(f"seed={{seed}} failed rc={{r.returncode}}: {{r.stderr[-300:]}} {{r.stdout[-300:]}}")
    gz_out = out_dir / f"s{{seed}}_future.fct1.gz"
    with open(fct1, "rb") as fin, gzip.open(gz_out, "wb", compresslevel=1) as fout:
        shutil.copyfileobj(fin, fout, length=1024*1024)
    shutil.rmtree(gdir, ignore_errors=True)
    return str(gz_out)

with concurrent.futures.ThreadPoolExecutor(max_workers=min(36, len(jobs))) as ex:
    res = list(ex.map(run_one, jobs))
print(f"DONE {{len(res)}} space teacher streams")
"""
    t0 = time.monotonic()
    r = subprocess.run([*fleet._ssh_base(ip), f"python3 - <<'PY'\n{runner_py}\nPY"], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"Space shard {shard_idx} ({vm['name']}) failed:\n{r.stderr[-600:]}\n{r.stdout[-600:]}")
    local_raw_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "scp", "-q", "-i", fleet.SSH_KEY,
            "-o", "UserKnownHostsFile=/dev/null", "-o", "StrictHostKeyChecking=no",
            f"guido@{ip}:{rr}/space_fct1/*.fct1.gz",
            str(local_raw_dir) + "/",
        ],
        check=True,
    )
    print(f"[space-bank] shard {shard_idx} ({vm['name']}, seeds {seed_start}..{seed_start + n_seeds - 1}) done in {time.monotonic() - t0:.1f}s", flush=True)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Build Real-BNW Spaceship-Closing Demonstration Bank")
    ap.add_argument("--out-dir", default="/home/guido/civ/data/space_closing_demos")
    ap.add_argument("--seed-start", type=int, default=830001)
    ap.add_argument("--n-seeds", type=int, default=36)
    ap.add_argument("--train-seeds", type=int, default=30)
    ap.add_argument("--turns", type=int, default=65)
    ap.add_argument("--vms", type=int, default=2)
    ap.add_argument("--fleet-offset", type=int, default=2)
    ap.add_argument("--skip-record", action="store_true")
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir)
    raw_dir = out_dir / "raw_fct1"
    raw_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_record:
        run_id = f"space_{int(time.time())}_{os.getpid()}"
        off = max(0, min(int(args.fleet_offset), len(fleet.DEFAULT_FLEET) - 1))
        target_vms = list(fleet.DEFAULT_FLEET[off : off + max(1, min(args.vms, len(fleet.DEFAULT_FLEET) - off))])
        started_vms: List[Tuple[str, str]] = []
        dummy_ckpt = Path("/home/guido/civ/weights/milestones/pure_civformer_v20_u50/v20_u50.cvfc")
        try:
            ready_vms: List[Dict[str, Any]] = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(target_vms)) as ex:
                futs = {
                    ex.submit(
                        fleet._start_and_prepare_vm,
                        name, zone,
                        binary=fleet.DEFAULT_BIN,
                        checkpoint=dummy_ckpt,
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
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(chunks)) as ex:
                futs = [
                    ex.submit(
                        _record_space_shard,
                        ready_vms[i],
                        shard_idx=i,
                        seed_start=s0,
                        n_seeds=cnt,
                        turns=args.turns,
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
                print(f"[space-bank] Unconditionally stopping {len(started_vms)} Spot CPU VMs...", flush=True)
                with concurrent.futures.ThreadPoolExecutor(max_workers=len(started_vms)) as ex:
                    list(ex.map(lambda nz: fleet._stop_vm(nz[0], nz[1]), started_vms))
                print("[space-bank] All Spot CPU VMs STOPPED ($0.00/hr).", flush=True)

    train_max = args.seed_start + args.train_seeds - 1
    train_recs: List[Dict[str, Any]] = []
    val_recs: List[Dict[str, Any]] = []
    agg_stats = {"apollo": 0, "ss_part": 0, "ss_add_gp": 0, "ss_tech": 0, "total_dec": 0}
    seed_re = re.compile(r"s(\d+)_")

    for f in sorted(raw_dir.glob("*.fct1.gz")):
        m = seed_re.search(f.name)
        if not m:
            continue
        s_num = int(m.group(1))
        recs, st = parse_space_teacher_fct1(f, seed=s_num)
        for k, v in st.items():
            agg_stats[k] += v
        if args.seed_start <= s_num <= train_max:
            train_recs.extend(recs)
        elif s_num > train_max:
            val_recs.extend(recs)

    train_p = out_dir / f"space_demos_train_{args.seed_start}_{train_max}.npz"
    val_p = out_dir / f"space_demos_val_{train_max + 1}_{args.seed_start + args.n_seeds - 1}.npz"
    m_tr = bank_mod.pack_bank_npz(train_recs, train_p)
    m_va = bank_mod.pack_bank_npz(val_recs, val_p)
    manifest = {"stats": agg_stats, "train": m_tr, "val": m_va}
    (out_dir / "space_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
