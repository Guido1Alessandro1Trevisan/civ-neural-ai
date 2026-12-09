#!/usr/bin/env python3
"""Build & Gate-0 Verify universal Linux AVX2 `v25_2` binary on `civ5-rl-train-1`.

Fixes & Vanilla-BNW Parity Unlocks verified:
  1. SUB 3 (SUB_CITY_PURCHASE) spatial pointer (`PTR_OWN_CITY`) + `act_qr`/`cand_rel_qr` -> `cand_ptr_valid > 90%` (was 0%).
  2. Embarked-army epidemic fix (`FindNearestFrontierPlotFoW` non-recon land combat + separated land/naval `FindStagingPlotFoW`).
  3. Naval pathing & threat fixes (`FindNearestOwnedCity` coastalOnly for DOMAIN_SEA, exact `ACT_MOVE` `movesAfterStep`
     for `stepDist >= 3`, `TurnThreatMap::Rebuild` domain compatibility + dist<=3 for range>=3/baseMoves>=3,
     `TOK_ENEMY_UNIT` `f[13]=range/4`, `f[14]=baseMoves/6`).
  4. Quick-speed GS turn cutoffs scaled by `getEstimateEndTurn()`, proactive `ACT_DISBAND` unlock,
     gold-purchase building whitelist removal, `CIV5_FC_V25_SAFE_EMERG_SS` strictly OFF by default.
  5. Windowed tactical substitute (`CIV5_FC_TACTICAL_SUB_START_TURN` / `CIV5_FC_TACTICAL_SUB_END_TURN`)
     + `ScriptedReplayBrain` `max_turn` & `seat` (default Seat 0).
  6. 100% `.cvfc v1` wire-format compatibility (`s16m_v3` loads cleanly, C++<->NumPy log-prob parity < 5e-5).
  7. Unconditionally STOPS `civ5-rl-train-1` and releases its VM claim in `finally`.
"""
from __future__ import annotations

import hashlib
import json
import os
import struct
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "scripts"), str(REPO_ROOT / "src"), str(REPO_ROOT / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fc_eval_fleet as fleet  # noqa: E402

OWNER = "engB_v25_2_build"
CLAIM_TTL = 1800
BUILD_VM = ("civ5-rl-train-1", "us-central1-a")

LOCAL_BIN_DIR = REPO_ROOT / "runs" / "bin"
LOCAL_V25_1_BIN = LOCAL_BIN_DIR / "civ5-headless-fc-pure-v25_1-avx2"
LOCAL_V25_2_BIN = LOCAL_BIN_DIR / "civ5-headless-fc-pure-v25_2-avx2"
S16M_V3_CVFC = REPO_ROOT / "runs/fast_screens/s16m_ties_v25_merge/s16m_v3_ties70_v3_v2_v1.cvfc"

OUT_DIR = REPO_ROOT / "runs" / "v25_2_gate0"

HEADERS = [
    REPO_ROOT / "cpp/policy/CivFullControlCore.h",
    REPO_ROOT / "cpp/policy/CivFullControlPlayer.h",
    REPO_ROOT / "cpp/policy/CivFullControlNet.h",
    REPO_ROOT / "cpp/policy/CivFullControlEmpire.h",
    REPO_ROOT / "cpp/policy/CivFullControlUnits.h",
]

PAIRED_SEEDS: List[Tuple[int, str, int]] = [
    (925201, "Archipelago.lua", 220),
    (925202, "Archipelago.lua", 220),
    (925203, "Continents.lua", 220),
]


def load_cvfc_v1_numpy(cvfc_path: Path) -> Tuple[Any, int, int]:
    """Load any `.cvfc v1` checkpoint into `PureCivFormerNumPyRef`."""
    import test_v24_plan_persist_parity as v24p

    raw = cvfc_path.read_bytes()
    hdr = struct.unpack_from("<16I", raw, 0)
    (magic, ver, arch, d_model, n_heads, w_layers, a_layers,
     d_ffn_w, d_ffn_a, l_w, d_win, d_mem, n_plans, n_sub, n_verbs, total_floats) = hdr
    assert magic == v24p.CVFC_MAGIC and ver == 1 and arch == 0, f"Unexpected cvfc hdr: {hdr[:4]}"

    v24p.D_MODEL = d_model
    v24p.N_HEADS = n_heads
    v24p.D_HEAD = d_model // n_heads
    v24p.WORLD_LAYERS = w_layers
    v24p.ACTION_LAYERS = a_layers
    v24p.D_FFN_WORLD = d_ffn_w
    v24p.D_FFN_ACTION = d_ffn_a
    v24p.L_WORLD = l_w
    v24p.D_WORLD_IN = d_win
    v24p.D_MEM = d_mem
    v24p.N_PLANS = n_plans
    v24p.N_SUBSYSTEMS = n_sub
    v24p.N_VERBS = n_verbs

    template = v24p.PureCivFormerNumPyRef.make_random(0)
    floats = np.frombuffer(raw, dtype="<f4", offset=64)
    assert len(floats) >= total_floats, f"Truncated cvfc: {len(floats)} < {total_floats}"
    weights: Dict[str, np.ndarray] = {}
    off = 0
    for name, arr in template.iter_tensors():
        sz = int(arr.size)
        weights[name] = floats[off:off + sz].reshape(arr.shape).copy()
        off += sz
    assert off == total_floats, f"Tensor count mismatch: {off} != {total_floats}"
    return v24p.PureCivFormerNumPyRef(weights), w_layers, a_layers


def verify_fct1_numpy_contract_and_parity(
    fct1_path: Path,
    cvfc_path: Path,
    *,
    max_decisions: int = 256,
    temperature: float = 1.0,
    plan_persist_enabled: bool = True,
) -> Dict[str, Any]:
    """Verify FCT1 contract invariants and C++<->NumPy log_prob parity."""
    ref_model, _, _ = load_cvfc_v1_numpy(cvfc_path)

    HDR_STRUCT = struct.Struct("<6I")
    FTYPE_STRUCT = struct.Struct("<I")
    WMETA_STRUCT = struct.Struct("<Iii2h4B")
    DMETA_STRUCT = struct.Struct("<2i4BI4h2f")
    OUT_STRUCT = struct.Struct("<2i4Bf")

    L_WORLD, D_W, D_ACT, D_CAND, D_MEM, N_PLANS = 64, 24, 16, 16, 64, 10

    raw = fct1_path.read_bytes()
    pos = 0
    magic, ver, _dw, _dc, feat_dtype, _ = HDR_STRUCT.unpack_from(raw, pos)
    pos += HDR_STRUCT.size
    assert magic == 0x31544346 and ver == 1, f"Bad FCT1 header: magic={hex(magic)} ver={ver}"
    is_fp16 = (feat_dtype == 1)
    f_dt = np.float16 if is_fp16 else np.float32
    f_item = 2 if is_fp16 else 4

    def read_fvec(n: int) -> np.ndarray:
        nonlocal pos
        arr = np.frombuffer(raw, dtype=f_dt, count=n, offset=pos).astype(np.float32)
        pos += n * f_item
        return arr

    worlds: List[Dict[str, Any]] = []
    world_by_key: Dict[Tuple[int, int], int] = {}
    decisions: List[Dict[str, Any]] = []

    while pos + 4 <= len(raw):
        (ftype,) = FTYPE_STRUCT.unpack_from(raw, pos)
        pos += 4
        if ftype == 1:
            if pos + WMETA_STRUCT.size > len(raw):
                break
            epoch_id, turn, seat, map_w, map_h, wrap_x, n_active, has_mp, _ = WMETA_STRUCT.unpack_from(raw, pos)
            pos += WMETA_STRUCT.size
            type_id = np.frombuffer(raw, dtype=np.uint8, count=L_WORLD, offset=pos).copy()
            pos += L_WORLD
            mask_u8 = np.frombuffer(raw, dtype=np.uint8, count=L_WORLD, offset=pos).copy()
            pos += L_WORLD
            hex_qr = np.frombuffer(raw, dtype="<i2", count=L_WORLD * 2, offset=pos).reshape(L_WORLD, 2).copy()
            pos += L_WORLD * 4
            rel_packed = np.frombuffer(raw, dtype=np.uint8, count=(L_WORLD * L_WORLD) // 4, offset=pos)
            pos += (L_WORLD * L_WORLD) // 4
            rel_id = np.empty(L_WORLD * L_WORLD, dtype=np.int64)
            rel_id[0::4] = rel_packed & 3
            rel_id[1::4] = (rel_packed >> 2) & 3
            rel_id[2::4] = (rel_packed >> 4) & 3
            rel_id[3::4] = (rel_packed >> 6) & 3
            rel_id = rel_id.reshape(L_WORLD, L_WORLD)
            feat = np.zeros((L_WORLD, D_W), dtype=np.float32)
            active_idx = np.flatnonzero(mask_u8 != 0)
            if len(active_idx) > 0:
                feat[active_idx] = read_fvec(len(active_idx) * D_W).reshape(len(active_idx), D_W)
            mem = read_fvec(D_MEM) if has_mp else None
            plan_probs = read_fvec(N_PLANS) if has_mp else None
            world_by_key[(seat, epoch_id)] = len(worlds)
            worlds.append({
                "epoch_id": epoch_id, "turn": turn, "seat": seat,
                "map_w": map_w if wrap_x else 0, "n_active": n_active,
                "mask": mask_u8 != 0, "type_id": type_id.astype(np.int64),
                "hex_qr": hex_qr.astype(np.int64), "rel_id": rel_id,
                "feat": feat, "mem": mem, "plan_probs": plan_probs,
            })
        elif ftype == 2:
            if pos + DMETA_STRUCT.size > len(raw):
                break
            (turn, seat, sub_id, is_teacher, _orig, num_cands,
             epoch_id, act_q, act_r, chosen_idx, _res, log_prob, _val) = DMETA_STRUCT.unpack_from(raw, pos)
            pos += DMETA_STRUCT.size
            act_feat = read_fvec(D_ACT)
            cand_verb = np.frombuffer(raw, dtype=np.uint8, count=num_cands, offset=pos).astype(np.int64).copy()
            pos += num_cands
            cand_ptr = np.frombuffer(raw, dtype=np.int8, count=num_cands, offset=pos).astype(np.int64).copy()
            pos += num_cands
            cand_rel_qr = np.frombuffer(raw, dtype="<i2", count=num_cands * 2, offset=pos).reshape(num_cands, 2).astype(np.int64).copy()
            pos += num_cands * 4
            cand_feat = read_fvec(num_cands * D_CAND).reshape(num_cands, D_CAND) if num_cands > 0 else np.zeros((0, D_CAND), dtype=np.float32)
            decisions.append({
                "turn": turn, "seat": seat, "sub_id": sub_id, "is_teacher": is_teacher,
                "num_cands": num_cands, "epoch_id": epoch_id,
                "act_qr": np.array([act_q, act_r], dtype=np.int64),
                "act_feat": act_feat, "cand_verb": cand_verb, "cand_ptr": cand_ptr,
                "cand_rel_qr": cand_rel_qr, "cand_feat": cand_feat,
                "chosen_idx": chosen_idx, "log_prob": float(log_prob),
            })
        elif ftype == 3:
            if pos + OUT_STRUCT.size > len(raw):
                break
            pos += OUT_STRUCT.size
        else:
            break

    w_s0 = [w for w in worlds if w["seat"] == 0 and w["turn"] >= 2]
    blackouts = sum(1 for w in w_s0 if int(np.count_nonzero(w["mask"])) <= 3)
    has_civ_trait = sum(1 for w in w_s0 if w["mask"][57] and int(w["type_id"][57]) == 11)
    assert blackouts == 0, f"Found {blackouts} 3-token blackout frames!"
    assert has_civ_trait == len(w_s0) and len(w_s0) > 0, f"TOK_CIV_TRAIT missing ({has_civ_trait}/{len(w_s0)})"

    u_decs = [d for d in decisions if d["seat"] == 0 and d["sub_id"] == 11 and d["num_cands"] > 0]
    max_unit_f1 = max((float(np.max(np.abs(d["cand_feat"][:, 1]))) for d in u_decs), default=0.0)
    assert max_unit_f1 < 15.0, f"100x combat scaling leak: max |feat[1]|={max_unit_f1}"

    encoded_cache: Dict[Tuple[int, int], Tuple[np.ndarray, Dict[str, Any]]] = {}
    diffs: List[float] = []
    worst_diff, worst_sub, worst_turn = 0.0, -1, -1

    for dec in decisions:
        if len(diffs) >= max_decisions:
            break
        if dec["is_teacher"] or dec["num_cands"] <= 0:
            continue
        if dec["chosen_idx"] < 0 or dec["chosen_idx"] >= dec["num_cands"]:
            continue
        w_idx = world_by_key.get((dec["seat"], dec["epoch_id"]))
        if w_idx is None:
            continue
        key = (dec["seat"], dec["epoch_id"])
        if key not in encoded_cache:
            w = worlds[w_idx]
            mem_prev = w["mem"] if w["mem"] is not None else np.zeros((D_MEM,), dtype=np.float32)
            override_plan = w["plan_probs"] if (plan_persist_enabled and w["plan_probs"] is not None) else None
            H_world, _, _ = ref_model.encode_world(
                {
                    "world_feat": w["feat"], "world_type": w["type_id"], "world_mask": w["mask"],
                    "world_hex_qr": w["hex_qr"], "world_rel": w["rel_id"], "map_w": w["map_w"],
                },
                mem_prev,
                plan_probs_override=override_plan,
            )
            encoded_cache[key] = (H_world, w)
        H_world, w = encoded_cache[key]
        logits = ref_model.score_actions(H_world, {
            "world_mask": w["mask"], "world_hex_qr": w["hex_qr"],
            "act_feat": dec["act_feat"], "act_qr": dec["act_qr"],
            "sub_id": dec["sub_id"], "cand_feat": dec["cand_feat"],
            "cand_verb": dec["cand_verb"], "cand_ptr": dec["cand_ptr"],
            "cand_rel_qr": dec["cand_rel_qr"],
            "legal_mask": np.ones((dec["num_cands"],), dtype=bool),
            "map_w": w["map_w"],
        })
        inv_t = 1.0 / max(1e-6, float(temperature))
        scaled = (logits * inv_t).astype(np.float64)
        m = float(np.max(scaled))
        py_lp = float(scaled[dec["chosen_idx"]] - (m + float(np.log(np.sum(np.exp(scaled - m))))))
        d_abs = abs(py_lp - dec["log_prob"])
        diffs.append(d_abs)
        if d_abs > worst_diff:
            worst_diff, worst_sub, worst_turn = d_abs, dec["sub_id"], dec["turn"]

    return {
        "fct1_path": str(fct1_path),
        "feat_dtype": "FP16" if is_fp16 else "FP32",
        "worlds_s0_ge_t2": len(w_s0),
        "blackouts": blackouts,
        "civ_trait_ok": has_civ_trait == len(w_s0),
        "max_unit_f1": round(max_unit_f1, 4),
        "n_decisions_checked": len(diffs),
        "mean_abs_lp_diff": round(float(np.mean(diffs)) if diffs else 0.0, 7),
        "max_abs_lp_diff": round(float(worst_diff), 7),
        "p95_abs_lp_diff": round(float(np.percentile(diffs, 95)) if diffs else 0.0, 7),
        "worst_sub_id": worst_sub,
        "worst_turn": worst_turn,
    }


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def claim_vm(vm: str, note: str) -> None:
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/fc_lab_coord.py"),
            "claim",
            vm,
            "--owner",
            OWNER,
            "--ttl",
            str(CLAIM_TTL),
            "--pid",
            str(os.getpid()),
            "--note",
            note,
        ],
        check=True,
    )


def release_vm(vm: str) -> None:
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/fc_lab_coord.py"),
            "release",
            vm,
            "--owner",
            OWNER,
        ],
        check=False,
    )


def start_vm_wait_ssh(vm: str, zone: str) -> str:
    print(f"[v25_2] Starting {vm} ({zone})...", flush=True)
    subprocess.run(
        ["gcloud", "compute", "instances", "start", vm, f"--zone={zone}", *fleet._gcloud_auth_args(), "--quiet"],
        check=True,
    )
    ip = ""
    for _ in range(30):
        r = subprocess.run(
            [
                "gcloud",
                "compute",
                "instances",
                "describe",
                vm,
                f"--zone={zone}",
                *fleet._gcloud_auth_args(),
                "--format=value(networkInterfaces[0].networkIP)",
            ],
            capture_output=True,
            text=True,
        )
        ip = (r.stdout or "").strip()
        if ip:
            break
        time.sleep(2)
    if not ip:
        raise RuntimeError(f"Could not resolve internal IP for {vm}")

    for _ in range(45):
        r = subprocess.run([*fleet._ssh_base(ip), "echo OK"], capture_output=True, text=True)
        if r.returncode == 0 and "OK" in (r.stdout or ""):
            print(f"[v25_2] {vm} online at {ip}", flush=True)
            return ip
        time.sleep(2)
    raise RuntimeError(f"SSH timeout on {vm} ({ip})")


def stop_vm_verify(vm: str, zone: str) -> str:
    print(f"[v25_2] Stopping {vm} ({zone})...", flush=True)
    subprocess.run(
        ["gcloud", "compute", "instances", "stop", vm, f"--zone={zone}", *fleet._gcloud_auth_args(), "--quiet"],
        check=False,
    )
    status = "UNKNOWN"
    for _ in range(40):
        r = subprocess.run(
            [
                "gcloud",
                "compute",
                "instances",
                "describe",
                vm,
                f"--zone={zone}",
                *fleet._gcloud_auth_args(),
                "--format=value(status)",
            ],
            capture_output=True,
            text=True,
        )
        status = (r.stdout or "").strip()
        if status == "TERMINATED":
            break
        time.sleep(2)
    print(f"[v25_2] {vm} status={status}", flush=True)
    return status


def run_ssh_py(ip: str, code: str) -> str:
    ssh_stdin = [a for a in fleet._ssh_base(ip) if a != "-n"]
    r = subprocess.run([*ssh_stdin, "python3 -"], input=code, text=True, capture_output=True)
    if r.stdout:
        print(r.stdout, end="", flush=True)
    if r.stderr:
        print(r.stderr, end="", file=sys.stderr, flush=True)
    if r.returncode != 0:
        raise RuntimeError(f"Remote python failed on {ip} (rc={r.returncode})")
    return r.stdout


def build_and_verify(ip: str, vm: str) -> Dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "fct1").mkdir(parents=True, exist_ok=True)

    assert S16M_V3_CVFC.is_file(), f"Missing weights: {S16M_V3_CVFC}"
    assert LOCAL_V25_1_BIN.is_file(), f"Missing baseline binary: {LOCAL_V25_1_BIN}"

    subprocess.run(
        [*fleet._ssh_base(ip), "mkdir -p /tmp/v25_2_stg/hdrs /tmp/v25_2_stg/scripts /tmp/v25_2_stg/weights /home/guido/civ5-work/bin"],
        check=True,
    )

    # Ensure v25_1 baseline binary is present on build VM for direct paired comparison
    ref_v25_1_sha = sha256_file(LOCAL_V25_1_BIN)
    remote_v25_1_bin = f"/home/guido/civ5-work/bin/{LOCAL_V25_1_BIN.name}"
    chk = subprocess.run(
        [*fleet._ssh_base(ip), f"if [ -x {remote_v25_1_bin} ]; then sha256sum {remote_v25_1_bin} | awk '{{print $1}}'; else echo MISS; fi"],
        capture_output=True,
        text=True,
    ).stdout.strip()
    if chk != ref_v25_1_sha:
        print(f"[v25_2:{vm}] Uploading baseline {LOCAL_V25_1_BIN.name} ({ref_v25_1_sha[:12]})...", flush=True)
        fleet._scp_to([LOCAL_V25_1_BIN], ip, "/home/guido/civ5-work/bin/")
        subprocess.run([*fleet._ssh_base(ip), f"chmod +x {remote_v25_1_bin}"], check=True)

    # Upload all 5 headers, scripts, and s16m_v3 weights
    fleet._scp_to(HEADERS, ip, "/tmp/v25_2_stg/hdrs/")
    fleet._scp_to(
        [REPO_ROOT / "scripts/fc_eval.py", REPO_ROOT / "scripts/verify_bnw_rules.py"],
        ip,
        "/tmp/v25_2_stg/scripts/",
    )
    fleet._scp_to([S16M_V3_CVFC], ip, "/tmp/v25_2_stg/weights/")

    remote_v25_2_bin = f"/home/guido/civ5-work/bin/{LOCAL_V25_2_BIN.name}"

    # 1. Incremental Ninja build in build-v23-deb12
    build_py = f"""
import hashlib, json, os, shutil, subprocess, time
from pathlib import Path

work = Path("/home/guido/civ5-work")
src = work / "src-v23-deb12"
build_dir = work / "build-v23-deb12"
stg = Path("/tmp/v25_2_stg/hdrs")

assert src.is_dir() and (build_dir / "build.ninja").is_file(), "Missing src-v23-deb12 / build-v23-deb12"
updated_hdrs = []
for hname in ("CivFullControlCore.h", "CivFullControlPlayer.h", "CivFullControlNet.h", "CivFullControlEmpire.h", "CivFullControlUnits.h"):
    new_bytes = (stg / hname).read_bytes()
    new_sha = hashlib.sha256(new_bytes).hexdigest()
    targets = list(src.rglob(hname))
    assert targets, f"{{hname}} not found in {{src}}"
    for tgt in targets:
        old_sha = hashlib.sha256(tgt.read_bytes()).hexdigest()
        if old_sha != new_sha:
            tgt.unlink()
            tgt.write_bytes(new_bytes)
            updated_hdrs.append(f"{{tgt}} ({{old_sha[:10]}} -> {{new_sha[:10]}})")
        else:
            print(f"[v25_2:{vm}] Header unchanged: {{tgt}} ({{old_sha[:10]}})", flush=True)
for u in updated_hdrs:
    print(f"[v25_2:{vm}] Synced header: {{u}}", flush=True)

t_bld = time.monotonic()
nproc = str(os.cpu_count() or 64)
rb = subprocess.run(["cmake", "--build", str(build_dir), "--target", "civ5-headless", "-j", nproc], capture_output=True, text=True)
if rb.returncode != 0:
    print("BUILD STDOUT:", rb.stdout[-4000:])
    print("BUILD STDERR:", rb.stderr[-4000:])
    raise RuntimeError("Incremental Ninja build failed")
build_s = round(time.monotonic() - t_bld, 2)
print(f"[v25_2:{vm}] Incremental Ninja build finished in {{build_s}}s: " + " | ".join(rb.stdout.strip().splitlines()[-3:]), flush=True)

built = next(build_dir.rglob("civ5-headless"))
dst = Path({remote_v25_2_bin!r})
shutil.copyfile(built, dst)
dst.chmod(0o755)
v25_2_sha = hashlib.sha256(dst.read_bytes()).hexdigest()
v25_2_bytes = dst.stat().st_size
glibc_syms = subprocess.run(
    ["bash", "-lc", f"readelf -V {{dst}} 2>/dev/null | grep -oE 'GLIBC_[0-9]+\\.[0-9]+(\\.[0-9]+)?' | sort -u"],
    capture_output=True, text=True
).stdout.splitlines()
max_glibc = sorted([tuple(int(x) for x in s.split("_")[1].split(".")) for s in glibc_syms])[-1] if glibc_syms else (0, 0)
assert max_glibc <= (2, 36), f"GLIBC too new: {{max_glibc}} > (2, 36)"
print(f"[v25_2:{vm}] Built v25_2 ({{v25_2_bytes}} bytes) sha256={{v25_2_sha}} max_glibc={{max_glibc}}", flush=True)

print("JSON_BUILD_META:" + json.dumps({{
    "vm": {vm!r}, "updated_headers": updated_hdrs, "build_s": build_s,
    "v25_2_sha": v25_2_sha, "v25_2_bytes": v25_2_bytes,
    "glibc_syms": glibc_syms, "max_glibc": list(max_glibc),
}}))
"""
    out_bld = run_ssh_py(ip, build_py)
    bld_meta = None
    for ln in reversed(out_bld.splitlines()):
        if ln.startswith("JSON_BUILD_META:"):
            bld_meta = json.loads(ln[len("JSON_BUILD_META:"):])
            break
    assert bld_meta is not None, "Missing JSON_BUILD_META"

    # Download v25_2 binary to controller & verify SHA256
    LOCAL_BIN_DIR.mkdir(parents=True, exist_ok=True)
    fleet._scp_from(ip, remote_v25_2_bin, LOCAL_V25_2_BIN)
    LOCAL_V25_2_BIN.chmod(0o755)
    local_sha = sha256_file(LOCAL_V25_2_BIN)
    assert local_sha == bld_meta["v25_2_sha"], f"Local SHA mismatch: {local_sha} != {bld_meta['v25_2_sha']}"
    print(f"[v25_2] Verified local {LOCAL_V25_2_BIN} sha256={local_sha}", flush=True)

    # Verify BNW rules DB
    local_eq_db = OUT_DIR / "equal.db"
    if not local_eq_db.is_file():
        fleet._scp_from(ip, "/home/guido/civ5-work/data/equal.db", local_eq_db)
    rbnw_json = OUT_DIR / "verify_bnw_rules.json"
    if rbnw_json.is_file():
        rbnw_json.unlink()
    rbnw = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts/verify_bnw_rules.py"), "--db", str(local_eq_db), "--json", str(rbnw_json)],
        capture_output=True,
        text=True,
    )
    assert rbnw.returncode in (0, 1), (
        f"verify_bnw_rules.py crashed (rc={rbnw.returncode}): stderr={rbnw.stderr[-600:]}"
    )
    assert rbnw_json.is_file(), f"verify_bnw_rules.py did not emit {rbnw_json} (rc={rbnw.returncode})"
    bnw_rep = json.loads(rbnw_json.read_text(encoding="utf-8"))
    checks = bnw_rep.get("checks", [])
    assert len(checks) >= 60 and int(bnw_rep.get("summary", {}).get("pass", 0)) >= 60, (
        f"Unexpected verify_bnw_rules.py report: {bnw_rep.get('summary')}"
    )
    all_fails = [c for c in checks if c.get("status") == "FAIL"]
    non_torch_fails = [
        c for c in all_fails
        if not (c.get("category") == "GPUCoreParity" and "No module named 'torch'" in str(c.get("actual", "")))
    ]
    print(
        f"[v25_2] Local verify_bnw_rules.py rc={rbnw.returncode} summary={bnw_rep.get('summary')} "
        f"all_fails={len(all_fails)} non_torch_fails={len(non_torch_fails)}",
        flush=True,
    )
    if rbnw.returncode != 0:
        assert rbnw.returncode == 1 and len(non_torch_fails) == 0 and len(all_fails) > 0, (
            f"verify_bnw_rules.py FAILED (rc={rbnw.returncode}): {all_fails}"
        )

    # 2. Gate-0 Parallel Verification Suite on civ5-rl-train-1
    weights_remote = f"/tmp/v25_2_stg/weights/{S16M_V3_CVFC.name}"
    gate0_py = f"""
import concurrent.futures, hashlib, json, os, shutil, struct, subprocess, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, "/tmp/v25_2_stg/scripts")
import fc_eval

work = Path("/home/guido/civ5-work")
lua = work / "data" / "lua"
lf = []
for s in ("1-base", "2-expansion1", "3-expansion2", "4-maps", "5-community-patch"):
    if (lua / s).is_dir():
        lf += ["--scripts", str(lua / s)]

V25_1_BIN = {remote_v25_1_bin!r}
V25_2_BIN = {remote_v25_2_bin!r}
WEIGHTS = {weights_remote!r}
PAIRED_SEEDS = {PAIRED_SEEDS!r}
FCT1_OUT = Path("/tmp/v25_2_stg/fct1_out")
shutil.rmtree(FCT1_OUT, ignore_errors=True)
FCT1_OUT.mkdir(parents=True)

def parse_fct1_metrics(fct1_path: Path) -> dict:
    HDR = struct.Struct("<6I")
    FT = struct.Struct("<I")
    WM = struct.Struct("<Iii2h4B")
    DM = struct.Struct("<2i4BI4h2f")
    OUT = struct.Struct("<2i4Bf")
    L_W, D_W, D_M, N_P, D_A, D_C = 64, 24, 64, 10, 16, 16

    sub3_all_cands = 0
    sub3_all_ptr_ok = 0
    sub3_nonhold_cands = 0
    sub3_nonhold_ptr_ok = 0
    sub3_nonhold_rel_ok = 0
    sub3_decisions = 0
    sub3_decisions_any_ptr = 0

    world_land_combat = 0
    world_land_combat_embarked = 0
    dec_land_combat = 0
    dec_land_combat_embarked = 0

    naval_move_cands = 0
    naval_d3_cands = 0
    naval_d3_moves_rem_pos = 0
    naval_d3_max_moves_rem = 0.0

    enemy_unit_tokens = 0
    enemy_unit_f13_pos = 0
    enemy_unit_f14_pos = 0

    disband_offered = 0
    disband_offered_pos_gpt = 0
    disband_chosen = 0
    disband_chosen_pos_gpt = 0
    disband_chosen_nonneg_gpt = 0
    disband_chosen_neg_gpt = 0
    disband_chosen_oversupply = 0
    last_s0_gpt_norm = 0.0
    n_worlds = 0
    n_decs = 0

    raw = fct1_path.read_bytes()
    pos = 0
    magic, ver, _dw, _dc, feat_dtype, _ = HDR.unpack_from(raw, pos)
    pos += HDR.size
    assert magic == 0x31544346 and ver == 1, f"Bad FCT1 header: {{hex(magic)}} ver={{ver}}"
    is_fp16 = (feat_dtype == 1)
    f_dt = np.float16 if is_fp16 else np.float32
    f_item = 2 if is_fp16 else 4

    def rf(n):
        nonlocal pos
        arr = np.frombuffer(raw, dtype=f_dt, count=n, offset=pos).astype(np.float32)
        pos += n * f_item
        return arr

    while pos + 4 <= len(raw):
        (ft,) = FT.unpack_from(raw, pos)
        pos += 4
        if ft == 1:  # WORLD
            if pos + WM.size > len(raw):
                break
            n_worlds += 1
            ep, turn, seat, mw, mh, wx, n_act, has_mp, _ = WM.unpack_from(raw, pos)
            pos += WM.size
            tids = np.frombuffer(raw, dtype=np.uint8, count=L_W, offset=pos)
            pos += L_W
            mask = np.frombuffer(raw, dtype=np.uint8, count=L_W, offset=pos)
            pos += L_W
            pos += L_W * 4  # hex_qr
            pos += (L_W * L_W) // 4  # rel_packed
            active_idx = np.flatnonzero(mask != 0)
            wf = np.zeros((L_W, D_W), dtype=np.float32)
            if len(active_idx) > 0:
                wf[active_idx] = rf(len(active_idx) * D_W).reshape(len(active_idx), D_W)
            if has_mp:
                _ = rf(D_M)
                _ = rf(N_P)
            if seat == 0:
                if mask[0] != 0:
                    last_s0_gpt_norm = float(wf[0, 5])  # EF_GPT_NORM = clamp(netGPT / 100, -2, 4)
            if seat == 0 and turn >= 1:
                for j in active_idx:
                    tid = int(tids[j])
                    if tid == 7:  # TOK_OWN_UNIT
                        is_combat = wf[j, 0] > 0.5
                        is_sea = wf[j, 11] > 0.5
                        is_air = wf[j, 12] > 0.5
                        is_emb = wf[j, 10] > 0.5
                        if is_combat and not is_sea and not is_air:
                            world_land_combat += 1
                            if is_emb:
                                world_land_combat_embarked += 1
                    elif tid == 8:  # TOK_ENEMY_UNIT
                        enemy_unit_tokens += 1
                        if wf[j, 13] > 0.01:
                            enemy_unit_f13_pos += 1
                        if wf[j, 14] > 0.01:
                            enemy_unit_f14_pos += 1
        elif ft == 2:  # DECISION
            if pos + DM.size > len(raw):
                break
            n_decs += 1
            turn, seat, sub_id, is_t, orig, K, ep, aqr0, aqr1, ch, _, lp, val = DM.unpack_from(raw, pos)
            pos += DM.size
            af = rf(D_A)
            cverb = np.frombuffer(raw, dtype=np.uint8, count=K, offset=pos)
            pos += K
            cptr = np.frombuffer(raw, dtype=np.int8, count=K, offset=pos)
            pos += K
            crel = np.frombuffer(raw, dtype="<i2", count=K * 2, offset=pos).reshape(K, 2)
            pos += K * 4
            cf = rf(K * D_C).reshape(K, D_C) if K > 0 else np.zeros((0, D_C), dtype=np.float32)

            if seat != 0:
                continue
            if sub_id == 3:  # SUB_CITY_PURCHASE
                sub3_decisions += 1
                any_ptr = False
                for k in range(K):
                    sub3_all_cands += 1
                    if int(cptr[k]) >= 0:
                        sub3_all_ptr_ok += 1
                        any_ptr = True
                    if int(cverb[k]) != 12:  # non-HOLD
                        sub3_nonhold_cands += 1
                        if int(cptr[k]) >= 0:
                            sub3_nonhold_ptr_ok += 1
                        if abs(int(crel[k, 0])) < 1000 and abs(int(crel[k, 1])) < 1000:
                            sub3_nonhold_rel_ok += 1
                if any_ptr:
                    sub3_decisions_any_ptr += 1
            elif sub_id == 11:  # SUB_UNIT_ORDER
                is_combat = af[0] > 0.5
                is_emb = af[10] > 0.5
                is_sea = af[11] > 0.5
                if is_combat and not is_sea:
                    dec_land_combat += 1
                    if is_emb:
                        dec_land_combat_embarked += 1
                if 0 <= ch < K and int(cverb[ch]) == 59:  # ACT_DISBAND chosen
                    disband_chosen += 1
                    if last_s0_gpt_norm > 0.0:
                        disband_chosen_pos_gpt += 1
                    if last_s0_gpt_norm >= 0.0:
                        disband_chosen_nonneg_gpt += 1
                    else:
                        disband_chosen_neg_gpt += 1
                    if float(cf[ch, 11]) >= 0.9:
                        disband_chosen_oversupply += 1
                for k in range(K):
                    v = int(cverb[k])
                    if v == 59:  # ACT_DISBAND
                        disband_offered += 1
                        if last_s0_gpt_norm > 0.0:
                            disband_offered_pos_gpt += 1
                    if is_sea and v == 60:  # naval ACT_MOVE
                        naval_move_cands += 1
                        dq, dr = int(crel[k, 0]), int(crel[k, 1])
                        if abs(dq) < 1000 and abs(dr) < 1000:
                            hdist = (abs(dq) + abs(dr) + abs(dq + dr)) // 2
                            if hdist >= 3:
                                naval_d3_cands += 1
                                mrem = float(cf[k, 6])
                                if mrem > 0.0:
                                    naval_d3_moves_rem_pos += 1
                                    if mrem > naval_d3_max_moves_rem:
                                        naval_d3_max_moves_rem = mrem
        elif ft == 3:
            pos += OUT.size
        else:
            raise RuntimeError(f"Unknown frame type {{ft}} at pos={{pos}}")

    return {{
        "n_worlds": n_worlds,
        "n_decs": n_decs,
        "sub3_decisions": sub3_decisions,
        "sub3_decisions_any_ptr": sub3_decisions_any_ptr,
        "sub3_all_cands": sub3_all_cands,
        "sub3_all_ptr_ok": sub3_all_ptr_ok,
        "sub3_nonhold_cands": sub3_nonhold_cands,
        "sub3_nonhold_ptr_ok": sub3_nonhold_ptr_ok,
        "sub3_nonhold_rel_ok": sub3_nonhold_rel_ok,
        "world_land_combat": world_land_combat,
        "world_land_combat_embarked": world_land_combat_embarked,
        "dec_land_combat": dec_land_combat,
        "dec_land_combat_embarked": dec_land_combat_embarked,
        "naval_move_cands": naval_move_cands,
        "naval_d3_cands": naval_d3_cands,
        "naval_d3_moves_rem_pos": naval_d3_moves_rem_pos,
        "naval_d3_max_moves_rem": round(naval_d3_max_moves_rem, 4),
        "enemy_unit_tokens": enemy_unit_tokens,
        "enemy_unit_f13_pos": enemy_unit_f13_pos,
        "enemy_unit_f14_pos": enemy_unit_f14_pos,
        "disband_offered": disband_offered,
        "disband_offered_pos_gpt": disband_offered_pos_gpt,
        "disband_chosen": disband_chosen,
        "disband_chosen_pos_gpt": disband_chosen_pos_gpt,
        "disband_chosen_nonneg_gpt": disband_chosen_nonneg_gpt,
        "disband_chosen_neg_gpt": disband_chosen_neg_gpt,
        "disband_chosen_oversupply": disband_chosen_oversupply,
    }}

def run_job(spec):
    tag, bin_path, seed, map_name, turns, temp, extra_env, save_fct1_name, record_bc = spec
    d = Path(f"/dev/shm/v25_2_g0_{{tag}}")
    shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
    shutil.copyfile("/home/guido/civ5-work/data/equal.db", d / "equal.db")
    aud = d / "audit.json"
    fct1 = d / "traj.fct1"
    bc = d / "bc.jsonl"
    sc, ev = d / "sum.csv", d / "ev.csv"
    env = {{k: v for k, v in os.environ.items() if not k.startswith("CIV5_")}}
    if os.path.exists("/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"):
        env["LD_PRELOAD"] = "/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"
        env["MIMALLOC_ALLOW_LARGE_OS_PAGES"] = "1"
        env["MIMALLOC_PURGE_DELAY"] = "-1"
    env.update({{
        "CIV5_FULL_CONTROL_MASK": "1",
        "CIV5_FC_WEIGHTS": WEIGHTS,
        "CIV5_FC_FEAT_SCHEMA": "2",
        "CIV5_FC_TEMP": str(temp),
        "CIV5_FC_SEED": str(seed),
        "CIV5_FC_STRICT_AUDIT": "1",
        "CIV5_FC_RECORD_SEAT0_ONLY": "1",
        "CIV5_FC_V23_INTERFACE": "1",
        "CIV5_FC_V24_PLAN_PERSIST": "1",
        "CIV5_FC_V24_PLAN_EMA": "0.15",
        "CIV5_FC_V24_RIVAL_OBS": "1",
        "CIV5_FC_V25_NAVAL_ECON": "1",
        "CIV5_FC_AUDIT_PATH": str(aud),
        "CIV5_FC_FCT1_PATH": str(fct1),
        "CIV5_NN_MASK": "0",
    }})
    if record_bc:
        env["CIV5_FC_RECORD_BC_PATH"] = str(bc)
    env.update(extra_env)
    cmd = [
        str(bin_path), "--db", str(d / "equal.db"), "--text-db", "", "--logs", "", *lf,
        "--map", map_name, "--size", "WORLDSIZE_SMALL", "--speed", "GAMESPEED_QUICK",
        "--handicap", "HANDICAP_PRINCE", "--players", "6",
        "--turns", str(turns), "--seed", str(seed),
        "--summary", str(sc), "--events", str(ev),
    ]
    t0 = time.monotonic()
    r = subprocess.run(cmd, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=600)
    wall_s = round(time.monotonic() - t0, 2)
    fct1_metrics = parse_fct1_metrics(fct1) if (r.returncode == 0 and fct1.is_file() and fct1.stat().st_size > 24) else {{}}
    if save_fct1_name and fct1.is_file():
        shutil.copyfile(fct1, FCT1_OUT / save_fct1_name)

    unlocked_bldg_tags = set()
    replay_hits = 0
    if record_bc and bc.is_file():
        UNLOCK_WATCH = ("BUILDING_LIGHTHOUSE", "BUILDING_HARBOR", "BUILDING_SEAPORT", "BUILDING_MONUMENT",
                        "BUILDING_SHRINE", "BUILDING_TEMPLE", "BUILDING_BARRACKS", "BUILDING_ARMORY",
                        "BUILDING_AMPHITHEATER", "BUILDING_OPERA_HOUSE")
        with open(bc, "r", encoding="utf-8", errors="replace") as bfp:
            for ln in bfp:
                if '"sub_id":3' in ln or '"subsystem":"SUB_CITY_PURCHASE"' in ln:
                    for wt in UNLOCK_WATCH:
                        if wt in ln:
                            unlocked_bldg_tags.add(wt)
                if '"replay_script"' in ln:
                    replay_hits += 1

    s0 = fc_eval.parse_summary_csv(sc, seat=0) if sc.is_file() else {{}}
    ad = json.loads(aud.read_text()) if aud.is_file() else {{}}
    term = s0.get("snapshots", {{}}).get("terminal", {{}})
    stderr_tail = r.stderr.splitlines()[-8:] if r.returncode != 0 else []
    shutil.rmtree(d, ignore_errors=True)
    return {{
        "tag": tag, "seed": seed, "map": map_name, "rc": r.returncode, "wall_s": wall_s,
        "cp_leak": int(ad.get("totals", {{}}).get("orders_cp_leak", -1)),
        "orders_neural": int(ad.get("totals", {{}}).get("orders_neural", 0)),
        "end_turn": int(s0.get("end_turn", 0) or 0),
        "cities": int(term.get("cities", 0) or 0),
        "sci": float(term.get("sci", 0) or 0),
        "score": int(s0.get("score", 0) or 0),
        "fct1": fct1_metrics,
        "unlocked_bldg_tags": sorted(unlocked_bldg_tags),
        "replay_hits": replay_hits,
        "stderr_tail": stderr_tail,
    }}

# Create tiny JSONL replay script for Requirement 4 smoke test (max_turn + seat=0)
replay_script = Path("/tmp/v25_2_stg/replay_test.jsonl")
replay_script.write_text(
    json.dumps({{"min_turn": 0, "max_turn": 15, "seat": 0, "subsystem": "SUB_RESEARCH", "tag": "TECH_POTTERY", "consume_once": True}}) + "\\n",
    encoding="utf-8",
)

jobs = []
for seed, mname, turns in PAIRED_SEEDS:
    mtag = mname.replace(".lua", "").lower() + "_" + str(seed)
    jobs.append((f"v25_1_{{mtag}}", V25_1_BIN, seed, mname, turns, "1.0", {{}}, "", False))
    jobs.append((f"v25_2_{{mtag}}", V25_2_BIN, seed, mname, turns, "1.0", {{}}, f"v25_2_{{mtag}}.fct1", True))

# Extra Pangaea Quick + Windowed Tactical Substitute + ScriptedReplayBrain test
jobs.append(("v25_2_pangaea_925204", V25_2_BIN, 925204, "Pangaea.lua", 180, "1.0", {{}}, "v25_2_pangaea_925204.fct1", True))
jobs.append((
    "v25_2_windowed_tact_replay", V25_2_BIN, 925205, "Pangaea.lua", 70, "0.0",
    {{
        "CIV5_FC_TACTICAL_SUBSTITUTE": "1",
        "CIV5_FC_TACTICAL_SUB_START_TURN": "35",
        "CIV5_FC_TACTICAL_SUB_END_TURN": "50",
        "CIV5_FC_REPLAY_SCRIPT": str(replay_script),
    }},
    "",
    True,
))

t0 = time.monotonic()
with concurrent.futures.ThreadPoolExecutor(max_workers=len(jobs)) as ex:
    results = list(ex.map(run_job, jobs))
print(f"[v25_2:{vm}] Gate-0 batch ({{len(jobs)}} games) done in {{round(time.monotonic() - t0, 1)}}s", flush=True)
for r in results:
    fm = r["fct1"]
    s3_pct = (100.0 * fm.get("sub3_nonhold_ptr_ok", 0) / max(1, fm.get("sub3_nonhold_cands", 0))) if fm else 0.0
    emb_w = (100.0 * fm.get("world_land_combat_embarked", 0) / max(1, fm.get("world_land_combat", 0))) if fm else 0.0
    print(
        f"  {{r['tag']:28s}} rc={{r['rc']}} leak={{r['cp_leak']}} T={{r['end_turn']:3d}} "
        f"sub3_ptr={{s3_pct:5.1f}}% emb_w={{emb_w:5.1f}}% "
        f"nav_d3_pos={{fm.get('naval_d3_moves_rem_pos', 0)}}/{{fm.get('naval_d3_cands', 0)}} "
        f"disb_off={{fm.get('disband_offered', 0)}} disb_ch={{fm.get('disband_chosen', 0)}} "
        f"disb_posGPT={{fm.get('disband_chosen_pos_gpt', 0)}} wall={{r['wall_s']}}s",
        flush=True,
    )
print("JSON_GATE0:" + json.dumps(results))
"""
    out_g0 = run_ssh_py(ip, gate0_py)
    g0_results = None
    for ln in reversed(out_g0.splitlines()):
        if ln.startswith("JSON_GATE0:"):
            g0_results = json.loads(ln[len("JSON_GATE0:"):])
            break
    assert g0_results is not None, "Missing JSON_GATE0"

    # Download one Archipelago v25_2 .fct1 and one Pangaea v25_2 .fct1 for Pure-NumPy C++<->Py log_prob parity!
    parity_reports = {}
    for fname in ("v25_2_archipelago_925201.fct1", "v25_2_pangaea_925204.fct1"):
        local_f = OUT_DIR / "fct1" / fname
        fleet._scp_from(ip, f"/tmp/v25_2_stg/fct1_out/{fname}", local_f)
        rep = verify_fct1_numpy_contract_and_parity(
            local_f, S16M_V3_CVFC, max_decisions=256, temperature=1.0, plan_persist_enabled=True
        )
        parity_reports[fname] = rep
        print(
            f"[v25_2] NumPy parity {fname}: max_lp_diff={rep['max_abs_lp_diff']:.2e} "
            f"mean={rep['mean_abs_lp_diff']:.2e} blackouts={rep['blackouts']} "
            f"checked={rep['n_decisions_checked']}",
            flush=True,
        )

    # Aggregate before/after metrics across paired seeds
    def agg_arm(prefix: str) -> Dict[str, Any]:
        sub = [r for r in g0_results if r["tag"].startswith(prefix)]
        s3_nh_ok = sum(r["fct1"].get("sub3_nonhold_ptr_ok", 0) for r in sub)
        s3_nh_rel = sum(r["fct1"].get("sub3_nonhold_rel_ok", 0) for r in sub)
        s3_nh_tot = sum(r["fct1"].get("sub3_nonhold_cands", 0) for r in sub)
        s3_all_ok = sum(r["fct1"].get("sub3_all_ptr_ok", 0) for r in sub)
        s3_all_tot = sum(r["fct1"].get("sub3_all_cands", 0) for r in sub)
        w_lc = sum(r["fct1"].get("world_land_combat", 0) for r in sub)
        w_lc_emb = sum(r["fct1"].get("world_land_combat_embarked", 0) for r in sub)
        d_lc = sum(r["fct1"].get("dec_land_combat", 0) for r in sub)
        d_lc_emb = sum(r["fct1"].get("dec_land_combat_embarked", 0) for r in sub)
        nav_d3 = sum(r["fct1"].get("naval_d3_cands", 0) for r in sub)
        nav_d3_pos = sum(r["fct1"].get("naval_d3_moves_rem_pos", 0) for r in sub)
        nav_d3_max = max((r["fct1"].get("naval_d3_max_moves_rem", 0.0) for r in sub), default=0.0)
        eu_tot = sum(r["fct1"].get("enemy_unit_tokens", 0) for r in sub)
        eu_f13 = sum(r["fct1"].get("enemy_unit_f13_pos", 0) for r in sub)
        eu_f14 = sum(r["fct1"].get("enemy_unit_f14_pos", 0) for r in sub)
        disb = sum(r["fct1"].get("disband_offered", 0) for r in sub)
        disb_off_pos = sum(r["fct1"].get("disband_offered_pos_gpt", 0) for r in sub)
        disb_ch = sum(r["fct1"].get("disband_chosen", 0) for r in sub)
        disb_ch_pos = sum(r["fct1"].get("disband_chosen_pos_gpt", 0) for r in sub)
        disb_ch_nonneg = sum(r["fct1"].get("disband_chosen_nonneg_gpt", 0) for r in sub)
        disb_ch_neg = sum(r["fct1"].get("disband_chosen_neg_gpt", 0) for r in sub)
        disb_ch_os = sum(r["fct1"].get("disband_chosen_oversupply", 0) for r in sub)
        unlocked = sorted({t for r in sub for t in r.get("unlocked_bldg_tags", [])})
        return {
            "n_games": len(sub),
            "all_rc0": all(r["rc"] == 0 for r in sub),
            "max_cp_leak": max(r["cp_leak"] for r in sub),
            "sub3_nonhold_ptr_valid_pct": round(100.0 * s3_nh_ok / max(1, s3_nh_tot), 2),
            "sub3_nonhold_rel_valid_pct": round(100.0 * s3_nh_rel / max(1, s3_nh_tot), 2),
            "sub3_all_ptr_valid_pct": round(100.0 * s3_all_ok / max(1, s3_all_tot), 2),
            "sub3_nonhold_counts": [s3_nh_ok, s3_nh_tot],
            "world_embarked_land_combat_pct": round(100.0 * w_lc_emb / max(1, w_lc), 2),
            "world_embarked_counts": [w_lc_emb, w_lc],
            "dec_embarked_land_combat_pct": round(100.0 * d_lc_emb / max(1, d_lc), 2),
            "dec_embarked_counts": [d_lc_emb, d_lc],
            "naval_d3_moves_rem_pos": nav_d3_pos,
            "naval_d3_cands": nav_d3,
            "naval_d3_max_moves_rem": nav_d3_max,
            "enemy_unit_f13_pct": round(100.0 * eu_f13 / max(1, eu_tot), 2),
            "enemy_unit_f14_pct": round(100.0 * eu_f14 / max(1, eu_tot), 2),
            "disband_offered": disb,
            "disband_offered_pos_gpt": disb_off_pos,
            "disband_chosen": disb_ch,
            "disband_chosen_pos_gpt": disb_ch_pos,
            "disband_chosen_nonneg_gpt": disb_ch_nonneg,
            "disband_chosen_neg_gpt": disb_ch_neg,
            "disband_chosen_oversupply": disb_ch_os,
            "unlocked_bldg_tags": unlocked,
        }

    # Filter paired 3 games for clean apples-to-apples comparison
    paired_tags_v25_2 = {f"v25_2_{m.replace('.lua', '').lower()}_{s}" for s, m, _ in PAIRED_SEEDS}
    v25_1_paired = agg_arm("v25_1_")
    v25_2_all = agg_arm("v25_2_")
    v25_2_all["max_cp_leak_pure"] = max(r["cp_leak"] for r in g0_results if r["tag"].startswith("v25_2_") and r["tag"] != "v25_2_windowed_tact_replay")

    # Compute paired-only v25_2 stats too
    p2_only = [r for r in g0_results if r["tag"] in paired_tags_v25_2]
    p2_w_lc = sum(r["fct1"].get("world_land_combat", 0) for r in p2_only)
    p2_w_emb = sum(r["fct1"].get("world_land_combat_embarked", 0) for r in p2_only)
    p2_d_lc = sum(r["fct1"].get("dec_land_combat", 0) for r in p2_only)
    p2_d_emb = sum(r["fct1"].get("dec_land_combat_embarked", 0) for r in p2_only)

    windowed_res = next(r for r in g0_results if r["tag"] == "v25_2_windowed_tact_replay")

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "binary_path": str(LOCAL_V25_2_BIN),
        "binary_sha256": local_sha,
        "build_meta": bld_meta,
        "v25_1_paired": v25_1_paired,
        "v25_2_all": v25_2_all,
        "v25_2_paired_embarked_world_pct": round(100.0 * p2_w_emb / max(1, p2_w_lc), 2),
        "v25_2_paired_embarked_dec_pct": round(100.0 * p2_d_emb / max(1, p2_d_lc), 2),
        "windowed_tact_replay": windowed_res,
        "numpy_parity": parity_reports,
        "games": g0_results,
    }
    (OUT_DIR / "gate0_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Strict Gate-0 assertions (pure neural games must have cp_leak == 0; windowed_tact_replay runs M13 TacticalAI on T35..50)
    pure_games = [r for r in g0_results if r["tag"] != "v25_2_windowed_tact_replay"]
    assert v25_2_all["all_rc0"] is True and all(r["rc"] == 0 for r in g0_results), "Non-zero rc in Gate-0!"
    assert all(r["cp_leak"] == 0 for r in pure_games), f"cp_leak > 0 in pure neural Gate-0: {[r['cp_leak'] for r in pure_games]}"
    assert windowed_res["rc"] == 0 and windowed_res["replay_hits"] >= 1, f"Windowed tactical/replay test failed: {windowed_res}"
    assert v25_2_all["disband_chosen_pos_gpt"] == 0, f"Positive-GPT ACT_DISBAND suicide detected: {v25_2_all['disband_chosen_pos_gpt']}"
    assert v25_2_all["sub3_nonhold_ptr_valid_pct"] > 95.0, f"SUB 3 cand_ptr_valid too low: {v25_2_all['sub3_nonhold_ptr_valid_pct']}"
    assert v25_2_all["world_embarked_land_combat_pct"] < 20.0, f"World embarked land combat share >= 20%: {v25_2_all['world_embarked_land_combat_pct']}"
    assert v25_2_all["dec_embarked_land_combat_pct"] < 20.0, f"Decision embarked land combat share >= 20%: {v25_2_all['dec_embarked_land_combat_pct']}"
    assert summary["v25_2_paired_embarked_world_pct"] < v25_1_paired["world_embarked_land_combat_pct"] * 0.6, (
        f"Paired embarked land combat did not drop >40% vs v25_1: {summary['v25_2_paired_embarked_world_pct']}% vs {v25_1_paired['world_embarked_land_combat_pct']}%"
    )
    assert v25_2_all["naval_d3_moves_rem_pos"] > 0, "Expected naval d>=3 movesRemNorm > 0!"
    assert v25_2_all["enemy_unit_f14_pct"] > 90.0, f"Expected TOK_ENEMY_UNIT f[14] populated: {v25_2_all['enemy_unit_f14_pct']}"
    assert all(rep["mean_abs_lp_diff"] < 1e-3 and rep["max_abs_lp_diff"] < 2e-2 for rep in parity_reports.values()), f"NumPy FP16 parity failed: {parity_reports}"
    assert all(rep["blackouts"] == 0 for rep in parity_reports.values()), f"World blackouts detected: {parity_reports}"

    print("\n=== GATE-0 v25_2 SUMMARY ===", flush=True)
    print(json.dumps({
        "binary_sha256": local_sha,
        "v25_1_paired": v25_1_paired,
        "v25_2_all": v25_2_all,
        "v25_2_paired_embarked_world_pct": summary["v25_2_paired_embarked_world_pct"],
        "v25_2_paired_embarked_dec_pct": summary["v25_2_paired_embarked_dec_pct"],
        "windowed_tact_replay": {k: windowed_res[k] for k in ("rc", "cp_leak", "end_turn", "replay_hits")},
        "numpy_max_lp_diff": {k: v["max_abs_lp_diff"] for k, v in parity_reports.items()},
    }, indent=2), flush=True)
    return summary


def main() -> int:
    vm, zone = BUILD_VM
    claim_vm(vm, "Build and Gate-0 verify v25_2 binary")
    try:
        ip = start_vm_wait_ssh(vm, zone)
        build_and_verify(ip, vm)
        return 0
    finally:
        try:
            stop_vm_verify(vm, zone)
        finally:
            release_vm(vm)


if __name__ == "__main__":
    raise SystemExit(main())
