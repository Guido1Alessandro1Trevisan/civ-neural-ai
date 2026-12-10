#!/usr/bin/env python3
"""Slim Continuous ON-Mode Binary Verifier & VarLen `.fct1` Serializer Fuzzer.

Two execution modes:
  1. `--offline-only` (<5s in CI, zero compiled binary required):
     - Property/fuzz checks on VarLen `.fct1` / `.fct1.gz` serialization across all 4 dynamic
       world buckets (`64, 96, 128, 192`), FP16 & FP32, `cand_ptr >= 128` (`int16`), 2-bit
       packed `world_rel` padding/unpacking parity, Space funnel preservation at `L=192`,
       malformed/truncated stream safety, synthetic `events.csv` <-> `.fct1` reward
       reconciliation, and `tests/test_fc_on_mode_invariants.py` with `CIV5_ON_MODE_FCT1_PATH`.
  2. Live ON-mode binary mode (`--binary <path> --checkpoint <path>`):
     - Runs offline serializer fuzzer first, then runs N randomized King/Prince games across
       `Pangaea.lua`, `Continents.lua`, `Archipelago.lua` with `CIV5_FC_V26_SPACE_CONV=1`
       and `CIV5_FC_VARLEN_WORLD=1`.
     - Verifies `rc == 0`, `cp_leak == 0`, `unhandled == 0`, valid `.fct1` VarLen round-trip,
       `events.csv` <-> `.fct1` reward reconciliation, and invokes
       `tests/test_fc_on_mode_invariants.py` with `CIV5_ON_MODE_FCT1_PATH`.

Every verification run and every newly discovered failure (with reproducer seed/cmd) is
automatically recorded into `runs/scientific_registry.db` via `scripts/fc_lab_memory.py`.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
SRC_DIR = REPO_ROOT / "src"
for _p in (str(SCRIPTS_DIR), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fc_build_preserve_bank as bm  # noqa: E402
import fc_eval  # noqa: E402
import fc_lab_memory  # noqa: E402
import fc_real_bnw_rl as real_rl  # noqa: E402

MAPS_ROTATION: Tuple[str, ...] = ("Pangaea.lua", "Continents.lua", "Archipelago.lua")
DIFFS_ROTATION: Tuple[str, ...] = ("king", "prince")


# ---------------------------------------------------------------------------
# VarLen FCT1 Binary Builder (exact CivFullControlNet.h wire layout)
# ---------------------------------------------------------------------------


def _pack_rel_2bit(rel_mat: np.ndarray) -> np.ndarray:
    """Pack `[L, L]` uint8 relation IDs (0..3) into `ceil(L*L/4)` bytes, 4 entries/byte."""
    flat = np.asarray(rel_mat, dtype=np.uint8).reshape(-1) & 0x03
    n_bytes = (flat.size + 3) // 4
    padded = np.zeros(n_bytes * 4, dtype=np.uint8)
    padded[: flat.size] = flat
    packed = (
        padded[0::4]
        | (padded[1::4] << 2)
        | (padded[2::4] << 4)
        | (padded[3::4] << 6)
    )
    return packed.astype(np.uint8, copy=False)


def _write_synthetic_varlen_fct1(
    path: Path,
    *,
    rng: np.random.Generator,
    buckets: Sequence[int],
    use_fp16: bool = True,
    include_space_funnel: bool = True,
    compress_gz: bool = False,
) -> Dict[str, Any]:
    """Emit a synthetic VarLen `.fct1(.gz)` stream matching C++ `FCT1Recorder` byte-for-byte."""
    feat_dtype = bm.FCT1_DTYPE_FP16 if use_fp16 else 0
    f_dt = np.dtype("<f2") if use_fp16 else np.dtype("<f4")
    flags = real_rl.FCT1_FLAG_VARLEN_WORLD

    chunks: List[bytes] = [
        bm._HDR.pack(bm.FCT1_MAGIC, bm.FCT1_VERSION, bm.D_WORLD_IN, bm.D_CAND_IN, feat_dtype, flags)
    ]
    expected_decisions: List[Dict[str, Any]] = []
    expected_apollo = 0
    expected_ss_pick = 0
    expected_ss_add = 0

    for epoch_idx, l_w in enumerate(buckets):
        l_w = int(l_w)
        assert l_w in real_rl.VALID_WORLD_BUCKETS
        turn = 10 + epoch_idx * 40
        n_active = min(l_w, max(6, int(rng.integers(max(6, l_w - 20), l_w + 1))))
        type_id = rng.integers(3, 10, size=(l_w,), dtype=np.uint8)
        type_id[0], type_id[1], type_id[2] = 0, 1, 2
        mask = np.zeros((l_w,), dtype=np.uint8)
        mask[:n_active] = 1
        hex_qr = np.full((l_w, 2), -1, dtype="<i2")
        hex_qr[3:n_active] = rng.integers(0, 48, size=(n_active - 3, 2), dtype="<i2")
        rel_mat = rng.integers(0, 4, size=(l_w, l_w), dtype=np.uint8)
        rel_mat[n_active:, :] = 3
        rel_mat[:, n_active:] = 3
        rel_packed = _pack_rel_2bit(rel_mat)

        feat_active = rng.normal(0.0, 0.5, size=(n_active, bm.D_WORLD_IN)).astype(f_dt)
        mem_vec = rng.normal(0.0, 0.2, size=(bm.D_MEM,)).astype(f_dt)
        plan_raw = rng.dirichlet(np.ones(bm.N_PLANS)).astype(f_dt)

        # Also emit a non-seat-0 world frame to test seat-0 skip logic cleanly
        for seat in (1, 0):
            chunks.append(bm._FTYPE.pack(bm.FCT1_FRAME_WORLD))
            chunks.append(
                bm._WMETA.pack(
                    epoch_idx + 1,
                    turn,
                    seat,
                    66,
                    42,
                    1,
                    min(255, n_active),
                    1,
                    l_w,
                )
            )
            chunks.append(type_id.tobytes())
            chunks.append(mask.tobytes())
            chunks.append(hex_qr.tobytes())
            chunks.append(rel_packed.tobytes())
            chunks.append(feat_active.tobytes())
            chunks.append(mem_vec.tobytes())
            chunks.append(plan_raw.tobytes())

        # Emit 2 decisions per epoch for seat 0 (plus 1 for seat 1 to verify seat filtering)
        dec_specs: List[Tuple[int, int, str]] = [
            (0, 11, "unit_high_ptr"),
            (1, 0, "other_seat"),
        ]
        if include_space_funnel and l_w == 192:
            dec_specs.extend(
                [
                    (0, 1, "apollo"),
                    (0, 1, "ss_part"),
                    (0, 14, "ss_add"),
                ]
            )
        else:
            dec_specs.append((0, 0, "research"))

        for seat, sub_id, kind in dec_specs:
            k = int(rng.integers(3, 12))
            act_q, act_r = int(rng.integers(0, 30)), int(rng.integers(0, 30))
            chosen_idx = int(rng.integers(0, k))
            log_prob = float(-rng.uniform(0.05, 2.5))
            val_est = float(rng.uniform(-0.5, 1.5))

            act_feat = rng.normal(0.0, 0.4, size=(bm.D_ACT_IN,)).astype(f_dt)
            c_verb = rng.integers(0, 50, size=(k,), dtype=np.uint8)
            c_ptr = rng.integers(-1, n_active, size=(k,), dtype="<i2")
            if n_active > 135:
                c_ptr[0] = np.int16(n_active - 1)  # Explicitly > 127 (would corrupt under int8!)
            c_rel = rng.integers(-6, 7, size=(k, 2), dtype="<i2")
            c_feat = rng.normal(0.0, 0.3, size=(k, bm.D_CAND_IN)).astype(f_dt)

            if kind == "apollo":
                chosen_idx = 1
                c_verb[chosen_idx] = 6
                c_ptr[chosen_idx] = np.int16(min(n_active - 1, 165))
                c_feat[chosen_idx, 12] = np.asarray(1.0, dtype=f_dt)
                expected_apollo += 1
            elif kind == "ss_part":
                chosen_idx = 2
                c_verb[chosen_idx] = 4
                c_ptr[chosen_idx] = np.int16(min(n_active - 1, 170))
                c_feat[chosen_idx, 12] = np.asarray(1.0, dtype=f_dt)
                expected_ss_pick += 1
            elif kind == "ss_add":
                chosen_idx = 0
                c_verb[chosen_idx] = 59
                c_ptr[chosen_idx] = np.int16(min(n_active - 1, 175))
                c_feat[chosen_idx, 0] = np.asarray(4.0, dtype=f_dt)
                c_feat[chosen_idx, 2] = np.asarray(3.0, dtype=f_dt)
                c_feat[chosen_idx, 12] = np.asarray(1.0, dtype=f_dt)
                expected_ss_add += 1

            chunks.append(bm._FTYPE.pack(bm.FCT1_FRAME_DECISION))
            chunks.append(
                bm._DMETA.pack(
                    turn,
                    seat,
                    sub_id,
                    0,
                    0,
                    k,
                    epoch_idx + 1,
                    act_q,
                    act_r,
                    chosen_idx,
                    0,
                    log_prob,
                    val_est,
                )
            )
            chunks.append(act_feat.tobytes())
            chunks.append(c_verb.tobytes())
            chunks.append(c_ptr.tobytes())
            chunks.append(c_rel.tobytes())
            chunks.append(c_feat.tobytes())

            if seat == 0:
                expected_decisions.append(
                    {
                        "world_len": l_w,
                        "turn": turn,
                        "sub_id": sub_id,
                        "k": k,
                        "chosen_idx": chosen_idx,
                        "old_logp": log_prob,
                        "cand_ptr": c_ptr.astype(np.int16, copy=True),
                        "cand_verb": c_verb.copy(),
                        "rel_mat": rel_mat.copy(),
                        "n_active": n_active,
                    }
                )

    chunks.append(bm._FTYPE.pack(bm.FCT1_FRAME_OUTCOME))
    chunks.append(bm._OUTCOME.pack(0, 260, 1, 1, 1, 0, 0.42))

    raw = b"".join(chunks)
    path.parent.mkdir(parents=True, exist_ok=True)
    if compress_gz:
        with gzip.open(path, "wb", compresslevel=1) as fp:
            fp.write(raw)
    else:
        path.write_bytes(raw)

    return {
        "path": str(path),
        "expected_decisions": expected_decisions,
        "expected_apollo": expected_apollo,
        "expected_ss_pick": expected_ss_pick,
        "expected_ss_add": expected_ss_add,
        "n_bytes": len(raw),
    }


def _reconcile_events_and_fct1_rewards(
    summary_csv: Path,
    events_csv: Path,
    fct1_path: Path,
) -> Dict[str, Any]:
    """Verify `events.csv` <-> `.fct1` reward & milestone consistency."""
    e_info = fc_eval.parse_events_csv(events_csv, seat=0)
    f_info = fc_eval.parse_fct1_space_funnel(fct1_path, seat=0)
    g_by_turn, meta = real_rl.compute_turn_returns_from_game(
        summary_csv,
        events_csv,
        fct1_path,
        reward_mode="deity_v4_monotone",
        include_turn_rewards=True,
    )
    if not g_by_turn:
        raise AssertionError("compute_turn_returns_from_game returned empty G_by_turn")
    vals = [float(v) for v in g_by_turn.values()]
    if not all(math.isfinite(v) for v in vals):
        raise AssertionError(f"Non-finite discounted returns in G_by_turn: {vals[:5]}")
    t_rew = meta.get("_turn_rewards") or meta.get("turn_rewards") or {}
    if not t_rew or not all(math.isfinite(float(v)) for v in t_rew.values()):
        raise AssertionError("Missing or non-finite _turn_rewards from compute_turn_returns_from_game")

    # Verify terminal win flag consistency between events.csv and return metadata
    ev_won = bool(e_info.get("official_ended", False) and int(e_info.get("winner", -1)) == 0)
    if bool(meta.get("won", False)) != ev_won:
        raise AssertionError(f"events.csv won={ev_won} != reward meta won={meta.get('won')}")

    # Verify Space parts added in events.csv X-Ray are not silently contradicted by a Space win
    if ev_won and str(e_info.get("victory_type", "")).upper() == "SPACE":
        if max(vals) <= 0.0:
            raise AssertionError(f"Space win produced non-positive max G_t={max(vals):.4f}")

    return {
        "n_turns": len(g_by_turn),
        "g_min": round(min(vals), 4),
        "g_max": round(max(vals), 4),
        "won": ev_won,
        "apollo_fct1": int(f_info.get("apollo_picked", 0)),
        "ss_add_fct1": int(f_info.get("ss_parts_added", 0)),
        "ss_add_events": e_info.get("xray", {}).get("ss_parts_added_events"),
    }


def _run_on_mode_invariants_pytest(fct1_path: Path) -> Tuple[bool, str]:
    """Invoke `tests/test_fc_on_mode_invariants.py` with `CIV5_ON_MODE_FCT1_PATH` set."""
    env = dict(os.environ)
    env["CIV5_ON_MODE_FCT1_PATH"] = str(fct1_path)
    cmd = [
        sys.executable,
        "-m",
        "pytest",
        str(REPO_ROOT / "tests" / "test_fc_on_mode_invariants.py"),
        "-q",
    ]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=60, check=False)
    out = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
    return proc.returncode == 0, out


# ---------------------------------------------------------------------------
# Phase 1: Fast Offline VarLen Serializer / Property Fuzzer (<5s in CI)
# ---------------------------------------------------------------------------


def _unpack_rel_2bit_np(packed: np.ndarray, l_src: int, l_trim: int) -> np.ndarray:
    """Pure-NumPy 2-bit relation matrix unpacker matching `_unpack_rel_2bit_varlen_gpu`."""
    p = np.asarray(packed, dtype=np.uint8).reshape(-1)
    out = np.empty(p.size * 4, dtype=np.uint8)
    out[0::4] = p & 0x03
    out[1::4] = (p >> 2) & 0x03
    out[2::4] = (p >> 4) & 0x03
    out[3::4] = (p >> 6) & 0x03
    mat = out[: l_src * l_src].reshape(l_src, l_src)
    return mat[:l_trim, :l_trim]


def run_offline_fct1_property_fuzzer(
    *,
    work_dir: Path,
    n_trials: int = 12,
    seed: int = 20261210,
) -> Dict[str, Any]:
    """Run deterministic randomized VarLen `.fct1` serializer, packing, Space-funnel & fuzz checks."""
    try:
        import torch  # type: ignore
    except ImportError:
        torch = None  # type: ignore[assignment]

    t0 = time.perf_counter()
    rng = np.random.default_rng(int(seed))
    failures: List[Dict[str, Any]] = []
    work_dir.mkdir(parents=True, exist_ok=True)

    sample_fct1_for_pytest: Optional[Path] = None
    total_decisions_checked = 0

    for trial in range(max(1, int(n_trials))):
        use_fp16 = (trial % 2 == 0)
        compress_gz = (trial % 3 == 0)
        ext = ".fct1.gz" if compress_gz else ".fct1"
        fct1_p = work_dir / f"fuzz_trial_{trial:02d}{ext}"

        # Always include L=192 on trial 0 so high cand_ptr >= 160 & Space funnel are guaranteed tested
        if trial == 0:
            buckets = (64, 96, 128, 192)
        else:
            k_b = int(rng.integers(2, 5))
            buckets = tuple(int(b) for b in rng.choice(real_rl.VALID_WORLD_BUCKETS, size=k_b, replace=True))

        try:
            spec = _write_synthetic_varlen_fct1(
                fct1_p,
                rng=rng,
                buckets=buckets,
                use_fp16=use_fp16,
                include_space_funnel=(192 in buckets),
                compress_gz=compress_gz,
            )
            if sample_fct1_for_pytest is None and (192 in buckets):
                sample_fct1_for_pytest = fct1_p

            g_map = {10 + i * 40: float(0.1 * (i + 1)) for i in range(len(buckets))}
            recs = real_rl.parse_fct1_with_returns(
                fct1_p,
                g_map,
                seed=1000 + trial,
                unit_order_keep_prob=1.0,
                micro_keep_prob=1.0,
                rng=np.random.default_rng(trial),
            )
            exp = spec["expected_decisions"]
            if len(recs) != len(exp):
                raise AssertionError(f"Decision count mismatch: parsed={len(recs)} != expected={len(exp)}")

            for r, e in zip(recs, exp):
                if int(r["w"]["world_len"]) != int(e["world_len"]):
                    raise AssertionError(f"world_len mismatch: {r['w']['world_len']} != {e['world_len']}")
                if int(r["chosen_idx"]) != int(e["chosen_idx"]) or int(r["k"]) != int(e["k"]):
                    raise AssertionError("chosen_idx/k mismatch during VarLen round-trip")
                if not np.array_equal(r["cand_ptr"], e["cand_ptr"]):
                    raise AssertionError(f"cand_ptr mismatch (possible int8 wrap!): {r['cand_ptr']} != {e['cand_ptr']}")
                if not np.array_equal(r["cand_verb"], e["cand_verb"]):
                    raise AssertionError("cand_verb mismatch during VarLen round-trip")
                if abs(float(r["old_logp"]) - float(e["old_logp"])) > 1e-5:
                    raise AssertionError(f"old_logp drift: {r['old_logp']} != {e['old_logp']}")
                total_decisions_checked += 1

            # Pack into NPZ and verify 2-bit packed world_rel padding & GPU/CPU unpack bit-exactness
            npz_p = work_dir / f"fuzz_trial_{trial:02d}.npz"
            real_rl.pack_rl_batch_npz(recs, npz_p)
            with np.load(npz_p) as z:
                l_stored = int(z["world_feat"].shape[1])
                wrel_p_np = z["world_rel_packed"]
                wrel_p_t = torch.from_numpy(wrel_p_np) if torch is not None else None
                for idx_i, e in enumerate(exp):
                    l_i = int(e["world_len"])
                    unpacked = (
                        real_rl._unpack_rel_2bit_varlen_gpu(
                            wrel_p_t[idx_i : idx_i + 1], l_src=l_stored, l_trim=l_i
                        )[0].numpy()
                        if wrel_p_t is not None
                        else _unpack_rel_2bit_np(wrel_p_np[idx_i], l_src=l_stored, l_trim=l_i)
                    )
                    if not np.array_equal(unpacked, e["rel_mat"]):
                        raise AssertionError(
                            f"2-bit rel_id pad/unpack mismatch on trial={trial}, l_i={l_i}, l_stored={l_stored}"
                        )
                    if l_stored > l_i:
                        full_unp = (
                            real_rl._unpack_rel_2bit_varlen_gpu(
                                wrel_p_t[idx_i : idx_i + 1], l_src=l_stored, l_trim=l_stored
                            )[0].numpy()
                            if wrel_p_t is not None
                            else _unpack_rel_2bit_np(wrel_p_np[idx_i], l_src=l_stored, l_trim=l_stored)
                        )
                        if not bool(np.all(full_unp[l_i:, :] == 3) and np.all(full_unp[:, l_i:] == 3)):
                            raise AssertionError("Padded rel_id tail was not filled with NEUTRAL=3")

            # Verify Space funnel parser on L=192 high cand_ptr stream (Wave 5 regression guard)
            if 192 in buckets:
                sf = fc_eval.parse_fct1_space_funnel(fct1_p, seat=0)
                if (
                    int(sf["apollo_picked"]) != int(spec["expected_apollo"])
                    or int(sf["ss_parts_picked"]) != int(spec["expected_ss_pick"])
                    or int(sf["ss_parts_added"]) != int(spec["expected_ss_add"])
                ):
                    raise AssertionError(
                        f"VarLen L=192 Space funnel mismatch: got {sf}, expected "
                        f"apollo={spec['expected_apollo']} ss_pick={spec['expected_ss_pick']} ss_add={spec['expected_ss_add']}"
                    )
        except Exception as exc:
            failures.append(
                {
                    "category": "serialization",
                    "severity": "P0",
                    "title": f"Continuous verifier offline VarLen .fct1 fuzz failure (trial={trial})",
                    "root_cause": str(exc),
                    "reproducer": (
                        f"python3 scripts/fc_continuous_verifier.py --offline-only --fuzz-trials {n_trials} "
                        f"(seed={seed}, trial={trial}, buckets={buckets}, fp16={use_fp16}, gz={compress_gz})"
                    ),
                }
            )

    # Synthetic events.csv + summary.csv <-> .fct1 reward reconciliation property check
    try:
        assert sample_fct1_for_pytest is not None
        syn_sum = work_dir / "synthetic_summary.csv"
        syn_ev = work_dir / "synthetic_events.csv"
        syn_sum.write_text(
            "turn,player,alive,cities,population,science,production,gold,gpt,happiness,military_might,workers,techs,wonders,score\n"
            "0,0,1,1,1,4,3,0,2,9,10,0,1,0,40\n"
            "50,0,1,3,12,28,22,120,6,6,180,3,12,0,210\n"
            "100,0,1,4,32,95,60,300,15,8,450,4,28,0,460\n"
            "150,0,1,4,55,190,110,500,25,10,800,4,45,0,780\n"
            "200,0,1,4,82,310,165,750,35,12,1200,4,62,0,1150\n"
            "260,0,1,4,105,480,240,1200,45,14,1800,4,78,0,1620\n"
            "260,1,1,3,60,220,100,400,10,5,900,3,58,0,980\n",
            encoding="utf-8",
        )
        syn_ev.write_text(
            "turn,event,player,other,detail\n"
            "210,project_done,0,-1,PROJECT_APOLLO_PROGRAM\n"
            "250,ss_part_added,0,-1,UNIT_SS_BOOSTER\n"
            "260,victory,0,-1,VICTORY_SPACE_RACE\n",
            encoding="utf-8",
        )
        rec_info = _reconcile_events_and_fct1_rewards(syn_sum, syn_ev, sample_fct1_for_pytest)
    except Exception as exc:
        rec_info = {}
        failures.append(
            {
                "category": "reward_credit",
                "severity": "P0",
                "title": "Continuous verifier offline events.csv<->.fct1 reward reconciliation failure",
                "root_cause": str(exc),
                "reproducer": "python3 scripts/fc_continuous_verifier.py --offline-only",
            }
        )

    # Malformed / truncated .fct1 safety fuzzing (must never crash or hang)
    malformed_cases: List[Tuple[str, bytes]] = [
        ("empty", b""),
        ("short_header", b"FCT1\x01\x00"),
        ("bad_magic", bm._HDR.pack(0xDEADBEEF, 1, 24, 16, 1, 1)),
        ("truncated_world_frame", bm._HDR.pack(bm.FCT1_MAGIC, 1, 24, 16, 1, 1) + bm._FTYPE.pack(1) + b"\x00" * 12),
        ("truncated_decision_frame", bm._HDR.pack(bm.FCT1_MAGIC, 1, 24, 16, 1, 1) + bm._FTYPE.pack(2) + b"\x00" * 10),
        ("unknown_frame_type", bm._HDR.pack(bm.FCT1_MAGIC, 1, 24, 16, 1, 1) + bm._FTYPE.pack(99) + b"\xff" * 64),
    ]
    for label, payload_bytes in malformed_cases:
        mp = work_dir / f"malformed_{label}.fct1"
        mp.write_bytes(payload_bytes)
        try:
            r_mal = real_rl.parse_fct1_with_returns(
                mp, {0: 0.0}, seed=0, unit_order_keep_prob=1.0, micro_keep_prob=1.0, rng=np.random.default_rng(0)
            )
            sf_mal = fc_eval.parse_fct1_space_funnel(mp, seat=0)
            if not isinstance(r_mal, list) or not isinstance(sf_mal, dict):
                raise AssertionError(f"Unexpected malformed parse return for {label}")
        except Exception as exc:
            failures.append(
                {
                    "category": "serialization",
                    "severity": "P1",
                    "title": f"Malformed .fct1 case '{label}' raised uncaught exception",
                    "root_cause": str(exc),
                    "reproducer": f"python3 scripts/fc_continuous_verifier.py --offline-only (malformed={label})",
                }
            )

    # Invoke tests/test_fc_on_mode_invariants.py with CIV5_ON_MODE_FCT1_PATH on our L=192 stream
    pytest_ok = False
    pytest_out = ""
    if sample_fct1_for_pytest is not None:
        pytest_ok, pytest_out = _run_on_mode_invariants_pytest(sample_fct1_for_pytest)
        if not pytest_ok:
            failures.append(
                {
                    "category": "cpp_invariants",
                    "severity": "P0",
                    "title": "test_fc_on_mode_invariants.py failed on VarLen L=192 trace",
                    "root_cause": pytest_out[-600:],
                    "reproducer": f"CIV5_ON_MODE_FCT1_PATH={sample_fct1_for_pytest} pytest tests/test_fc_on_mode_invariants.py -q",
                }
            )

    return {
        "mode": "offline",
        "trials": int(n_trials),
        "decisions_checked": total_decisions_checked,
        "malformed_checked": len(malformed_cases),
        "reconcile_info": rec_info,
        "on_mode_invariants_pytest_ok": pytest_ok,
        "wall_s": round(time.perf_counter() - t0, 2),
        "failures": failures,
    }


# ---------------------------------------------------------------------------
# Phase 2: Live Headless ON-Mode Binary Verification
# ---------------------------------------------------------------------------


def _parse_seeds_arg(seeds_arg: str, seed_base: int) -> List[int]:
    raw = str(seeds_arg).strip()
    if "," in raw:
        return [int(tok.strip()) for tok in raw.split(",") if tok.strip()]
    n = int(raw)
    if n <= 0:
        raise ValueError(f"--seeds must be positive, got {seeds_arg!r}")
    return [int(seed_base) + i for i in range(n)]


def _discover_default_db_and_lua(
    db_override: Optional[Path],
    lua_override: Optional[Path],
) -> Tuple[Path, Path]:
    db_candidates = [
        db_override,
        Path("/home/guido/civ5-work/data/equal.db"),
        REPO_ROOT / "data" / "equal.db",
    ]
    lua_candidates = [
        lua_override,
        Path("/home/guido/civ5-work/data/lua"),
        REPO_ROOT / "data" / "lua",
    ]
    db_p = next((p for p in db_candidates if p is not None and p.is_file()), None)
    lua_p = next((p for p in lua_candidates if p is not None and p.is_dir()), None)
    if db_p is None:
        raise FileNotFoundError("Could not locate equal.db; pass --db-path explicitly")
    if lua_p is None:
        raise FileNotFoundError("Could not locate Civ5 lua root; pass --lua-root explicitly")
    return db_p, lua_p


def _preflight_binary_shared_libs(binary: Path) -> List[str]:
    """Return missing shared library entries reported by `ldd` (empty list if OK or unsupported)."""
    if sys.platform != "linux":
        return []
    try:
        proc = subprocess.run(
            ["ldd", str(binary)],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    if proc.returncode != 0:
        return []
    missing: List[str] = []
    for line in (proc.stdout or "").splitlines():
        if "=> not found" in line:
            missing.append(line.strip())
    return missing


def run_live_binary_verification(
    *,
    binary: Path,
    checkpoint: Path,
    seeds: Sequence[int],
    turns: int,
    out_dir: Path,
    db_path: Optional[Path] = None,
    lua_root: Optional[Path] = None,
    timeout_s: int = 600,
) -> Dict[str, Any]:
    """Run N randomized King/Prince ON-mode games (`CIV5_FC_V26_SPACE_CONV=1`) & check all invariants."""
    t0 = time.perf_counter()
    if not binary.is_file():
        raise FileNotFoundError(f"Headless binary not found: {binary}")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

    engine_hash = fc_eval.sha256_file(binary)[:12]
    missing_libs = _preflight_binary_shared_libs(binary)
    if missing_libs:
        return {
            "mode": "live",
            "binary": str(binary),
            "engine_hash": engine_hash,
            "checkpoint": str(checkpoint),
            "games": [],
            "wall_s": round(time.perf_counter() - t0, 2),
            "failures": [
                {
                    "category": "infra_env",
                    "severity": "P1",
                    "title": f"ON-mode verifier host missing shared libraries for {binary.name}",
                    "root_cause": "Missing runtime shared libraries via ldd: " + "; ".join(missing_libs),
                    "reproducer": f"ldd {binary}",
                }
            ],
        }

    eff_db, eff_lua = _discover_default_db_and_lua(db_path, lua_root)
    lua_flags = fc_eval._discover_lua_flags(eff_lua)
    db_hash = fc_eval.sha256_file(eff_db)[:12]
    lua_hash = fc_eval.sha256_tree(eff_lua)[:12]

    games_work = out_dir / "live_games"
    games_work.mkdir(parents=True, exist_ok=True)
    failures: List[Dict[str, Any]] = []
    game_reports: List[Dict[str, Any]] = []

    prev_space_conv = os.environ.get("CIV5_FC_V26_SPACE_CONV")
    prev_varlen = os.environ.get("CIV5_FC_VARLEN_WORLD")
    os.environ["CIV5_FC_V26_SPACE_CONV"] = "1"
    os.environ["CIV5_FC_VARLEN_WORLD"] = "1"

    try:
        for idx, seed in enumerate(seeds):
            map_name = MAPS_ROTATION[idx % len(MAPS_ROTATION)]
            diff = DIFFS_ROTATION[idx % len(DIFFS_ROTATION)]
            opp_handicap = "HANDICAP_KING" if diff == "king" else "HANDICAP_PRINCE"
            repro_cmd = (
                f"CIV5_FC_V26_SPACE_CONV=1 CIV5_FC_VARLEN_WORLD=1 "
                f"python3 scripts/fc_continuous_verifier.py --binary {binary} "
                f"--checkpoint {checkpoint} --seeds 1 --seed-base {seed} --turns {turns}"
            )
            job: Dict[str, Any] = {
                "arm": "verifier",
                "mode": "verifier",
                "binary": str(binary),
                "weights": str(checkpoint),
                "checkpoint_label": checkpoint.name,
                "db_path": str(eff_db),
                "lua_flags": lua_flags,
                "engine_hash": engine_hash,
                "db_hash": db_hash,
                "lua_hash": lua_hash,
                "seed": int(seed),
                "map": map_name,
                "difficulty": diff,
                "opp_handicap": opp_handicap,
                "seat": 0,
                "turns": int(turns),
                "temp": 0.15,
                "record_fct1": True,
                "keep_artifacts": True,
                "work_dir": str(games_work),
                "timeout": int(timeout_s),
            }
            row = fc_eval.run_single_eval_game(job)
            gdir = games_work / f"verifier_{diff}_s{seed}_p0_{os.getpid()}"
            fct1_p = gdir / "g.fct1"
            sum_csv = gdir / "summary.csv"
            ev_csv = gdir / "events.csv"

            game_errs: List[Tuple[str, str, str]] = []
            rc = int(row.get("rc", -1))
            cp_leak = int(row.get("cp_leak", -1))
            unhandled = int(row.get("unhandled", -1))
            stderr_tail = str(row.get("stderr_tail", "") or "").strip()
            is_loader_env_err = (rc in (126, 127)) or ("error while loading shared libraries" in stderr_tail.lower())
            if rc != 0:
                detail = f"rc={rc} on {diff}/{map_name}/seed={seed}"
                if stderr_tail:
                    detail += f" | stderr={stderr_tail[-240:]}"
                if is_loader_env_err:
                    game_errs.append(("infra_env", "P1", detail))
                else:
                    game_errs.append(("cpp_crash", "P0", detail))
                    # Only report genuine positive audit leaks on a crashed process; never cascade `-1` missing-audit sentinels.
                    if cp_leak > 0:
                        game_errs.append(("cpp_ownership", "P0", f"cp_leak={cp_leak} before crash (rc={rc})"))
                    if unhandled > 0:
                        game_errs.append(("cpp_ownership", "P0", f"unhandled={unhandled} before crash (rc={rc})"))
            else:
                if cp_leak != 0 or bool(row.get("missing_audit", False)):
                    game_errs.append(("cpp_ownership", "P0", f"cp_leak={cp_leak} missing_audit={row.get('missing_audit')}"))
                if unhandled != 0:
                    game_errs.append(("cpp_ownership", "P0", f"unhandled={unhandled} != 0"))

            n_parsed_dec = 0
            reconcile_res: Dict[str, Any] = {}
            pytest_ok = False
            if rc != 0:
                pass
            elif fct1_p.is_file() and fct1_p.stat().st_size >= 24:
                try:
                    reconcile_res = _reconcile_events_and_fct1_rewards(sum_csv, ev_csv, fct1_p)
                    g_by_turn, _ = real_rl.compute_turn_returns_from_game(
                        sum_csv, ev_csv, fct1_p, reward_mode="deity_v4_monotone"
                    )
                    recs = real_rl.parse_fct1_with_returns(
                        fct1_p,
                        g_by_turn,
                        seed=int(seed),
                        unit_order_keep_prob=1.0,
                        micro_keep_prob=1.0,
                        rng=np.random.default_rng(int(seed)),
                    )
                    n_parsed_dec = len(recs)
                    if n_parsed_dec <= 0:
                        raise AssertionError("parse_fct1_with_returns returned 0 Seat-0 decisions")
                    real_rl.pack_rl_batch_npz(recs, gdir / "roundtrip.npz")
                except Exception as exc:
                    game_errs.append(("serialization", "P0", f"VarLen .fct1/reward round-trip failed: {exc}"))

                pytest_ok, pytest_out = _run_on_mode_invariants_pytest(fct1_p)
                if not pytest_ok:
                    game_errs.append(
                        ("cpp_invariants", "P0", f"test_fc_on_mode_invariants.py failed: {pytest_out[-400:]}")
                    )
            else:
                game_errs.append(("serialization", "P0", f"Missing or empty g.fct1 at {fct1_p}"))

            for cat, sev, msg in game_errs:
                failures.append(
                    {
                        "category": cat,
                        "severity": sev,
                        "title": f"ON-mode verifier failure ({cat}) on {diff}/{map_name} seed={seed}",
                        "root_cause": msg,
                        "reproducer": repro_cmd,
                    }
                )

            game_reports.append(
                {
                    "seed": int(seed),
                    "difficulty": diff,
                    "map": map_name,
                    "rc": rc,
                    "cp_leak": cp_leak,
                    "unhandled": unhandled,
                    "end_turn": int(row.get("end_turn", 0)),
                    "parsed_decisions": n_parsed_dec,
                    "reconcile": reconcile_res,
                    "on_mode_invariants_pytest_ok": pytest_ok,
                    "passed": len(game_errs) == 0,
                }
            )
    finally:
        if prev_space_conv is None:
            os.environ.pop("CIV5_FC_V26_SPACE_CONV", None)
        else:
            os.environ["CIV5_FC_V26_SPACE_CONV"] = prev_space_conv
        if prev_varlen is None:
            os.environ.pop("CIV5_FC_VARLEN_WORLD", None)
        else:
            os.environ["CIV5_FC_VARLEN_WORLD"] = prev_varlen

    return {
        "mode": "live",
        "binary": str(binary),
        "engine_hash": engine_hash,
        "checkpoint": str(checkpoint),
        "games": game_reports,
        "wall_s": round(time.perf_counter() - t0, 2),
        "failures": failures,
    }


def _record_verification_in_registry(
    *,
    report: Mapping[str, Any],
    registry_db: Path,
) -> None:
    """Auto-record verification summary and any newly discovered failures in `scientific_registry.db`."""
    all_failures = list(report.get("failures", []))
    verdict = "PASS" if not all_failures else "FAIL"
    mode = str(report.get("mode", "offline"))
    tag = f"continuous_verifier_{mode}"
    ckpt = str(report.get("checkpoint", "") or "")
    engine_sha = str(report.get("engine_hash", "") or "")
    notes = (
        f"mode={mode}; wall_s={report.get('wall_s')}; failures={len(all_failures)}; "
        f"offline_decisions={report.get('offline', {}).get('decisions_checked', 0)}"
    )
    fc_lab_memory.record_experiment(
        tag=tag,
        hypothesis="Continuous ON-mode binary & VarLen .fct1 serializer verification",
        checkpoint=ckpt,
        engine_sha=engine_sha,
        config=report,
        cost_usd=0.0,
        verdict=verdict,
        notes=notes,
        db_path=registry_db,
    )
    for f in all_failures:
        fc_lab_memory.record_bug(
            category=str(f.get("category", "verifier")),
            severity=str(f.get("severity", "P0")),
            title=str(f.get("title", "Continuous verifier failure")),
            root_cause=str(f.get("root_cause", "")),
            reproducer=str(f.get("reproducer", "")),
            regression_test="scripts/fc_continuous_verifier.py",
            status="OPEN",
            upsert_by_title=True,
            db_path=registry_db,
        )


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Slim Continuous ON-Mode Binary Verifier & VarLen Serializer Fuzzer")
    ap.add_argument("--binary", type=Path, default=None, help="Compiled headless Civ5 binary path")
    ap.add_argument("--checkpoint", type=Path, default=None, help="`.cvfc` checkpoint path")
    ap.add_argument("--seeds", default="3", help="Number of randomized seeds or comma-separated seed list")
    ap.add_argument("--seed-base", type=int, default=940001, help="Base seed when --seeds is a count")
    ap.add_argument("--turns", type=int, default=120, help="Max turns per live verification game")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "runs" / "continuous_verifier", help="Output directory")
    ap.add_argument("--registry-db", type=Path, default=None, help="SQLite scientific_registry.db path (defaults to CIV5_SCIENTIFIC_REGISTRY_DB or runs/scientific_registry.db)")
    ap.add_argument("--offline-only", action="store_true", help="Run fast (<5s) offline serializer/VarLen fuzzer without a binary")
    ap.add_argument("--fuzz-trials", type=int, default=12, help="Number of randomized offline VarLen .fct1 trials")
    ap.add_argument("--db-path", type=Path, default=None, help="Optional equal.db override for live binary mode")
    ap.add_argument("--lua-root", type=Path, default=None, help="Optional Civ5 lua directory override for live binary mode")
    ap.add_argument("--timeout", type=int, default=600, help="Per-game timeout seconds in live mode")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="fc_verifier_offline_") as tmp_off:
        offline_res = run_offline_fct1_property_fuzzer(
            work_dir=Path(tmp_off),
            n_trials=int(args.fuzz_trials),
        )

    live_res: Optional[Dict[str, Any]] = None
    if not args.offline_only:
        if args.binary is None or args.checkpoint is None:
            ap.error("--binary and --checkpoint are required unless --offline-only is set")
        seeds_list = _parse_seeds_arg(args.seeds, args.seed_base)
        live_res = run_live_binary_verification(
            binary=args.binary,
            checkpoint=args.checkpoint,
            seeds=seeds_list,
            turns=int(args.turns),
            out_dir=args.out_dir,
            db_path=args.db_path,
            lua_root=args.lua_root,
            timeout_s=int(args.timeout),
        )

    all_failures = list(offline_res.get("failures", []))
    if live_res is not None:
        all_failures.extend(live_res.get("failures", []))

    report: Dict[str, Any] = {
        "mode": "offline" if args.offline_only else "live",
        "verdict": "PASS" if not all_failures else "FAIL",
        "wall_s": round(time.perf_counter() - t0, 2),
        "checkpoint": str(args.checkpoint) if args.checkpoint is not None else "",
        "engine_hash": str(live_res.get("engine_hash", "")) if live_res is not None else "",
        "offline": offline_res,
        "live": live_res,
        "failures": all_failures,
    }

    report_path = args.out_dir / "continuous_verifier_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    eff_registry_db = args.registry_db if args.registry_db is not None else fc_lab_memory.get_default_db_path()
    try:
        _record_verification_in_registry(report=report, registry_db=eff_registry_db)
    except Exception as exc:
        print(f"[continuous_verifier] warning: failed recording to {eff_registry_db}: {exc}", flush=True)

    print(
        f"[continuous_verifier] verdict={report['verdict']} mode={report['mode']} "
        f"wall_s={report['wall_s']} offline_decisions={offline_res['decisions_checked']} "
        f"failures={len(all_failures)} report={report_path}",
        flush=True,
    )
    if all_failures:
        for f in all_failures:
            print(f"  FAIL [{f['severity']}/{f['category']}] {f['title']}: {f['root_cause']}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
