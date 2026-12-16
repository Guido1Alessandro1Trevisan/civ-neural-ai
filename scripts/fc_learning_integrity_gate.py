#!/usr/bin/env python3
"""Permanent Learning Integrity & Mutation Gate (Gate 1) for Civ V Online RL.

Verifies the REAL production parsing, GAE, reward, and causal-retention codepaths
with zero mocked reimplementations and zero GPU requirement (target < 10s):

  1. VarLen `.fct1` End-to-End Space Signal Reachability (`L in {64,96,128,192}`,
     raw `.fct1` & `.fct1.gz`, `int16` `cand_ptr >= 128` overflow guard).
  2. Independent Reference GAE & Truncation Parity against
     `src/civ_ai/civ5/training/rl_methodology_fixes.py` (and `fc_real_bnw_rl.py`).
  3. Reward Dominance & Temporal Credit Assignment Audit (discounted return `G_0`
     at `gamma=0.9985`, capture-turn capital-loss timing, no double-counting,
     no post-capital-loss zombie T100/T200 survival milestones).
  4. Causal Tactical Retention Audit (`>= 99%` wartime unit-order retention,
     strictly causal filtering with zero future-outcome leakage).
  5. Optional Live Batch / Pre-Flight Health Validator (`--batch-summary <path>`).

Usage:
    python3 scripts/fc_learning_integrity_gate.py --json
    python3 scripts/fc_learning_integrity_gate.py --batch-summary path/to/summary.json --json
"""
from __future__ import annotations

import argparse
import gzip
import inspect
import json
import math
import struct
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent
for _p in (str(_THIS_DIR), str(_REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fc_build_preserve_bank as bm  # noqa: E402
import fc_eval  # noqa: E402
import fc_online_actor_worker as worker  # noqa: E402
import fc_online_rl as online_rl  # noqa: E402
from civ_ai.civ5.training import rl_methodology_fixes as rl_fix  # noqa: E402

try:
    import fc_real_bnw_rl as bnw_rl  # noqa: E402
except Exception:  # pragma: no cover - optional if torch absent
    bnw_rl = None  # type: ignore[assignment]


GATE_VERSION = "learning_integrity_gate_v1"
DEFAULT_GAMMA_TURN = 0.9985
DEFAULT_GAE_LAMBDA = 0.95
ACTIVE_WORLD_BUCKETS: Tuple[int, ...] = (64, 96, 128, 192)
FCT1_FLAG_VARLEN_WORLD = 1


# ============================================================================
# Synthetic Golden `.fct1` Binary Builder (1:1 C++ FCT1 Format)
# ============================================================================

def _pack_world_frame(
    *,
    w_epoch: int,
    turn: int,
    seat: int = 0,
    l_world: int = 64,
    is_varlen: bool = True,
    has_mp: bool = True,
    at_war: bool = False,
    enemy_unit_near: bool = False,
    city_damaged: bool = False,
    active_slots: Optional[Sequence[int]] = None,
) -> bytes:
    """Pack one canonical `FCT1_FRAME_WORLD` binary record for any active bucket `l_world`."""
    l_w = int(l_world)
    dw = bm.D_WORLD_IN
    type_id = np.zeros((l_w,), dtype=np.uint8)
    mask = np.zeros((l_w,), dtype=np.uint8)
    hex_qr = np.zeros((l_w, 2), dtype="<i2")
    rel_packed = np.zeros(((l_w * l_w + 3) // 4,), dtype=np.uint8)

    # Slot 0: TOK_EMP (type_id=0); Slot 1: TOK_OWN_CITY (type_id=3); Slot 2: TOK_ENEMY_UNIT (type_id=8)
    slots = sorted(set(active_slots if active_slots is not None else [0, 1, 2, min(l_w - 1, 5)]))
    for s in slots:
        if 0 <= s < l_w:
            mask[s] = 1
    type_id[0] = 0
    if l_w > 1:
        type_id[1] = 3  # TOK_OWN_CITY
    if l_w > 2 and enemy_unit_near:
        type_id[2] = 8  # TOK_ENEMY_UNIT

    active_idx = np.flatnonzero(mask)
    n_active = int(active_idx.size)
    feat_full = np.zeros((l_w, dw), dtype=np.float16)
    if at_war:
        feat_full[0, 15] = np.float16(0.25)  # EF_AT_WAR_COUNT / 4.0 > 0.05
    if l_w > 1:
        feat_full[1, 7] = np.float16(0.75 if city_damaged else 1.0)
        feat_full[1, 17] = np.float16(0.05 if city_damaged else 0.0)
    if l_w > 2 and enemy_unit_near:
        feat_full[2, 1] = np.float16(1.0)  # at_war
        feat_full[2, 2] = np.float16(1.0)  # is_combat
        feat_full[2, 7] = np.float16(0.12)  # 3 hexes away (0.12 * 25 = 3 <= 8)

    active_feat = feat_full[active_idx].astype("<f2", copy=False)
    parts: List[bytes] = [
        bm._FTYPE.pack(bm.FCT1_FRAME_WORLD),
        bm._WMETA.pack(
            int(w_epoch),
            int(turn),
            int(seat),
            66,  # map_w
            42,  # map_h
            1,   # wrap_x
            min(255, n_active),
            1 if has_mp else 0,
            l_w if is_varlen else 0,
        ),
        type_id.tobytes(),
        mask.tobytes(),
        hex_qr.tobytes(),
        rel_packed.tobytes(),
        active_feat.tobytes(),
    ]
    if has_mp:
        mem = np.zeros((bm.D_MEM,), dtype="<f2")
        plans = np.full((bm.N_PLANS,), 1.0 / float(bm.N_PLANS), dtype="<f2")
        parts.append(mem.tobytes())
        parts.append(plans.tobytes())
    return b"".join(parts)


def _pack_decision_frame(
    *,
    turn: int,
    w_epoch: int,
    sub_id: int,
    cand_verbs: Sequence[int],
    cand_ptrs: Sequence[int],
    cand_feats: np.ndarray,
    chosen_idx: int,
    seat: int = 0,
    is_varlen: bool = True,
    log_prob: float = -0.75,
    val_est: float = 0.25,
) -> bytes:
    """Pack one canonical `FCT1_FRAME_DECISION` binary record (`int16` `cand_ptr` if `is_varlen`)."""
    k = len(cand_verbs)
    assert len(cand_ptrs) == k
    assert cand_feats.shape == (k, bm.D_CAND_IN)
    act_feat = np.zeros((bm.D_ACT_IN,), dtype="<f2")
    cv = np.asarray(cand_verbs, dtype=np.uint8)
    cp = np.asarray(cand_ptrs, dtype="<i2" if is_varlen else np.int8)
    cr = np.zeros((k, 2), dtype="<i2")
    cf = np.asarray(cand_feats, dtype="<f2")
    return b"".join(
        [
            bm._FTYPE.pack(bm.FCT1_FRAME_DECISION),
            bm._DMETA.pack(
                int(turn),
                int(seat),
                int(sub_id),
                0,   # is_t
                0,   # orig
                int(k),
                int(w_epoch),
                10,  # act_q
                10,  # act_r
                int(chosen_idx),
                0,   # pad
                float(log_prob),
                float(val_est),
            ),
            act_feat.tobytes(),
            cv.tobytes(),
            cp.tobytes(),
            cr.tobytes(),
            cf.tobytes(),
        ]
    )


def _pack_outcome_frame(turn: int = 320, winner: int = 0) -> bytes:
    return bm._FTYPE.pack(bm.FCT1_FRAME_OUTCOME) + bm._OUTCOME.pack(int(turn), int(winner), 1, 0, 0, 0, 1.0)


def build_golden_space_funnel_fct1_bytes(l_world: int, *, is_varlen: bool = True) -> Tuple[bytes, List[int]]:
    """Build a synthetic golden `.fct1` binary with Rocketry -> Apollo -> SS-part build -> SS-part add."""
    flags = FCT1_FLAG_VARLEN_WORLD if is_varlen else 0
    hdr = bm._HDR.pack(
        bm.FCT1_MAGIC,
        bm.FCT1_VERSION,
        bm.D_WORLD_IN,
        bm.D_CAND_IN,
        bm.FCT1_DTYPE_FP16,
        flags,
    )
    # Use high cand_ptr >= 128 on L=192 to catch any int8 wraparound bug
    high_ptrs = [
        min(l_world - 1, 160) if l_world >= 192 else min(l_world - 1, 40),
        min(l_world - 1, 165) if l_world >= 192 else min(l_world - 1, 45),
        min(l_world - 1, 170) if l_world >= 192 else min(l_world - 1, 50),
    ]
    active_slots = [0, 1, 2, high_ptrs[0], high_ptrs[1], high_ptrs[2]]

    chunks: List[bytes] = [hdr]

    # T240: Rocketry unlocked -> Apollo Program offered & picked (sub_id=1, verb=6, feat[12]=1.0)
    chunks.append(_pack_world_frame(w_epoch=1, turn=240, l_world=l_world, is_varlen=is_varlen, active_slots=active_slots))
    cf_apollo = np.zeros((3, bm.D_CAND_IN), dtype=np.float16)
    cf_apollo[1, 12] = np.float16(1.0)
    chunks.append(
        _pack_decision_frame(
            turn=240,
            w_epoch=1,
            sub_id=1,
            cand_verbs=[1, 6, 2],
            cand_ptrs=[0, high_ptrs[0], 1],
            cand_feats=cf_apollo,
            chosen_idx=1,
            is_varlen=is_varlen,
        )
    )

    # T260: Apollo done -> SS part build offered & picked (sub_id=1, verb=4, feat[12]=1.0)
    chunks.append(_pack_world_frame(w_epoch=2, turn=260, l_world=l_world, is_varlen=is_varlen, active_slots=active_slots))
    cf_ss = np.zeros((3, bm.D_CAND_IN), dtype=np.float16)
    cf_ss[2, 12] = np.float16(1.0)
    chunks.append(
        _pack_decision_frame(
            turn=260,
            w_epoch=2,
            sub_id=1,
            cand_verbs=[1, 2, 4],
            cand_ptrs=[0, 1, high_ptrs[1]],
            cand_feats=cf_ss,
            chosen_idx=2,
            is_varlen=is_varlen,
        )
    )

    # T275: SS part add offered & picked (sub_id=14, verb=59, feat[0]=4.0, feat[2]=3.0, feat[12]=1.0)
    # Include distractor GP move (verb=57) and GP hurry wonder (verb=59, feat[0]=9.8) to verify exact filtering
    chunks.append(_pack_world_frame(w_epoch=3, turn=275, l_world=l_world, is_varlen=is_varlen, active_slots=active_slots))
    cf_add = np.zeros((3, bm.D_CAND_IN), dtype=np.float16)
    cf_add[0, 0], cf_add[0, 2], cf_add[0, 12] = np.float16(3.8), np.float16(2.8), np.float16(1.0)
    cf_add[1, 0], cf_add[1, 2], cf_add[1, 12] = np.float16(4.0), np.float16(3.0), np.float16(1.0)
    cf_add[2, 0], cf_add[2, 2], cf_add[2, 12] = np.float16(9.8), np.float16(4.0), np.float16(1.0)
    chunks.append(
        _pack_decision_frame(
            turn=275,
            w_epoch=3,
            sub_id=14,
            cand_verbs=[57, 59, 59],
            cand_ptrs=[1, high_ptrs[2], 2],
            cand_feats=cf_add,
            chosen_idx=1,
            is_varlen=is_varlen,
        )
    )

    chunks.append(_pack_outcome_frame(turn=290, winner=0))
    return b"".join(chunks), high_ptrs


# ============================================================================
# Check 1: VarLen `.fct1` End-to-End Space Signal Reachability
# ============================================================================

def check_varlen_fct1_space_signal() -> Dict[str, Any]:
    """Verify real `fc_eval.parse_fct1_space_funnel` and worker varlen parser across all buckets."""
    import fc_depth_expansion as depth

    reasons: List[str] = []
    bucket_metrics: Dict[str, Any] = {}

    with tempfile.TemporaryDirectory(prefix="fc_gate1_varlen_") as tmpdir:
        tmp = Path(tmpdir)
        for l_world in ACTIVE_WORLD_BUCKETS:
            payload, expected_high_ptrs = build_golden_space_funnel_fct1_bytes(l_world, is_varlen=True)
            from civ_ai.civ5.training.fct1_stream_reader import cpp_fct1_to_rl_trajectory
            for compact in (False, True):
                # The golden fixture has synthetic origins. Check the standalone
                # converter independently of the online worker parser.
                traj = cpp_fct1_to_rl_trajectory(payload, compact_world=compact, include_teacher=True)
                table = traj["world_table"] if compact else traj
                ptrs = traj["cand_ptr"][np.arange(3), traj["action_idx"]].tolist()
                if table["world_feat"].shape[1] != l_world or ptrs != expected_high_ptrs:
                    reasons.append(f"L{l_world}: RL trajectory mismatch compact={compact} ptrs={ptrs}")
            # Losing even one frame must not promote the surviving prefix to a terminal episode.
            damaged = tmp / "damaged.fct1"
            for cut in (1, bm._OUTCOME.size + 4, bm._OUTCOME.size + 5):
                damaged.write_bytes(payload[:-cut])
                if worker.parse_fct1_with_returns(
                    damaged, {290: 1.0}, seed=1, rng=np.random.default_rng(0), require_outcome=True
                ):
                    reasons.append(f"L{l_world}: accepted truncated FCT1 (-{cut} bytes)")
            raw_path = tmp / f"golden_L{l_world}.fct1"
            gz_path = tmp / f"golden_L{l_world}.fct1.gz"
            raw_path.write_bytes(payload)
            with gzip.open(gz_path, "wb", compresslevel=1) as fh:
                fh.write(payload)

            for fmt_label, fpath in (("raw", raw_path), ("gz", gz_path)):
                key = f"L{l_world}_{fmt_label}"
                try:
                    batches = depth._load_real_state_batches([fpath], max_samples_per_file=3)
                    if [b["world_feat"].shape[1] for b in batches] != [l_world] * 3:
                        reasons.append(f"{key}: depth parity lost native decisions or world slots")
                except ValueError as exc:
                    reasons.append(f"{key}: depth parity rejected native FCT1: {exc}")
                funnel = fc_eval.parse_fct1_space_funnel(fpath, seat=0)
                bucket_metrics[key] = dict(funnel)
                if funnel.get("rocketry_turn") != 240:
                    reasons.append(f"{key}: rocketry_turn={funnel.get('rocketry_turn')} != 240")
                if int(funnel.get("apollo_offered", 0) or 0) <= 0:
                    reasons.append(f"{key}: apollo_offered={funnel.get('apollo_offered')} <= 0")
                if int(funnel.get("apollo_picked", 0) or 0) <= 0:
                    reasons.append(f"{key}: apollo_picked={funnel.get('apollo_picked')} <= 0")
                if funnel.get("apollo_done_turn") != 260:
                    reasons.append(f"{key}: apollo_done_turn={funnel.get('apollo_done_turn')} != 260")
                if int(funnel.get("ss_parts_offered", 0) or 0) <= 0:
                    reasons.append(f"{key}: ss_parts_offered={funnel.get('ss_parts_offered')} <= 0")
                if int(funnel.get("ss_parts_picked", 0) or 0) <= 0:
                    reasons.append(f"{key}: ss_parts_picked={funnel.get('ss_parts_picked')} <= 0")
                if int(funnel.get("ss_add_offered", 0) or 0) <= 0:
                    reasons.append(f"{key}: ss_add_offered={funnel.get('ss_add_offered')} <= 0")
                if int(funnel.get("ss_parts_added", 0) or 0) <= 0:
                    reasons.append(f"{key}: ss_parts_added={funnel.get('ss_parts_added')} <= 0")

                # Verify worker varlen parser preserves world_len and int16 cand_ptr >= 128 on L=192
                recs = worker.parse_fct1_with_returns(
                    fpath,
                    {240: 1.0, 260: 1.5, 275: 2.0},
                    seed=777,
                    unit_order_keep_prob=1.0,
                    micro_keep_prob=1.0,
                    rng=np.random.default_rng(0),
                )
                if len(recs) != 3:
                    reasons.append(f"{key}: worker.parse_fct1_with_returns returned {len(recs)} records (expected 3)")
                    continue
                chosen_ptrs = [int(r["cand_ptr"][int(r["chosen_idx"])]) for r in recs]
                world_lens = [int(r["w"].get("world_len", -1)) for r in recs]
                bucket_metrics[key]["worker_world_lens"] = world_lens
                bucket_metrics[key]["worker_chosen_ptrs"] = chosen_ptrs
                if world_lens != [l_world, l_world, l_world]:
                    reasons.append(f"{key}: worker world_lens={world_lens} != {[l_world]*3}")
                if chosen_ptrs != expected_high_ptrs:
                    reasons.append(
                        f"{key}: cand_ptr mismatch got={chosen_ptrs} expected={expected_high_ptrs} (int8 overflow?)"
                    )
                if l_world >= 192 and any(p < 128 for p in chosen_ptrs):
                    reasons.append(f"{key}: int8 overflow detected on L=192 cand_ptr={chosen_ptrs}")

    return {
        "ok": len(reasons) == 0,
        "reasons": reasons,
        "metrics": bucket_metrics,
    }


# ============================================================================
# Check 2: Independent Reference GAE & Truncation Parity
# ============================================================================

def reference_turn_gae(
    rewards: Sequence[float],
    values: Sequence[float],
    terminated: Sequence[bool],
    episode_end: Sequence[bool],
    next_values: Sequence[float],
    *,
    gamma: float = DEFAULT_GAMMA_TURN,
    lam: float = DEFAULT_GAE_LAMBDA,
) -> Tuple[np.ndarray, np.ndarray]:
    """Clean, independent textbook GAE(lambda) reference implementation in FP64.

    Mathematical definition:
      delta_t = r_t + gamma * V(s_{t+1}) * (1 - terminated_t) - V(s_t)
      A_t     = delta_t + gamma * lam * (1 - terminated_t) * (1 - episode_end_t) * A_{t+1}
      R_t     = A_t + V(s_t)

    Crucially, at a TRUNCATED boundary (`episode_end_t=True, terminated_t=False`):
      - `V(s_{t+1})` IS bootstrapped (`1 - terminated_t == 1`), NEVER zeroed!
      - The eligibility trace `A_{t+1}` IS reset (`1 - episode_end_t == 0`), so zero
        credit leaks across episodes.
    """
    n = len(rewards)
    r = np.asarray(rewards, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    term = np.asarray(terminated, dtype=np.bool_)
    ep_end = np.asarray(episode_end, dtype=np.bool_)
    v_next = np.asarray(next_values, dtype=np.float64)

    adv = np.zeros((n,), dtype=np.float64)
    running = 0.0
    for t in range(n - 1, -1, -1):
        not_term = 0.0 if bool(term[t]) else 1.0
        not_end = 0.0 if bool(ep_end[t]) else 1.0
        delta = r[t] + float(gamma) * v_next[t] * not_term - v[t]
        running = delta + float(gamma) * float(lam) * not_term * not_end * running
        adv[t] = running
    ret = adv + v
    return adv, ret


def check_reference_gae_truncation_parity() -> Dict[str, Any]:
    """Compare production GAE against independent textbook reference on terminals & truncations."""
    reasons: List[str] = []
    gamma = DEFAULT_GAMMA_TURN
    lam = DEFAULT_GAE_LAMBDA

    # Multi-episode trajectory:
    # Ep 10 (idx 0..3): TRUE terminal at idx 3 (dummy next_value=0.90 MUST be zeroed)
    # Ep 20 (idx 4..7): TRUNCATED boundary at idx 7 (next_value=1.35 MUST be bootstrapped, NO Ep 30 leakage!)
    # Ep 30 (idx 8..11): High-reward terminal episode to catch any cross-episode leakage
    rewards = np.array(
        [0.02, -0.05, 0.04, 2.22,   0.01, 0.03, -0.02, 0.05,   10.0, 20.0, 30.0, 40.0],
        dtype=np.float64,
    )
    values = np.array(
        [0.40, 0.45, 0.55, 1.10,    0.60, 0.70, 0.75, 0.85,    5.0, 12.0, 22.0, 35.0],
        dtype=np.float64,
    )
    terminated = np.array(
        [False, False, False, True,  False, False, False, False, False, False, False, True],
        dtype=np.bool_,
    )
    episode_ids = np.array(
        [10, 10, 10, 10,             20, 20, 20, 20,            30, 30, 30, 30],
        dtype=np.int64,
    )
    episode_end = np.array(
        [False, False, False, True,  False, False, False, True, False, False, False, True],
        dtype=np.bool_,
    )
    next_values = np.array(
        [0.45, 0.55, 1.10, 0.90,     0.70, 0.75, 0.85, 1.35,    12.0, 22.0, 35.0, 99.0],
        dtype=np.float64,
    )

    ref_adv, ref_ret = reference_turn_gae(
        rewards, values, terminated, episode_end, next_values, gamma=gamma, lam=lam
    )
    prod_adv, prod_ret = rl_fix.compute_turn_gae(
        rewards,
        values,
        terminated,
        gamma=gamma,
        lam=lam,
        normalize=False,
        next_values=next_values,
        episode_ids=episode_ids,
    )
    prod_adv_np = np.asarray(prod_adv, dtype=np.float64)
    prod_ret_np = np.asarray(prod_ret, dtype=np.float64)

    max_adv_diff = float(np.max(np.abs(prod_adv_np - ref_adv)))
    max_ret_diff = float(np.max(np.abs(prod_ret_np - ref_ret)))
    if max_adv_diff >= 1e-5:
        reasons.append(f"compute_turn_gae advantage mismatch vs textbook reference: max_abs_diff={max_adv_diff:.3e} >= 1e-5")
    if max_ret_diff >= 1e-5:
        reasons.append(f"compute_turn_gae return mismatch vs textbook reference: max_abs_diff={max_ret_diff:.3e} >= 1e-5")

    # Explicit check on truncated alive boundary row idx 7: MUST bootstrap gamma * 1.35 (not zero it!)
    expected_trunc_adv = float(rewards[7] + gamma * next_values[7] - values[7])
    trunc_err = abs(float(prod_adv_np[7]) - expected_trunc_adv)
    if trunc_err >= 1e-5:
        reasons.append(
            f"truncated alive row idx=7 failed bootstrap check: got={prod_adv_np[7]:.6f} "
            f"expected={expected_trunc_adv:.6f} (forced done=True zeroing V_next?)"
        )

    # Zero cross-episode leakage check: perturb Ep 30 rewards by +1000.0; Ep 10 & Ep 20 must be untouched!
    rewards_pert = rewards.copy()
    rewards_pert[8:] += 1000.0
    pert_adv, pert_ret = rl_fix.compute_turn_gae(
        rewards_pert,
        values,
        terminated,
        gamma=gamma,
        lam=lam,
        normalize=False,
        next_values=next_values,
        episode_ids=episode_ids,
    )
    leak_adv = float(np.max(np.abs(np.asarray(pert_adv, dtype=np.float64)[:8] - prod_adv_np[:8])))
    leak_ret = float(np.max(np.abs(np.asarray(pert_ret, dtype=np.float64)[:8] - prod_ret_np[:8])))
    if leak_adv > 1e-12 or leak_ret > 1e-12:
        reasons.append(f"cross-episode GAE leakage detected: adv_leak={leak_adv:.3e}, ret_leak={leak_ret:.3e}")

    # Decision-level multi-decision-per-turn aggregation parity (2 terminal episodes + 1 truncated
    # 40T-scenario-style episode where done=False on final turn -> MUST bootstrap V(s_{T_end})!, Bug #38)
    dec_ep = np.array([1, 1, 1, 1, 1,   2, 2, 2, 2,   3, 3, 3, 3], dtype=np.int64)
    dec_turn = np.array([10, 10, 11, 11, 12,   5, 5, 6, 6,   100, 100, 101, 101], dtype=np.int64)
    dec_rew = np.array(
        [0.05, 0.05, -0.02, 0.00, 1.50,   0.01, 0.02, 0.00, -0.40,   0.00, 0.00, 0.00, 0.00],
        dtype=np.float64,
    )
    dec_val = np.array(
        [0.30, 0.31, 0.40, 0.42, 0.80,   0.20, 0.25, 0.15, 0.10,   0.45, 0.48, 0.50, 0.55],
        dtype=np.float64,
    )
    dec_done = np.array(
        [False, False, False, False, True,   False, False, False, True,   False, False, False, False],
        dtype=np.bool_,
    )

    dec_adv, dec_ret = rl_fix.compute_decision_level_turn_gae(
        dec_rew, dec_val, dec_turn, dec_done,
        episode_ids=dec_ep, gamma=gamma, lam=lam, normalize=False, value_agg="first",
    )
    # Expected turn buckets: Ep1 T10(r=0.10,v=0.30), T11(r=-0.02,v=0.40), T12(r=1.50,v=0.80,done=T)
    #                        Ep2 T5(r=0.03,v=0.20), T6(r=-0.40,v=0.15,done=T)
    #                        Ep3 T100(r=0.0,v=0.45), T101(r=0.0,v=0.50,done=F -> v_next=0.55!)
    b_r = [0.10, -0.02, 1.50, 0.03, -0.40, 0.0, 0.0]
    b_v = [0.30, 0.40, 0.80, 0.20, 0.15, 0.45, 0.50]
    b_term = [False, False, True, False, True, False, False]
    b_end = [False, False, True, False, True, False, True]
    b_vnext = [0.40, 0.80, 0.0, 0.15, 0.0, 0.50, 0.55]
    b_ref_adv, b_ref_ret = reference_turn_gae(b_r, b_v, b_term, b_end, b_vnext, gamma=gamma, lam=lam)
    b_idx = np.array([0, 0, 1, 1, 2, 3, 3, 4, 4, 5, 5, 6, 6], dtype=np.int64)
    dec_adv_diff = float(np.max(np.abs(np.asarray(dec_adv, dtype=np.float64) - b_ref_adv[b_idx])))
    dec_ret_diff = float(np.max(np.abs(np.asarray(dec_ret, dtype=np.float64) - b_ref_ret[b_idx])))
    if dec_adv_diff >= 1e-5 or dec_ret_diff >= 1e-5:
        reasons.append(
            f"compute_decision_level_turn_gae mismatch: adv_diff={dec_adv_diff:.3e}, ret_diff={dec_ret_diff:.3e}"
        )

    # Also verify fc_real_bnw_rl.compute_turn_gae parity when exposed
    bnw_parity_diff: Optional[float] = None
    if bnw_rl is not None and hasattr(bnw_rl, "compute_turn_gae"):
        bnw_adv, _ = bnw_rl.compute_turn_gae(
            rewards,
            values,
            terminated,
            gamma=gamma,
            lam=lam,
            normalize=False,
            next_values=next_values,
            episode_ids=episode_ids,
        )
        bnw_parity_diff = float(np.max(np.abs(np.asarray(bnw_adv, dtype=np.float64) - ref_adv)))
        if bnw_parity_diff >= 1e-5:
            reasons.append(f"fc_real_bnw_rl.compute_turn_gae mismatch: max_abs_diff={bnw_parity_diff:.3e} >= 1e-5")

    # Verify fc_online_rl.merge_and_validate_npz_shards never splits an episode or forges mid-game done=True
    group_cut_ok: Optional[bool] = None
    shard_cut_ok: Optional[bool] = None
    shard_false_terminals = 0
    if hasattr(online_rl, "merge_and_validate_npz_shards"):
        with tempfile.TemporaryDirectory(prefix="fc_gate1_merge_") as tmpdir:
            tmp = Path(tmpdir)
            shard_p = tmp / "shard0.npz"
            out_p = tmp / "merged.npz"
            # Ep 101: 10 turns (0..9, done at 9); Ep 102: 10 turns (0..9, done at 9); cap at 15 (mid-Ep 102)
            ep_arr = np.array([101] * 10 + [102] * 10, dtype=np.int64)
            turn_arr = np.array(list(range(10)) + list(range(10)), dtype=np.int16)
            done_arr = np.array([False] * 9 + [True] + [False] * 9 + [True], dtype=np.bool_)
            dec_arr = np.arange(20, dtype=np.int64)
            sub_arr = np.full((20,), 11, dtype=np.uint8)
            np.savez(
                shard_p,
                episode_id=ep_arr,
                turn=turn_arr,
                done=done_arr,
                decision_id=dec_arr,
                sub_id=sub_arr,
                turn_reward=np.zeros((20,), dtype=np.float32),
                returns=np.zeros((20,), dtype=np.float32),
            )
            m_meta = online_rl.merge_and_validate_npz_shards(
                [shard_p], out_p, observed_cp_leak=0, max_decisions=15
            )
            with np.load(out_p, allow_pickle=False) as zm:
                m_ep = np.asarray(zm["episode_id"])
                m_done = np.asarray(zm["done"], dtype=np.bool_)
                m_turn = np.asarray(zm["turn"])
            # Any row with turn < 9 having done=True is a forged mid-game terminal!
            shard_false_terminals = int(np.sum(m_done & (m_turn < 9)))
            trunc_flag = bool(m_meta.get("truncated_last_episode", False))
            shard_cut_ok = (len(m_ep) == 10) and (not trunc_flag) and (shard_false_terminals == 0)
            if not shard_cut_ok:
                reasons.append(
                    f"merge_and_validate_npz_shards mid-episode truncation regression: "
                    f"retained={len(m_ep)} (expected 10), truncated_last_episode={trunc_flag}, "
                    f"false_terminals={shard_false_terminals}"
                )

            # A difficulty quota can split a held K=8 group without splitting
            # any episode. The final three slots must remain unused.
            np.savez(shard_p, episode_id=np.arange(24), decision_id=np.arange(24),
                     seed=np.repeat([10, 11, 12], 8), diff_id=np.repeat([4, 0, 0], 8),
                     done=np.ones(24, dtype=bool))
            online_rl.merge_and_validate_npz_shards(
                [shard_p], out_p, max_decisions=19, hold_complete_crn_groups=True,
                max_diff_row_shares={0: .60}, min_diff_row_shares={0: .25},
            )
            with np.load(out_p, allow_pickle=False) as zm:
                group_cut_ok = np.array_equal(zm["episode_id"], np.arange(16))
            if not group_cut_ok:
                reasons.append("Difficulty quota split or displaced a held CRN group")

    return {
        "ok": len(reasons) == 0,
        "reasons": reasons,
        "metrics": {
            "max_adv_diff": max_adv_diff,
            "max_ret_diff": max_ret_diff,
            "trunc_row_err": trunc_err,
            "cross_ep_leak_adv": leak_adv,
            "cross_ep_leak_ret": leak_ret,
            "decision_level_adv_diff": dec_adv_diff,
            "decision_level_ret_diff": dec_ret_diff,
            "bnw_rl_parity_diff": bnw_parity_diff,
            "shard_episode_boundary_cut_ok": shard_cut_ok,
            "shard_crn_group_cut_ok": group_cut_ok,
            "shard_false_terminals": shard_false_terminals,
        },
    }


# ============================================================================
# Check 3: Reward Dominance & Temporal Credit Assignment Audit
# ============================================================================

def _call_turn_rewards_compat(
    turns: Sequence[int],
    r_tot: float,
    *,
    seat_rows: Optional[Mapping[int, Mapping[str, Any]]] = None,
    events_csv: Optional[Path] = None,
    cap_loss_turn: Optional[int] = None,
    space_tech_turns: Optional[Mapping[str, Any]] = None,
    combat_kd_by_turn: Optional[Mapping[int, int]] = None,
    apollo_done_turn: Optional[int] = None,
    ss_part_added_turns: Optional[Sequence[int]] = None,
    official_win: Optional[bool] = None,
    reward_v6_event: Optional[bool] = None,
    gamma_turn: float = DEFAULT_GAMMA_TURN,
    diag_out: Optional[Dict[str, Any]] = None,
) -> Dict[int, float]:
    """Call production `worker.compute_causal_deity_v4_turn_rewards` adapting cleanly to supported kwargs."""
    fn = worker.compute_causal_deity_v4_turn_rewards
    sig = inspect.signature(fn)
    params = sig.parameters
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    kwargs: Dict[str, Any] = {}
    if seat_rows is not None and ("seat_rows" in params or has_var_kw):
        kwargs["seat_rows"] = seat_rows
    if events_csv is not None and ("events_csv" in params or has_var_kw):
        kwargs["events_csv"] = events_csv
    if cap_loss_turn is not None and ("cap_loss_turn" in params or has_var_kw):
        kwargs["cap_loss_turn"] = cap_loss_turn
    if space_tech_turns is not None and ("space_tech_turns" in params or has_var_kw):
        kwargs["space_tech_turns"] = space_tech_turns
    if combat_kd_by_turn is not None and ("combat_kd_by_turn" in params or has_var_kw):
        kwargs["combat_kd_by_turn"] = combat_kd_by_turn
    if apollo_done_turn is not None and ("apollo_done_turn" in params or has_var_kw):
        kwargs["apollo_done_turn"] = apollo_done_turn
    if ss_part_added_turns is not None and ("ss_part_added_turns" in params or has_var_kw):
        kwargs["ss_part_added_turns"] = ss_part_added_turns
    if official_win is not None and ("official_win" in params or has_var_kw):
        kwargs["official_win"] = official_win
    if reward_v6_event is not None and ("reward_v6_event" in params or has_var_kw):
        kwargs["reward_v6_event"] = reward_v6_event
    if "gamma_turn" in params or has_var_kw:
        kwargs["gamma_turn"] = gamma_turn
    if diag_out is not None and ("diag_out" in params or has_var_kw):
        kwargs["diag_out"] = diag_out
    return fn(turns, r_tot, **kwargs)


def build_apollo_zero_aluminum_fct1_bytes(l_world: int = 64) -> bytes:
    """Build a synthetic varlen `.fct1` where Apollo is offered & picked, with `ss_parts_offered == 0` (0 Aluminum)."""
    hdr = bm._HDR.pack(
        bm.FCT1_MAGIC,
        bm.FCT1_VERSION,
        bm.D_WORLD_IN,
        bm.D_CAND_IN,
        bm.FCT1_DTYPE_FP16,
        FCT1_FLAG_VARLEN_WORLD,
    )
    chunks: List[bytes] = [hdr]
    chunks.append(_pack_world_frame(w_epoch=1, turn=240, l_world=l_world, is_varlen=True))
    cf_apollo = np.zeros((3, bm.D_CAND_IN), dtype=np.float16)
    cf_apollo[1, 12] = np.float16(1.0)
    chunks.append(
        _pack_decision_frame(
            turn=240,
            w_epoch=1,
            sub_id=1,
            cand_verbs=[1, 6, 2],
            cand_ptrs=[0, 1, 2],
            cand_feats=cf_apollo,
            chosen_idx=1,
            is_varlen=True,
        )
    )
    chunks.append(_pack_outcome_frame(turn=280, winner=1))
    return b"".join(chunks)


def _has_r6_support() -> bool:
    return hasattr(worker, "_is_reward_v6_event_enabled") or ("v26_space_conv_r6" in getattr(worker, "VALID_ENGINE_PROFILES", ()))


def _make_synthetic_seat_rows(
    end_turn: int,
    *,
    peak_sci: float = 300.0,
    cap_loss_turn: Optional[int] = None,
    cities_start: int = 1,
    cities_peak: int = 5,
) -> Dict[int, Dict[str, Any]]:
    rows: Dict[int, Dict[str, Any]] = {}
    for t in range(0, end_turn + 1):
        frac = min(1.0, float(t) / max(1.0, float(end_turn)))
        if cap_loss_turn is not None and t >= cap_loss_turn:
            cities = max(1, cities_peak - 2) if t == cap_loss_turn else max(1, cities_peak - 2)
            alive = 1
            sci = peak_sci * 0.25
        else:
            cities = min(cities_peak, cities_start + (t // 25))
            alive = 1
            sci = peak_sci * (frac ** 1.2)
        rows[t] = {
            "turn": t,
            "player": 0,
            "alive": alive,
            "cities": cities,
            "population": int(4 + 80 * frac),
            "science": round(sci, 2),
            "production": round(10.0 + 180.0 * frac, 2),
            "techs": int(1 + 65 * frac),
            "workers": min(5, 1 + t // 30),
            "military_might": round(30.0 + 200.0 * frac, 1),
            "gold": 250.0,
            "gold_per_turn": 20.0,
            "happiness": 8.0,
        }
    return rows


def _discounted_return_g0(turn_r: Mapping[int, float], turns: Sequence[int], gamma: float = DEFAULT_GAMMA_TURN) -> float:
    arr = np.array([float(turn_r[t]) for t in turns], dtype=np.float64)
    g_arr = worker.compute_discounted_turn_returns(arr, gamma=float(gamma))
    return float(g_arr[0]) if g_arr.size > 0 else 0.0


def _check_r6_terminal_credit(reasons: List[str]) -> None:
    """Stress simultaneous penalties, capture timing and partial trajectories."""
    fn = worker.compute_causal_deity_v4_turn_rewards
    for value in (-0.5, 1.25):
        for apollo, expected in ((None, 0.0), (170, 0.04), (171, 0.0)):
            tr = fn([170], value, reward_v6_event=True, truncated=True,
                    cap_loss_turn=171, apollo_done_turn=apollo)
            if abs(tr[170] - expected) > 1e-8:
                reasons.append(f"singleton truncation paid {tr[170]} instead of {expected}")

    capture = dict(reward_v6_event=True, end_turn=290, cap_loss_turn=240, official_win=False)
    paid = worker.compute_deity_v4_monotone_episode_reward_components(dict(
        capture, apollo_done_turn=200, ss_parts_added=2, ss_part_added_turns=[220, 240]))
    if abs(paid["space_shaping"] - (0.04 + 0.05 + 0.0125)) > 1e-8:
        reasons.append("pre-capture Space credit reversed or post-capture credit inflated")

    returns = []
    turns = list(range(321))
    for win in (True, False):
        cap = 125 if win else None
        rows = _make_synthetic_seat_rows(320, peak_sci=300 if win else 1100,
                                         cities_peak=4 if win else 7, cap_loss_turn=cap)
        for t, row in rows.items():
            row.update(military_units=6, improved_plots=min(40, t // 4))
            if win and 75 <= t < 275:
                row.update(gold=0, gold_per_turn=-2, happiness=-2 if t < 175 else 1)
        events = dict(reward_v6_event=True, official_win=win, cap_loss_turn=cap,
                      combat_kd_by_turn={t: -1 if win else 1 for t in range(90, 170, 2)})
        if not win:
            events.update(apollo_done_turn=210, space_tech_turns={
                name: 180 + 15 * i for i, (name, _, _) in enumerate(worker.R6_SPACE_TECH_SPECS)})
        parts = [] if win else [245, 250, 255, 260, 265]
        game = dict(events, non_time_win=win, end_turn=320, ss_parts_added=len(parts),
                    snapshots={f"t{t}": fc_eval._row_to_snapshot(rows[t]) for t in worker.R6_MILESTONE_TURNS},
                    cities_captured=0 if win else 3, cities_lost=2 * win,
                    bankrupt_turns=200 * win, unhappy_turns=100 * win)
        total = worker.compute_deity_v4_monotone_episode_reward(game)
        diag = {}
        rewards = fn(turns, total, seat_rows=rows, ss_part_added_turns=parts, diag_out=diag, **events)
        if abs(sum(rewards.values()) - total - diag.get("outcome_adjustment", 0.0)) > 1e-6:
            reasons.append("unaccounted terminal reward adjustment")
        returns.append(sum(DEFAULT_GAMMA_TURN ** t * rewards[t] for t in turns))
    if not returns[0] > returns[1]:
        reasons.append(f"stressed T320 win dominated by loss: {returns}")


def check_reward_dominance_and_credit_assignment() -> Dict[str, Any]:
    """Audit discounted win dominance, capture-turn capital-loss placement, and zombie milestone gating."""
    reasons: List[str] = []
    r6_active = _has_r6_support()
    gamma = DEFAULT_GAMMA_TURN

    if r6_active:
        _check_r6_terminal_credit(reasons)

    # --- 3a: Winning T320 trajectory vs rich 300-sci, 330-turn losing trajectory ---
    win_game: Dict[str, Any] = {
        "end_turn": 320,
        "cap_lost": False,
        "cap_loss_turn": None,
        "term_alive": True,
        "alive_t50": True,
        "alive_t100": True,
        "alive_t150": True,
        "alive_t200": True,
        "snapshots": {
            "t50": {"military_units": 5, "cities": 3},
            "t100": {"military_units": 7, "workers": 3, "cities": 4},
            "t150": {"turn": 150, "alive": True, "wonders": 1},
            "t200": {"sci": 220.0, "wonders": 1},
        },
        "t200_sci": 220.0,
        "cities_captured": 0,
        "cities_lost": 0,
        "apollo_done_turn": 265,
        "ss_parts_picked": 6,
        "ss_parts_added": 6,
        "bankrupt_turns": 0,
        "unhappy_turns": 0,
        "official_win": True,
        "non_time_win": True,
        "reward_v5_surv": True,
        "reward_v6_event": r6_active,
    }
    rich_loss_game: Dict[str, Any] = {
        "end_turn": 330,
        "cap_lost": False,
        "cap_loss_turn": None,
        "term_alive": True,
        "alive_t50": True,
        "alive_t100": True,
        "alive_t150": True,
        "alive_t200": True,
        "snapshots": {
            "t50": {"military_units": 6, "cities": 4},
            "t100": {"military_units": 12, "workers": 4, "cities": 5},
            "t150": {"turn": 150, "alive": True, "wonders": 2},
            "t200": {"sci": 300.0, "wonders": 2},
        },
        "t200_sci": 300.0,
        "cities_captured": 3,
        "cities_lost": 0,
        "apollo_done_turn": 245,
        "ss_parts_picked": 5,
        "ss_parts_added": 5,
        "bankrupt_turns": 0,
        "unhappy_turns": 0,
        "official_win": False,
        "non_time_win": False,
        "reward_v5_surv": True,
        "reward_v6_event": r6_active,
    }

    r_tot_win = float(worker.compute_deity_v4_monotone_episode_reward(win_game))
    r_tot_loss = float(worker.compute_deity_v4_monotone_episode_reward(rich_loss_game))
    win_turns = list(range(0, 321))
    loss_turns = list(range(0, 331))
    win_rows = _make_synthetic_seat_rows(320, peak_sci=220.0, cities_peak=4)
    loss_rows = _make_synthetic_seat_rows(330, peak_sci=300.0, cities_peak=6)

    tr_win = _call_turn_rewards_compat(
        win_turns, r_tot_win, seat_rows=win_rows, reward_v6_event=r6_active, gamma_turn=gamma
    )
    tr_loss = _call_turn_rewards_compat(
        loss_turns, r_tot_loss, seat_rows=loss_rows, reward_v6_event=r6_active, gamma_turn=gamma
    )
    g0_win = _discounted_return_g0(tr_win, win_turns, gamma=gamma)
    g0_loss = _discounted_return_g0(tr_loss, loss_turns, gamma=gamma)

    if not (g0_win > g0_loss):
        reasons.append(
            f"discounted win dominance violated (gamma={gamma}): "
            f"G0(T320 win)={g0_win:.4f} <= G0(300-sci T330 loss)={g0_loss:.4f} "
            f"(r_tot_win={r_tot_win:.4f}, r_tot_loss={r_tot_loss:.4f})"
        )
    if abs(sum(tr_win.values()) - r_tot_win) > 1e-6:
        reasons.append(f"win turn reward sum mismatch: sum={sum(tr_win.values()):.6f} != r_tot={r_tot_win:.6f}")
    if abs(sum(tr_loss.values()) - r_tot_loss) > 1e-6:
        reasons.append(f"loss turn reward sum mismatch: sum={sum(tr_loss.values()):.6f} != r_tot={r_tot_loss:.6f}")

    # --- 3b: Capital-loss penalty lands on capture turn (<= 1 turn of T90), zero double-counting ---
    cap_turn = 90
    cap_end = 260
    cap_turns = list(range(0, cap_end + 1))
    cap_rows = _make_synthetic_seat_rows(cap_end, peak_sci=180.0, cap_loss_turn=cap_turn, cities_peak=4)
    # Ensure exact single-city drop at T90 (capital itself) and steady cities after
    for t in cap_turns:
        cap_rows[t]["cities"] = 3 if t < cap_turn else 2
        cap_rows[t]["science"] = 40.0
        cap_rows[t]["production"] = 30.0
        cap_rows[t]["population"] = 20
        cap_rows[t]["techs"] = 15
        cap_rows[t]["workers"] = 2
        cap_rows[t]["military_might"] = 60.0

    cap_game: Dict[str, Any] = {
        "end_turn": cap_end,
        "cap_lost": True,
        "cap_loss_turn": cap_turn,
        "term_alive": False,
        "alive_t50": True,
        "alive_t100": True,   # intentionally set True as if secondary city survived
        "alive_t150": True,
        "alive_t200": True,
        "t200_sci": 120.0,
        "cities_lost": 1,
        "bankrupt_turns": 0,
        "unhappy_turns": 0,
        "official_win": False,
        "non_time_win": False,
        "reward_v5_surv": True,
        "reward_v6_event": r6_active,
    }
    r_tot_cap = float(worker.compute_deity_v4_monotone_episode_reward(cap_game))
    cap_diag: Dict[str, Any] = {}
    tr_cap = _call_turn_rewards_compat(
        cap_turns,
        r_tot_cap,
        seat_rows=cap_rows,
        cap_loss_turn=cap_turn,
        reward_v6_event=r6_active,
        gamma_turn=gamma,
        diag_out=cap_diag,
    )
    cap_sum = float(sum(tr_cap.values()))
    cap_sum_err = abs(cap_sum - r_tot_cap)
    if cap_sum_err > 1e-6:
        reasons.append(f"capital-loss reward double-counting/conservation error: sum={cap_sum:.6f} vs r_tot={r_tot_cap:.6f}")

    min_cap_r_turn = min(tr_cap.keys(), key=lambda t: tr_cap[t])
    min_cap_r_val = float(tr_cap[min_cap_r_turn])
    cap_t_reward = float(tr_cap[cap_turn])
    end_t_reward = float(tr_cap[cap_end])
    if r6_active:
        expected_cap_pen = -0.30 * float(getattr(worker, "R6_CAP_LOSS_PEN_RAW", 1.20))
        if abs(min_cap_r_turn - cap_turn) > 1:
            reasons.append(
                f"R6 capital-loss penalty landed on turn {min_cap_r_turn} (r={min_cap_r_val:.4f}), "
                f"expected within <=1 turn of capture turn {cap_turn} (r[{cap_turn}]={cap_t_reward:.4f}, "
                f"r[{cap_end}]={end_t_reward:.4f})"
            )
        if cap_t_reward > expected_cap_pen * 0.75:
            reasons.append(
                f"R6 capital-loss impulse missing at capture turn {cap_turn}: "
                f"r[{cap_turn}]={cap_t_reward:.4f} (expected <= {expected_cap_pen * 0.75:.4f})"
            )
        if end_t_reward <= expected_cap_pen * 0.75:
            reasons.append(
                f"R6 capital-loss penalty dumped onto end_turn {cap_end}: r[{cap_end}]={end_t_reward:.4f}"
            )

    # --- 3c: Post-capital-loss turns must NOT receive zombie T100/T200 survival milestones under R6 ---
    zombie_diff = 0.0
    post_cap_surv_leak = 0.0
    if r6_active:
        base_dead_t80: Dict[str, Any] = {
            "end_turn": 260,
            "cap_lost": True,
            "cap_loss_turn": 80,
            "term_alive": False,
            "alive_t50": True,
            "alive_t100": False,
            "alive_t150": False,
            "alive_t200": False,
            "snapshots": {
                "t50": {"military_units": 4, "cities": 2},
                "t100": {"military_units": 0, "workers": 0, "cities": 0},
                "t150": {"turn": 150, "alive": False, "wonders": 0},
                "t200": {"sci": 0.0, "wonders": 0},
            },
            "t200_sci": 0.0,
            "cities_lost": 1,
            "bankrupt_turns": 0,
            "unhappy_turns": 0,
            "official_win": False,
            "non_time_win": False,
            "reward_v5_surv": True,
            "reward_v6_event": True,
        }
        zombie_t80 = dict(base_dead_t80)
        zombie_t80.update(
            {
                "alive_t100": True,
                "alive_t150": True,
                "alive_t200": True,
                "snapshots": {
                    "t50": {"military_units": 4, "cities": 2},
                    "t100": {"military_units": 12, "workers": 4, "cities": 4},
                    "t150": {"turn": 150, "alive": True, "wonders": 0},
                    "t200": {"sci": 300.0, "wonders": 0},
                },
                "t200_sci": 300.0,
            }
        )
        r_clean_dead = float(worker.compute_deity_v4_monotone_episode_reward(base_dead_t80))
        r_zombie = float(worker.compute_deity_v4_monotone_episode_reward(zombie_t80))
        zombie_diff = abs(r_zombie - r_clean_dead)
        if zombie_diff > 1e-6:
            reasons.append(
                f"R6 zombie T100/T200 survival milestone leak after cap_loss_turn=80: "
                f"r_zombie={r_zombie:.6f} vs r_clean={r_clean_dead:.6f} (diff={zombie_diff:.6f})"
            )

        # Also verify post-cap-loss intermediate turns (91..259) receive zero positive survival increments
        # on constant post-cap state
        post_cap_rewards = [float(tr_cap[t]) for t in range(cap_turn + 2, cap_end)]
        post_cap_surv_leak = max(post_cap_rewards) if post_cap_rewards else 0.0
        if post_cap_surv_leak > 1e-6:
            reasons.append(
                f"R6 post-cap-loss intermediate turns received positive survival shaping: max={post_cap_surv_leak:.6f}"
            )

    # --- 3d: Worst-case T=500 discounted G_0 win dominance (max shaping + max Space-tech + max K/D cap) ---
    g0_t500_nt_win: Optional[float] = None
    g0_t500_time_win: Optional[float] = None
    g0_t500_pure_time_win: Optional[float] = None
    g0_t500_worst_loser: Optional[float] = None
    g0_t500_worst_loser_adv: Optional[float] = None
    apollo_zero_al_turn: Optional[int] = None
    apollo_zero_al_delta: Optional[float] = None
    barb_civ_kd_shaping: Optional[float] = None
    major_kill_turn_delta: Optional[float] = None
    major_loss_turn_delta: Optional[float] = None
    space_tech_total_paid: Optional[float] = None
    if r6_active:
        t500_turns = list(range(0, 501))
        t500_dense_rows = {
            t: {
                "turn": t,
                "player": 0,
                "alive": 1,
                "cities": min(8, 1 + t // 25),
                "population": min(180, 1 + t // 2),
                "science": min(600.0, 4.0 + 2.0 * t),
                "production": min(300.0, 4.0 + float(t)),
                "techs": min(80, 1 + t // 4),
                "workers": min(6, t // 20),
                "military_might": min(400.0, 10.0 + float(t)),
                "gold": 500.0,
                "gold_per_turn": 40.0,
                "happiness": 15.0,
            }
            for t in t500_turns
        }
        t500_modest_rows = {
            t: {
                "turn": t,
                "player": 0,
                "alive": 1,
                "cities": min(4, 1 + t // 60),
                "population": min(60, 1 + t // 5),
                "science": min(150.0, 4.0 + 0.5 * t),
                "production": min(90.0, 4.0 + 0.25 * t),
                "techs": min(55, 1 + t // 6),
                "workers": min(3, t // 40),
                "military_might": min(120.0, 10.0 + float(t) / 3.0),
                "gold": 50.0,
                "gold_per_turn": 2.0,
                "happiness": 2.0,
            }
            for t in t500_turns
        }
        all5_techs_early = {
            "TECH_ROCKETRY": 180,
            "TECH_ADVANCED_BALLISTICS": 195,
            "TECH_SATELLITES": 205,
            "TECH_PARTICLE_PHYSICS": 215,
            "TECH_NANOTECHNOLOGY": 225,
        }
        all5_techs_adv = {k: 1 for k in all5_techs_early}
        max_kd_early = {10: 10, 20: 10}  # 20 major-civ combat kills -> hits +cap early
        max_kd_adv = {1: 25}

        worst_loser_t500: Dict[str, Any] = {
            "end_turn": 500,
            "cap_lost": False,
            "cap_loss_turn": None,
            "term_alive": True,
            "alive_t50": True,
            "alive_t100": True,
            "alive_t150": True,
            "alive_t200": True,
            "t50_mil": 6,
            "t50_cities": 4,
            "t100_mil": 12,
            "t100_workers": 4,
            "t100_cities": 6,
            "t200_sci": 350.0,
            "cities_captured": 3,
            "cities_lost": 0,
            "apollo_done_turn": 230,
            "ss_parts_picked": 6,
            "ss_parts_added": 6,
            "space_tech_turns": all5_techs_early,
            "combat_kd_by_turn": max_kd_early,
            "bankrupt_turns": 0,
            "unhappy_turns": 0,
            "official_win": False,
            "non_time_win": False,
            "reward_v5_surv": True,
            "reward_v6_event": True,
        }
        t500_nt_win_game: Dict[str, Any] = {
            "end_turn": 500,
            "cap_lost": False,
            "cap_loss_turn": None,
            "term_alive": True,
            "alive_t50": True,
            "alive_t100": True,
            "alive_t150": True,
            "alive_t200": True,
            "t200_sci": 80.0,
            "bankrupt_turns": 40,
            "unhappy_turns": 0,
            "official_win": True,
            "non_time_win": True,
            "reward_v5_surv": True,
            "reward_v6_event": True,
        }
        t500_time_win_game = {**t500_nt_win_game, "non_time_win": False}

        c_wl = worker.compute_deity_v4_monotone_episode_reward_components(worst_loser_t500)
        c_nt500 = worker.compute_deity_v4_monotone_episode_reward_components(t500_nt_win_game)
        c_time500 = worker.compute_deity_v4_monotone_episode_reward_components(t500_time_win_game)

        tr_wl = _call_turn_rewards_compat(
            t500_turns,
            float(c_wl["total"]),
            seat_rows=t500_dense_rows,
            space_tech_turns=all5_techs_early,
            combat_kd_by_turn=max_kd_early,
            apollo_done_turn=230,
            ss_part_added_turns=[240, 250, 260, 270, 280, 290],
            reward_v6_event=True,
            gamma_turn=gamma,
        )
        tr_wl_adv = _call_turn_rewards_compat(
            t500_turns,
            float(c_wl["total"]),
            seat_rows=t500_dense_rows,
            space_tech_turns=all5_techs_adv,
            combat_kd_by_turn=max_kd_adv,
            apollo_done_turn=230,
            ss_part_added_turns=[240, 250, 260, 270, 280, 290],
            reward_v6_event=True,
            gamma_turn=gamma,
        )
        tr_nt500 = _call_turn_rewards_compat(
            t500_turns,
            float(c_nt500["total"]),
            seat_rows=t500_modest_rows,
            official_win=True,
            reward_v6_event=True,
            gamma_turn=gamma,
        )
        tr_time500 = _call_turn_rewards_compat(
            t500_turns,
            float(c_time500["total"]),
            seat_rows=t500_modest_rows,
            official_win=True,
            reward_v6_event=True,
            gamma_turn=gamma,
        )
        g0_t500_worst_loser = _discounted_return_g0(tr_wl, t500_turns, gamma=gamma)
        g0_t500_worst_loser_adv = _discounted_return_g0(tr_wl_adv, t500_turns, gamma=gamma)
        g0_t500_nt_win = _discounted_return_g0(tr_nt500, t500_turns, gamma=gamma)
        g0_t500_time_win = _discounted_return_g0(tr_time500, t500_turns, gamma=gamma)
        # Theoretical absolute floor: pure TIME win bonus discounted gamma^500 with zero intermediate shaping
        g0_t500_pure_time_win = float(c_time500["win_bonus"]) * (gamma ** 500)

        if abs(sum(tr_wl.values()) - float(c_wl["total"])) > 1e-6:
            reasons.append(
                f"T500 worst-case loser turn reward conservation error: "
                f"sum={sum(tr_wl.values()):.6f} != r_tot={float(c_wl['total']):.6f}"
            )
        if not (g0_t500_nt_win > g0_t500_worst_loser_adv):
            reasons.append(
                f"T500 discounted NT-win dominance violated (gamma={gamma}): "
                f"G0(T500 NT win)={g0_t500_nt_win:.4f} <= G0(T500 worst loser adv)={g0_t500_worst_loser_adv:.4f}"
            )
        if not (g0_t500_time_win > g0_t500_worst_loser_adv):
            reasons.append(
                f"T500 discounted TIME-win dominance violated (gamma={gamma}): "
                f"G0(T500 TIME win)={g0_t500_time_win:.4f} <= G0(T500 worst loser adv)={g0_t500_worst_loser_adv:.4f}"
            )
        if not (g0_t500_pure_time_win > g0_t500_worst_loser_adv):
            reasons.append(
                f"T500 pure zero-shaping TIME-win floor violated (gamma={gamma}): "
                f"G0(T500 pure TIME floor)={g0_t500_pure_time_win:.4f} <= "
                f"G0(T500 worst loser adv)={g0_t500_worst_loser_adv:.4f}"
            )

        # --- 3e: Apollo 0-Aluminum X-Ray events.csv merge + Space-tech & Combat K/D causality ---
        with tempfile.TemporaryDirectory(prefix="fc_gate1_r6_events_") as tmpdir:
            tmp = Path(tmpdir)
            zero_al_fct1 = tmp / "apollo_zero_al.fct1"
            zero_al_fct1.write_bytes(build_apollo_zero_aluminum_fct1_bytes(l_world=64))
            ev_csv = tmp / "events.csv"
            ev_rows = [
                "turn,type,a,a_civ,b,b_civ,detail",
                # Barbarian kill & loss -> MUST get 0.0 K/D shaping
                "20,unit_killed,0,Poland,63,Barbarian,land|UNITCLASS_WARRIOR|embarked=0",
                "22,unit_killed,63,Barbarian,0,Poland,land|UNITCLASS_ARCHER|embarked=0",
                # City-state kill -> MUST get 0.0 K/D shaping
                "24,unit_killed,0,Poland,25,Geneva,land|UNITCLASS_SPEARMAN|embarked=0",
                # Civilian kills against major civ -> MUST get 0.0 K/D shaping
                "25,unit_killed,0,Poland,2,Korea,land|UNITCLASS_WORKER|embarked=0",
                "26,unit_killed,0,Poland,2,Korea,land|UNITCLASS_SETTLER|embarked=0",
                "27,unit_killed,0,Poland,2,Korea,land|UNITCLASS_SCIENTIST|embarked=0",
                "28,unit_killed,0,Poland,2,Korea,land|UNITCLASS_GREAT_GENERAL|embarked=0",
                "29,unit_killed,0,Poland,2,Korea,land|UNITCLASS_CARAVAN|embarked=0",
                "30,unit_killed,0,Poland,2,Korea,naval|UNITCLASS_CARGO_SHIP|embarked=0",
                "31,unit_killed,0,Poland,2,Korea,land|UNITCLASS_MISSIONARY|embarked=0",
                "32,unit_killed,0,Poland,2,Korea,naval|UNITCLASS_WORKBOAT|embarked=0",
                "33,unit_killed,0,Poland,2,Korea,land|UNITCLASS_SS_BOOSTER|embarked=0",
                # Major-civ combat unit kill (+0.008 on T50) and loss (-0.008 on T60)
                "50,unit_killed,0,Poland,2,Korea,land|UNITCLASS_ARCHER|embarked=0",
                "60,unit_killed,2,Korea,0,Poland,land|UNITCLASS_SPEARMAN|embarked=0",
                # Rival seat 1 Apollo & Rocketry -> MUST be ignored for seat 0
                "190,tech,1,Korea,-1,-,TECH_ROCKETRY",
                "230,project,1,Korea,-1,-,PROJECT_APOLLO_PROGRAM|count=1",
                # Seat 0 Space techs (Rocketry duplicated on T201 to test paid-once deduplication)
                "200,tech,0,Poland,-1,-,TECH_ROCKETRY",
                "201,tech,0,Poland,-1,-,TECH_ROCKETRY",
                "210,tech,0,Poland,-1,-,TECH_ADVANCED_BALLISTICS",
                "220,tech,0,Poland,-1,-,TECH_SATELLITES",
                "225,tech,0,Poland,-1,-,TECH_ECOLOGY",
                "230,tech,0,Poland,-1,-,TECH_PARTICLE_PHYSICS",
                "240,tech,0,Poland,-1,-,TECH_NANOTECHNOLOGY",
                # Confirmed Apollo completion at T255 with 0 Aluminum (ss_parts_offered == 0 in .fct1)
                "255,project,0,Poland,-1,-,PROJECT_APOLLO_PROGRAM|count=1",
                # Confirmed SS-part deliveries on exact event turns T265 & T272
                "265,ss_part_added,0,Poland,-1,-,PROJECT_SS_COCKPIT|ss_parts_added=1",
                "272,ss_part_added,0,Poland,-1,-,PROJECT_SS_BOOSTER|ss_parts_added=2",
            ]
            ev_csv.write_text("\n".join(ev_rows) + "\n", encoding="utf-8")

            # Verify Apollo 0-Aluminum fix through production worker.resolve_game_space_telemetry
            sp_merged = worker.resolve_game_space_telemetry(
                fct1_path=zero_al_fct1,
                events_csv=ev_csv,
                seat=0,
            )
            apollo_zero_al_turn = sp_merged.get("apollo_done_turn")
            if apollo_zero_al_turn != 255:
                reasons.append(
                    f"Apollo 0-Aluminum merge failed: resolved apollo_done_turn={apollo_zero_al_turn!r} != 255 "
                    f"(ss_parts_offered={sp_merged.get('ss_parts_offered')})"
                )
            base_ap_g: Dict[str, Any] = {
                "end_turn": 280,
                "cap_lost": False,
                "term_alive": True,
                "alive_t50": True,
                "alive_t100": True,
                "alive_t150": True,
                "alive_t200": True,
                "t200_sci": 220.0,
                "ss_parts_added": 0,
                "official_win": False,
                "non_time_win": False,
                "reward_v6_event": True,
            }
            c_no_ap = worker.compute_deity_v4_monotone_episode_reward_components({**base_ap_g, "apollo_done_turn": None})
            c_with_ap = worker.compute_deity_v4_monotone_episode_reward_components(
                {**base_ap_g, "apollo_done_turn": apollo_zero_al_turn}
            )
            apollo_zero_al_delta = float(c_with_ap["space_shaping"] - c_no_ap["space_shaping"])
            expected_ap = float(getattr(worker, "R6_APOLLO_SCALED", 0.04))
            if apollo_zero_al_delta < expected_ap - 1e-6:
                reasons.append(
                    f"Apollo 0-Aluminum reward missing: space_shaping delta={apollo_zero_al_delta:.6f} < {expected_ap:.6f}"
                )

            # Verify Barbarian + Civilian filtering (isolated CSV containing ONLY barbarians & civilians)
            ev_bc_csv = tmp / "events_barb_civ.csv"
            ev_bc_csv.write_text("\n".join(ev_rows[:13]) + "\n", encoding="utf-8")
            parsed_bc = fc_eval.parse_events_csv(ev_bc_csv, seat=0)
            kd_bc_map = parsed_bc.get("major_combat_kd_by_turn") or {}
            _, barb_civ_kd_shaping = worker.compute_r6_combat_kd_turn_deltas(kd_bc_map)
            if abs(barb_civ_kd_shaping) > 1e-9 or kd_bc_map:
                reasons.append(
                    f"Barbarian/civilian unit_killed leaked into K/D shaping: "
                    f"shaping={barb_civ_kd_shaping:.6f}, map={kd_bc_map}"
                )

            # Verify exact same-turn symmetric +0.008 / -0.008 & once-per-game Space-tech turns
            parsed_full = fc_eval.parse_events_csv(ev_csv, seat=0)
            kd_full_map = parsed_full.get("major_combat_kd_by_turn") or {}
            st_full_map = sp_merged.get("space_tech_turns") or {}
            if sp_merged.get("ecology_turn") != 225:
                reasons.append(f"TECH_ECOLOGY telemetry missing: ecology_turn={sp_merged.get('ecology_turn')!r} != 225")

            flat_t = list(range(0, 291))
            flat_row = {
                "cities": 3, "population": 20, "science": 50.0, "production": 30.0,
                "techs": 20, "workers": 2, "military_might": 60.0, "alive": 1,
                "gold": 100.0, "gold_per_turn": 10.0, "happiness": 6.0,
            }
            flat_rows = {t: flat_row for t in flat_t}
            c_ev = worker.compute_deity_v4_monotone_episode_reward_components(
                {
                    **base_ap_g,
                    "end_turn": 290,
                    "apollo_done_turn": apollo_zero_al_turn,
                    "ss_parts_added": 2,
                    "space_tech_turns": st_full_map,
                    "combat_kd_by_turn": kd_full_map,
                }
            )
            c_base_ev = worker.compute_deity_v4_monotone_episode_reward_components(
                {**base_ap_g, "end_turn": 290, "apollo_done_turn": None, "ss_parts_added": 0}
            )
            space_tech_total_paid = float(c_ev.get("space_tech_shaping", 0.0))
            expected_st_tot = float(getattr(worker, "R6_SPACE_TECH_CAP_SCALED", 0.13))
            if abs(space_tech_total_paid - expected_st_tot) > 1e-6:
                reasons.append(
                    f"Space-tech milestone total mismatch: got={space_tech_total_paid:.6f} expected={expected_st_tot:.6f}"
                )

            tr_ev = _call_turn_rewards_compat(
                flat_t,
                float(c_ev["total"]),
                seat_rows=flat_rows,
                events_csv=ev_csv,
                space_tech_turns=st_full_map,
                combat_kd_by_turn=kd_full_map,
                reward_v6_event=True,
                gamma_turn=gamma,
            )
            tr_base_ev = _call_turn_rewards_compat(
                flat_t,
                float(c_base_ev["total"]),
                seat_rows=flat_rows,
                reward_v6_event=True,
                gamma_turn=gamma,
            )
            if abs(sum(tr_ev.values()) - float(c_ev["total"])) > 1e-6:
                reasons.append(
                    f"Event-timed turn reward conservation mismatch: sum={sum(tr_ev.values()):.6f} != r_tot={float(c_ev['total']):.6f}"
                )
            kd_step = float(getattr(worker, "R6_COMBAT_KD_STEP_SCALED", 0.008))
            major_kill_turn_delta = float(tr_ev[50] - tr_base_ev[50])
            major_loss_turn_delta = float(tr_ev[60] - tr_base_ev[60])
            if abs(major_kill_turn_delta - kd_step) > 1e-6:
                reasons.append(
                    f"Major-civ kill exact-turn delta mismatch at T50: got={major_kill_turn_delta:.6f} != {kd_step:.6f}"
                )
            if abs(major_loss_turn_delta + kd_step) > 1e-6:
                reasons.append(
                    f"Major-civ loss exact-turn delta mismatch at T60: got={major_loss_turn_delta:.6f} != {-kd_step:.6f}"
                )
            # Barbarian/civilian turns (T20, T22, T25..T33) and terminal T290 must have exact 0.0 delta
            for zero_t in (20, 22, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 201, 225, 290):
                dt_zero = float(tr_ev[zero_t] - tr_base_ev[zero_t])
                if abs(dt_zero) > 1e-6:
                    reasons.append(f"Spurious non-zero event reward delta at T{zero_t}: delta={dt_zero:.6f}")
            # Space-tech + Apollo + SS-part exact event turns (T200..240 techs, T255 Apollo, T265/T272 SS parts)
            expected_tech_impulses = {
                200: float(getattr(worker, "R6_SPACE_TECH_ROCKETRY_SCALED", 0.03)),
                210: float(getattr(worker, "R6_SPACE_TECH_SS_PART_SCALED", 0.025)),
                220: float(getattr(worker, "R6_SPACE_TECH_SS_PART_SCALED", 0.025)),
                230: float(getattr(worker, "R6_SPACE_TECH_SS_PART_SCALED", 0.025)),
                240: float(getattr(worker, "R6_SPACE_TECH_SS_PART_SCALED", 0.025)),
                255: float(getattr(worker, "R6_APOLLO_SCALED", 0.04)),
                265: float(getattr(worker, "R6_SS_PART_SCALED", 0.05)),
                272: float(getattr(worker, "R6_SS_PART_SCALED", 0.05)),
            }
            for tech_t, exp_r in expected_tech_impulses.items():
                got_r = float(tr_ev[tech_t] - tr_base_ev[tech_t])
                if abs(got_r - exp_r) > 1e-6:
                    reasons.append(
                        f"Space milestone exact-turn delta mismatch at T{tech_t}: got={got_r:.6f} != {exp_r:.6f}"
                    )

    return {
        "ok": len(reasons) == 0,
        "reasons": reasons,
        "metrics": {
            "reward_contract": "r6_event" if r6_active else "r5_surv",
            "gamma_turn": gamma,
            "r_tot_win": round(r_tot_win, 6),
            "r_tot_rich_loss": round(r_tot_loss, 6),
            "g0_win": round(g0_win, 6),
            "g0_rich_loss": round(g0_loss, 6),
            "g0_win_minus_loss": round(g0_win - g0_loss, 6),
            "cap_loss_turn_expected": cap_turn,
            "cap_loss_min_reward_turn": int(min_cap_r_turn),
            "cap_loss_turn_reward": round(cap_t_reward, 6),
            "cap_loss_end_turn_reward": round(end_t_reward, 6),
            "cap_loss_sum_err": cap_sum_err,
            "zombie_milestone_diff": zombie_diff,
            "post_cap_max_step_reward": post_cap_surv_leak,
            "g0_t500_nt_win": round(g0_t500_nt_win, 6) if g0_t500_nt_win is not None else None,
            "g0_t500_time_win": round(g0_t500_time_win, 6) if g0_t500_time_win is not None else None,
            "g0_t500_pure_time_win": round(g0_t500_pure_time_win, 6) if g0_t500_pure_time_win is not None else None,
            "g0_t500_worst_loser": round(g0_t500_worst_loser, 6) if g0_t500_worst_loser is not None else None,
            "g0_t500_worst_loser_adv": round(g0_t500_worst_loser_adv, 6) if g0_t500_worst_loser_adv is not None else None,
            "apollo_zero_al_turn": apollo_zero_al_turn,
            "apollo_zero_al_delta": round(apollo_zero_al_delta, 6) if apollo_zero_al_delta is not None else None,
            "barb_civ_kd_shaping": round(barb_civ_kd_shaping, 6) if barb_civ_kd_shaping is not None else None,
            "major_kill_turn_delta": round(major_kill_turn_delta, 6) if major_kill_turn_delta is not None else None,
            "major_loss_turn_delta": round(major_loss_turn_delta, 6) if major_loss_turn_delta is not None else None,
            "space_tech_total_paid": round(space_tech_total_paid, 6) if space_tech_total_paid is not None else None,
        },
    }


# ============================================================================
# Check 4: Causal Tactical Retention Audit
# ============================================================================

def _build_war_peace_fct1_bytes(
    *,
    l_world: int = 128,
    n_war_decisions: int = 100,
    n_peace_decisions: int = 100,
    future_war_after_t80: bool = False,
) -> bytes:
    """Build synthetic varlen `.fct1` with wartime (T40..T59) and peaceful (T60..T79) SUB_UNIT_ORDER decisions."""
    hdr = bm._HDR.pack(
        bm.FCT1_MAGIC,
        bm.FCT1_VERSION,
        bm.D_WORLD_IN,
        bm.D_CAND_IN,
        bm.FCT1_DTYPE_FP16,
        FCT1_FLAG_VARLEN_WORLD,
    )
    chunks: List[bytes] = [hdr]
    cf = np.zeros((3, bm.D_CAND_IN), dtype=np.float16)
    epoch = 1

    # Wartime window: turns 40..59 (5 SUB_UNIT_ORDER decisions per turn = 100 total)
    per_war_t = max(1, n_war_decisions // 20)
    rem_war = n_war_decisions
    for t in range(40, 60):
        chunks.append(
            _pack_world_frame(
                w_epoch=epoch,
                turn=t,
                l_world=l_world,
                is_varlen=True,
                at_war=True,
                enemy_unit_near=True,
                city_damaged=(t % 2 == 0),
            )
        )
        cnt = per_war_t if t < 59 else rem_war
        rem_war -= cnt
        for j in range(cnt):
            chunks.append(
                _pack_decision_frame(
                    turn=t,
                    w_epoch=epoch,
                    sub_id=11,  # SUB_UNIT_ORDER
                    cand_verbs=[10, 11, 12],
                    cand_ptrs=[0, 1, 2],
                    cand_feats=cf,
                    chosen_idx=j % 3,
                    is_varlen=True,
                )
            )
        epoch += 1

    # Peaceful window: turns 60..79 (5 SUB_UNIT_ORDER decisions per turn = 100 total)
    per_peace_t = max(1, n_peace_decisions // 20)
    rem_peace = n_peace_decisions
    for t in range(60, 80):
        chunks.append(
            _pack_world_frame(
                w_epoch=epoch,
                turn=t,
                l_world=l_world,
                is_varlen=True,
                at_war=False,
                enemy_unit_near=False,
                city_damaged=False,
            )
        )
        cnt = per_peace_t if t < 79 else rem_peace
        rem_peace -= cnt
        for j in range(cnt):
            chunks.append(
                _pack_decision_frame(
                    turn=t,
                    w_epoch=epoch,
                    sub_id=11,  # SUB_UNIT_ORDER
                    cand_verbs=[10, 11, 12],
                    cand_ptrs=[0, 1, 2],
                    cand_feats=cf,
                    chosen_idx=j % 3,
                    is_varlen=True,
                )
            )
        epoch += 1

    # Post-T80 future suffix (T90..T95) differs between Trajectory A (peaceful win) and B (capital loss)
    for t in range(90, 96):
        chunks.append(
            _pack_world_frame(
                w_epoch=epoch,
                turn=t,
                l_world=l_world,
                is_varlen=True,
                at_war=future_war_after_t80,
                enemy_unit_near=future_war_after_t80,
                city_damaged=future_war_after_t80,
            )
        )
        chunks.append(
            _pack_decision_frame(
                turn=t,
                w_epoch=epoch,
                sub_id=11,
                cand_verbs=[10, 11, 12],
                cand_ptrs=[0, 1, 2],
                cand_feats=cf,
                chosen_idx=0,
                is_varlen=True,
            )
        )
        epoch += 1

    chunks.append(_pack_outcome_frame(turn=100, winner=1 if future_war_after_t80 else 0))
    return b"".join(chunks)


def _call_parse_fct1_compat(
    fct1_path: Path,
    G_by_turn: Dict[int, float],
    *,
    seed: int,
    unit_order_keep_prob: float,
    micro_keep_prob: float,
    rng: np.random.Generator,
    siege_keep_all: bool,
    cap_loss_turn: Optional[int] = None,
) -> List[Dict[str, Any]]:
    fn = worker.parse_fct1_with_returns
    sig = inspect.signature(fn)
    params = sig.parameters
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    kwargs: Dict[str, Any] = {
        "seed": seed,
        "unit_order_keep_prob": unit_order_keep_prob,
        "micro_keep_prob": micro_keep_prob,
        "rng": rng,
    }
    if "siege_keep_all" in params or has_var_kw:
        kwargs["siege_keep_all"] = siege_keep_all
    if "cap_loss_turn" in params:
        kwargs["cap_loss_turn"] = cap_loss_turn
    return fn(fct1_path, G_by_turn, **kwargs)


def check_causal_tactical_retention(engine_profile: str = "v26_space_conv_r6") -> Dict[str, Any]:
    """Audit wartime unit-order retention >= 99% and strict causality (zero future-outcome leak)."""
    reasons: List[str] = []
    n_war = 100
    n_peace = 100

    # Resolve active production keep probabilities & siege flag for the active RL profile
    if hasattr(worker, "resolve_keep_probs"):
        unit_keep_prob, micro_keep_prob = worker.resolve_keep_probs(engine_profile)
    else:
        unit_keep_prob, micro_keep_prob = 0.50, 0.25
    if hasattr(worker, "_is_siege_keep_all_enabled"):
        siege_keep_all = bool(worker._is_siege_keep_all_enabled(engine_profile=engine_profile))
    else:
        siege_keep_all = False

    with tempfile.TemporaryDirectory(prefix="fc_gate1_tactical_") as tmpdir:
        tmp = Path(tmpdir)
        traj_a_path = tmp / "traj_a_peaceful_win.fct1"
        traj_b_path = tmp / "traj_b_future_cap_loss.fct1"
        traj_a_path.write_bytes(
            _build_war_peace_fct1_bytes(n_war_decisions=n_war, n_peace_decisions=n_peace, future_war_after_t80=False)
        )
        traj_b_path.write_bytes(
            _build_war_peace_fct1_bytes(n_war_decisions=n_war, n_peace_decisions=n_peace, future_war_after_t80=True)
        )

        # Future returns differ sharply: Trajectory A wins (+2.5), Trajectory B loses capital at T90 (-0.5)
        g_a = {t: 2.5 for t in range(40, 101)}
        g_b = {t: (-0.5 if t >= 85 else -0.3) for t in range(40, 101)}

        recs_a = _call_parse_fct1_compat(
            traj_a_path,
            g_a,
            seed=1001,
            unit_order_keep_prob=float(unit_keep_prob),
            micro_keep_prob=float(micro_keep_prob),
            rng=np.random.default_rng(4242),
            siege_keep_all=siege_keep_all,
            cap_loss_turn=None,
        )
        recs_b = _call_parse_fct1_compat(
            traj_b_path,
            g_b,
            seed=1001,
            unit_order_keep_prob=float(unit_keep_prob),
            micro_keep_prob=float(micro_keep_prob),
            rng=np.random.default_rng(4242),
            siege_keep_all=siege_keep_all,
            cap_loss_turn=90,
        )

        war_a = [r for r in recs_a if int(r["sub_id"]) == 11 and 40 <= int(r["turn"]) <= 59]
        peace_a = [r for r in recs_a if int(r["sub_id"]) == 11 and 60 <= int(r["turn"]) <= 79]
        war_b = [r for r in recs_b if int(r["sub_id"]) == 11 and 40 <= int(r["turn"]) <= 59]
        peace_b = [r for r in recs_b if int(r["sub_id"]) == 11 and 60 <= int(r["turn"]) <= 79]

        war_ret_a = float(len(war_a)) / float(n_war)
        war_ret_b = float(len(war_b)) / float(n_war)
        peace_ret_a = float(len(peace_a)) / float(n_peace)
        peace_ret_b = float(len(peace_b)) / float(n_peace)

        if war_ret_a < 0.99 or war_ret_b < 0.99:
            reasons.append(
                f"wartime unit-order retention below 0.99 floor: war_ret_a={war_ret_a:.4f}, "
                f"war_ret_b={war_ret_b:.4f} (unit_keep_prob={unit_keep_prob}, siege_keep_all={siege_keep_all})"
            )

        # Strict causality: identical observable state up to T=79 + identical RNG seed -> IDENTICAL retained prefix!
        sig_a = [(int(r["turn"]), int(r["sub_id"]), int(r["chosen_idx"])) for r in recs_a if int(r["turn"]) <= 79]
        sig_b = [(int(r["turn"]), int(r["sub_id"]), int(r["chosen_idx"])) for r in recs_b if int(r["turn"]) <= 79]
        prefix_identical = sig_a == sig_b
        if not prefix_identical:
            reasons.append(
                f"non-causal outcome-dependent sampling leak detected on identical prefix t<=79: "
                f"len(traj_a)={len(sig_a)} (peace_ret={peace_ret_a:.3f}) vs "
                f"len(traj_b)={len(sig_b)} (peace_ret={peace_ret_b:.3f})"
            )

        # Sub-unit stress test (unit_keep_prob <= 0.50): verifies BOTH causal war/siege 100% override
        # AND strict causality even when production default unit_keep_prob == 1.00!
        stress_u = min(float(unit_keep_prob), 0.50)
        stress_m = min(float(micro_keep_prob), 0.25)
        s_recs_a = _call_parse_fct1_compat(
            traj_a_path,
            g_a,
            seed=1001,
            unit_order_keep_prob=stress_u,
            micro_keep_prob=stress_m,
            rng=np.random.default_rng(4242),
            siege_keep_all=siege_keep_all,
            cap_loss_turn=None,
        )
        s_recs_b = _call_parse_fct1_compat(
            traj_b_path,
            g_b,
            seed=1001,
            unit_order_keep_prob=stress_u,
            micro_keep_prob=stress_m,
            rng=np.random.default_rng(4242),
            siege_keep_all=siege_keep_all,
            cap_loss_turn=90,
        )
        s_war_a = float(sum(1 for r in s_recs_a if int(r["sub_id"]) == 11 and 40 <= int(r["turn"]) <= 59)) / float(n_war)
        s_war_b = float(sum(1 for r in s_recs_b if int(r["sub_id"]) == 11 and 40 <= int(r["turn"]) <= 59)) / float(n_war)
        s_sig_a = [(int(r["turn"]), int(r["sub_id"]), int(r["chosen_idx"])) for r in s_recs_a if int(r["turn"]) <= 79]
        s_sig_b = [(int(r["turn"]), int(r["sub_id"]), int(r["chosen_idx"])) for r in s_recs_b if int(r["turn"]) <= 79]
        stress_prefix_identical = s_sig_a == s_sig_b
        if s_war_a < 0.99 or s_war_b < 0.99:
            reasons.append(
                f"causal war/siege override failed at stress unit_keep_prob={stress_u}: "
                f"war_ret_a={s_war_a:.4f}, war_ret_b={s_war_b:.4f} (siege_keep_all={siege_keep_all})"
            )
        if not stress_prefix_identical:
            reasons.append(
                f"non-causal outcome-dependent sampling leak detected at stress unit_keep_prob={stress_u}: "
                f"len(traj_a)={len(s_sig_a)} vs len(traj_b)={len(s_sig_b)}"
            )

    return {
        "ok": len(reasons) == 0,
        "reasons": reasons,
        "metrics": {
            "engine_profile": engine_profile,
            "unit_keep_prob": float(unit_keep_prob),
            "micro_keep_prob": float(micro_keep_prob),
            "siege_keep_all": bool(siege_keep_all),
            "war_retention_a": round(war_ret_a, 4),
            "war_retention_b": round(war_ret_b, 4),
            "peace_retention_a": round(peace_ret_a, 4),
            "peace_retention_b": round(peace_ret_b, 4),
            "causal_prefix_identical": bool(prefix_identical and stress_prefix_identical),
            "stress_unit_keep_prob": stress_u,
            "stress_war_retention_a": round(s_war_a, 4),
            "stress_war_retention_b": round(s_war_b, 4),
            "stress_causal_prefix_identical": bool(stress_prefix_identical),
        },
    }


# ============================================================================
# Check 5: Live Batch / Pre-Flight Health Validator (`--batch-summary <path>`)
# ============================================================================

def _lookup_nested(summary: Mapping[str, Any], key: str) -> Any:
    if key in summary and summary[key] is not None:
        return summary[key]
    extra = summary.get("extra")
    if isinstance(extra, Mapping) and key in extra and extra[key] is not None:
        return extra[key]
    return None


def _extract_unit_order_row_share(summary: Mapping[str, Any]) -> Optional[float]:
    direct = _lookup_nested(summary, "unit_order_row_share")
    if direct is not None:
        return float(direct)
    sub_share = _lookup_nested(summary, "subsystem_row_share")
    if isinstance(sub_share, Mapping):
        if "SUB_UNIT_ORDER" in sub_share:
            return float(sub_share["SUB_UNIT_ORDER"])
        if "11" in sub_share:
            return float(sub_share["11"])
    sub_counts = _lookup_nested(summary, "subsystem_counts")
    if isinstance(sub_counts, Mapping) and sub_counts:
        tot = sum(float(v or 0.0) for v in sub_counts.values())
        if tot > 0.0:
            u_cnt = float(sub_counts.get("SUB_UNIT_ORDER", sub_counts.get("11", 0.0)) or 0.0)
            return u_cnt / tot
    return None


def _extract_missing_reward_events(summary: Mapping[str, Any]) -> Optional[int]:
    direct = _lookup_nested(summary, "missing_expected_reward_events")
    if direct is not None:
        return int(direct)
    cap_games = _lookup_nested(summary, "cap_loss_games")
    cap_hits = _lookup_nested(summary, "cap_loss_on_capture_turn_hits")
    if cap_games is not None and cap_hits is not None:
        return max(0, int(cap_games) - int(cap_hits))
    cap_frac = _lookup_nested(summary, "cap_loss_on_capture_turn_frac")
    if cap_frac is not None:
        return 0 if float(cap_frac) >= 0.999999 else 1
    return None


def _extract_stale_drop_rates_by_turn(summary: Mapping[str, Any]) -> Tuple[Optional[float], Optional[float]]:
    for key in ("stale_drop_rate_by_turn", "policy_lag_drop_rates", "stale_drop_rates"):
        m = _lookup_nested(summary, key)
        if isinstance(m, Mapping):
            r_short = m.get("t_lt_150")
            r_long = m.get("t_ge_250")
            if r_short is not None and r_long is not None:
                return float(r_short), float(r_long)

    r_s_direct = _lookup_nested(summary, "stale_drop_rate_t_lt_150")
    r_l_direct = _lookup_nested(summary, "stale_drop_rate_t_ge_250")
    if r_s_direct is not None and r_l_direct is not None:
        return float(r_s_direct), float(r_l_direct)

    # Bug #41: Prefer full-game-only turn buckets (`full_stale_dropped_by_turn` + `full_games_by_turn`)
    # when present so 40-turn reloaded siege scenarios (which finish in ~23s with 0 stale drops and
    # mostly end <T150) NEVER dilute `t_lt_150` to 0.0 and falsely quarantine healthy mixed waves!
    full_drops_m = _lookup_nested(summary, "full_stale_dropped_by_turn")
    full_kept_m = _lookup_nested(summary, "full_games_by_turn")
    if isinstance(full_drops_m, Mapping) and isinstance(full_kept_m, Mapping):
        if "t_lt_150" in full_drops_m and "t_ge_250" in full_drops_m:
            fd_s, fd_l = float(full_drops_m["t_lt_150"] or 0.0), float(full_drops_m["t_ge_250"] or 0.0)
            fk_s, fk_l = float(full_kept_m.get("t_lt_150", 0.0) or 0.0), float(full_kept_m.get("t_ge_250", 0.0) or 0.0)
            if (fd_s + fk_s) >= 5.0 and (fd_l + fk_l) >= 5.0:
                return fd_s / (fd_s + fk_s), fd_l / (fd_l + fk_l)
            return None, None

    drops_m = _lookup_nested(summary, "stale_dropped_by_turn") or _lookup_nested(summary, "stale_drops_by_turn")
    if isinstance(drops_m, Mapping):
        totals_m = _lookup_nested(summary, "games_total_by_turn") or _lookup_nested(summary, "attempted_by_turn")
        kept_m = _lookup_nested(summary, "games_by_turn")
        if isinstance(totals_m, Mapping) and "t_lt_150" in drops_m and "t_ge_250" in drops_m:
            d_s, d_l = float(drops_m["t_lt_150"] or 0.0), float(drops_m["t_ge_250"] or 0.0)
            t_s, t_l = float(totals_m.get("t_lt_150", 0.0) or 0.0), float(totals_m.get("t_ge_250", 0.0) or 0.0)
            if t_s > 0.0 and t_l > 0.0:
                return d_s / t_s, d_l / t_l
        if isinstance(kept_m, Mapping) and "t_lt_150" in drops_m and "t_ge_250" in drops_m:
            d_s, d_l = float(drops_m["t_lt_150"] or 0.0), float(drops_m["t_ge_250"] or 0.0)
            k_s, k_l = float(kept_m.get("t_lt_150", 0.0) or 0.0), float(kept_m.get("t_ge_250", 0.0) or 0.0)
            if (d_s + k_s) > 0.0 and (d_l + k_l) > 0.0:
                return d_s / (d_s + k_s), d_l / (d_l + k_l)

    return None, None


def _extract_unit_order_retention(summary: Mapping[str, Any]) -> Dict[str, Any]:
    def _opt_int(key: str) -> Optional[int]:
        raw = _lookup_nested(summary, key)
        if raw is None:
            return None
        try:
            return max(0, int(raw))
        except (TypeError, ValueError):
            return None

    def _opt_float(key: str) -> Optional[float]:
        raw = _lookup_nested(summary, key)
        if raw is None:
            return None
        try:
            fv = float(raw)
            return fv if math.isfinite(fv) else None
        except (TypeError, ValueError):
            return None

    elig_tot = _opt_int("unit_orders_eligible_total")
    ret_tot = _opt_int("unit_orders_retained_total")
    war_elig = _opt_int("unit_orders_war_eligible")
    war_ret = _opt_int("unit_orders_war_retained")
    peace_elig = _opt_int("unit_orders_peace_eligible")
    peace_ret = _opt_int("unit_orders_peace_retained")

    ret_rate = _opt_float("unit_order_retention_rate")
    if ret_rate is None and elig_tot is not None and ret_tot is not None and elig_tot > 0:
        ret_rate = float(ret_tot) / float(elig_tot)

    war_ret_rate = _opt_float("unit_order_war_retention_rate")
    if war_ret_rate is None and war_elig is not None and war_ret is not None and war_elig > 0:
        war_ret_rate = float(war_ret) / float(war_elig)

    peace_ret_rate = _opt_float("unit_order_peace_retention_rate")
    if peace_ret_rate is None and peace_elig is not None and peace_ret is not None and peace_elig > 0:
        peace_ret_rate = float(peace_ret) / float(peace_elig)

    return {
        "unit_orders_eligible_total": elig_tot,
        "unit_orders_retained_total": ret_tot,
        "unit_orders_war_eligible": war_elig,
        "unit_orders_war_retained": war_ret,
        "unit_orders_peace_eligible": peace_elig,
        "unit_orders_peace_retained": peace_ret,
        "unit_order_retention_rate": ret_rate,
        "unit_order_war_retention_rate": war_ret_rate,
        "unit_order_peace_retention_rate": peace_ret_rate,
    }


def check_batch_preflight_health(
    summary: Mapping[str, Any],
    *,
    min_unit_order_share: float = 0.15,
    min_unit_order_war_retention: float = 0.99,
    min_unit_order_war_eligible: int = 50,
    max_long_game_drop_ratio: float = 2.0,
    min_cap_loss_on_capture_turn_frac: Optional[float] = 1.0,
    require_present: bool = True,
) -> Dict[str, Any]:
    """Validate live batch / canary summary JSON against all 4 pre-flight health invariants."""
    reasons: List[str] = []
    warnings: List[str] = []

    false_term_raw = _lookup_nested(summary, "false_terminal_flags")
    if false_term_raw is None:
        mm = _lookup_nested(summary, "merge_meta")
        if isinstance(mm, Mapping):
            if mm.get("false_terminal_flags") is not None:
                false_term_raw = mm["false_terminal_flags"]
            elif "truncated_last_episode" in mm:
                false_term_raw = 1 if bool(mm["truncated_last_episode"]) else 0
    false_term: Optional[int] = int(false_term_raw) if false_term_raw is not None else None
    if false_term is None:
        if require_present:
            reasons.append("batch_summary missing required field: false_terminal_flags")
        else:
            warnings.append("false_terminal_flags not present in batch summary; skipped")
    elif false_term != 0:
        reasons.append(f"false_terminal_flags={false_term} != 0 (forced mid-game terminal truncation bug)")

    unit_ret = _extract_unit_order_retention(summary)
    war_elig = unit_ret["unit_orders_war_eligible"]
    war_ret = unit_ret["unit_orders_war_retained"]
    war_ret_rate = unit_ret["unit_order_war_retention_rate"]
    has_direct_war_ret = (
        war_elig is not None
        and int(war_elig) >= int(min_unit_order_war_eligible)
        and war_ret_rate is not None
    )
    if float(min_unit_order_war_retention) > 0.0 and war_elig is not None and int(war_elig) >= int(min_unit_order_war_eligible):
        if war_ret_rate is None:
            if require_present:
                reasons.append("batch_summary missing unit_order_war_retention_rate despite unit_orders_war_eligible >= 50")
            else:
                warnings.append("unit_order_war_retention_rate not present; skipped")
        elif float(war_ret_rate) < float(min_unit_order_war_retention):
            reasons.append(
                f"unit_order_war_retention_rate={float(war_ret_rate):.4f} < {float(min_unit_order_war_retention):.2f} floor "
                f"(war_retained={war_ret}/{war_elig}; wartime tactical subsampling collapse)"
            )

    unit_share = _extract_unit_order_row_share(summary)
    if float(min_unit_order_share) > 0.0:
        if unit_share is None:
            if require_present and not has_direct_war_ret:
                reasons.append("batch_summary missing unit_order_row_share (or subsystem_row_share.SUB_UNIT_ORDER)")
            else:
                warnings.append("unit_order_row_share not present in batch summary; skipped")
        elif unit_share < float(min_unit_order_share):
            reasons.append(
                f"unit_order_row_share={unit_share:.4f} < {min_unit_order_share:.2f} floor (tactical subsampling collapse)"
            )

    cap_frac_raw = _lookup_nested(summary, "cap_loss_on_capture_turn_frac")
    cap_games_raw = _lookup_nested(summary, "cap_loss_games")
    cap_hits_raw = _lookup_nested(summary, "cap_loss_on_capture_turn_hits")
    cap_games: Optional[int] = int(cap_games_raw) if cap_games_raw is not None else None
    cap_frac: Optional[float] = float(cap_frac_raw) if cap_frac_raw is not None else None
    if cap_frac is None and cap_games is not None and cap_hits_raw is not None:
        if cap_games > 0:
            cap_frac = float(int(cap_hits_raw)) / float(cap_games)

    explicit_missing_ev = _lookup_nested(summary, "missing_expected_reward_events")
    missing_ev = _extract_missing_reward_events(summary)
    if min_cap_loss_on_capture_turn_frac is not None:
        if explicit_missing_ev is not None and int(explicit_missing_ev) != 0:
            reasons.append(
                f"missing_expected_reward_events={int(explicit_missing_ev)} != 0 "
                f"(capital/city loss reward events missing or delayed)"
            )
        elif cap_frac is not None:
            if cap_frac < float(min_cap_loss_on_capture_turn_frac):
                missing_suffix = (
                    f"; missing_expected_reward_events={missing_ev}"
                    if (missing_ev is not None and missing_ev > 0)
                    else ""
                )
                reasons.append(
                    f"cap_loss_on_capture_turn_frac={cap_frac:.4f} < "
                    f"{float(min_cap_loss_on_capture_turn_frac):.2f} floor "
                    f"(capital-loss reward events missing or delayed{missing_suffix})"
                )
        elif (explicit_missing_ev is not None and int(explicit_missing_ev) == 0) or (cap_games is not None and cap_games == 0):
            pass
        elif require_present:
            reasons.append("batch_summary missing cap_loss_on_capture_turn_frac (or cap_loss_games/hits)")
        else:
            warnings.append("cap_loss_on_capture_turn_frac not present (or 0 cap_loss_games); skipped")
    else:
        if missing_ev is None:
            if require_present:
                reasons.append("batch_summary missing missing_expected_reward_events (or cap_loss_games/hits)")
            else:
                warnings.append("missing_expected_reward_events not present in batch summary; skipped")
        elif require_present and missing_ev != 0:
            reasons.append(
                f"missing_expected_reward_events={missing_ev} != 0 (capital/city loss reward events missing or delayed)"
            )
        elif (not require_present) and explicit_missing_ev is not None and int(explicit_missing_ev) != 0:
            reasons.append(
                f"missing_expected_reward_events={int(explicit_missing_ev)} != 0 "
                f"(capital/city loss reward events missing or delayed)"
            )

    r_short, r_long = _extract_stale_drop_rates_by_turn(summary)
    drop_bias_ratio: Optional[float] = None
    drop_bias_triggered = False
    if r_short is not None and r_long is not None:
        if r_short > 0.0:
            drop_bias_ratio = r_long / r_short
            if drop_bias_ratio > float(max_long_game_drop_ratio):
                drop_bias_triggered = True
                reasons.append(
                    f"policy_lag_long_game_drop_bias: t_ge_250 stale-drop rate ({r_long:.4f}) > "
                    f"{max_long_game_drop_ratio:.1f}x t_lt_150 rate ({r_short:.4f}, ratio={drop_bias_ratio:.2f}x)"
                )
        elif r_long > 0.05:
            drop_bias_ratio = float("inf")
            drop_bias_triggered = True
            reasons.append(
                f"policy_lag_long_game_drop_bias: t_ge_250 stale-drop rate ({r_long:.4f}) > 0 while t_lt_150 rate is 0.0"
            )
        else:
            drop_bias_ratio = 0.0 if r_long == 0.0 else float("inf")
    elif summary.get("policy_lag_long_game_drop_bias") is True:
        drop_bias_triggered = True
        reasons.append("policy_lag_long_game_drop_bias flagged True in batch summary")
    else:
        warnings.append("stale_drop_rate_by_turn not present in batch summary; policy_lag_long_game_drop_bias skipped")

    return {
        "ok": len(reasons) == 0,
        "skipped": False,
        "reasons": reasons,
        "warnings": warnings,
        "metrics": {
            "false_terminal_flags": false_term,
            "unit_order_row_share": round(unit_share, 6) if unit_share is not None else None,
            "unit_orders_eligible_total": unit_ret["unit_orders_eligible_total"],
            "unit_orders_retained_total": unit_ret["unit_orders_retained_total"],
            "unit_orders_war_eligible": unit_ret["unit_orders_war_eligible"],
            "unit_orders_war_retained": unit_ret["unit_orders_war_retained"],
            "unit_orders_peace_eligible": unit_ret["unit_orders_peace_eligible"],
            "unit_orders_peace_retained": unit_ret["unit_orders_peace_retained"],
            "unit_order_retention_rate": (
                round(float(unit_ret["unit_order_retention_rate"]), 6)
                if unit_ret["unit_order_retention_rate"] is not None
                else None
            ),
            "unit_order_war_retention_rate": (
                round(float(unit_ret["unit_order_war_retention_rate"]), 6)
                if unit_ret["unit_order_war_retention_rate"] is not None
                else None
            ),
            "unit_order_peace_retention_rate": (
                round(float(unit_ret["unit_order_peace_retention_rate"]), 6)
                if unit_ret["unit_order_peace_retention_rate"] is not None
                else None
            ),
            "cap_loss_on_capture_turn_frac": round(cap_frac, 6) if cap_frac is not None else None,
            "missing_expected_reward_events": missing_ev,
            "stale_drop_rate_t_lt_150": round(r_short, 6) if r_short is not None else None,
            "stale_drop_rate_t_ge_250": round(r_long, 6) if r_long is not None else None,
            "policy_lag_long_game_drop_ratio": (
                None if drop_bias_ratio is None else ("inf" if math.isinf(drop_bias_ratio) else round(drop_bias_ratio, 4))
            ),
            "policy_lag_long_game_drop_bias": bool(drop_bias_triggered),
        },
    }


# ============================================================================
# Top-Level Gate Runner & CLI
# ============================================================================

def check_sparse_reward_events() -> Dict[str, Any]:
    """Exercise production schema, sparse credit, and original capital identity."""
    reasons = []
    gamma = DEFAULT_GAMMA_TURN
    turns = [128, 282]
    mc = worker.compute_discounted_turn_returns([0., 1.], gamma=gamma, turn_ids=turns)
    _, ret = rl_fix.compute_decision_level_turn_gae(
        [0., 1.], [0., 0.], turns, [False, True], gamma=gamma, lam=1., normalize=False)
    if not np.allclose([mc[0], ret[0]], gamma ** 154, rtol=0, atol=1e-6):
        reasons.append("sparse turn discount compressed")
    for retained, expect_hit in (
        ([10, 20, 180], False),
        ([20], False),
        ([174], True),
        ([10, 174, 180], True),
        ([10, 173, 174, 180], True),
        ([10, 20, 173], True),
        ([10, 173, 180], True),
        ([10, 20, 172], False),
        ([10, 172, 180], False),
    ):
        diag = {}
        _call_turn_rewards_compat(retained, -0.36, cap_loss_turn=174, reward_v6_event=True, diag_out=diag)
        if (diag.get("cap_loss_on_capture_turn") != expect_hit or
                (174 in retained and diag.get("cap_loss_pen_turn") != 174)):
            reasons.append(f"false capture timing for {retained}")
    snap = fc_eval._row_to_snapshot({"turn": "100", "cities": "3", "improved_plots": "34"})
    gain = worker.compute_r6_milestone_at_turn(100, snap) - worker.compute_r6_milestone_at_turn(
        100, dict(snap, improved_plots=0))
    if abs(gain - .01) > 1e-8:
        reasons.append("improved_plots missing from T100 reward")
    for t in (150, 200):
        totals = [worker.compute_deity_v4_monotone_episode_reward(dict(
            end_turn=300, cap_lost=True, cap_loss_turn=c, cities_lost=1, bankrupt_turns=100,
            term_alive=True, reward_v6_event=True)) for c in (t, t + 1)]
        if totals[1] < totals[0]:
            reasons.append(f"bankruptcy rewards earlier capital loss at {t}")
    with tempfile.TemporaryDirectory() as tmp:
        events = Path(tmp) / "events.csv"
        events.write_text("turn,type,a,b,detail\n"
                          "147,capture,0,2,Athens|orig_cap=1|orig_owner=0|recapture=1\n"
                          "160,capture,3,2,City|capital=0\n"
                          "222,capture,3,2,Paris|orig_cap=1|capital=1|orig_owner=2\n")
        for mod in (worker, bnw_rl):
            if mod is None:
                continue
            captures = mod.extract_capital_events_from_game(Path(tmp) / "summary.csv", events, seat=2)
            if captures["capital_capture_turns"] != [222]:
                reasons.append(f"{mod.__name__} misidentified capital owner")
        if fc_eval.parse_events_csv(events, seat=2).get("first_capital_loss_turn") != 222:
            reasons.append("evaluation misidentified capital owner")
    return {"ok": not reasons, "reasons": reasons, "metrics": {"tile_gain": gain, "gap_return": float(mc[0])}}


def check_dagger_capital_loss() -> Dict[str, Any]:
    """An untagged elimination must agree with the full-game evaluation."""
    import fc_dagger_bootstrap as dag

    reasons = []
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "events.csv").write_text("turn,type,a,b,detail\n255,victory,3,-1,victory_id=4\n")
        for alive in (0, 1):
            (root / "summary.csv").write_text(
                f"turn,player,cities,alive\n255,0,{alive},{alive}\n255,3,5,1\n")
            result = dag._parse_game_outcome(root)
            if result["cap_lost"] != (alive == 0):
                reasons.append(f"wrong capital outcome for alive={alive} without tagged capture")
    return {"ok": not reasons, "reasons": reasons, "metrics": {"cases": 2}}


def check_dagger_row_budgets() -> Dict[str, Any]:
    """Reject unequal exposure from held-out rows, long worlds or partial batches."""
    import fc_dagger_bootstrap as dag

    reasons = []
    for length, n_val in [(64, 3), (192, 7)]:
        data = {"seed": np.r_[np.zeros(n_val), np.ones(17)],
                "map_w": np.full(n_val + 17, 66), "world_len": np.full(n_val + 17, length)}
        train, val = dag._matched_train_split(data, {0}, 13, 42)
        batches = dag._matched_batches(train, 8, 5, np.random.default_rng(42))
        if len(train["seed"]) != 13 or np.any(train["seed"] == 0) or len(val["seed"]) != n_val:
            reasons.append(f"L={length}: held-out rows changed training budget")
        if [len(idx) for _, _, idx in batches] != [8] * 5:
            reasons.append(f"L={length}: unequal draws per step")
    return {"ok": not reasons, "reasons": reasons, "metrics": {"steps": 5, "batch_size": 8}}


def check_online_partitions() -> Dict[str, Any]:
    """Check engine provenance, the K=8 Deity curriculum and K=4 map partitioning."""
    reasons = []
    expected = "a" * 64
    try:
        online_rl.verify_stream_engine_hashes({"valid": expected}, expected)
    except RuntimeError:
        reasons.append("rejected a verified streaming engine")
    for digest, pin in (("", expected), ("b" * 64, expected), (expected, "")):
        try:
            online_rl.verify_stream_engine_hashes({"valid": expected, "other": digest}, pin)
        except RuntimeError:
            continue
        reasons.append("accepted unverified streaming engine")
    # Check actual actor assignments. The streaming collector shares a single
    # non-Prince quota across all other difficulties, regardless of weights.
    scheduler = online_rl.CurriculumScheduler(initial_stage="deity_anchor")
    planned = worker.build_jobs_from_mix_spec(
        json.loads(scheduler.to_mix_spec_json()), total_games=80, group_k=8,
        seed_start=2153001, map_shard=0,
    )
    if sum(j["difficulty"] == "prince" and j["map"] == "Archipelago.lua" for j in planned) != 16:
        reasons.append("missing peaceful Prince anchor")
    if sum(j["difficulty"] == "deity" and j["diff_id"] == 4 and
           j["opp_handicap"] == "HANDICAP_DEITY" for j in planned) != 64 or len(planned) != 80:
        reasons.append("non-anchor games must be Deity")
    if bnw_rl is not None:
        # The default actor must collect whole groups for the learner's
        # positive CRN blend, even if neither CLI override was supplied.
        cfg = online_rl.OnlineRLConfig(lineage_id="gate_crn", actor_mode="stream", group_k=4)
        if (cfg.crn_grpo_weight != bnw_rl.DEFAULT_CRN_GRPO_WEIGHT
                or not cfg.hold_complete_crn_groups):
            reasons.append("default CRN blend and actor buffering disagree")
        # A capped batch can contain only one Prince opening, with all wins.
        for openings in (8, 11):  # One validation slot or four.
            seeds = np.repeat(np.arange(openings), 48)
            diffs = np.where(seeds == 0, 0, 4)
            train, val, _ = bnw_rl.build_stratified_seed_val_split(
                seeds, val_frac=.15, rng_seed=42, official_outcome=(diffs == 0), diff_ids=diffs
            )
            if set(diffs[train]) != {0, 4} or set(diffs[val]) != {4} or np.intersect1d(seeds[train], seeds[val]).size:
                reasons.append("validation removed or split the sole Prince opening")
    spec = {"difficulty_weights": {"king": 1.0}, "peaceful_archipelago_share": 0.0,
            "map_weights": {"Archipelago": .34, "Continents": .33, "Pangaea": .33}}
    seen = set()
    for iteration in (1, 2):
        maps = {}
        for vm in range(12):
            start = worker.batch_seed_start(1850001, iteration, vm, 8, 4)
            jobs = worker.build_jobs_from_mix_spec(spec, total_games=8, group_k=4,
                                                   seed_start=start, map_shard=vm)
            for job in jobs:
                maps[job["map"]] = maps.get(job["map"], 0) + 1
                if job["episode_id"] in seen:
                    reasons.append("overlapping CRN episode blocks")
                seen.add(job["episode_id"])
        if sorted(maps.values()) != [32, 32, 32]:
            reasons.append(f"map shard bias: {maps}")
    return {"ok": not reasons, "reasons": reasons, "metrics": {"episodes": len(seen)}}


def check_highbatch_control() -> Dict[str, Any]:
    """Exercise the production CRN signal and verify strict collection before any spend."""
    import fc_gpu_shard_merge as merge
    import fc_highbatch_rl_causal as hb
    import fc_highbatch_eval as evaluation

    reasons = []
    good = np.array([1.] * 13 + [-.01] * 7)
    minority = np.array([1., -.01] * 10)
    flips = [True] + [False] * 24
    for raw, strat, expected in ((good, good, True), (good, minority, False), (minority, good, False)):
        if evaluation.passes_causal_screen(raw, strat, .29, .29, flips) != expected:
            reasons.append("incorrect raw or stratified winner preference threshold")
    if bnw_rl is not None:
        shard = {"sub_id": np.arange(4), "world_feat": np.ones((4, 64, 24), dtype=np.float16)}
        joined = bnw_rl._join_rl_shards([shard])
        if not np.shares_memory(joined["world_feat"], shard["world_feat"]):
            reasons.append("duplicated merged learner features")
    jobs = worker.build_jobs_from_mix_spec(hb.KING_MIX, total_games=48, group_k=4,
                                           seed_start=2100001, map_shard=0)
    if len(jobs) != 48 or any(j["opp_handicap"] != "HANDICAP_KING" for j in jobs):
        reasons.append("unexpected actor difficulty")
    for leak in (1, None):
        try:
            hb.validate_actor_telemetry(dict(cp_leak=leak, games_attempted=48, games_completed=48, king_n=48), 48)
        except RuntimeError:
            continue
        reasons.append("actor leak accepted")
    ids = np.repeat(np.arange(8), np.arange(2, 10))
    scores = ids.astype(np.float32)
    with tempfile.TemporaryDirectory() as td:
        src, dst = Path(td) / "actor.npz", Path(td) / "control.npz"
        np.savez(src, episode_id=ids, seed=ids // 4, diff_id=np.ones_like(ids),
                 official_outcome=np.where(ids % 4 == 0, 1., -1.), cf_score=scores)
        try:
            merge.permute_crn_scores_within_openings(src, dst)
            with np.load(dst) as z:
                alt = z["cf_score"]
                if np.array_equal(alt, scores) or not np.array_equal(merge.official_labels(z), ids % 4 == 0):
                    reasons.append("identity shuffle or incorrect official labels")
                for start in (0, 4):
                    group = [np.unique(alt[ids == i]).tolist() for i in range(start, start + 4)]
                    if sorted(group) != [[i] for i in range(start, start + 4)]:
                        reasons.append("score crossed opening or episode")
        except (OSError, KeyError, ValueError) as exc:
            reasons.append(str(exc))
    return {"ok": not reasons, "reasons": reasons, "metrics": {"games": len(jobs)}}


def check_macro_behavior_replay() -> Dict[str, Any]:
    """Compare PPO replay against the legal-action mixture sampled by the C++ actor."""
    import torch

    sid = torch.tensor([0, 1, 3, 11, 1])
    eps = bnw_rl.macro_uniform_eps({"behavior_macro_eps": [.08] * 4 + [0.]}, sid)
    logits = torch.tensor([[1., -2., 50.]] * 5)
    mask = torch.tensor([[True, True, False]] * 5)
    lp = bnw_rl.compute_behavior_log_probs(
        logits, mask, torch.ones(5, dtype=torch.long), torch.full((5,), .25), eps
    )
    rare = 1. / (1. + math.exp(12.))
    expected = torch.tensor([math.log(.92 * rare + .04)] * 3 + [math.log(rare)] * 2)
    reasons = [] if torch.allclose(lp, expected, atol=1e-6, rtol=0) else ["macro replay mismatch"]
    return {"ok": not reasons, "reasons": reasons}


def check_credit_boundaries() -> Dict[str, Any]:
    """Check option timing, validation isolation and gradients on small real learner inputs."""
    import torch
    from civ_ai.civ5.models.recurrent_plan import compute_smdp_plan_advantages as plan

    reasons = []
    if bnw_rl is not None:
        sample = [{"turn": t} for t in (0, 10)]
        bnw_rl.assign_turn_rewards_to_decisions(sample, {5: 1., 10: 2.}, episode_id=1, gamma_turn=.98)
        if not math.isclose(sample[0]["turn_reward"], .98**5):
            reasons.append("undiscounted sparse collector reward")
        other = [dict(row, episode_id=2) for row in sample]
        kept = bnw_rl.cap_collection_episodes(sample + other, 3, np.random.default_rng(1))
        if len(kept) != 2 or not kept[-1]["done"] or kept[-1]["turn_reward"] != 2.:
            reasons.append("collector cap split episode")
    for interval in (5, 200):
        _, ret, _ = plan([0., 1.], [0., 0.], [152, 257], [0, 1],
                         commit_interval=interval, lam_opt=1., gamma=DEFAULT_GAMMA_TURN)
        if not math.isclose(ret[0], DEFAULT_GAMMA_TURN ** 105, abs_tol=1e-6):
            reasons.append(f"PLAN gap discount at interval {interval}")
    # A mid-turn emergency commits immediately. The next turn continues
    # that plan and cannot collect a second revision credit.
    _, ret, mask = plan([1., 2., 4., 8.], [0.] * 4, [0, 1, 1, 2], [0, 0, 0, 1],
                        plan_probs=np.array([[.9, .1]] * 2 + [[.1, .9]] * 2), gamma=.5)
    if not np.array_equal(mask, [1, 0, 1, 0]) or not np.allclose(ret, [2., 0., 8., 0.]):
        reasons.append("mid-turn PLAN revision credit")
    _, ret, mask = plan([1., 2., 4., 8.], [0.] * 4, [0, 1, 1, 2], [0, 0, 0, 1],
                        plan_probs=np.array([[.9, .1]] * 4), gamma=.5,
                        sampled_revisions=[True, False, True, False])
    if not np.array_equal(mask, [1, 0, 1, 0]) or not np.allclose(ret, [2., 0., 8., 0.]):
        reasons.append("repeated sampled PLAN draw lost")
    masks = []
    for q in (.8, .1):
        _, _, mask = plan([0.] * 4, [0.] * 4, [1, 2, 1, 2], [0, 1, 0, 1], [10, 10, 20, 20],
                          plan_probs=np.array([[.9, .1], [.6, .4], [.8, .2], [q, 1 - q]]))
        masks.append(mask[:2])
    if not np.array_equal(*masks):
        reasons.append("held-out PLAN changes training revisions")

    cmd = online_rl.build_gpu_learner_command(init_cvfc="a", anchor_cvfc="b", rl_batch="c",
                                               out_cvfc="d", metrics_json="e", vf_coef=0., crn_grpo_weight=1.)
    if float(cmd[cmd.index("--plan-pg-coef") + 1]) != 0.:
        reasons.append("critic-free default enables critic PLAN loss")

    default_cmd = online_rl.build_gpu_learner_command(init_cvfc="a", anchor_cvfc="b", rl_batch="c",
                                                       out_cvfc="d", metrics_json="e")
    if float(default_cmd[default_cmd.index("--plan-pg-coef") + 1]) != 0.:
        reasons.append("online default requests unsupported discrete PLAN credit")
    try:
        online_rl.validate_actor_plan_pg(.2)
    except ValueError:
        pass
    else:
        reasons.append("online FCT1 accepts discrete PLAN credit without sampled draws")

    bank = [dict(load_save=f"save{i}", bank_seed=3000000+i, horizon_turns=30) for i in range(8)]
    jobs = worker.build_jobs_from_mix_spec({}, total_games=64, group_k=2, seed_start=1700000,
                                           scenario_entries=bank, scenario_share=1.)
    columns = {key: np.array([j.get(key, j["seed"]) for j in jobs]) for key in ("source_seed", "seed")}
    groups = bnw_rl.validation_openings(columns, len(jobs))
    if not np.array_equal(groups, [3000000 + int(j["load_save"][4:]) for j in jobs]):
        reasons.append("scenario validation uses synthetic seeds")

    ep = torch.arange(4).repeat_interleave(8)
    zero = torch.zeros_like(ep, dtype=torch.float32)
    for complete in (True, False):
        done = torch.arange(len(ep)) % 8 == 7
        if not complete:
            done[-1] = False
        adv, _ = bnw_rl.compute_normalized_advantages(
            zero, ep.float() / 4, zero, zero, ep, done_t=done,
            cf_score_t=-ep.float() / 4, crn_grpo_weight=1.)
        if not bool(adv[0] > adv[-1] if complete else adv[0] < adv[-1]):
            reasons.append(f"CRN opening return mismatch complete={complete}")

    # Dynamic sampling must remove a flat group from GAE normalization too.
    ids = torch.arange(8).repeat_interleave(8)
    seeds = ids // 4
    score = torch.where(seeds == 0, ids.float(), 0.)
    raw = torch.where(seeds == 0, ids.float(), 100.)
    blended, _ = bnw_rl.compute_normalized_advantages(
        raw, score, torch.zeros_like(ids), seeds, ids, dr_grpo=True, done_t=torch.arange(len(ids)) % 8 == 7,
        dynamic_sampling_min_std=.02, crn_grpo_weight=.75)
    if blended[32:].any() or not torch.allclose(blended[:32].mean(), torch.tensor(0.), atol=1e-6):
        reasons.append("dropped group contaminates blended GAE")

    for win in (False, True):
        rewards = worker.compute_causal_deity_v4_turn_rewards(
            [190, 200, 210, 300], 0., cap_loss_turn=200, space_tech_turns={"rocketry_turn": 210},
            official_win=win, reward_v6_event=True)
        if abs(rewards[210]) > 1e-7:
            reasons.append("post-loss tech milestone uses future outcome")

    x = torch.full((4,), -1., requires_grad=True)
    ratios = bnw_rl.compute_clipped_is_ratio(x, x.detach() - torch.tensor([9., 10., 11., 90.]), rho_bar=1.2)
    loss = bnw_rl.compute_ppo_pg_row(ratios["ratio"], ratios["clipped_ratio"], ratios["vtrace_rho"],
                                     -torch.ones_like(x), clip_eps=.16, rho_bar=1.2)
    loss.sum().backward()
    if not torch.allclose(x.grad, torch.full_like(x, 1.2)):
        reasons.append("bounded corrective gradient lost")
    return {"ok": not reasons, "reasons": reasons, "metrics": {"ppo_grad": x.grad.tolist()}}


def check_es_receipts() -> Dict[str, Any]:
    import fc_es_policy_opt as es

    row = dict(seed=1, arm="challenger", rc=0, cp_leak=0, unhandled=0, summary_valid=True,
               official_ended=True, missing_audit=False, neural_ownership_pct=100,
               official_win=False, cap_lost=False)
    other = dict(row, arm="champion", cap_lost=True, cap_loss_turn=100)
    errors = []
    if es.summarize_antithetic_pair([row, other])["n_paired"] != 1:
        errors.append("clean pair rejected")
    for field, value in (("summary_valid", False), ("official_ended", False),
                         ("missing_audit", True), ("neural_ownership_pct", 99)):
        result = es.summarize_antithetic_pair([dict(row, **{field: value}), other])
        if result["n_paired"] or result["bad_rows"] != 1 or result["delta_fitness_mean"]:
            errors.append(f"invalid ES fitness accepted for {field}")
    crashed = dict(row, rc=136, cp_leak=-1, unhandled=-1, missing_audit=True)
    for index in (0, 1):
        pair = [crashed, other]
        pair[index] = dict(pair[index], cp_leak=1)
        try:
            es.drop_crashed_seed_pairs(pair, [1], 1)
        except ValueError:
            pass
        else:
            errors.append(f"crash tolerance masked cp_leak on arm {index}")
    receipt = dict(row, **dict.fromkeys(fc_eval._PAIR_CONTEXT, "pinned"),
                   seat=0, difficulty="king", non_time_win=False)
    for seed in (1, 2):
        try:
            fc_eval.validate_matched_panel(
                {"parent": [receipt], "variant": [dict(receipt, seed=seed)]},
                seeds=range(1, 2), difficulty="king", engine_hash="pinned",
            )
        except ValueError:
            if seed == 1:
                errors.append("clean paired panel rejected")
        else:
            if seed != 1:
                errors.append("mismatched openings accepted")
    return {"ok": not errors, "reasons": errors}


def check_shard_metadata_pairing() -> Dict[str, Any]:
    """Disjoint seeds alone cannot detect stale metadata after a bank reorder."""
    import fc_distill_ensemble as distill

    reasons = []
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for i in range(2):
            np.savez(root / f"src{i}.npz", source_seed=[i], cf_group_id=[10 + i])
            (root / f"src{i}.json").write_text("{}")
        shard = root / "shard_00.npz"
        shard.symlink_to(root / "src1.npz")
        meta = shard.with_suffix(".json")
        meta.symlink_to(root / "src0.json")
        try:
            distill.verify_disjoint_shard_splits([shard], [root / "src0.npz"])
        except ValueError as exc:
            if "Shard metadata mismatch" not in str(exc):
                raise
        else:
            reasons.append("accepted stale shard metadata")
        meta.unlink()
        meta.symlink_to(root / "src1.json")
        distill.verify_disjoint_shard_splits([shard], [root / "src0.npz"])
    return {"ok": not reasons, "reasons": reasons, "skipped": False, "warnings": [], "metrics": {}}


def check_surgical_holdout() -> Dict[str, Any]:
    """Exercise the same conversion and retention gate used on learner exports."""
    import fc_surgical_cf_distill as surgical

    valid = dict(non_target_kl=0.002, non_target_agree=0.99, early_defense_purch_acc=0.93,
                 peace_prod_agree=0.99, peace_purch_agree=0.99)
    reasons = []
    for mode in ("early_defense_purch", "early_defense"):
        row = dict(valid)
        if mode == "early_defense":
            row["early_defense_prod_acc"] = 0.91
        if not surgical.check_zero_collision_gate(row, mode=mode)["passed"]:
            reasons.append(f"{mode} rejected complete metrics")
        for key in row:
            missing = dict(row)
            del missing[key]
            for bad in (missing, {**row, key: float("nan")}):
                if surgical.check_zero_collision_gate(bad, mode=mode)["passed"]:
                    reasons.append(f"{mode} accepted missing or nonfinite {key}")
    return {"ok": not reasons, "reasons": reasons, "skipped": False, "warnings": [], "metrics": {}}


def check_exit_balance() -> Dict[str, Any]:
    """Uneven branch lengths and rare actions must not tilt signed credit."""
    import fc_reseed_exit_distill as ex

    groups = np.array([1, 1, 1, 2, 2, 2])
    positive = np.array([True, True, False, True, False, False])
    factors = ex.de.compute_subsystem_weights(np.array([1, 2, 1, 1, 1, 3]))[[1, 2, 1, 1, 1, 3]]
    reasons = []
    for seed in (None, 42):
        w, _ = ex.compute_group_balanced_contrastive_weights(
            groups, np.ones(6), positive, subsystem_weights=factors, shuffle_seed=seed,
        )
        if not np.allclose(np.bincount(groups, w), 0, atol=1e-6):
            reasons.append("unbalanced effective ExIt group weights")
        if not (abs(w[1]) > abs(w[0]) > 0):
            reasons.append("rare subsystem weighting missing")
        # One paired window, unequal turn sizes. At one scored row per
        # turn the two-row turns must each carry twice the full-bank weight.
        data = dict(sub_id=np.ones(6), episode_id=np.array([1, 1, 2, 3, 4, 4]),
                    cf_group_id=groups, turn=np.ones(6), mem_prev=np.zeros((6, 2)))
        windows = ex.build_turn_bptt_windows(data, is_pos=positive)
        pairs = ex._group_paired_bptt_windows(windows)
        effective = ex.bptt_sampling_weights(pairs, w, 1) / np.array([2, 2, 1, 1, 2, 2])
        if not np.allclose(effective, w, atol=1e-6):
            reasons.append("BPTT decision sampling changed signed credit")
    return {"ok": not reasons, "reasons": reasons, "skipped": False, "warnings": [], "metrics": {}}


def check_bounded_pbrs() -> Dict[str, Any]:
    """Check the production bound on unequal turn gaps and terminal boundaries."""
    gamma = DEFAULT_GAMMA_TURN
    turns = np.array([0, 2, 2, 7, 10, 0, 2, 2, 7, 10, 3, 6])
    episodes = np.repeat([1, 2, 3], [5, 5, 2])
    done = np.zeros(len(turns), dtype=bool)
    done[[4, 9]] = True
    idx = rl_fix.extract_episode_turn_first_indices(episodes, turns)
    phi = [.02, .12, .06, -.13, .02, -.12, -.06, .13, .03, -.09]
    delta, _ = rl_fix.compute_clipped_pbrs_decision_deltas(
        len(turns), episodes, turns, done, idx, phi, gamma=gamma, pbrs_clip=.08,
    )
    offsets = (delta[:10] * gamma**turns[:10]).reshape(2, 5).sum(axis=1)
    reasons = []
    if not np.allclose(offsets, 0, atol=1e-7):
        reasons.append("Bounded PBRS changed complete discounted returns")
    if not 0 < np.max(np.abs(delta)) <= .08 + 1e-7:
        reasons.append("Bounded PBRS inactive or outside the per-turn bound")
    if delta[2] or delta[7] or delta[-1] or not np.isclose(delta[-2], -.04 * gamma**3):
        reasons.append("Bounded PBRS misplaced a decision or truncated transition")
    return {"ok": not reasons, "reasons": reasons, "discounted_offsets": offsets.tolist()}


def check_survival_audit() -> Dict[str, Any]:
    """A label-only change must tie, and unknown leak counts cannot contribute wins."""
    reasons = []
    for cities, proxy in ((1, None), (0, "bad"), (0, float("nan"))):
        rows = [dict(cp_leak=0, cap_lost=lost, cities_lost=cities, shaping_total=proxy)
                for lost in (True, False)]
        result = fc_eval.compute_reward_quality_and_routing(rows)
        if result["shaping_vs_survival_non_circular_auc"] != .5:
            reasons.append(f"Capital label affects fallback score with {cities} lost cities and proxy {proxy}")
    unknown = [dict(cp_leak=value, official_win=True) for value in (None, False, .5)]
    result = fc_eval.compute_reward_quality_and_routing([dict(cp_leak=0), *unknown])
    if result["n_games"] != 1 or result["official_wins"] or result["recommended_track"] != "infra_debug":
        reasons.append("Unknown leak counts must be quarantined before routing")
    return {"ok": not reasons, "reasons": reasons}


def check_map_collapse_routing() -> Dict[str, Any]:
    """Replay the capital-loss counts of the arb1285 Immortal control."""
    rows = [
        dict(map=name, cp_leak=0, cap_lost=i < losses, combat_kd_ratio=.643,
             shaping_score=float(i >= losses), official_win=False)
        for name, losses in (("Pangaea", 8), ("Continents", 10), ("Archipelago", 3))
        for i in range(12)
    ]
    result = fc_eval.compute_reward_quality_and_routing(rows)
    ok = ("map_specific_collapse" in result["triggered_audits"]
          and result["recommended_track"] == "tactical_combat")
    return {"ok": ok, "reasons": [] if ok else ["Missed non-Pangaea capital collapse"]}


def run_gate(
    *,
    engine_profile: str = "v26_space_conv_r6",
    batch_summary: Optional[Mapping[str, Any]] = None,
    batch_summary_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Execute all Learning Integrity & Mutation Gate checks and return structured report."""
    t0 = time.monotonic()
    checks: Dict[str, Dict[str, Any]] = {
        "exit_balance": check_exit_balance(),
        "surgical_holdout": check_surgical_holdout(),
        "shard_metadata_pairing": check_shard_metadata_pairing(),
        "es_receipts": check_es_receipts(),
        "credit_boundaries": check_credit_boundaries(),
        "map_collapse_routing": check_map_collapse_routing(),
        "survival_audit": check_survival_audit(),
        "bounded_pbrs": check_bounded_pbrs(),
        "macro_behavior_replay": check_macro_behavior_replay(),
        "online_partitions": check_online_partitions(),
        "highbatch_control": check_highbatch_control(),
        "sparse_reward_events": check_sparse_reward_events(),
        "dagger_row_budgets": check_dagger_row_budgets(),
        "dagger_capital_loss": check_dagger_capital_loss(),
        "varlen_fct1_space_signal": check_varlen_fct1_space_signal(),
        "reference_gae_truncation_parity": check_reference_gae_truncation_parity(),
        "reward_dominance_and_credit_assignment": check_reward_dominance_and_credit_assignment(),
        "causal_tactical_retention": check_causal_tactical_retention(engine_profile=engine_profile),
    }

    if batch_summary is not None:
        checks["batch_preflight_health"] = check_batch_preflight_health(batch_summary)
    elif batch_summary_path is not None:
        p = Path(batch_summary_path)
        if not p.is_file():
            checks["batch_preflight_health"] = {
                "ok": False,
                "skipped": False,
                "reasons": [f"batch summary file not found: {p}"],
                "warnings": [],
                "metrics": {},
            }
        else:
            try:
                loaded = json.loads(p.read_text(encoding="utf-8"))
                if not isinstance(loaded, Mapping):
                    raise ValueError(f"Expected JSON object in {p}, got {type(loaded).__name__}")
                checks["batch_preflight_health"] = check_batch_preflight_health(loaded)
            except Exception as exc:
                checks["batch_preflight_health"] = {
                    "ok": False,
                    "skipped": False,
                    "reasons": [f"failed to parse batch summary {p}: {type(exc).__name__}: {exc}"],
                    "warnings": [],
                    "metrics": {},
                }
    else:
        checks["batch_preflight_health"] = {
            "ok": True,
            "skipped": True,
            "reasons": [],
            "warnings": [],
            "metrics": {},
        }

    failed_checks = [name for name, res in checks.items() if not bool(res.get("ok"))]
    failure_reasons: List[str] = []
    for name in failed_checks:
        for r in checks[name].get("reasons", []):
            failure_reasons.append(f"[{name}] {r}")

    return {
        "gate": GATE_VERSION,
        "all_ok": len(failed_checks) == 0,
        "elapsed_s": round(time.monotonic() - t0, 4),
        "checks": checks,
        "failed_checks": failed_checks,
        "failure_reasons": failure_reasons,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Civ V RL Learning Integrity & Mutation Gate (Gate 1)")
    ap.add_argument("--json", action="store_true", dest="as_json", help="Emit structured JSON report on stdout")
    ap.add_argument(
        "--batch-summary",
        default="",
        help="Optional path to live batch/canary summary JSON for Check 5 pre-flight health validation",
    )
    ap.add_argument(
        "--engine-profile",
        default="v26_space_conv_r6",
        help="Engine profile to audit in Check 4 (default: v26_space_conv_r6)",
    )
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    bs_path = Path(args.batch_summary) if str(args.batch_summary or "").strip() else None
    report = run_gate(engine_profile=str(args.engine_profile), batch_summary_path=bs_path)
    if args.as_json:
        print(json.dumps(report, indent=2, sort_keys=False), flush=True)
    else:
        status = "PASS" if report["all_ok"] else "FAIL"
        print(f"[Gate 1: {GATE_VERSION}] {status} in {report['elapsed_s']:.3f}s", flush=True)
        for name, res in report["checks"].items():
            tag = "SKIP" if res.get("skipped") else ("PASS" if res.get("ok") else "FAIL")
            print(f"  - {name}: {tag}", flush=True)
            for reason in res.get("reasons", []):
                print(f"      * {reason}", flush=True)
    return 0 if report["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
