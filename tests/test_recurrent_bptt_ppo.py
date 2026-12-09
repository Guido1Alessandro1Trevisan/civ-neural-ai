#!/usr/bin/env python3
"""Comprehensive tests & throughput benchmark for R2D2-Style Recurrent PPO (BPTT = 1 / 8 / 16 / 32).

Verifies all 4 Track-2 deliverables:
  1. Pure-NumPy/PyTorch-compatible `build_recurrent_turn_chunks` & `pack_recurrent_chunk_minibatches`
     matching C++ `CivFullControlNet.h` once-per-turn `mem_gru` update semantics, strict
     within-episode contiguous windows, right-aligned burn-in, and zero episode-boundary crossings.
  2. Test 1 (Exact multi-turn gradient flow): Synthetic delayed-signal Civ task (cue at turn 0
     determines reward/target at turn t+6) proves `bptt_len=1` gets EXACTLY 0.0 cross-turn
     gradient from turn t+6 back to turn 0, while `bptt_len=8, 16, 32` gets strictly nonzero
     cross-turn `mem_gru` & turn-0 input gradients and reduces delayed-cue loss!
  3. Test 2 (Strict episode-boundary masking): Proves zero hidden-state and zero gradient leakage
     across episode boundaries, plus exact `turn == 0` zero-memory reset even with corrupted
     `stored_mem_prev`.
  4. Test 3 (R2D2 burn-in staleness): Proves `burn_in=4` strictly reduces `mem_state` drift when
     initial `stored_mem_prev` is stale/perturbed, while emitting zero gradient into burn-in turns.
  5. Test 4 (End-to-end `cmd_train` parity): Runs `fc_real_bnw_rl.py train` with
     `--bptt-len 8 --bptt-burn-in 2` and verifies `step0_approx_kl < 1e-4`,
     `mem_gru_grad_norm > 0`, `bptt_step_ms > 0`, `n_chunks > 0`, zero val-seed leak,
     `.cvfc v1` header bit-identity, and `.critic.pt` sidecar save/load round-trip.
  6. `fc_online_rl.py` CLI / `OnlineRLConfig` / manifest / `build_gpu_learner_command` wiring.
  7. Throughput benchmark on `PureCivFormer Deep-128` for `BPTT = 1 vs 8 vs 16 vs 32`.
"""
from __future__ import annotations

import json
import math
import py_compile
import struct
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pytest

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _PROJECT_ROOT / "src"
_SCRIPTS_ROOT = _PROJECT_ROOT / "scripts"
for _p in (str(_SRC_ROOT), str(_SCRIPTS_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fc_online_rl as online_rl  # noqa: E402
import fc_real_bnw_rl as bnw_rl  # noqa: E402
from civ_ai.civ5.training.rl_methodology_fixes import (  # noqa: E402
    build_recurrent_turn_chunks,
    pack_recurrent_chunk_minibatches,
)

try:
    import torch
    import torch.nn.functional as F

    _HAS_TORCH = True
except ImportError:  # pragma: no cover - CPU-only controller without PyTorch
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    _HAS_TORCH = False


# ============================================================================
# 0. Pure-Python Compile, Chunker & Online-RL Wiring Tests (Zero PyTorch Req)
# ============================================================================

def test_track2_modified_files_py_compile_cleanly() -> None:
    for rel in (
        "src/civ_ai/civ5/training/rl_methodology_fixes.py",
        "scripts/fc_real_bnw_rl.py",
        "scripts/fc_online_rl.py",
    ):
        p = _PROJECT_ROOT / rel
        assert py_compile.compile(str(p), doraise=True), f"py_compile failed for {rel}"


@pytest.mark.parametrize("bptt_len", [1, 8, 16, 32])
@pytest.mark.parametrize("burn_in", [0, 2, 4])
def test_build_recurrent_turn_chunks_invariants_multi_decision_per_turn(
    bptt_len: int,
    burn_in: int,
) -> None:
    """Every decision appears in active_mask EXACTLY ONCE; zero episode-boundary crossings."""
    rng = np.random.default_rng(123 + bptt_len * 7 + burn_in)
    # 3 episodes with different turn lengths (short < bptt_len, medium, long) and 1..3 decisions/turn
    ep_specs = [(101, 5), (202, 19), (303, 37)]
    ep_list: List[int] = []
    turn_list: List[int] = []
    dec_order_list: List[int] = []
    global_idx = 0
    for eid, n_t in ep_specs:
        for t in range(n_t):
            n_d = int(rng.integers(1, 4))
            for d in range(n_d):
                ep_list.append(eid)
                turn_list.append(t)
                dec_order_list.append(global_idx * 10 + d)
                global_idx += 1

    n_total = len(ep_list)
    # Shuffle input order to prove chunker sorts chronologically by (episode_id, turn, decision_order)
    perm = rng.permutation(n_total)
    ep_arr = np.asarray(ep_list, dtype=np.int64)[perm]
    turn_arr = np.asarray(turn_list, dtype=np.int64)[perm]
    dec_idx_arr = np.arange(n_total, dtype=np.int64)[perm]
    dec_ord_arr = np.asarray(dec_order_list, dtype=np.int64)[perm]
    mem_prev_arr = rng.normal(0.0, 1.0, size=(n_total, 16)).astype(np.float32)

    chunks = build_recurrent_turn_chunks(
        ep_arr,
        turn_arr,
        dec_idx_arr,
        bptt_len=bptt_len,
        burn_in=burn_in,
        mem_prev=mem_prev_arr,
        decision_order=dec_ord_arr,
    )

    c_cnt = chunks["n_chunks"]
    w_len = burn_in + bptt_len
    assert chunks["window_len"] == w_len
    assert chunks["turn_numbers"].shape == (c_cnt, w_len)
    assert chunks["valid_mask"].shape == (c_cnt, w_len)
    assert chunks["is_burn_in"].shape == (c_cnt, w_len)
    assert chunks["active_mask"].shape == (c_cnt, w_len)
    assert chunks["stored_mem_prev"].shape == (c_cnt, 16)

    # Burn-in strictly occupies slots < burn_in; active strictly occupies slots >= burn_in
    if burn_in > 0:
        assert not bool(chunks["active_mask"][:, :burn_in].any())
        assert not bool(chunks["is_burn_in"][:, burn_in:].any())
    else:
        assert not bool(chunks["is_burn_in"].any())
    np.testing.assert_array_equal(
        chunks["valid_mask"],
        chunks["is_burn_in"] | chunks["active_mask"],
    )

    # Check every chunk is strictly within ONE episode, strictly ascending turns, and turn==0 resets mem
    seen_active_decs: List[int] = []
    for c in range(c_cnt):
        cid_ep = int(chunks["chunk_episode_id"][c])
        v_slots = np.flatnonzero(chunks["valid_mask"][c])
        assert v_slots.size >= 1
        # Valid slots must be contiguous
        np.testing.assert_array_equal(v_slots, np.arange(v_slots[0], v_slots[-1] + 1))
        t_seq = chunks["turn_numbers"][c, v_slots]
        assert bool(np.all(np.diff(t_seq) > 0)), f"Non-increasing turns in chunk {c}: {t_seq}"

        # Chunk starting at turn 0 must reset stored_mem_prev to exact zeros
        if int(t_seq[0]) == 0:
            assert bool(chunks["chunk_reset_mem"][c]) is True
            np.testing.assert_array_equal(chunks["stored_mem_prev"][c], np.zeros((16,), dtype=np.float32))
        else:
            assert bool(chunks["chunk_reset_mem"][c]) is False
            init_dec = int(chunks["chunk_init_decision_idx"][c])
            np.testing.assert_allclose(chunks["stored_mem_prev"][c], mem_prev_arr[init_dec], atol=1e-6)

        for w in v_slots.tolist():
            os_i, oe_i = int(chunks["turn_dec_offsets"][c, w, 0]), int(chunks["turn_dec_offsets"][c, w, 1])
            decs_cw = chunks["turn_dec_indices"][os_i:oe_i]
            assert decs_cw.size >= 1
            assert int(decs_cw[0]) == int(chunks["anchor_decision_idx"][c, w])
            # Every decision in this chunk belongs to the exact same episode_id!
            for d_global in decs_cw.tolist():
                assert ep_list[d_global] == cid_ep
                assert turn_list[d_global] == int(chunks["turn_numbers"][c, w])
            if bool(chunks["active_mask"][c, w]):
                seen_active_decs.extend(decs_cw.tolist())

    # Every single decision is covered in active_mask EXACTLY ONCE!
    assert len(seen_active_decs) == n_total
    assert sorted(seen_active_decs) == list(range(n_total))
    assert chunks["n_active_decisions"] == n_total

    # Chunk minibatch packer covers every chunk exactly once
    mbs = pack_recurrent_chunk_minibatches(chunks["chunk_active_dec_counts"], target_decisions=12)
    packed_ids = np.concatenate(mbs, axis=0)
    assert sorted(packed_ids.tolist()) == list(range(c_cnt))


def test_online_rl_bptt_config_cli_manifest_and_command_wiring(tmp_path: Path) -> None:
    parser = online_rl.build_arg_parser()
    args = parser.parse_args(
        [
            "plan",
            "--lineage-id", "test_bptt_lin",
            "--bptt-len", "16",
            "--bptt-burn-in", "4",
            "--work-dir", str(tmp_path / "work"),
        ]
    )
    cfg = online_rl._config_from_args(args)
    assert cfg.bptt_len == 16
    assert cfg.bptt_burn_in == 4

    plan = online_rl.build_lineage_plan(cfg)
    assert plan["hyperparams"]["bptt_len"] == 16
    assert plan["hyperparams"]["bptt_burn_in"] == 4

    cmd_def = online_rl.build_gpu_learner_command(
        init_cvfc=tmp_path / "init.cvfc",
        anchor_cvfc=tmp_path / "init.cvfc",
        rl_batch=str(tmp_path / "batch.npz"),
        out_cvfc=tmp_path / "out.cvfc",
        metrics_json=tmp_path / "metrics.json",
    )
    assert "--bptt-len" in cmd_def and cmd_def[cmd_def.index("--bptt-len") + 1] == "1"
    assert "--bptt-burn-in" in cmd_def and cmd_def[cmd_def.index("--bptt-burn-in") + 1] == "0"

    cmd_bptt = online_rl.build_gpu_learner_command(
        init_cvfc=tmp_path / "init.cvfc",
        anchor_cvfc=tmp_path / "init.cvfc",
        rl_batch=str(tmp_path / "batch.npz"),
        out_cvfc=tmp_path / "out.cvfc",
        metrics_json=tmp_path / "metrics.json",
        bptt_len=16,
        bptt_burn_in=4,
    )
    assert cmd_bptt[cmd_bptt.index("--bptt-len") + 1] == "16"
    assert cmd_bptt[cmd_bptt.index("--bptt-burn-in") + 1] == "4"

    with pytest.raises(ValueError, match="bptt_len"):
        online_rl.OnlineRLConfig(bptt_len=0)
    with pytest.raises(ValueError, match="bptt_burn_in"):
        online_rl.OnlineRLConfig(bptt_burn_in=-1)


# ============================================================================
# Shared Torch Helpers for Tests 1-4 & Deep-128 Throughput Benchmark
# ============================================================================

def _make_synthetic_recurrent_tensors(
    *,
    n_episodes: int,
    turns_per_ep: int,
    decs_per_turn: int = 1,
    n_cands: int = 8,
    seed: int = 7,
) -> Dict[str, np.ndarray]:
    from civ_ai.civ5.models.pure_civformer import (
        D_ACT_IN,
        D_CAND_IN,
        D_MEM,
        D_WORLD_IN,
        L_WORLD,
        N_PLANS,
        N_SUBSYSTEMS,
        N_VERBS,
    )

    rng = np.random.default_rng(seed)
    n_total = n_episodes * turns_per_ep * decs_per_turn
    ep_ids = np.repeat(np.arange(1, n_episodes + 1, dtype=np.int64), turns_per_ep * decs_per_turn)
    seeds = np.repeat(np.arange(1_700_001, 1_700_001 + n_episodes, dtype=np.int32), turns_per_ep * decs_per_turn)
    turns = np.tile(np.repeat(np.arange(turns_per_ep, dtype=np.int16), decs_per_turn), n_episodes)

    wf = rng.normal(0.0, 0.25, size=(n_total, L_WORLD, D_WORLD_IN)).astype(np.float32)
    wt = rng.integers(0, 11, size=(n_total, L_WORLD), dtype=np.uint8)
    wm = np.ones((n_total, L_WORLD), dtype=np.bool_)
    wqr = rng.integers(0, 16, size=(n_total, L_WORLD, 2), dtype=np.int16)
    wrel_p = np.zeros((n_total, (L_WORLD * L_WORLD) // 4), dtype=np.uint8)
    mp = np.zeros((n_total, D_MEM), dtype=np.float32)
    af = rng.normal(0.0, 0.25, size=(n_total, D_ACT_IN)).astype(np.float32)
    aqr = rng.integers(0, 16, size=(n_total, 2), dtype=np.int16)
    sid = rng.integers(0, N_SUBSYSTEMS, size=(n_total,), dtype=np.uint8)
    cf = rng.normal(0.0, 0.25, size=(n_total, n_cands, D_CAND_IN)).astype(np.float32)
    cv = rng.integers(0, N_VERBS, size=(n_total, n_cands), dtype=np.uint8)
    cp = rng.integers(-1, L_WORLD, size=(n_total, n_cands), dtype=np.int8)
    cr = rng.integers(-3, 4, size=(n_total, n_cands, 2), dtype=np.int16)
    cm = np.ones((n_total, n_cands), dtype=np.bool_)
    plan_raw = rng.uniform(0.05, 1.0, size=(n_total, N_PLANS)).astype(np.float32)
    plan_probs = plan_raw / plan_raw.sum(axis=-1, keepdims=True)
    return {
        "episode_id": ep_ids,
        "seed": seeds,
        "turn": turns,
        "world_feat": wf,
        "world_type": wt,
        "world_mask": wm,
        "world_hex_qr": wqr,
        "world_rel_packed": wrel_p,
        "mem_prev": mp,
        "act_feat": af,
        "act_qr": aqr,
        "sub_id": sid,
        "cand_feat": cf,
        "cand_verb": cv,
        "cand_ptr": cp,
        "cand_rel_qr": cr,
        "cand_mask": cm,
        "plan_probs": plan_probs,
    }


def _rollout_exact_cpp_mem_and_logp(
    model: Any,
    arrs: Dict[str, np.ndarray],
    *,
    beh_temps: np.ndarray,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Roll out exact once-per-turn `mem_gru` semantics matching C++ `CivFullControlNet.h`."""
    from civ_ai.civ5.training.fc_gpu_rl_trainer import _unpack_rel_2bit_gpu

    n_total = int(arrs["episode_id"].shape[0])
    d_mem = int(arrs["mem_prev"].shape[1])
    k_cands = int(arrs["cand_mask"].shape[1])
    mp_exact = np.zeros((n_total, d_mem), dtype=np.float32)
    chosen = np.zeros((n_total,), dtype=np.int16)
    old_lp = np.zeros((n_total,), dtype=np.float32)

    wf_t = torch.from_numpy(arrs["world_feat"])
    wt_t = torch.from_numpy(arrs["world_type"])
    wm_t = torch.from_numpy(arrs["world_mask"])
    wqr_t = torch.from_numpy(arrs["world_hex_qr"])
    wrel_p_t = torch.from_numpy(arrs["world_rel_packed"])
    af_t = torch.from_numpy(arrs["act_feat"])
    aqr_t = torch.from_numpy(arrs["act_qr"])
    sid_t = torch.from_numpy(arrs["sub_id"])
    cf_t = torch.from_numpy(arrs["cand_feat"])
    cv_t = torch.from_numpy(arrs["cand_verb"])
    cp_t = torch.from_numpy(arrs["cand_ptr"])
    cr_t = torch.from_numpy(arrs["cand_rel_qr"])
    cm_t = torch.from_numpy(arrs["cand_mask"])
    pp_t = torch.from_numpy(arrs["plan_probs"])

    model.eval()
    with torch.no_grad():
        ep_ids = arrs["episode_id"]
        turns = arrs["turn"]
        for eid in np.unique(ep_ids).tolist():
            ep_rows = np.flatnonzero(ep_ids == eid)
            mem_cur = torch.zeros((1, d_mem), dtype=torch.float32)
            for t_val in np.unique(turns[ep_rows]).tolist():
                t_rows = ep_rows[turns[ep_rows] == t_val]
                idx_t = torch.from_numpy(t_rows.astype(np.int64))
                mem_in = mem_cur.expand(int(t_rows.size), -1)
                mp_exact[t_rows] = mem_in.numpy()
                H_w, mem_next, _ = model.encode_world(
                    wf_t[idx_t],
                    wt_t[idx_t],
                    wm_t[idx_t],
                    wqr_t[idx_t],
                    world_rel=_unpack_rel_2bit_gpu(wrel_p_t[idx_t]),
                    mem_prev=mem_in,
                    map_w=66,
                    plan_probs_override=pp_t[idx_t],
                    use_sdpa=True,
                )
                lg = model.score_actions(
                    H_w, wm_t[idx_t], wqr_t[idx_t], af_t[idx_t], aqr_t[idx_t], sid_t[idx_t],
                    cf_t[idx_t], cv_t[idx_t], cp_t[idx_t], cr_t[idx_t], cm_t[idx_t],
                    map_w=66, use_sdpa=True,
                ).float()
                bt_t = torch.from_numpy(beh_temps[t_rows].astype(np.float32)).unsqueeze(-1)
                scaled = (lg / bt_t).masked_fill(~cm_t[idx_t], -1e9)
                lp_beh = F.log_softmax(scaled, dim=-1)
                probs_beh = lp_beh.exp().numpy()
                for local_j, g_row in enumerate(t_rows.tolist()):
                    p_j = probs_beh[local_j]
                    p_j = p_j / p_j.sum()
                    ch = int(rng.choice(k_cands, p=p_j))
                    chosen[g_row] = ch
                    old_lp[g_row] = float(lp_beh[local_j, ch].item())
                # Once-per-turn mem_gru commit from first (anchor) decision of turn!
                mem_cur = mem_next[:1].detach().clone()
    return mp_exact, chosen, old_lp


# ============================================================================
# Test 1: Exact Multi-Turn Gradient Flow on Delayed-Signal Civ Task (t=0 -> t+6)
# ============================================================================

@pytest.mark.skipif(not _HAS_TORCH, reason="PyTorch not installed")
def test_1_exact_multi_turn_gradient_flow_and_delayed_cue_learning() -> None:
    from civ_ai.civ5.models.pure_civformer import D_MEM, D_WORLD_IN, L_WORLD, N_PLANS, PureCivFormer
    from civ_ai.civ5.training.fc_gpu_rl_trainer import _autocast_ctx, _unpack_rel_2bit_gpu

    torch.manual_seed(17)
    dev = torch.device("cpu")
    model = PureCivFormer(world_layers=2, action_layers=1, n_plans=N_PLANS).train()

    # Construct 4 episodes x 32 turns:
    #   - Cue (+3.0 vs -3.0 across slot 0 features) appears ONLY at turn 0!
    #   - Turns 1..31 have IDENTICAL neutral zero observations across all episodes!
    #   - At turn t=6, target action/value depends strictly on the turn-0 cue (+1 -> cand 0, -1 -> cand 1).
    n_eps = 4
    n_turns = 32
    cue_signs = np.array([+1.0, -1.0, +1.0, -1.0], dtype=np.float32)
    arrs = _make_synthetic_recurrent_tensors(n_episodes=n_eps, turns_per_ep=n_turns, decs_per_turn=1, n_cands=4, seed=41)
    # Neutralize world/action/candidate features for turns > 0 so ONLY turn-0 cue carries the signal!
    wf_base = np.zeros_like(arrs["world_feat"])
    af_base = np.zeros_like(arrs["act_feat"])
    cf_base = np.zeros_like(arrs["cand_feat"])
    cf_base[:, 0, 0] = 1.0
    cf_base[:, 1, 1] = 1.0
    for ep_i in range(n_eps):
        row_t0 = ep_i * n_turns
        wf_base[row_t0, 0, :8] = 3.0 * cue_signs[ep_i]
        wf_base[row_t0, 3, :8] = 2.0 * cue_signs[ep_i]
    arrs["world_feat"] = wf_base
    arrs["act_feat"] = af_base
    arrs["cand_feat"] = cf_base
    arrs["sub_id"][:] = 1
    arrs["cand_verb"][:] = 0
    arrs["cand_ptr"][:] = -1
    arrs["cand_rel_qr"][:] = 0
    arrs["cand_mask"][:] = False
    arrs["cand_mask"][:, :2] = True

    wt = torch.from_numpy(arrs["world_type"])
    wm = torch.from_numpy(arrs["world_mask"])
    wqr = torch.from_numpy(arrs["world_hex_qr"])
    wrel_p = torch.from_numpy(arrs["world_rel_packed"])
    af = torch.from_numpy(arrs["act_feat"])
    aqr = torch.from_numpy(arrs["act_qr"])
    sid = torch.from_numpy(arrs["sub_id"])
    cf = torch.from_numpy(arrs["cand_feat"])
    cv = torch.from_numpy(arrs["cand_verb"])
    cp = torch.from_numpy(arrs["cand_ptr"])
    cr = torch.from_numpy(arrs["cand_rel_qr"])
    cm = torch.from_numpy(arrs["cand_mask"])
    mp_zero = torch.zeros((n_eps * n_turns, D_MEM), dtype=torch.float32)

    # Target at turn t+6 (turn 6): cand 0 for +1 cue, cand 1 for -1 cue
    target_t6_rows = [ep_i * n_turns + 6 for ep_i in range(n_eps)]
    target_actions = torch.tensor([0 if c > 0 else 1 for c in cue_signs], dtype=torch.long)
    target_vals = torch.tensor([1.0 if c > 0 else -1.0 for c in cue_signs], dtype=torch.float32)
    t0_rows = [ep_i * n_turns for ep_i in range(n_eps)]

    # (A) bptt_len = 1: turn 6 reads DETACHED stored mem_prev -> EXACTLY 0.0 gradient back to turn 0!
    wf_b1 = torch.from_numpy(wf_base).clone().requires_grad_(True)
    model.zero_grad(set_to_none=True)
    # Simulate detached single-step rollout: compute stored mp with no_grad first, then single-step forward at t=6
    with torch.no_grad():
        mem_cur = torch.zeros((n_eps, D_MEM), dtype=torch.float32)
        for t in range(6):
            r_t = torch.tensor([ep_i * n_turns + t for ep_i in range(n_eps)], dtype=torch.long)
            _, mem_cur, _ = model.encode_world(
                wf_b1[r_t], wt[r_t], wm[r_t], wqr[r_t],
                world_rel=_unpack_rel_2bit_gpu(wrel_p[r_t]),
                mem_prev=mem_cur, map_w=66, plan_probs_override=None, use_sdpa=True,
            )
        mem_stored_t6 = mem_cur.detach()
    r_t6 = torch.tensor(target_t6_rows, dtype=torch.long)
    H_t6, mem_n_t6, _ = model.encode_world(
        wf_b1[r_t6], wt[r_t6], wm[r_t6], wqr[r_t6],
        world_rel=_unpack_rel_2bit_gpu(wrel_p[r_t6]),
        mem_prev=mem_stored_t6, map_w=66, plan_probs_override=None, use_sdpa=True,
    )
    lg_t6 = model.score_actions(
        H_t6, wm[r_t6], wqr[r_t6], af[r_t6], aqr[r_t6], sid[r_t6],
        cf[r_t6], cv[r_t6], cp[r_t6], cr[r_t6], cm[r_t6], map_w=66, use_sdpa=True,
    )
    v_t6 = model.compute_critic_and_aux(
        H_t6, wm[r_t6], mem_n_t6, rl_critic_only=True,
        world_summary=getattr(model, "_last_pma_summary", None),
    )["v_win"]
    loss_b1 = F.cross_entropy(lg_t6[:, :2], target_actions) + F.mse_loss(v_t6, target_vals)
    loss_b1.backward()
    assert wf_b1.grad is not None
    grad_t0_bptt1 = float(wf_b1.grad[t0_rows].abs().sum().item())
    assert grad_t0_bptt1 == 0.0, f"Expected 0.0 cross-turn gradient for bptt_len=1, got {grad_t0_bptt1}"

    # (B) bptt_len in {8, 16, 32}: strictly NONZERO cross-turn gradient from turn 6 back to turn 0 AND mem_gru!
    for bptt_k in (8, 16, 32):
        chunks = build_recurrent_turn_chunks(
            arrs["episode_id"], arrs["turn"], np.arange(n_eps * n_turns, dtype=np.int64),
            bptt_len=bptt_k, burn_in=0,
        )
        # Select the first chunk of each episode (covering turns 0..bptt_k-1, which includes both turn 0 and turn 6!)
        first_cids = np.array(
            [c for c in range(chunks["n_chunks"]) if int(chunks["turn_numbers"][c, 0]) == 0],
            dtype=np.int64,
        )
        assert first_cids.size == n_eps
        wf_bk = torch.from_numpy(wf_base).clone().requires_grad_(True)
        model.zero_grad(set_to_none=True)
        out = bnw_rl.unroll_bptt_chunk_minibatch(
            model, chunks, first_cids,
            wf=wf_bk, wt=wt, wm=wm, wqr=wqr, wrel_p=wrel_p, mp=mp_zero,
            plan_probs_override_t=None, map_w=66, dev=dev, use_bf16=False,
            freeze_backbone=False, unpack_rel_fn=_unpack_rel_2bit_gpu, autocast_ctx_fn=_autocast_ctx,
        )
        idx_out = out["idx"]
        # Isolate ONLY turn-6 rows from the concatenated active unroll output
        pos_t6 = torch.tensor(
            [int((idx_out == r).nonzero(as_tuple=False)[0].item()) for r in target_t6_rows],
            dtype=torch.long,
        )
        H_6 = out["H_w"][pos_t6]
        m_6 = out["mem_n"][pos_t6]
        ws_6 = out["ws_pma"][pos_t6] if out["ws_pma"] is not None else None
        lg_6 = model.score_actions(
            H_6, wm[r_t6], wqr[r_t6], af[r_t6], aqr[r_t6], sid[r_t6],
            cf[r_t6], cv[r_t6], cp[r_t6], cr[r_t6], cm[r_t6], map_w=66, use_sdpa=True,
        )
        v_6 = model.compute_critic_and_aux(
            H_6, wm[r_t6], m_6, rl_critic_only=True, world_summary=ws_6,
        )["v_win"]
        loss_bk = F.cross_entropy(lg_6[:, :2], target_actions) + F.mse_loss(v_6, target_vals)
        loss_bk.backward()
        assert wf_bk.grad is not None
        grad_t0_bk = float(wf_bk.grad[t0_rows].norm().item())
        gru_gn_bk = bnw_rl._compute_mem_gru_grad_norm(model)
        assert grad_t0_bk > 1e-6, f"bptt_len={bptt_k}: expected nonzero turn-0 grad from turn-6 loss, got {grad_t0_bk}"
        assert gru_gn_bk > 1e-6, f"bptt_len={bptt_k}: expected nonzero mem_gru grad norm, got {gru_gn_bk}"

    # (C) Optimization check: 20 Adam steps with bptt_len=8 strictly reduces delayed turn-6 cue loss!
    chunks_8 = build_recurrent_turn_chunks(
        arrs["episode_id"], arrs["turn"], np.arange(n_eps * n_turns, dtype=np.int64),
        bptt_len=8, burn_in=0,
    )
    first_cids_8 = np.array(
        [c for c in range(chunks_8["n_chunks"]) if int(chunks_8["turn_numbers"][c, 0]) == 0],
        dtype=np.int64,
    )
    wf_const = torch.from_numpy(wf_base)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    losses_hist: List[float] = []
    for _ in range(20):
        opt.zero_grad(set_to_none=True)
        out = bnw_rl.unroll_bptt_chunk_minibatch(
            model, chunks_8, first_cids_8,
            wf=wf_const, wt=wt, wm=wm, wqr=wqr, wrel_p=wrel_p, mp=mp_zero,
            plan_probs_override_t=None, map_w=66, dev=dev, use_bf16=False,
            freeze_backbone=False, unpack_rel_fn=_unpack_rel_2bit_gpu, autocast_ctx_fn=_autocast_ctx,
        )
        idx_out = out["idx"]
        pos_t6 = torch.tensor(
            [int((idx_out == r).nonzero(as_tuple=False)[0].item()) for r in target_t6_rows],
            dtype=torch.long,
        )
        lg_6 = model.score_actions(
            out["H_w"][pos_t6], wm[r_t6], wqr[r_t6], af[r_t6], aqr[r_t6], sid[r_t6],
            cf[r_t6], cv[r_t6], cp[r_t6], cr[r_t6], cm[r_t6], map_w=66, use_sdpa=True,
        )
        v_6 = model.compute_critic_and_aux(
            out["H_w"][pos_t6], wm[r_t6], out["mem_n"][pos_t6], rl_critic_only=True,
            world_summary=(out["ws_pma"][pos_t6] if out["ws_pma"] is not None else None),
        )["v_win"]
        loss_step = F.cross_entropy(lg_6[:, :2], target_actions) + F.mse_loss(v_6, target_vals)
        losses_hist.append(float(loss_step.item()))
        loss_step.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    assert losses_hist[-1] < 0.5 * losses_hist[0], (
        f"Expected BPTT=8 to reduce delayed turn-6 cue loss by >50%, got start={losses_hist[0]:.4f}, end={losses_hist[-1]:.4f}"
    )


# ============================================================================
# Test 2: Strict Episode-Boundary Masking (Zero State & Gradient Leakage)
# ============================================================================

@pytest.mark.skipif(not _HAS_TORCH, reason="PyTorch not installed")
def test_2_strict_episode_boundary_masking_zero_state_and_grad_leakage() -> None:
    from civ_ai.civ5.models.pure_civformer import D_MEM, N_PLANS, PureCivFormer
    from civ_ai.civ5.training.fc_gpu_rl_trainer import _autocast_ctx, _unpack_rel_2bit_gpu

    torch.manual_seed(29)
    dev = torch.device("cpu")
    model = PureCivFormer(world_layers=2, action_layers=1, n_plans=N_PLANS).eval()

    # Two short episodes (6 turns each) with bptt_len=8, burn_in=2 -> strictly separate chunks!
    arrs = _make_synthetic_recurrent_tensors(n_episodes=2, turns_per_ep=6, decs_per_turn=2, n_cands=6, seed=55)
    n_total = int(arrs["episode_id"].shape[0])
    ep_a_rows = np.flatnonzero(arrs["episode_id"] == 1)
    ep_b_rows = np.flatnonzero(arrs["episode_id"] == 2)

    chunks = build_recurrent_turn_chunks(
        arrs["episode_id"], arrs["turn"], np.arange(n_total, dtype=np.int64),
        bptt_len=8, burn_in=2,
    )
    assert chunks["n_chunks"] == 2
    assert int(chunks["chunk_episode_id"][0]) == 1
    assert int(chunks["chunk_episode_id"][1]) == 2
    assert bool(chunks["chunk_reset_mem"][0]) is True
    assert bool(chunks["chunk_reset_mem"][1]) is True

    # Inject huge garbage into stored mem_prev at turn 0 of Episode B to verify hard zero reset!
    mp_corrupt = torch.zeros((n_total, D_MEM), dtype=torch.float32)
    mp_corrupt[ep_b_rows[0]] = 123.45

    wt = torch.from_numpy(arrs["world_type"])
    wm = torch.from_numpy(arrs["world_mask"])
    wqr = torch.from_numpy(arrs["world_hex_qr"])
    wrel_p = torch.from_numpy(arrs["world_rel_packed"])
    pp = torch.from_numpy(arrs["plan_probs"])
    all_cids = np.array([0, 1], dtype=np.int64)

    # Forward #1 (clean Episode A) vs Forward #2 (wildly perturbed Episode A)
    wf_1 = torch.from_numpy(arrs["world_feat"]).clone().requires_grad_(True)
    out_1 = bnw_rl.unroll_bptt_chunk_minibatch(
        model, chunks, all_cids,
        wf=wf_1, wt=wt, wm=wm, wqr=wqr, wrel_p=wrel_p, mp=mp_corrupt,
        plan_probs_override_t=pp, map_w=66, dev=dev, use_bf16=False,
        freeze_backbone=False, unpack_rel_fn=_unpack_rel_2bit_gpu, autocast_ctx_fn=_autocast_ctx,
    )
    # Verify zero gradient leakage from Episode B loss into Episode A's inputs!
    idx_1 = out_1["idx"]
    is_ep_b = torch.isin(idx_1, torch.from_numpy(ep_b_rows))
    loss_b_only = (out_1["H_w"][is_ep_b] ** 2).mean() + (out_1["mem_n"][is_ep_b] ** 2).mean()
    loss_b_only.backward()
    assert wf_1.grad is not None
    ep_a_grad = float(wf_1.grad[ep_a_rows].abs().max().item())
    ep_b_grad = float(wf_1.grad[ep_b_rows].abs().max().item())
    assert ep_a_grad == 0.0, f"Episode A leaked gradient from Episode B loss: {ep_a_grad}"
    assert ep_b_grad > 1e-6, f"Expected live gradient inside Episode B, got {ep_b_grad}"

    # Verify zero forward hidden-state leakage when Episode A's observations change massively AND
    # Episode B's stored mem_prev at turn 0 is completely clean (proving corrupted turn-0 mem was reset!)
    wf_2_np = arrs["world_feat"].copy()
    wf_2_np[ep_a_rows] += 50.0
    wf_2 = torch.from_numpy(wf_2_np)
    mp_clean = torch.zeros((n_total, D_MEM), dtype=torch.float32)
    with torch.no_grad():
        out_1_ng = bnw_rl.unroll_bptt_chunk_minibatch(
            model, chunks, all_cids,
            wf=wf_1.detach(), wt=wt, wm=wm, wqr=wqr, wrel_p=wrel_p, mp=mp_corrupt,
            plan_probs_override_t=pp, map_w=66, dev=dev, use_bf16=False,
            freeze_backbone=False, unpack_rel_fn=_unpack_rel_2bit_gpu, autocast_ctx_fn=_autocast_ctx,
        )
        out_2 = bnw_rl.unroll_bptt_chunk_minibatch(
            model, chunks, all_cids,
            wf=wf_2, wt=wt, wm=wm, wqr=wqr, wrel_p=wrel_p, mp=mp_clean,
            plan_probs_override_t=pp, map_w=66, dev=dev, use_bf16=False,
            freeze_backbone=False, unpack_rel_fn=_unpack_rel_2bit_gpu, autocast_ctx_fn=_autocast_ctx,
        )
        out_solo_b = bnw_rl.unroll_bptt_chunk_minibatch(
            model, chunks, np.array([1], dtype=np.int64),
            wf=wf_1.detach(), wt=wt, wm=wm, wqr=wqr, wrel_p=wrel_p, mp=mp_clean,
            plan_probs_override_t=pp, map_w=66, dev=dev, use_bf16=False,
            freeze_backbone=False, unpack_rel_fn=_unpack_rel_2bit_gpu, autocast_ctx_fn=_autocast_ctx,
        )
    idx_1_ng = out_1_ng["idx"]
    idx_2 = out_2["idx"]
    is_ep_b_1 = torch.isin(idx_1_ng, torch.from_numpy(ep_b_rows))
    is_ep_b_2 = torch.isin(idx_2, torch.from_numpy(ep_b_rows))
    np.testing.assert_array_equal(idx_1_ng[is_ep_b_1].numpy(), idx_2[is_ep_b_2].numpy())
    np.testing.assert_array_equal(idx_1_ng[is_ep_b_1].numpy(), out_solo_b["idx"].numpy())
    max_h_diff = float((out_1_ng["H_w"][is_ep_b_1] - out_2["H_w"][is_ep_b_2]).abs().max().item())
    max_m_diff = float((out_1_ng["mem_n"][is_ep_b_1] - out_2["mem_n"][is_ep_b_2]).abs().max().item())
    max_solo_diff = float((out_1_ng["mem_n"][is_ep_b_1] - out_solo_b["mem_n"]).abs().max().item())
    assert max_h_diff < 1e-5, f"Episode B H_w changed by {max_h_diff} when Episode A & turn-0 mem changed"
    assert max_m_diff < 1e-5, f"Episode B mem_n changed by {max_m_diff} when Episode A & turn-0 mem changed"
    assert max_solo_diff < 1e-5, f"Episode B mem_n differed from solo unroll by {max_solo_diff}"


# ============================================================================
# Test 3: R2D2 Burn-In Staleness Reduction (burn_in=4 vs burn_in=0)
# ============================================================================

@pytest.mark.skipif(not _HAS_TORCH, reason="PyTorch not installed")
def test_3_r2d2_burn_in_reduces_mem_state_staleness_and_blocks_burn_in_grads() -> None:
    from civ_ai.civ5.models.pure_civformer import N_PLANS, PureCivFormer
    from civ_ai.civ5.training.fc_gpu_rl_trainer import _autocast_ctx, _unpack_rel_2bit_gpu

    torch.manual_seed(73)
    dev = torch.device("cpu")
    model = PureCivFormer(world_layers=2, action_layers=1, n_plans=N_PLANS).eval()

    # 4 episodes x 16 turns -> Chunk 1 of each episode covers active turns 8..15 (burn-in turns 4..7)
    n_eps = 4
    n_turns = 16
    arrs = _make_synthetic_recurrent_tensors(n_episodes=n_eps, turns_per_ep=n_turns, decs_per_turn=1, n_cands=6, seed=88)
    rng = np.random.default_rng(88)
    mp_true, _, _ = _rollout_exact_cpp_mem_and_logp(
        model, arrs, beh_temps=np.ones((n_eps * n_turns,), dtype=np.float32), rng=rng
    )

    # Perturb stored mem_prev across ALL mid-episode turns to simulate stale replay hidden states!
    stale_noise = rng.normal(0.0, 0.8, size=mp_true.shape).astype(np.float32)
    mp_stale_np = mp_true + stale_noise
    mp_stale_t = torch.from_numpy(mp_stale_np)

    wt = torch.from_numpy(arrs["world_type"])
    wm = torch.from_numpy(arrs["world_mask"])
    wqr = torch.from_numpy(arrs["world_hex_qr"])
    wrel_p = torch.from_numpy(arrs["world_rel_packed"])
    pp = torch.from_numpy(arrs["plan_probs"])

    # True mem_state entering turn 8 for each episode
    t8_rows = [ep_i * n_turns + 8 for ep_i in range(n_eps)]
    true_mem_t8 = torch.from_numpy(mp_true[t8_rows])

    # Build chunks for burn_in=0 vs burn_in=4 and select the second chunk (active start = turn 8) of each episode
    c_b0 = build_recurrent_turn_chunks(arrs["episode_id"], arrs["turn"], np.arange(n_eps * n_turns), bptt_len=8, burn_in=0)
    c_b4 = build_recurrent_turn_chunks(arrs["episode_id"], arrs["turn"], np.arange(n_eps * n_turns), bptt_len=8, burn_in=4)
    mid_cids_b0 = np.array([c for c in range(c_b0["n_chunks"]) if int(c_b0["turn_numbers"][c, 0]) == 8], dtype=np.int64)
    mid_cids_b4 = np.array([c for c in range(c_b4["n_chunks"]) if int(c_b4["turn_numbers"][c, 4]) == 8], dtype=np.int64)
    assert mid_cids_b0.size == n_eps and mid_cids_b4.size == n_eps

    wf_t = torch.from_numpy(arrs["world_feat"]).clone().requires_grad_(True)
    with torch.no_grad():
        out_b0 = bnw_rl.unroll_bptt_chunk_minibatch(
            model, c_b0, mid_cids_b0,
            wf=wf_t, wt=wt, wm=wm, wqr=wqr, wrel_p=wrel_p, mp=mp_stale_t,
            plan_probs_override_t=pp, map_w=66, dev=dev, use_bf16=False,
            freeze_backbone=False, unpack_rel_fn=_unpack_rel_2bit_gpu, autocast_ctx_fn=_autocast_ctx,
        )

    out_b4 = bnw_rl.unroll_bptt_chunk_minibatch(
        model, c_b4, mid_cids_b4,
        wf=wf_t, wt=wt, wm=wm, wqr=wqr, wrel_p=wrel_p, mp=mp_stale_t,
        plan_probs_override_t=pp, map_w=66, dev=dev, use_bf16=False,
        freeze_backbone=False, unpack_rel_fn=_unpack_rel_2bit_gpu, autocast_ctx_fn=_autocast_ctx,
    )

    err_b0 = float((out_b0["mem_state_post_burn_in"] - true_mem_t8).norm(dim=-1).mean().item())
    err_b4 = float((out_b4["mem_state_post_burn_in"] - true_mem_t8).norm(dim=-1).mean().item())
    assert err_b4 < 0.5 * err_b0, (
        f"Expected burn_in=4 to sharply reduce mem_state staleness vs burn_in=0: err_b0={err_b0:.4f}, err_b4={err_b4:.4f}"
    )

    # Also prove burn-in turns (turns 4..7) receive EXACTLY 0.0 gradient (torch.no_grad())!
    loss_active = (out_b4["H_w"] ** 2).mean() + (out_b4["mem_n"] ** 2).mean()
    loss_active.backward()
    assert wf_t.grad is not None
    burn_in_rows = [ep_i * n_turns + t for ep_i in range(n_eps) for t in range(4, 8)]
    active_rows = [ep_i * n_turns + t for ep_i in range(n_eps) for t in range(8, 16)]
    burn_grad = float(wf_t.grad[burn_in_rows].abs().max().item())
    active_grad = float(wf_t.grad[active_rows].abs().max().item())
    assert burn_grad == 0.0, f"Burn-in turns leaked gradient: {burn_grad}"
    assert active_grad > 1e-6, f"Expected nonzero active-turn gradient, got {active_grad}"


# ============================================================================
# Test 4: End-to-End `cmd_train` Parity (--bptt-len 8 --bptt-burn-in 2)
# ============================================================================

@pytest.mark.skipif(not _HAS_TORCH, reason="PyTorch not installed")
def test_4_e2e_cmd_train_bptt8_burnin2_parity_diagnostics_cvfc_and_sidecar(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from civ_ai.civ5.models.pure_civformer import (
        N_PLANS,
        PureCivFormer,
        export_cvfc_binary,
        load_cvfc_binary,
    )

    torch.manual_seed(99)
    model = PureCivFormer(world_layers=2, action_layers=1, n_plans=N_PLANS).eval()
    pi0_path = tmp_path / "pi_0000.cvfc"
    export_cvfc_binary(model, pi0_path)
    orig_hdr = struct.unpack("<16I", pi0_path.read_bytes()[:64])

    # 8 seeds x 14 turns x 2 decisions/turn = 224 decisions (multi-decision-per-turn + multiple chunks/ep!)
    n_seeds = 8
    turns_per_ep = 14
    decs_per_turn = 2
    n_total = n_seeds * turns_per_ep * decs_per_turn
    arrs = _make_synthetic_recurrent_tensors(
        n_episodes=n_seeds, turns_per_ep=turns_per_ep, decs_per_turn=decs_per_turn, n_cands=12, seed=202
    )
    # Tag world_feat[:, 0, 1] with unique seed offset to verify ZERO val_idx leak during BPTT training
    for i in range(n_total):
        arrs["world_feat"][i, 0, 1] = float(arrs["seed"][i] - 1_700_000)

    beh_temps = np.array([0.18, 0.22, 0.28, 0.35], dtype=np.float32)[(arrs["seed"] - 1_700_001) % 4]
    rng = np.random.default_rng(202)
    mp_exact, chosen, old_lp = _rollout_exact_cpp_mem_and_logp(model, arrs, beh_temps=beh_temps, rng=rng)
    arrs["mem_prev"] = mp_exact

    win_rets = np.array([1.62, -0.30, 1.71, 0.15, 1.66, -0.20, 1.73, 0.25], dtype=np.float32)
    per_ep = turns_per_ep * decs_per_turn
    returns = np.repeat(win_rets, per_ep)
    turn_reward = np.zeros((n_total,), dtype=np.float32)
    done = np.zeros((n_total,), dtype=np.bool_)
    official_outcome = np.zeros((n_total,), dtype=np.int8)
    cap_lbl = np.zeros((n_total,), dtype=np.float32)
    cap_val = np.ones((n_total,), dtype=np.bool_)
    for e_i in range(n_seeds):
        base = e_i * per_ep
        end = base + per_ep
        turn_reward[end - decs_per_turn] = float(win_rets[e_i])
        done[end - decs_per_turn : end] = True
        official_outcome[base:end] = 2 if (e_i % 2 == 0) else -1
        cap_lbl[base:end] = 0.0 if (e_i % 2 == 0) else 1.0

    batch_npz = tmp_path / "bptt_batch.npz"
    np.savez(
        batch_npz,
        world_feat=arrs["world_feat"],
        world_type=arrs["world_type"],
        world_mask=arrs["world_mask"],
        world_hex_qr=arrs["world_hex_qr"],
        world_rel_packed=arrs["world_rel_packed"],
        mem_prev=arrs["mem_prev"],
        plan_probs=arrs["plan_probs"].astype(np.float16),
        act_feat=arrs["act_feat"],
        act_qr=arrs["act_qr"],
        sub_id=arrs["sub_id"],
        cand_feat=arrs["cand_feat"],
        cand_verb=arrs["cand_verb"],
        cand_ptr=arrs["cand_ptr"],
        cand_rel_qr=arrs["cand_rel_qr"],
        cand_mask=arrs["cand_mask"],
        chosen_idx=chosen,
        old_logp=old_lp,
        behavior_temp=beh_temps,
        returns=returns,
        turn_reward=turn_reward,
        done=done,
        episode_id=arrs["episode_id"],
        diff_id=np.zeros((n_total,), dtype=np.uint8),
        seed=arrs["seed"],
        turn=arrs["turn"],
        map_w=np.full((n_total,), 66, dtype=np.int16),
        official_outcome=official_outcome,
        cap_risk_20t_label=cap_lbl,
        cap_risk_20t_valid=cap_val,
    )

    # Spy on encode_world in training mode to prove ZERO held-out val seed leak!
    rng_sp = np.random.default_rng(42 + 9973)
    uniq_s = np.unique(arrs["seed"])
    val_seeds_expected = set(rng_sp.choice(uniq_s, size=max(1, int(round(len(uniq_s) * 0.25))), replace=False).tolist())
    seen_train_seeds: set[int] = set()
    orig_encode = PureCivFormer.encode_world

    def spy_encode_world(self_m: Any, world_feat_arg: Any, *a: Any, **kw: Any) -> Any:
        if self_m.training:
            s_ids = torch.round(world_feat_arg[:, 0, 1].detach().float()).long().cpu().tolist()
            seen_train_seeds.update(1_700_000 + int(x) for x in s_ids)
        return orig_encode(self_m, world_feat_arg, *a, **kw)

    monkeypatch.setattr(PureCivFormer, "encode_world", spy_encode_world)

    out_cvfc_1 = tmp_path / "pi_bptt_0001.cvfc"
    metrics_1 = tmp_path / "metrics_bptt_1.json"
    rc1 = bnw_rl.main(
        [
            "train",
            "--init-cvfc", str(pi0_path),
            "--rl-batch", str(batch_npz),
            "--use-behavior-logp",
            "--cap-risk-aux-coef", "0.25",
            "--bptt-len", "8",
            "--bptt-burn-in", "2",
            "--val-frac", "0.25",
            "--epochs", "2",
            "--minibatch-size", "64",
            "--lr", "2e-5",
            "--seed", "42",
            "--out-cvfc", str(out_cvfc_1),
            "--metrics-json", str(metrics_1),
        ]
    )
    assert rc1 == 0
    assert seen_train_seeds.isdisjoint(val_seeds_expected), (
        f"Val seeds leaked into BPTT training: {seen_train_seeds & val_seeds_expected}"
    )

    rep1 = json.loads(metrics_1.read_text(encoding="utf-8"))
    assert float(rep1["step0_approx_kl"]) < 1e-4
    assert float(rep1["step0_clip_fraction"]) < 0.01
    assert rep1["bptt_len"] == 8
    assert rep1["bptt_burn_in"] == 2
    assert int(rep1["n_chunks"]) == 6 * 2  # 6 train seeds x ceil(14/8)=2 chunks each!
    assert float(rep1["mem_gru_grad_norm"]) > 0.0
    assert float(rep1["bptt_step_ms"]) > 0.0
    assert math.isfinite(float(rep1["mem_drift_from_stored"])) and float(rep1["mem_drift_from_stored"]) >= 0.0
    assert float(rep1["v_win_clamped_frac"]) == 0.0
    assert rep1["plan_probs_override_active"] is True

    # Held-out offline validation metrics intact
    ov = rep1["offline_val"]
    assert ov is not None
    for k in ("val_explained_variance", "val_v_loss", "val_win_brier", "val_cap_risk_auroc"):
        assert ov[k] is not None and math.isfinite(float(ov[k]))

    # .cvfc v1 binary format 100% intact & reloadable!
    out_hdr = struct.unpack("<16I", out_cvfc_1.read_bytes()[:64])
    assert out_hdr == orig_hdr
    reloaded = load_cvfc_binary(out_cvfc_1, device=torch.device("cpu"))
    assert isinstance(reloaded, PureCivFormer)

    # .critic.pt sidecar saved and auto-loaded on iteration 2!
    sidecar_1 = bnw_rl.critic_sidecar_path(out_cvfc_1)
    assert sidecar_1.is_file()
    out_cvfc_2 = tmp_path / "pi_bptt_0002.cvfc"
    metrics_2 = tmp_path / "metrics_bptt_2.json"
    rc2 = bnw_rl.main(
        [
            "train",
            "--init-cvfc", str(out_cvfc_1),
            "--rl-batch", str(batch_npz),
            "--use-behavior-logp",
            "--bptt-len", "8",
            "--bptt-burn-in", "2",
            "--val-frac", "0.25",
            "--epochs", "1",
            "--minibatch-size", "64",
            "--lr", "2e-5",
            "--seed", "42",
            "--out-cvfc", str(out_cvfc_2),
            "--metrics-json", str(metrics_2),
        ]
    )
    assert rc2 == 0
    rep2 = json.loads(metrics_2.read_text(encoding="utf-8"))
    assert rep2["critic_sidecar_loaded"] is True
    assert Path(rep2["init_critic_sidecar"]) == sidecar_1
    assert Path(rep2["out_critic_sidecar"]).is_file()
    assert float(rep2["mem_gru_grad_norm"]) > 0.0


# ============================================================================
# Benchmark: PureCivFormer Deep-128 Wall-Time / Step (BPTT = 1 vs 8 vs 16 vs 32)
# ============================================================================

def benchmark_deep128_bptt_throughput(
    *,
    bptt_lens: Tuple[int, ...] = (1, 8, 16, 32),
    burn_in: int = 0,
    active_decisions_per_step: int = 64,
    n_warmup: int = 1,
    n_iters: int = 3,
) -> List[Dict[str, Any]]:
    """Measure exact forward+backward+opt wall-time/step on PureCivFormer Deep-128."""
    from civ_ai.civ5.models.pure_civformer import PureCivFormer, hl_gauss_loss
    from civ_ai.civ5.training.fc_gpu_rl_trainer import _autocast_ctx, _unpack_rel_2bit_gpu

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    use_bf16 = dev.type == "cuda"
    feat_dt = torch.bfloat16 if use_bf16 else torch.float32

    torch.manual_seed(7)
    model = PureCivFormer().to(dev).train()  # Canonical Deep-128 (d_model=128, 4W/2A layers)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5)

    max_bptt = max(bptt_lens)
    turns_per_ep = max(2 * max_bptt, max_bptt + burn_in)
    n_eps = max(2, math.ceil(active_decisions_per_step / min(bptt_lens)))
    # Build enough episodes to supply `active_decisions_per_step` full-length active chunks for every bptt_len
    n_eps = min(max(2, math.ceil(active_decisions_per_step / max_bptt) * max_bptt), active_decisions_per_step)
    arrs = _make_synthetic_recurrent_tensors(
        n_episodes=n_eps, turns_per_ep=turns_per_ep, decs_per_turn=1, n_cands=16, seed=314
    )
    n_total = int(arrs["episode_id"].shape[0])
    wf = torch.from_numpy(arrs["world_feat"]).to(dev, dtype=feat_dt)
    wt = torch.from_numpy(arrs["world_type"]).to(dev)
    wm = torch.from_numpy(arrs["world_mask"]).to(dev)
    wqr = torch.from_numpy(arrs["world_hex_qr"]).to(dev)
    wrel_p = torch.from_numpy(arrs["world_rel_packed"]).to(dev)
    mp = torch.from_numpy(arrs["mem_prev"]).to(dev, dtype=feat_dt)
    af = torch.from_numpy(arrs["act_feat"]).to(dev, dtype=feat_dt)
    aqr = torch.from_numpy(arrs["act_qr"]).to(dev)
    sid = torch.from_numpy(arrs["sub_id"]).to(dev)
    cf = torch.from_numpy(arrs["cand_feat"]).to(dev, dtype=feat_dt)
    cv = torch.from_numpy(arrs["cand_verb"]).to(dev)
    cp = torch.from_numpy(arrs["cand_ptr"]).to(dev)
    cr = torch.from_numpy(arrs["cand_rel_qr"]).to(dev)
    cm = torch.from_numpy(arrs["cand_mask"]).to(dev)
    pp = torch.from_numpy(arrs["plan_probs"]).to(dev, dtype=feat_dt)
    act = torch.zeros((n_total,), dtype=torch.long, device=dev)
    old_lp = torch.full((n_total,), -2.0, dtype=torch.float32, device=dev)
    adv = torch.ones((n_total,), dtype=torch.float32, device=dev)
    ret = torch.full((n_total,), 0.5, dtype=torch.float32, device=dev)

    results: List[Dict[str, Any]] = []
    base_ms: float = 0.0

    for bptt_k in bptt_lens:
        n_chunks_mb = max(1, active_decisions_per_step // bptt_k)
        chunks = (
            build_recurrent_turn_chunks(
                arrs["episode_id"], arrs["turn"], np.arange(n_total, dtype=np.int64),
                bptt_len=bptt_k, burn_in=burn_in,
            )
            if bptt_k > 1
            else None
        )
        if chunks is not None:
            # Prefer full-length mid-episode chunks (with real burn-in when burn_in > 0) for apples-to-apples timing
            full_mask = chunks["chunk_active_dec_counts"] == bptt_k
            if burn_in > 0:
                has_burn = chunks["is_burn_in"].sum(axis=1) == burn_in
                cand_cids = np.flatnonzero(full_mask & has_burn)
                if cand_cids.size < n_chunks_mb:
                    cand_cids = np.flatnonzero(full_mask)
            else:
                cand_cids = np.flatnonzero(full_mask)
            mb_cids = cand_cids[:n_chunks_mb].astype(np.int64)
        else:
            idx_flat = torch.arange(active_decisions_per_step, dtype=torch.long, device=dev)

        def _run_step() -> Tuple[int, float]:
            opt.zero_grad(set_to_none=True)
            if bptt_k == 1:
                idx = idx_flat
                with _autocast_ctx(dev, use_bf16):
                    H_w, mem_n, _ = model.encode_world(
                        wf[idx], wt[idx], wm[idx], wqr[idx],
                        world_rel=_unpack_rel_2bit_gpu(wrel_p[idx]),
                        mem_prev=mp[idx], map_w=66, plan_probs_override=pp[idx], use_sdpa=True,
                    )
                    ws_pma = getattr(model, "_last_pma_summary", None)
            else:
                assert chunks is not None
                b_out = bnw_rl.unroll_bptt_chunk_minibatch(
                    model, chunks, mb_cids,
                    wf=wf, wt=wt, wm=wm, wqr=wqr, wrel_p=wrel_p, mp=mp,
                    plan_probs_override_t=pp, map_w=66, dev=dev, use_bf16=use_bf16,
                    freeze_backbone=False, unpack_rel_fn=_unpack_rel_2bit_gpu, autocast_ctx_fn=_autocast_ctx,
                )
                idx = b_out["idx"]
                H_w = b_out["H_w"]
                mem_n = b_out["mem_n"]
                ws_pma = b_out["ws_pma"]
            with _autocast_ctx(dev, use_bf16):
                lg = model.score_actions(
                    H_w, wm[idx], wqr[idx], af[idx], aqr[idx], sid[idx],
                    cf[idx], cv[idx], cp[idx], cr[idx], cm[idx], map_w=66, use_sdpa=True,
                )
                cr_out = model.compute_critic_and_aux(
                    H_w, wm[idx], mem_n, rl_critic_only=True, world_summary=ws_pma,
                )
            lp_all = F.log_softmax(lg.float().masked_fill(~cm[idx], -1e9), dim=-1)
            new_lp = lp_all.gather(1, act[idx].unsqueeze(1)).squeeze(1)
            ratio = (new_lp - old_lp[idx]).clamp(-10.0, 10.0).exp()
            pg_loss = -torch.minimum(ratio * adv[idx], ratio.clamp(0.85, 1.15) * adv[idx]).mean()
            v_loss = hl_gauss_loss(
                cr_out["v_win_logits"].float(),
                ret[idx],
                model.training_heads.win_supports,
                model.training_heads.win_sigma,
            )
            loss = pg_loss + 0.5 * v_loss
            loss.backward()
            gn = bnw_rl._compute_mem_gru_grad_norm(model)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            return int(idx.shape[0]), gn

        for _ in range(n_warmup):
            _run_step()
        if dev.type == "cuda":
            torch.cuda.synchronize()
        times_ms: List[float] = []
        n_decs = 0
        gn_last = 0.0
        for _ in range(n_iters):
            t0 = time.perf_counter()
            n_decs, gn_last = _run_step()
            if dev.type == "cuda":
                torch.cuda.synchronize()
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        mean_ms = float(np.mean(times_ms))
        if bptt_k == 1:
            base_ms = mean_ms
        results.append(
            {
                "bptt_len": bptt_k,
                "burn_in": burn_in if bptt_k > 1 else 0,
                "active_decisions": n_decs,
                "step_ms": round(mean_ms, 2),
                "relative_wall_time": round(mean_ms / max(base_ms, 1e-6), 3),
                "decisions_per_sec": round(float(n_decs) / max(mean_ms / 1000.0, 1e-6), 1),
                "mem_gru_grad_norm": round(gn_last, 6),
                "device": str(dev),
            }
        )
    return results


@pytest.mark.skipif(not _HAS_TORCH, reason="PyTorch not installed")
def test_5_deep128_bptt_throughput_benchmark_smoke() -> None:
    rows = benchmark_deep128_bptt_throughput(
        bptt_lens=(1, 8, 16, 32),
        burn_in=0,
        active_decisions_per_step=32,
        n_warmup=1,
        n_iters=2,
    )
    assert len(rows) == 4
    for r in rows:
        assert r["active_decisions"] == 32
        assert r["step_ms"] > 0.0
        assert r["mem_gru_grad_norm"] > 0.0
    assert rows[0]["relative_wall_time"] == pytest.approx(1.0)
