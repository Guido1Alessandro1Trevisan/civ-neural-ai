from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT / "scripts"), str(ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fc_distill_ensemble as de  # noqa: E402
import fc_reseed_exit_distill as red  # noqa: E402
from fc_referee_audit import detect_architectural_ceilings  # noqa: E402
from civ_ai.civ5.models.pure_civformer import load_cvfc_binary  # noqa: E402

CHAMP_CKPT = ROOT / "runs/arb1074_tight_critic_awr_2xa100/tight_critic_awr_perm/student_critic_awr_bridge_head.cvfc"


def _make_multiturn_exit_npz(
    path: Path,
    seeds: list[int],
    groups_per_seed: int,
    turns_per_ep: int,
    dec_per_turn: int,
    score_sign: float,
    ep_offset: int,
) -> None:
    rng = np.random.default_rng(1000 + ep_offset)
    rows_per_ep = turns_per_ep * dec_per_turn
    n_eps = len(seeds) * groups_per_seed
    n = n_eps * rows_per_ep
    L, K = 64, 8
    rel_bytes = (L * L + 3) // 4

    source_seed = np.empty(n, dtype=np.int64)
    cf_group_id = np.empty(n, dtype=np.int64)
    episode_id = np.empty(n, dtype=np.int64)
    turn = np.empty(n, dtype=np.int16)
    decision_id = np.empty(n, dtype=np.int64)
    mem_prev = np.zeros((n, 64), dtype=np.float32)

    cursor = 0
    for s in seeds:
        for g_off in range(groups_per_seed):
            gid = s * 100 + g_off
            ep_id = gid * 10 + ep_offset
            for t in range(turns_per_ep):
                # Distinct turn-start vs post-commit mem_prev so Bug-#21 slot splitter separates pre/post rows
                m_pre = np.full(64, 0.05 * t, dtype=np.float32)
                m_post = np.full(64, 0.05 * (t + 1), dtype=np.float32)
                for d in range(dec_per_turn):
                    source_seed[cursor] = s
                    cf_group_id[cursor] = gid
                    episode_id[cursor] = ep_id
                    turn[cursor] = 20 + t
                    decision_id[cursor] = ep_id * 1000 + t * dec_per_turn + d
                    mem_prev[cursor] = m_pre if d == 0 else m_post
                    cursor += 1

    diff_id = np.where(source_seed % 2 == 0, 2, 3).astype(np.int8)
    cand_mask = np.zeros((n, K), dtype=bool)
    cand_mask[:, :3] = True
    chosen_idx = np.full(n, 0 if score_sign > 0 else 1, dtype=np.int64)
    world_mask = np.zeros((n, L), dtype=bool)
    world_mask[:, :8] = True
    cand_feat = rng.normal(scale=0.1, size=(n, K, 16)).astype(np.float32)
    cand_feat[:, 0, 0] = 2.5
    cand_feat[:, 1, 0] = -2.5
    cand_feat[:, 2, 0] = 0.0
    np.savez_compressed(
        str(path),
        world_feat=rng.normal(scale=0.1, size=(n, L, 24)).astype(np.float32),
        world_type=rng.integers(0, 10, size=(n, L), dtype=np.int8),
        world_mask=world_mask,
        world_hex_qr=rng.integers(0, 20, size=(n, L, 2), dtype=np.int16),
        world_rel_packed=np.zeros((n, rel_bytes), dtype=np.uint8),
        world_len=np.full(n, 8, dtype=np.int16),
        mem_prev=mem_prev,
        map_w=np.full(n, 40, dtype=np.int16),
        act_feat=rng.normal(scale=0.1, size=(n, 16)).astype(np.float32),
        act_qr=rng.integers(0, 20, size=(n, 2), dtype=np.int16),
        sub_id=rng.integers(0, 15, size=(n,), dtype=np.int8),
        cand_feat=cand_feat,
        cand_verb=rng.integers(0, 16, size=(n, K), dtype=np.int16),
        cand_ptr=np.zeros((n, K), dtype=np.int16),
        cand_rel_qr=np.zeros((n, K, 2), dtype=np.int16),
        cand_mask=cand_mask,
        chosen_idx=chosen_idx,
        source_seed=source_seed,
        cf_group_id=cf_group_id,
        cf_score=np.full(n, score_sign * 20.0, dtype=np.float32),
        diff_id=diff_id,
        official_outcome=np.ones(n, dtype=np.int8),
        episode_id=episode_id,
        turn=turn,
        decision_id=decision_id,
    )


def test_bridge_mem_u1_scope_unlocks_mem_gru_and_pma_only() -> None:
    if not CHAMP_CKPT.is_file():
        pytest.skip("champion cvfc not present locally")
    model = load_cvfc_binary(str(CHAMP_CKPT))
    bp, tp, n_train, _ = de.configure_student_trainable_params(model, "bridge_mem_u1")
    trainable_names = {n for n, p in model.named_parameters() if p.requires_grad}
    assert any(n.startswith("mem_gru.") for n in trainable_names)
    assert any(n.startswith("world_pma.") for n in trainable_names)
    assert any(n.startswith("world_blocks.5.") for n in trainable_names)
    # Lower world encoder blocks stay strictly frozen (preserving FoW probe stability)
    for b in range(5):
        assert not any(n.startswith(f"world_blocks.{b}.attn") or n.startswith(f"world_blocks.{b}.ffn") for n in trainable_names)
    assert n_train > 500_000
    assert len(bp) > 0 and len(tp) > 0


def test_bptt_propagates_cross_turn_gradient_to_earlier_turn_and_mem_gru(tmp_path: Path) -> None:
    if not CHAMP_CKPT.is_file():
        pytest.skip("champion cvfc not present locally")
    p = tmp_path / "ep.npz"
    _make_multiturn_exit_npz(p, seeds=[1001], groups_per_seed=1, turns_per_ep=4, dec_per_turn=2, score_sign=1.0, ep_offset=1)
    ds = red.load_exit_npz(p)
    windows = red.build_turn_bptt_windows(ds, bptt_len=4)
    assert len(windows) == 1
    assert len(windows[0]["slots"]) == 4

    model = load_cvfc_binary(str(CHAMP_CKPT)).eval()
    de.configure_student_trainable_params(model, "bridge_mem_u1")

    # Forward unroll T0 -> T1 -> T2 -> T3 where loss is taken ONLY on turn 3!
    # Verify non-zero gradient flows all the way back to T0's world_feat AND mem_gru.weight_hh.
    slots = windows[0]["slots"]
    c0 = slots[0]["commit_row"]
    mem = torch.from_numpy(ds["mem_prev"][c0 : c0 + 1]).float()
    wf_t0_leaf: torch.Tensor | None = None
    final_logits: torch.Tensor | None = None

    for t, slot in enumerate(slots):
        idx = np.array([slot["commit_row"]], dtype=np.int64)
        L = int(ds["world_len"][idx[0]])
        wf = torch.from_numpy(ds["world_feat"][idx, :L]).float()
        if t == 0:
            wf.requires_grad_(True)
            wf_t0_leaf = wf
        wt = torch.from_numpy(ds["world_type"][idx, :L]).long()
        wm = torch.from_numpy(ds["world_mask"][idx, :L]).bool()
        wqr = torch.from_numpy(ds["world_hex_qr"][idx, :L]).long()
        wrel = de.vc._unpack_rel_2bit_varlen(
            torch.from_numpy(np.asarray(ds["world_rel_packed"][idx], dtype=np.uint8)),
            int(ds["world_feat"].shape[1]),
        )[:, :L, :L]
        H_world, mem, _ = model.encode_world(
            wf, world_type=wt, world_mask=wm, world_hex_qr=wqr, world_rel=wrel, mem_prev=mem, map_w=int(ds["map_w"][idx[0]])
        )
        if t == 3:
            cm = torch.from_numpy(ds["cand_mask"][idx, :3]).bool()
            final_logits = model.score_actions(
                H_world,
                wm,
                world_hex_qr=wqr,
                act_feat=torch.from_numpy(ds["act_feat"][idx]).float(),
                act_qr=torch.from_numpy(ds["act_qr"][idx]).long(),
                sub_id=torch.from_numpy(ds["sub_id"][idx]).long(),
                cand_feat=torch.from_numpy(ds["cand_feat"][idx, :3]).float(),
                cand_verb=torch.from_numpy(ds["cand_verb"][idx, :3]).long(),
                cand_ptr=torch.from_numpy(ds["cand_ptr"][idx, :3]).long(),
                cand_rel_qr=torch.from_numpy(ds["cand_rel_qr"][idx, :3]).long(),
                cand_mask=cm,
                map_w=int(ds["map_w"][idx[0]]),
            )

    assert wf_t0_leaf is not None and final_logits is not None
    loss = final_logits[0, 0] - final_logits[0, 1]
    model.zero_grad(set_to_none=True)
    loss.backward()

    assert wf_t0_leaf.grad is not None
    assert float(wf_t0_leaf.grad.abs().max().item()) > 1e-7, "BPTT=4 must backprop T3 loss to T0 world_feat!"
    hh_grad = model.mem_gru.weight_hh.grad
    assert hh_grad is not None and float(hh_grad.norm().item()) > 1e-7


def test_bptt_train_reseed_exit_step1_zero_kl_and_clears_memory_ceiling(tmp_path: Path) -> None:
    if not CHAMP_CKPT.is_file():
        pytest.skip("champion cvfc not present locally")
    seeds = list(range(1001, 1007))
    pos_p = tmp_path / "pos.npz"
    neg_p = tmp_path / "neg.npz"
    k1_p = tmp_path / "k1.npz"
    _make_multiturn_exit_npz(pos_p, seeds, groups_per_seed=1, turns_per_ep=4, dec_per_turn=2, score_sign=1.0, ep_offset=1)
    _make_multiturn_exit_npz(neg_p, seeds, groups_per_seed=1, turns_per_ep=4, dec_per_turn=2, score_sign=-1.0, ep_offset=2)
    _make_multiturn_exit_npz(k1_p, seeds, groups_per_seed=1, turns_per_ep=4, dec_per_turn=2, score_sign=0.0, ep_offset=3)

    rep = red.train_reseed_exit(
        init_checkpoint=CHAMP_CKPT,
        pos_npz=pos_p,
        neg_npz=neg_p,
        k1_npz=k1_p,
        out_dir=tmp_path / "bptt4_real",
        mode="contrastive_real",
        scope="bridge_mem_u1",
        steps=4,
        batch_size=16,
        anchor_batch_size=16,
        kl_coef=0.8,
        anchor_kl_coef=0.8,
        outcome_gate=True,
        bptt_len=4,
        bptt_dec_per_turn=2,
        eval_recurrent=True,
        seed=42,
        device_str="cpu",
    )
    assert rep["step1_train_kl_sum"] < 1e-5
    assert rep["memory_telemetry"]["bptt_len"] == 4
    assert rep["memory_telemetry"]["mem_gru_trainable"] is True
    assert rep["memory_telemetry"]["mem_gru_grad_norm"] > 1e-7
    assert rep["final_val_recurrent"] is not None
    assert rep["final_val_recurrent"]["eval_mode"] == "live_recurrent_unroll"
    assert Path(rep["cvfc_path"]).is_file()
    # Directly verify MEMORY_HORIZON_CEILING is cleared by this telemetry!
    breaches = detect_architectural_ceilings(rep["memory_telemetry"])
    assert not any(b["code"] == "MEMORY_HORIZON_CEILING" for b in breaches)


@pytest.mark.parametrize("limit", [1, 2, 8])
def test_paired_window_expected_credit_matches_every_decision(limit):
    # Two overlapping windows vs a short branch. Row 1 shares the commit
    # memory and must remain reachable even though row 2 is post-commit.
    ds = dict(sub_id=np.ones(7), cf_group_id=np.ones(7), episode_id=np.array([1]*5 + [2]*2),
              turn=np.array([1, 1, 1, 2, 3, 1, 1]), mem_prev=np.array([[0], [0], [1], [1], [2], [0], [1]]))
    weights = np.array([1, 2, 3, 4, 5, -7, -8], dtype=np.float32)
    windows = red.build_turn_bptt_windows(ds, bptt_len=2, is_pos=weights > 0)
    pairs = red._group_paired_bptt_windows(windows)
    corrected = red.bptt_sampling_weights(pairs, weights, limit)
    inclusion = np.array([min(3, limit) / 6]*3 + [1, .5] + [min(2, limit) / 2]*2)
    np.testing.assert_allclose(corrected * inclusion, weights)
    rng = np.random.default_rng(42)
    draws = [red._sample_turn_rows(windows[0]["slots"][0], limit, rng) for _ in range(60)]
    assert {row for draw in draws for row in draw} == {(0, False), (1, False), (2, True)}
    assert all(len(set(draw)) == len(draw) == min(limit, 3) for draw in draws)


def test_low_ram_stream_split_and_pop_helpers_exact_parity(tmp_path: Path) -> None:
    """Regression guard for arb1211 OOM: low-RAM streaming split + destructive pop helpers
    must preserve exact parity with naive load/concat/slice while freeing source dicts."""
    seeds = list(range(2001, 2007))
    pos_p = tmp_path / "pos.npz"
    neg_p = tmp_path / "neg.npz"
    _make_multiturn_exit_npz(pos_p, seeds, groups_per_seed=1, turns_per_ep=3, dec_per_turn=2, score_sign=1.0, ep_offset=1)
    _make_multiturn_exit_npz(neg_p, seeds, groups_per_seed=1, turns_per_ep=3, dec_per_turn=2, score_sign=-1.0, ep_offset=2)

    raw_pos = red.load_exit_npz(pos_p)
    raw_neg = red.load_exit_npz(neg_p)
    ss_peek, dd_peek = red.peek_exit_opening_keys(pos_p)
    np.testing.assert_array_equal(ss_peek, raw_pos["source_seed"])
    np.testing.assert_array_equal(dd_peek, raw_pos["diff_id"])

    tr_seeds, va_seeds = red.stratified_opening_split(ss_peek, dd_peek, val_frac=0.25, split_seed=99)
    tr_pos, va_pos = red.load_and_split_exit_npz(pos_p, tr_seeds, va_seeds)
    tr_neg, va_neg = red.load_and_split_exit_npz(neg_p, tr_seeds, va_seeds)

    exp_tr_pos = red.slice_batch(raw_pos, np.flatnonzero(np.isin(raw_pos["source_seed"], tr_seeds)))
    exp_va_pos = red.slice_batch(raw_pos, np.flatnonzero(np.isin(raw_pos["source_seed"], va_seeds)))
    for k in exp_tr_pos:
        np.testing.assert_array_equal(tr_pos[k], exp_tr_pos[k])
        np.testing.assert_array_equal(va_pos[k], exp_va_pos[k])

    exp_cat = red.concat_batches([tr_pos, tr_neg])
    got_cat = red.pop_concat_batches([tr_pos, tr_neg])
    assert len(tr_pos) == 0 and len(tr_neg) == 0, "pop_concat_batches must free source dicts"
    for k in exp_cat:
        np.testing.assert_array_equal(got_cat[k], exp_cat[k])

    # Identity slice must return the same dict object with zero copy
    n_all = len(got_cat["sub_id"])
    same_ref = red.pop_slice_batch(got_cat, np.arange(n_all, dtype=np.int64))
    assert same_ref is got_cat

    # Subset slice must match slice_batch and empty source dict
    sub_idx = np.arange(0, n_all, 2, dtype=np.int64)
    exp_sub = red.slice_batch(exp_cat, sub_idx)
    got_sub = red.pop_slice_batch(got_cat, sub_idx)
    assert len(got_cat) == 0, "pop_slice_batch must free source dict on subset"
    for k in exp_sub:
        np.testing.assert_array_equal(got_sub[k], exp_sub[k])
