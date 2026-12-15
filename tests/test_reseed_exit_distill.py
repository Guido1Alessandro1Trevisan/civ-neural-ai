from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT / "scripts"), str(ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

import fc_reseed_exit_distill as red  # noqa: E402
from fc_referee_audit import detect_architectural_ceilings  # noqa: E402
from civ_ai.civ5.models.pure_civformer import (  # noqa: E402
    PureCivFormer,
    export_cvfc_binary,
    load_cvfc_binary,
)


def test_stratified_opening_split_disjoint_and_balanced() -> None:
    # 45 Emperor + 24 Immortal openings matching arb1157
    emp = np.repeat(np.arange(1731001, 1731046, dtype=np.int64), 10)
    imm = np.repeat(np.arange(1732001, 1732025, dtype=np.int64), 10)
    ss = np.concatenate([emp, imm])
    dd = np.concatenate([np.full(len(emp), 2, dtype=np.int64), np.full(len(imm), 3, dtype=np.int64)])

    tr, va = red.stratified_opening_split(ss, dd, val_frac=0.20, split_seed=20261214)
    assert len(set(tr.tolist()) & set(va.tolist())) == 0
    assert len(tr) + len(va) == 69
    va_emp = [x for x in va.tolist() if x < 1732000]
    va_imm = [x for x in va.tolist() if x >= 1732000]
    assert len(va_emp) == 9
    assert len(va_imm) == 5


def test_group_balanced_contrastive_weights_exact_zero_sum_and_shuffle() -> None:
    # 4 groups with unequal pos/neg row counts + 1 unpaired group (must get 0 weight)
    gids = np.array([10, 10, 10, 10, 10, 20, 20, 20, 30, 30, 30, 30, 40, 40, 50, 50], dtype=np.int64)
    is_pos = np.array([1, 1, 1, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 1, 1], dtype=bool)
    scores = np.array([50, 50, 50, -50, -50, 5, -5, -5, 100, 100, -100, -100, 10, -10, 99, 99], dtype=np.float32)

    w_real, st_real = red.compute_group_balanced_contrastive_weights(gids, scores, is_pos, shuffle_seed=None)
    assert st_real["n_paired_groups"] == 4
    assert st_real["n_flipped_groups"] == 0
    assert abs(st_real["weight_sum"]) < 1e-5
    # Unpaired group 50 gets exact 0
    assert np.all(w_real[gids == 50] == 0.0)
    # Every paired group sums to 0 and pos > 0 > neg
    for g in (10, 20, 30, 40):
        m = gids == g
        assert abs(float(np.sum(w_real[m]))) < 1e-5
        assert np.all(w_real[m & is_pos] > 0.0)
        assert np.all(w_real[m & (~is_pos)] < 0.0)

    w_shuf, st_shuf = red.compute_group_balanced_contrastive_weights(gids, scores, is_pos, shuffle_seed=1337)
    assert abs(st_shuf["weight_sum"]) < 1e-5
    assert st_shuf["n_paired_groups"] == 4
    assert 0 <= st_shuf["n_flipped_groups"] <= 4
    # Same absolute magnitude per row regardless of sign flip
    assert np.allclose(np.abs(w_real), np.abs(w_shuf), atol=1e-6)


def test_clipped_contrastive_loss_sign_direction() -> None:
    # Verify positive adv lowers loss when chosen prob increases; negative adv lowers loss when chosen prob decreases
    init_logits = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=torch.float32)
    cand_mask = torch.tensor([[True, True, True], [True, True, True]], dtype=torch.bool)
    chosen = torch.tensor([0, 0], dtype=torch.long)
    adv = torch.tensor([1.0, -1.0], dtype=torch.float32)

    logits_inc = torch.tensor([[0.3, 0.0, 0.0], [0.3, 0.0, 0.0]], dtype=torch.float32)
    logits_dec = torch.tensor([[-0.3, 0.0, 0.0], [-0.3, 0.0, 0.0]], dtype=torch.float32)

    loss_inc = red.compute_clipped_contrastive_loss_per_row(logits_inc, init_logits, chosen, cand_mask, adv, clip_eps=0.25)
    loss_dec = red.compute_clipped_contrastive_loss_per_row(logits_dec, init_logits, chosen, cand_mask, adv, clip_eps=0.25)
    # Row 0 (adv=+1): increasing chosen logit decreases loss
    assert float(loss_inc[0]) < float(loss_dec[0])
    # Row 1 (adv=-1): decreasing chosen logit decreases loss
    assert float(loss_dec[1]) < float(loss_inc[1])


def _make_synthetic_exit_npz(path: Path, seeds: list[int], groups_per_seed: int, score_sign: float) -> None:
    rng = np.random.default_rng(123 if score_sign > 0 else 456)
    n = len(seeds) * groups_per_seed * 4
    L, K = 64, 8
    rel_bytes = (L * L + 3) // 4
    source_seed = np.repeat(np.asarray(seeds, dtype=np.int64), groups_per_seed * 4)
    cf_group_id = np.concatenate(
        [np.repeat(np.arange(s * 100, s * 100 + groups_per_seed, dtype=np.int64), 4) for s in seeds]
    )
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
        mem_prev=np.zeros((n, 64), dtype=np.float32),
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
    )


def test_end_to_end_reseed_exit_smoke_and_export(tmp_path: Path, monkeypatch) -> None:
    init_ckpt = ROOT / "runs/arb1074_tight_critic_awr_2xa100/tight_critic_awr_perm/student_critic_awr_bridge_head.cvfc"
    if not init_ckpt.is_file():
        pytest.skip("champion cvfc not present locally")
    seeds = list(range(1001, 1011))
    pos_p = tmp_path / "pos.npz"
    neg_p = tmp_path / "neg.npz"
    k1_p = tmp_path / "k1.npz"
    _make_synthetic_exit_npz(pos_p, seeds, groups_per_seed=2, score_sign=1.0)
    _make_synthetic_exit_npz(neg_p, seeds, groups_per_seed=2, score_sign=-1.0)
    _make_synthetic_exit_npz(k1_p, seeds, groups_per_seed=2, score_sign=0.0)

    # Catch a second multiplication by subsystem weights in the actual loss.
    gradients = []
    original = red.compute_clipped_contrastive_loss_per_row

    def observe_loss(*args, **kwargs):
        rows = original(*args, **kwargs)
        rows.register_hook(lambda grad: gradients.append(grad.detach().clone()))
        return rows

    monkeypatch.setattr(red, "compute_clipped_contrastive_loss_per_row", observe_loss)
    rep_real = red.train_reseed_exit(
        init_checkpoint=init_ckpt,
        pos_npz=pos_p,
        neg_npz=neg_p,
        k1_npz=k1_p,
        out_dir=tmp_path / "real",
        mode="contrastive_real",
        scope="bridge_head",
        steps=10,
        batch_size=16,
        anchor_batch_size=16,
        lr=1e-3,
        kl_coef=0.5,
        anchor_kl_coef=0.5,
        device_str="cpu",
    )
    assert len(gradients) == 10
    for grad in gradients:
        torch.testing.assert_close(grad, torch.full_like(grad, 1 / grad.numel()))
    assert rep_real["step1_train_kl_sum"] < 1e-5
    assert rep_real["memory_telemetry"] == {
        "bptt_len": 1, "state_source": "stored_mem_prev", "mem_gru_trainable": False,
    }
    assert "MEMORY_HORIZON_CEILING" in {
        item["code"] for item in detect_architectural_ceilings(rep_real)
    }
    assert rep_real["delta_l2_vs_init"] > 0.0
    assert abs(rep_real["weight_stats"]["weight_sum"]) < 1e-5
    assert Path(rep_real["cvfc_path"]).is_file()
    reloaded = load_cvfc_binary(rep_real["cvfc_path"])
    assert isinstance(reloaded, PureCivFormer)
    assert rep_real["final_val"]["val_opening_margin_mean"] > 0.0
    assert len(set(rep_real["train_openings"]) & set(rep_real["val_openings"])) == 0


def test_outcome_gated_contrastive_weights_downweights_losses_and_preserves_zero_sum() -> None:
    # 3 groups with identical cf_score=25 and unequal pos/neg counts:
    # group 10: official_outcome=+1 (win), 3 pos / 2 neg
    # group 20: official_outcome=0  (survived loss), 3 pos / 2 neg
    # group 30: official_outcome=-1 (cap-lost loss), 2 pos / 3 neg
    gids = np.array([10, 10, 10, 10, 10, 20, 20, 20, 20, 20, 30, 30, 30, 30, 30], dtype=np.int64)
    is_pos = np.array([1, 1, 1, 0, 0, 1, 1, 1, 0, 0, 1, 1, 0, 0, 0], dtype=bool)
    scores = np.where(is_pos, 25.0, -25.0).astype(np.float32)
    outcomes = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0, -1, -1, -1, -1, -1], dtype=np.int8)

    w_base, st_base = red.compute_group_balanced_contrastive_weights(
        gids, scores, is_pos, official_outcome=outcomes, outcome_gate=False, loss_weight_scale=0.25
    )
    assert st_base["outcome_gate"] is False
    # Without gating, groups 10 and 20 have identical layout and score -> identical weights
    assert np.allclose(w_base[gids == 10], w_base[gids == 20], atol=1e-6)

    w_gated, st_gated = red.compute_group_balanced_contrastive_weights(
        gids, scores, is_pos, official_outcome=outcomes, outcome_gate=True, loss_weight_scale=0.25
    )
    assert st_gated["outcome_gate"] is True
    assert st_gated["n_win_groups"] == 1
    assert st_gated["n_loss_gated_groups"] == 2
    assert abs(st_gated["weight_sum"]) < 1e-5
    for g in (10, 20, 30):
        m = gids == g
        assert abs(float(np.sum(w_gated[m]))) < 1e-5
        assert np.all(w_gated[m & is_pos] > 0.0)
        assert np.all(w_gated[m & (~is_pos)] < 0.0)
    # Losing group 20 has exact 0.25x the magnitude of winning group 10
    assert np.allclose(w_gated[gids == 20], 0.25 * w_gated[gids == 10], atol=1e-5)
    assert np.isclose(
        float(np.sum(np.abs(w_gated[gids == 30]))),
        0.25 * float(np.sum(np.abs(w_gated[gids == 10]))),
        atol=1e-5,
    )

    # Shuffled + outcome_gate preserves exact per-group zero-sum and exact per-row magnitudes
    w_shuf, st_shuf = red.compute_group_balanced_contrastive_weights(
        gids, scores, is_pos, shuffle_seed=1337, official_outcome=outcomes, outcome_gate=True, loss_weight_scale=0.25
    )
    assert abs(st_shuf["weight_sum"]) < 1e-5
    for g in (10, 20, 30):
        assert abs(float(np.sum(w_shuf[gids == g]))) < 1e-5
    assert np.allclose(np.abs(w_gated), np.abs(w_shuf), atol=1e-6)


def test_reseed_exit_cli_outcome_gate_args() -> None:
    ap = red.build_arg_parser()
    base_argv = [
        "--init-checkpoint", "init.cvfc",
        "--pos-npz", "pos.npz",
        "--neg-npz", "neg.npz",
        "--k1-npz", "k1.npz",
        "--out-dir", "out",
        "--mode", "contrastive_real",
    ]
    args_def = ap.parse_args(base_argv)
    assert args_def.outcome_gate is False
    assert args_def.loss_weight_scale == pytest.approx(0.25)

    args_on = ap.parse_args([*base_argv, "--outcome-gate", "--loss-weight-scale", "0.15"])
    assert args_on.outcome_gate is True
    assert args_on.loss_weight_scale == pytest.approx(0.15)


@pytest.mark.parametrize("shuffle_seed", [None, 42])
def test_subsystem_balance_survives_unequal_branches(shuffle_seed):
    gids = np.array([1, 1, 1, 2, 2, 2, 3])
    pos = np.array([True, True, False, False, True, False, True])
    factors = np.array([1., 4., 2., 1., 8., 3., 1.])
    weights, stats = red.compute_group_balanced_contrastive_weights(
        gids, np.ones(7), pos, shuffle_seed=shuffle_seed, subsystem_weights=factors,
        official_outcome=np.array([1, 1, 1, -1, -1, -1, 1]), outcome_gate=True,
    )
    np.testing.assert_allclose(np.bincount(gids, weights), 0, atol=1e-6)
    assert stats["max_relative_group_imbalance"] < 1e-6
    assert weights[1] == pytest.approx(4 * weights[0])
    assert weights[5] == pytest.approx(3 * weights[3])
    assert abs(weights[4]) == pytest.approx(0.25 * abs(weights[2]))
    assert weights[6] == 0
    with pytest.raises(ValueError):
        red.compute_group_balanced_contrastive_weights(
            gids, np.ones(7), pos, subsystem_weights=factors * np.nan,
        )
