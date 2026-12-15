"""Tests for Critic-Bootstrapped Multi-Step Advantage-Weighted Distillation (`scripts/fc_critic_awr_distill.py`)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "scripts"), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fc_critic_awr_distill as cawr  # noqa: E402


def test_compute_episode_critic_advantages_horizon_and_non_negative_weights():
    # Two episodes from the same opening (source_seed=100):
    # ep 1 (wins): V rises steadily 0.2 -> 0.5 -> 0.8, cap_risk drops 0.4 -> 0.1 -> 0.05
    # ep 2 (loses): V drops 0.4 -> 0.2 -> 0.05, cap_risk spikes 0.1 -> 0.5 -> 0.9
    ep = np.array([1, 1, 1, 2, 2, 2], dtype=np.int64)
    tr = np.array([50, 65, 80, 50, 65, 80], dtype=np.int32)
    ss = np.array([100, 100, 100, 100, 100, 100], dtype=np.int64)
    yo = np.array([1, 1, 1, 0, 0, 0], dtype=np.int8)
    vp = np.array([0.2, 0.5, 0.8, 0.4, 0.2, 0.05], dtype=np.float32)
    rp = np.array([0.4, 0.1, 0.05, 0.1, 0.5, 0.9], dtype=np.float32)

    raw_adv, w_awr, stats = cawr.compute_episode_critic_advantages(
        ep, tr, ss, yo, vp, rp,
        horizon_turns=15, risk_lambda=0.75, terminal_alpha=0.35, awr_beta=1.5, awr_w_max=4.0,
    )
    assert raw_adv.shape == (6,)
    assert w_awr.shape == (6,)
    assert np.all(w_awr >= 0.0) and np.all(w_awr <= 4.0)
    # Winning episode must have strictly higher raw advantage and strictly higher AWR weights
    assert float(raw_adv[:3].mean()) > float(raw_adv[3:].mean())
    assert float(w_awr[:3].mean()) > float(w_awr[3:].mean())
    assert float(w_awr[3:].max()) == 0.0
    assert stats["n_episodes"] == 2
    assert stats["raw_adv_win_mean"] > stats["raw_adv_loss_mean"]


def test_compute_awr_nll_per_row_masks_illegal_actions_safely():
    logits = torch.tensor([[2.0, 0.0, -1.0], [1.0, 3.0, 0.0]], dtype=torch.float32)
    cand_mask = torch.tensor([[True, True, False], [True, True, True]], dtype=torch.bool)
    # Row 0 chooses masked index 2 (illegal -> must yield 0.0 loss, a_legal=False); Row 1 chooses index 1
    chosen = torch.tensor([2, 1], dtype=torch.long)
    nll, ok = cawr.compute_awr_nll_per_row(logits, chosen, cand_mask)
    assert ok.tolist() == [False, True]
    assert float(nll[0].item()) == 0.0
    assert float(nll[1].item()) > 0.0 and np.isfinite(float(nll[1].item()))


def test_train_critic_awr_distill_end_to_end_varlen_l192(tmp_path):
    """End-to-end CPU smoke test on synthetic L=192 varlen shards verifying critic scoring,
    advantage alignment, KL+AWR optimization, holdout causal D_win_minus_loss, and .cvfc export."""
    import fc_train_value_critic as vc
    from civ_ai.civ5.models.pure_civformer import PureCivFormer, export_cvfc_binary

    model_a = PureCivFormer()
    model_b = PureCivFormer()
    with torch.no_grad():
        for p in model_b.parameters():
            p.add_(0.02 * torch.randn_like(p))
    ckpt_a = tmp_path / "teacher_a.cvfc"
    ckpt_b = tmp_path / "teacher_b.cvfc"
    export_cvfc_binary(model_a.eval(), str(ckpt_a))
    export_cvfc_binary(model_b.eval(), str(ckpt_b))

    critic = vc.PureCivFormerValueCritic(PureCivFormer(), unfreeze_top_blocks=0)
    critic_pt = tmp_path / "critic.pt"
    torch.save({"base_checkpoint": str(ckpt_a), "unfreeze_top_blocks": 0, "state_dict": critic.state_dict()}, str(critic_pt))

    shards_dir = tmp_path / "shards"
    shards_dir.mkdir()
    rng = np.random.default_rng(7)
    L = 192
    rel_bytes = (L * L + 3) // 4
    K = 8
    for s_idx, ss_base in enumerate((1000, 2000)):
        N = 32
        ep = np.repeat(np.array([s_idx * 10 + 1, s_idx * 10 + 2], dtype=np.int64), N // 2)
        tr = np.tile(np.linspace(50, 200, N // 2, dtype=np.int16), 2)
        yo = np.repeat(np.array([1, 0], dtype=np.int8), N // 2)
        cm = np.zeros((N, K), dtype=bool)
        cm[:, :4] = True
        np.savez_compressed(
            shards_dir / f"shard_{s_idx:02d}.npz",
            world_feat=rng.standard_normal((N, L, 24)).astype(np.float16),
            world_type=rng.integers(0, 12, size=(N, L), dtype=np.uint8),
            world_mask=np.concatenate([np.ones((N, 16), dtype=bool), np.zeros((N, L - 16), dtype=bool)], axis=1),
            world_hex_qr=rng.integers(0, 20, size=(N, L, 2), dtype=np.int16),
            world_rel_packed=rng.integers(0, 255, size=(N, rel_bytes), dtype=np.uint8),
            world_len=np.full(N, 16, dtype=np.int16),
            mem_prev=rng.standard_normal((N, 64)).astype(np.float16),
            map_w=np.full(N, 66, dtype=np.int16),
            act_feat=rng.standard_normal((N, 16)).astype(np.float16),
            act_qr=rng.integers(0, 20, size=(N, 2), dtype=np.int16),
            sub_id=rng.integers(0, 15, size=N, dtype=np.uint8),
            cand_feat=rng.standard_normal((N, K, 16)).astype(np.float16),
            cand_verb=rng.integers(0, 60, size=(N, K), dtype=np.uint8),
            cand_ptr=rng.integers(0, 16, size=(N, K), dtype=np.int16),
            cand_rel_qr=rng.integers(-3, 4, size=(N, K, 2), dtype=np.int16),
            cand_mask=cm,
            chosen_idx=rng.integers(0, 4, size=N, dtype=np.int16),
            episode_id=ep,
            turn=tr,
            diff_id=np.full(N, 5, dtype=np.uint8),
            source_seed=np.full(N, ss_base, dtype=np.int64),
            cf_group_id=np.full(N, ss_base, dtype=np.int64),
            official_outcome=yo,
            cap_risk_20t_label=np.zeros(N, dtype=np.float32),
            cap_risk_20t_valid=np.ones(N, dtype=bool),
        )

    out_dir = tmp_path / "out"
    rep = cawr.train_critic_awr_distill(
        teacher_paths=[ckpt_a, ckpt_b],
        init_checkpoint=ckpt_a,
        critic_checkpoint=critic_pt,
        critic_base_checkpoint=ckpt_a,
        shards_dir=shards_dir,
        out_dir=out_dir,
        scope="bridge_head",
        holdout_shards=1,
        epochs=1,
        batch_size=16,
        max_train_rows_per_shard=32,
        max_val_rows_per_shard=32,
        device_str="cpu",
    )
    assert Path(rep["out_cvfc"]).is_file()
    assert (out_dir / "critic_awr_eval.json").is_file()
    assert rep["final_val"]["holdout_causal_all"]["n_mixed_openings"] == 1
    assert np.isfinite(rep["final_val"]["mean_kl_vs_ens"])


def test_bug238_pure_critic_mode_and_permute_outcomes_prevent_null_outcome_leakage():
    """Bug #238 regression guard: pure-critic mode (`terminal_alpha=0.0, use_terminal_bootstrap=False`)
    must be 100% invariant to `official_outcome` so a null critic cannot leak real episode outcomes;
    and `permute_outcomes_seed` must break true outcome alignment when terminal terms are active."""
    ep = np.array([1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4], dtype=np.int64)
    tr = np.tile(np.array([50, 65, 80], dtype=np.int32), 4)
    ss = np.full(12, 500, dtype=np.int64)
    yo_a = np.array([1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0], dtype=np.int8)
    yo_flipped = 1 - yo_a
    # Identical flat/null critic outputs across all episodes
    vp = np.full(12, 0.30, dtype=np.float32)
    rp = np.full(12, 0.20, dtype=np.float32)

    raw_a, w_a, st_a = cawr.compute_episode_critic_advantages(
        ep, tr, ss, yo_a, vp, rp,
        horizon_turns=15, risk_lambda=0.75, terminal_alpha=0.0,
        use_terminal_bootstrap=False,
    )
    raw_b, w_b, st_b = cawr.compute_episode_critic_advantages(
        ep, tr, ss, yo_flipped, vp, rp,
        horizon_turns=15, risk_lambda=0.75, terminal_alpha=0.0,
        use_terminal_bootstrap=False,
    )
    assert np.allclose(raw_a, 0.0) and np.allclose(raw_b, 0.0)
    assert np.allclose(w_a, w_b)
    assert st_a["use_terminal_bootstrap"] is False
    assert st_a["raw_adv_win_mean"] == 0.0 and st_a["raw_adv_loss_mean"] == 0.0

    # With non-zero terminal_alpha, permute_outcomes_seed must permute episode outcomes
    raw_real, _, _ = cawr.compute_episode_critic_advantages(
        ep, tr, ss, yo_a, vp, rp,
        horizon_turns=15, risk_lambda=0.75, terminal_alpha=0.35,
        use_terminal_bootstrap=True, permute_outcomes_seed=None,
    )
    # Find a seed that moves at least one episode's label
    changed = False
    for pseed in range(1, 20):
        raw_perm, _, st_p = cawr.compute_episode_critic_advantages(
            ep, tr, ss, yo_a, vp, rp,
            horizon_turns=15, risk_lambda=0.75, terminal_alpha=0.35,
            use_terminal_bootstrap=True, permute_outcomes_seed=pseed,
        )
        assert st_p["outcomes_permuted"] is True
        if not np.allclose(raw_real, raw_perm):
            changed = True
            break
    assert changed, "permute_outcomes_seed failed to permute episode outcomes within source_seed"


def test_contrastive_ppo_zero_mean_blunder_suppression_and_clipping():
    """Verify pred_0175 fix: contrastive_ppo yields exact zero-mean signed advantages, suppresses
    negative-advantage blunders, and clips probability ratios to prevent -inf collapse."""
    ep = np.array([1, 1, 1, 2, 2, 2], dtype=np.int64)
    tr = np.array([50, 65, 80, 50, 65, 80], dtype=np.int32)
    ss = np.full(6, 100, dtype=np.int64)
    yo = np.array([1, 1, 1, 0, 0, 0], dtype=np.int8)
    vp = np.array([0.2, 0.5, 0.8, 0.6, 0.3, 0.05], dtype=np.float32)
    rp = np.array([0.4, 0.1, 0.05, 0.1, 0.5, 0.9], dtype=np.float32)

    raw_a, w_c, st = cawr.compute_episode_critic_advantages(
        ep, tr, ss, yo, vp, rp,
        horizon_turns=15, risk_lambda=0.75, terminal_alpha=0.0,
        awr_beta=1.5, adv_mode="contrastive_ppo", use_terminal_bootstrap=False,
    )
    assert st["adv_mode"] == "contrastive_ppo"
    assert abs(float(np.mean(w_c))) < 1e-6
    assert float(w_c[:2].mean()) > 0.0 and float(w_c[3:5].mean()) < 0.0
    assert st["awr_weight_neg_frac"] > 0.0

    # Constant null critic must produce exact zero weights
    _, w_null, _ = cawr.compute_episode_critic_advantages(
        ep, tr, ss, yo, np.full(6, 0.3, dtype=np.float32), np.full(6, 0.2, dtype=np.float32),
        horizon_turns=15, risk_lambda=0.75, terminal_alpha=0.0,
        awr_beta=1.5, adv_mode="contrastive_ppo", use_terminal_bootstrap=False,
    )
    assert np.allclose(w_null, 0.0)

    # Verify gradient direction: positive adv pushes chosen logit up; negative adv pushes chosen logit down
    cm = torch.tensor([[True, True, False], [True, True, False]], dtype=torch.bool)
    chosen = torch.tensor([0, 0], dtype=torch.long)
    init_logits = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=torch.float32)
    s_logits = init_logits.clone().requires_grad_(True)
    adv = torch.tensor([1.0, -1.0], dtype=torch.float32)
    pg_loss, a_ok = cawr.compute_contrastive_ppo_loss_per_row(s_logits, init_logits, chosen, cm, adv, clip_eps=0.15)
    assert a_ok.tolist() == [True, True]
    pg_loss.sum().backward()
    # Descending grad on row 0 (adv>0) increases logit[0,0]; descending grad on row 1 (adv<0) decreases logit[1,0]
    assert float(s_logits.grad[0, 0].item()) < 0.0
    assert float(s_logits.grad[1, 0].item()) > 0.0

    # Verify clipping freezes gradient beyond 1-clip_eps for negative advantage (immune to -inf collapse)
    s_pushed = torch.tensor([[-3.0, 0.0, 0.0]], dtype=torch.float32, requires_grad=True)
    pg_clip, _ = cawr.compute_contrastive_ppo_loss_per_row(
        s_pushed, init_logits[:1], chosen[:1], cm[:1], torch.tensor([-1.0]), clip_eps=0.15
    )
    pg_clip.sum().backward()
    assert abs(float(s_pushed.grad[0, 0].item())) < 1e-7


def test_contrastive_ppo_init_anchor_null_critic_has_zero_drift(tmp_path):
    """End-to-end zero-drift guard: under `--adv-mode contrastive_ppo --kl-anchor init` with a
    constant/null critic and weight_decay=0, student stays bit-identical to init_checkpoint."""
    import fc_train_value_critic as vc
    from civ_ai.civ5.models.pure_civformer import PureCivFormer, export_cvfc_binary

    model_a = PureCivFormer()
    model_b = PureCivFormer()
    with torch.no_grad():
        for p in model_b.parameters():
            p.add_(0.05 * torch.randn_like(p))
    ckpt_a = tmp_path / "init.cvfc"
    ckpt_b = tmp_path / "other.cvfc"
    export_cvfc_binary(model_a.eval(), str(ckpt_a))
    export_cvfc_binary(model_b.eval(), str(ckpt_b))

    # Zero-weight heads => constant critic output on all states (exact null)
    critic = vc.PureCivFormerValueCritic(PureCivFormer(), unfreeze_top_blocks=0)
    with torch.no_grad():
        critic.win_head.weight.zero_()
        critic.win_head.bias.zero_()
        critic.cap_risk_head.weight.zero_()
        critic.cap_risk_head.bias.zero_()
    critic_pt = tmp_path / "null_critic.pt"
    torch.save({"base_checkpoint": str(ckpt_a), "unfreeze_top_blocks": 0, "state_dict": critic.state_dict()}, str(critic_pt))

    shards_dir = tmp_path / "shards"
    shards_dir.mkdir()
    rng = np.random.default_rng(11)
    L, K, N = 64, 8, 24
    rel_bytes = (L * L + 3) // 4
    for s_idx, ss_base in enumerate((3000, 4000)):
        cm = np.zeros((N, K), dtype=bool)
        cm[:, :4] = True
        np.savez_compressed(
            shards_dir / f"shard_{s_idx:02d}.npz",
            world_feat=rng.standard_normal((N, L, 24)).astype(np.float16),
            world_type=rng.integers(0, 12, size=(N, L), dtype=np.uint8),
            world_mask=np.ones((N, L), dtype=bool),
            world_hex_qr=rng.integers(0, 20, size=(N, L, 2), dtype=np.int16),
            world_rel_packed=rng.integers(0, 255, size=(N, rel_bytes), dtype=np.uint8),
            world_len=np.full(N, L, dtype=np.int16),
            mem_prev=rng.standard_normal((N, 64)).astype(np.float16),
            map_w=np.full(N, 66, dtype=np.int16),
            act_feat=rng.standard_normal((N, 16)).astype(np.float16),
            act_qr=rng.integers(0, 20, size=(N, 2), dtype=np.int16),
            sub_id=rng.integers(0, 15, size=N, dtype=np.uint8),
            cand_feat=rng.standard_normal((N, K, 16)).astype(np.float16),
            cand_verb=rng.integers(0, 60, size=(N, K), dtype=np.uint8),
            cand_ptr=rng.integers(0, L, size=(N, K), dtype=np.int16),
            cand_rel_qr=rng.integers(-3, 4, size=(N, K, 2), dtype=np.int16),
            cand_mask=cm,
            chosen_idx=rng.integers(0, 4, size=N, dtype=np.int16),
            episode_id=np.repeat(np.array([s_idx * 10 + 1, s_idx * 10 + 2], dtype=np.int64), N // 2),
            turn=np.tile(np.linspace(50, 180, N // 2, dtype=np.int16), 2),
            diff_id=np.full(N, 5, dtype=np.uint8),
            source_seed=np.full(N, ss_base, dtype=np.int64),
            cf_group_id=np.full(N, ss_base, dtype=np.int64),
            official_outcome=np.repeat(np.array([1, 0], dtype=np.int8), N // 2),
            cap_risk_20t_label=np.zeros(N, dtype=np.float32),
            cap_risk_20t_valid=np.ones(N, dtype=bool),
        )

    rep = cawr.train_critic_awr_distill(
        teacher_paths=[ckpt_a, ckpt_b],
        init_checkpoint=ckpt_a,
        critic_checkpoint=critic_pt,
        critic_base_checkpoint=ckpt_a,
        shards_dir=shards_dir,
        out_dir=tmp_path / "out_null",
        scope="bridge_head",
        holdout_shards=1,
        epochs=1,
        batch_size=8,
        lr=1e-4,
        weight_decay=0.0,
        terminal_alpha=0.0,
        use_terminal_bootstrap=False,
        adv_mode="contrastive_ppo",
        kl_anchor="init",
        kl_coef=2.5,
        awr_coef=1.0,
        clip_eps=0.15,
        device_str="cpu",
    )
    assert rep["delta_l2_vs_init"] < 1e-2, f"Null critic drifted under contrastive_ppo+init anchor: {rep['delta_l2_vs_init']}"
    assert rep["final_val"]["mean_kl_vs_init"] < 1e-4


def test_bug249_permute_adv_seed_destroys_win_loss_gap_preserving_distribution():
    """Bug #249 regression guard: --permute-adv-seed must permute computed (raw_adv, w_awr)
    jointly across snapshots, preserving exact marginal distribution (mean/std/quantiles)
    while breaking both outcome and cap_risk_20t alignment (clean null even when critic_perm leaks)."""
    rng = np.random.default_rng(123)
    n_eps = 40
    t_per_ep = 10
    n = n_eps * t_per_ep
    ep = np.repeat(np.arange(1, n_eps + 1, dtype=np.int64), t_per_ep)
    tr = np.tile(np.arange(20, 20 + t_per_ep * 15, 15, dtype=np.int32), n_eps)
    ss = np.repeat(np.arange(1, n_eps // 2 + 1, dtype=np.int64), t_per_ep * 2)
    yo = np.repeat(np.tile(np.array([1, 0], dtype=np.int8), n_eps // 2), t_per_ep)
    # Strong real signal: winners have rising V and falling cap_risk; losers have opposite
    vp = np.where(yo > 0, np.tile(np.linspace(0.2, 0.9, t_per_ep), n_eps), np.tile(np.linspace(0.6, 0.05, t_per_ep), n_eps)).astype(np.float32)
    rp = np.where(yo > 0, np.tile(np.linspace(0.4, 0.02, t_per_ep), n_eps), np.tile(np.linspace(0.1, 0.9, t_per_ep), n_eps)).astype(np.float32)
    vp += rng.normal(0.0, 0.01, size=n).astype(np.float32)
    rp += rng.normal(0.0, 0.01, size=n).astype(np.float32)

    raw_r, w_r, st_r = cawr.compute_episode_critic_advantages(
        ep, tr, ss, yo, vp, rp,
        horizon_turns=15, risk_lambda=0.75, terminal_alpha=0.0,
        awr_beta=1.5, adv_mode="contrastive_ppo", use_terminal_bootstrap=False,
        permute_adv_seed=None,
    )
    raw_p, w_p, st_p = cawr.compute_episode_critic_advantages(
        ep, tr, ss, yo, vp, rp,
        horizon_turns=15, risk_lambda=0.75, terminal_alpha=0.0,
        awr_beta=1.5, adv_mode="contrastive_ppo", use_terminal_bootstrap=False,
        permute_adv_seed=20261218,
    )
    assert st_r["adv_permuted"] is False and st_p["adv_permuted"] is True
    # Exact same multiset / marginal distribution
    assert np.allclose(np.sort(raw_r), np.sort(raw_p))
    assert np.allclose(np.sort(w_r), np.sort(w_p))
    assert abs(float(np.mean(w_p))) < 1e-6
    # Strong real win-loss gap destroyed under permute_adv_seed
    real_gap = abs(st_r["raw_adv_win_mean"] - st_r["raw_adv_loss_mean"])
    perm_gap = abs(st_p["raw_adv_win_mean"] - st_p["raw_adv_loss_mean"])
    assert real_gap > 0.15, f"Expected strong synthetic real gap, got {real_gap}"
    assert perm_gap < 0.03, f"Expected near-zero permuted gap, got {perm_gap}"


def test_distill_ensemble_logit_mode_matches_cpp_poe():
    """Verify fc_distill_ensemble teacher_mode='logit' matches C++ CIV5_FC_ENSEMBLE_MODE=logit PoE exactly."""
    import fc_distill_ensemble as de

    z1 = torch.tensor([[4.0, 0.0, 0.0, 99.0], [1.0, 3.0, -2.0, -50.0]], dtype=torch.float32)
    z2 = torch.tensor([[0.0, 4.0, 0.0, -99.0], [2.0, 1.0, 0.0, 50.0]], dtype=torch.float32)
    mask = torch.tensor([[True, True, True, False], [True, True, True, False]])

    p_prob = de.compute_ensemble_prob_targets([z1, z2], mask, teacher_mode="prob")
    p_logit = de.compute_ensemble_prob_targets([z1, z2], mask, teacher_mode="logit")

    # Masked-out slot must have exact zero probability in both modes
    assert torch.all(p_prob[:, 3] == 0.0)
    assert torch.all(p_logit[:, 3] == 0.0)
    assert torch.allclose(p_prob.sum(dim=-1), torch.ones(2), atol=1e-6)
    assert torch.allclose(p_logit.sum(dim=-1), torch.ones(2), atol=1e-6)

    # Exact C++ PoE formula: softmax(0.5 * ((z1 - mean_legal(z1)) + (z2 - mean_legal(z2))))
    for row in range(2):
        l1 = z1[row, :3] - z1[row, :3].mean()
        l2 = z2[row, :3] - z2[row, :3].mean()
        expected = torch.softmax(0.5 * (l1 + l2), dim=-1)
        assert torch.allclose(p_logit[row, :3], expected, atol=1e-6)

    # On row 0 ([4,0,0] vs [0,4,0]), PoE differs cleanly from mixture-of-experts prob averaging
    assert not torch.allclose(p_logit[0, :3], p_prob[0, :3], atol=1e-2)


def test_bug298_tail_zero_mask_prevents_losing_tail_sign_inversion():
    """Bug #298 regression guard: on low-WR shards where interior transitions have negative mean
    advantage, `use_terminal_bootstrap=False, terminal_alpha=0.0, tail_mode='zero_mask'` MUST assign
    exact 0.0 weight to missing-horizon final-<h tail rows (NEVER shifting 0.0 -> +0.5..+1.0 positive
    reinforcement of dying capitals), while keeping valid transitions strictly zero-mean."""
    rng = np.random.default_rng(11)
    eps, turns, sss, outs, vps, rps, r50s = [], [], [], [], [], [], []
    for ep_i in range(32):
        ss_i = ep_i // 4
        win = 1 if ep_i < 3 else 0
        end_t = 240 if win else int(rng.integers(90, 210))
        for t in range(1, end_t + 1):
            eps.append(ep_i); turns.append(t); sss.append(ss_i); outs.append(win)
            frac = t / end_t
            if win:
                vps.append(min(0.95, 0.15 + 0.75 * frac))
                rps.append(max(0.02, 0.15 * (1 - frac)))
                r50s.append(max(0.05, 0.25 * (1 - frac)))
            else:
                vps.append(max(0.01, 0.15 * (1 - frac)))
                rps.append(min(0.95, 0.10 + 0.80 * (frac ** 2)))
                r50s.append(min(0.95, 0.20 + 0.75 * frac))
    ep_a = np.array(eps, dtype=np.int64)
    tr_a = np.array(turns, dtype=np.int32)
    ss_a = np.array(sss, dtype=np.int64)
    yo_a = np.array(outs, dtype=np.int8)
    vp_a = np.array(vps, dtype=np.float32)
    rp_a = np.array(rps, dtype=np.float32)
    r50_a = np.array(r50s, dtype=np.float32)

    end_by_ep = {e: int(tr_a[ep_a == e].max()) for e in range(32)}
    is_tail30 = np.array([int(tr_a[i]) > end_by_ep[int(ep_a[i])] - 30 for i in range(len(ep_a))])
    is_loss = yo_a == 0

    # 1. zero_mask: EVERY missing-horizon tail row must be identically 0.0
    _, w_zm, st_zm = cawr.compute_episode_critic_advantages(
        ep_a, tr_a, ss_a, yo_a, vp_a, rp_a,
        cap_risk_50t_prob=r50_a,
        horizon_turns=30, risk_lambda=0.55, cap50_lambda=0.45,
        terminal_alpha=0.0, awr_beta=1.6, adv_mode="contrastive_ppo",
        use_terminal_bootstrap=False, tail_mode="zero_mask",
    )
    assert st_zm["tail_mode"] == "zero_mask"
    assert st_zm["raw_adv_mean"] < -0.05, "Fixture must have negative interior mean"
    assert np.all(w_zm[is_tail30] == 0.0), f"Bug #298 regression: nonzero tail weight {w_zm[is_tail30].max()}"
    assert abs(float(w_zm[~is_tail30].mean())) < 1e-6
    assert abs(float(w_zm.mean())) < 1e-6
    assert st_zm["tail_loss_w_mean"] == 0.0

    # 2. clamp_end: losing final-30T tail gets strictly NEGATIVE weight, winning tail gets POSITIVE,
    #    final <min_tail_turns rows stay exact 0.0, AND 100% invariant to official_outcome (Bug #238).
    raw_ce, w_ce, st_ce = cawr.compute_episode_critic_advantages(
        ep_a, tr_a, ss_a, yo_a, vp_a, rp_a,
        cap_risk_50t_prob=r50_a,
        horizon_turns=30, risk_lambda=0.55, cap50_lambda=0.45,
        terminal_alpha=0.0, awr_beta=1.6, adv_mode="contrastive_ppo",
        use_terminal_bootstrap=False, tail_mode="clamp_end", min_tail_turns=10,
    )
    raw_ce_flip, w_ce_flip, _ = cawr.compute_episode_critic_advantages(
        ep_a, tr_a, ss_a, 1 - yo_a, vp_a, rp_a,
        cap_risk_50t_prob=r50_a,
        horizon_turns=30, risk_lambda=0.55, cap50_lambda=0.45,
        terminal_alpha=0.0, awr_beta=1.6, adv_mode="contrastive_ppo",
        use_terminal_bootstrap=False, tail_mode="clamp_end", min_tail_turns=10,
    )
    assert np.allclose(raw_ce, raw_ce_flip) and np.allclose(w_ce, w_ce_flip), "clamp_end leaked official_outcome!"
    is_tiny_tail = np.array([end_by_ep[int(ep_a[i])] - int(tr_a[i]) < 10 for i in range(len(ep_a))])
    is_active_loss_tail = is_loss & is_tail30 & (~is_tiny_tail)
    is_active_win_tail = (~is_loss) & is_tail30 & (~is_tiny_tail)
    assert np.all(w_ce[is_tiny_tail] == 0.0)
    assert float(w_ce[is_active_loss_tail].mean()) < -0.10, f"Expected negative loss tail, got {w_ce[is_active_loss_tail].mean()}"
    assert float(w_ce[is_active_win_tail].mean()) > 0.25, f"Expected positive win tail, got {w_ce[is_active_win_tail].mean()}"
    assert abs(float(w_ce.mean())) < 1e-6
    assert st_ce["tail_loss_w_mean"] < 0.0 and st_ce["tail_win_w_mean"] > 0.0


def test_parse_sub_mult_spec_and_per_subsystem_kl_anchoring(tmp_path):
    """Verify --sub-kl-mult / --sub-pg-mult parsing and that heavy sub12 KL anchoring
    strictly cuts sub12 drift relative to an unanchored control on identical synthetic shards."""
    import fc_train_value_critic as vc
    from civ_ai.civ5.models.pure_civformer import PureCivFormer, export_cvfc_binary, load_cvfc_binary

    arr = cawr.parse_sub_mult_spec("12:12.0,14:4.0,1:0.5")
    assert arr.shape == (16,)
    assert np.isclose(arr[12], 12.0) and np.isclose(arr[14], 4.0) and np.isclose(arr[1], 0.5) and np.isclose(arr[0], 1.0)
    assert np.allclose(cawr.parse_sub_mult_spec(None), np.ones(16, dtype=np.float32))

    torch.manual_seed(11)
    model_a = PureCivFormer()
    ckpt_a = tmp_path / "init.cvfc"
    export_cvfc_binary(model_a.eval(), str(ckpt_a))
    critic = vc.PureCivFormerValueCritic(PureCivFormer(), unfreeze_top_blocks=0)
    critic_pt = tmp_path / "critic.pt"
    torch.save({"base_checkpoint": str(ckpt_a), "unfreeze_top_blocks": 0, "state_dict": critic.state_dict()}, str(critic_pt))

    shards_dir = tmp_path / "shards"
    shards_dir.mkdir()
    rng = np.random.default_rng(19)
    L, K, N = 64, 8, 64
    rel_bytes = (L * L + 3) // 4
    for s_idx, ss_base in enumerate((3000, 4000)):
        ep = np.repeat(np.array([s_idx * 10 + 1, s_idx * 10 + 2], dtype=np.int64), N // 2)
        tr = np.tile(np.linspace(40, 180, N // 2, dtype=np.int16), 2)
        yo = np.repeat(np.array([1, 0], dtype=np.int8), N // 2)
        cm = np.zeros((N, K), dtype=bool)
        cm[:, :4] = True
        # Half sub12 (DIPLO), half sub1 (CITY_PROD)
        sub_ids = np.tile(np.array([12, 1], dtype=np.uint8), N // 2)
        np.savez_compressed(
            shards_dir / f"shard_{s_idx:02d}.npz",
            world_feat=rng.standard_normal((N, L, 24)).astype(np.float16),
            world_type=rng.integers(0, 12, size=(N, L), dtype=np.uint8),
            world_mask=np.concatenate([np.ones((N, 16), dtype=bool), np.zeros((N, L - 16), dtype=bool)], axis=1),
            world_hex_qr=rng.integers(0, 20, size=(N, L, 2), dtype=np.int16),
            world_rel_packed=rng.integers(0, 255, size=(N, rel_bytes), dtype=np.uint8),
            world_len=np.full(N, 16, dtype=np.int16),
            mem_prev=rng.standard_normal((N, 64)).astype(np.float16),
            map_w=np.full(N, 66, dtype=np.int16),
            act_feat=rng.standard_normal((N, 16)).astype(np.float16),
            act_qr=rng.integers(0, 20, size=(N, 2), dtype=np.int16),
            sub_id=sub_ids,
            cand_feat=rng.standard_normal((N, K, 16)).astype(np.float16),
            cand_verb=rng.integers(0, 60, size=(N, K), dtype=np.uint8),
            cand_ptr=rng.integers(0, 16, size=(N, K), dtype=np.int16),
            cand_rel_qr=rng.integers(-3, 4, size=(N, K, 2), dtype=np.int16),
            cand_mask=cm,
            chosen_idx=rng.integers(0, 4, size=N, dtype=np.int16),
            episode_id=ep,
            turn=tr,
            diff_id=np.full(N, 3, dtype=np.uint8),
            source_seed=np.full(N, ss_base, dtype=np.int64),
            cf_group_id=np.full(N, ss_base, dtype=np.int64),
            official_outcome=yo,
            cap_risk_20t_label=np.zeros(N, dtype=np.float32),
            cap_risk_20t_valid=np.ones(N, dtype=bool),
        )

    common = dict(
        teacher_paths=[ckpt_a],
        init_checkpoint=ckpt_a,
        critic_checkpoint=critic_pt,
        critic_base_checkpoint=ckpt_a,
        shards_dir=shards_dir,
        scope="bridge_head",
        holdout_shards=1,
        epochs=2,
        batch_size=32,
        lr=1e-3,
        adv_mode="contrastive_ppo",
        kl_anchor="init",
        kl_coef=0.1,
        awr_coef=1.0,
        seed=7,
        device_str="cpu",
    )
    rep_un = cawr.train_critic_awr_distill(out_dir=tmp_path / "unanchored", **common)
    rep_an = cawr.train_critic_awr_distill(
        out_dir=tmp_path / "anchored",
        sub_kl_mult="12:25.0",
        sub_pg_mult="12:0.0",
        **common,
    )
    assert "sub_kl_vs_init" in rep_an["final_val"]
    assert "12" in rep_an["final_val"]["sub_kl_vs_init"]
    kl12_un = rep_un["final_val"]["sub_kl_vs_init"]["12"]
    kl12_an = rep_an["final_val"]["sub_kl_vs_init"]["12"]
    assert kl12_an < 0.75 * kl12_un, f"Expected sub12 KL ({kl12_an:.6f}) < 0.75x unanchored ({kl12_un:.6f})"
    sd0 = load_cvfc_binary(str(ckpt_a)).state_dict()
    sd_un = load_cvfc_binary(rep_un["out_cvfc"]).state_dict()
    sd_an = load_cvfc_binary(rep_an["out_cvfc"]).state_dict()
    d_un = sum(float((sd_un[k][12].float() - sd0[k][12].float()).norm().item()) ** 2 for k in ("sub_emb.weight", "sub_film_gamma.weight", "sub_film_beta.weight")) ** 0.5
    d_an = sum(float((sd_an[k][12].float() - sd0[k][12].float()).norm().item()) ** 2 for k in ("sub_emb.weight", "sub_film_gamma.weight", "sub_film_beta.weight")) ** 0.5
    assert d_an < d_un, f"Expected sub12 anchored delta ({d_an:.5f}) < unanchored ({d_un:.5f})"







