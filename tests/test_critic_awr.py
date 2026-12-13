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


