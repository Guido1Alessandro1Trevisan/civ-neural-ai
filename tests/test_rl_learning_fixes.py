"""Unit tests proving the 4 P0 RL learning, recurrence, freshness, and kill-switch fixes."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
SRC_DIR = REPO_ROOT / "src"
for p in (str(SCRIPTS_DIR), str(SRC_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import fc_online_rl as online_rl  # noqa: E402
import fc_real_bnw_rl as bnw_rl  # noqa: E402
from civ_ai.civ5.models import pure_civformer as bm  # noqa: E402
from civ_ai.civ5.training.fc_gpu_rl_trainer import _autocast_ctx, _unpack_rel_2bit_gpu  # noqa: E402
from civ_ai.civ5.training.rl_methodology_fixes import build_recurrent_turn_chunks  # noqa: E402


# ============================================================================
# 1. Multi-Episode CRN-GRPO & Single-Episode Per-Difficulty Fallback
# ============================================================================

def test_crn_grpo_single_episode_seeds_preserve_between_game_win_loss_sign() -> None:
    """Single-episode (diff, seed) groups MUST NOT normalize against themselves."""
    # Two single-episode King games on different seeds: ep 100 wins (+1.5), ep 101 dies (-0.8)
    n_per_ep = 64  # >= 32 decisions per game, would previously trip the old bug!
    raw_adv = torch.cat([torch.full((n_per_ep,), 1.5), torch.full((n_per_ep,), -0.8)])
    ret = torch.cat([torch.full((n_per_ep,), 1.6), torch.full((n_per_ep,), 0.1)])
    diff_id = torch.ones((2 * n_per_ep,), dtype=torch.long)  # King
    seed_t = torch.cat([torch.full((n_per_ep,), 5001), torch.full((n_per_ep,), 5002)])
    ep_id = torch.cat([torch.full((n_per_ep,), 100), torch.full((n_per_ep,), 101)])

    adv, stats = bnw_rl.compute_normalized_advantages(
        raw_adv, ret, diff_id, seed_t, ep_id, crn_grpo=True
    )
    win_mean = float(adv[:n_per_ep].mean().item())
    loss_mean = float(adv[n_per_ep:].mean().item())
    assert win_mean > 0.5, f"Winning episode lost positive credit: {win_mean}"
    assert loss_mean < -0.5, f"Losing episode lost negative credit: {loss_mean}"
    assert stats["crn_grpo_multi_ep_groups"] == 0
    assert stats["crn_grpo_fallback_diff_frac"] == pytest.approx(1.0)


def test_crn_grpo_multi_episode_seed_group_uses_group_relative_normalization() -> None:
    """When a (diff, seed) actually has >=2 episodes, CRN-GRPO group normalization applies."""
    n_ep = 32
    # Seed 7001 has TWO episodes (ep 1 beats ep 2 on same map); Seed 7002 has ONE episode
    raw_adv = torch.cat(
        [
            torch.full((n_ep,), 0.9),
            torch.full((n_ep,), -0.1),
            torch.full((n_ep,), -0.6),
        ]
    )
    ret = torch.cat(
        [
            torch.full((n_ep,), 1.4),
            torch.full((n_ep,), 0.4),
            torch.full((n_ep,), 0.1),
        ]
    )
    diff_id = torch.ones((3 * n_ep,), dtype=torch.long)
    seed_t = torch.cat([torch.full((2 * n_ep,), 7001), torch.full((n_ep,), 7002)])
    ep_id = torch.cat([torch.full((n_ep,), 1), torch.full((n_ep,), 2), torch.full((n_ep,), 3)])

    adv, stats = bnw_rl.compute_normalized_advantages(
        raw_adv, ret, diff_id, seed_t, ep_id, crn_grpo=True, min_group_episodes=2, crn_grpo_weight=1.0
    )
    assert stats["crn_grpo_multi_ep_groups"] == 1
    assert stats["crn_grpo_multi_ep_frac"] == pytest.approx(2.0 / 3.0, abs=1e-4)
    assert float(adv[:n_ep].mean().item()) > 0.5
    assert float(adv[n_ep : 2 * n_ep].mean().item()) < -0.5
    assert float(adv[2 * n_ep :].mean().item()) < -0.5


# ============================================================================
# 2. Stratified Seed Val Split & Leak-Free Critic Param Groups
# ============================================================================

def test_stratified_seed_val_split_balances_wins_and_losses_with_min_four_seeds() -> None:
    rng = np.random.default_rng(7)
    n_seeds = 24
    per_seed = 40
    seeds = np.repeat(np.arange(1000, 1000 + n_seeds, dtype=np.int64), per_seed)
    # 8 winning seeds, 16 losing seeds
    outcomes = np.zeros_like(seeds, dtype=np.float32)
    outcomes[: 8 * per_seed] = 1.0
    returns = outcomes + rng.normal(0.0, 0.05, size=seeds.shape).astype(np.float32)

    tr, va, info = bnw_rl.build_stratified_seed_val_split(
        seeds, val_frac=0.15, rng_seed=42, official_outcome=outcomes, returns=returns
    )
    assert info["val_n_seeds"] >= 4
    assert info["val_pos_seeds"] >= 1
    assert info["val_neg_seeds"] >= 1
    assert info["stratified"] is True
    assert set(np.unique(seeds[tr]).tolist()).isdisjoint(set(np.unique(seeds[va]).tolist()))


def test_ppo_optimizer_param_groups_separate_critic_and_bptt_mem_gru() -> None:
    model = bm.PureCivFormer(world_layers=1, action_layers=1, n_plans=bm.N_PLANS)
    groups, trainable, info = bnw_rl.build_ppo_optimizer_param_groups(model, base_lr=1e-5, bptt_len=8)
    names = {g["name"]: g for g in groups}
    assert "actor_backbone" in names
    assert "mem_gru" in names
    assert "critic_heads" in names
    assert names["mem_gru"]["lr"] == pytest.approx(5e-6)
    assert names["critic_heads"]["lr"] == pytest.approx(3e-5)
    assert names["critic_heads"]["weight_decay"] == pytest.approx(1e-2)
    assert len(trainable) == len({id(p) for p in trainable})
    assert info["mem_gru_lr"] == pytest.approx(5e-6)


# ============================================================================
# 3. BPTT Turn-Gap Resync & End-to-End cmd_train Parity (OOF + Sidecar Skip + Val Unroll)
# ============================================================================

def _make_tiny_varlen_batch(
    tmp_path: Path,
    model: bm.PureCivFormer,
    *,
    n_seeds: int = 12,
    turns_per_ep: int = 6,
    turn_gap: bool = False,
) -> Path:
    rng = np.random.default_rng(123)
    l_w = bm.L_WORLD
    k_c = 4
    rows = []
    ep_counter = 1
    for s_i in range(n_seeds):
        seed_v = 2000 + s_i
        won = 1.0 if (s_i % 3 == 0) else 0.0
        t_seq = [0, 1, 2, 5, 6, 7] if turn_gap else list(range(turns_per_ep))
        for t_idx, t_v in enumerate(t_seq):
            rows.append((ep_counter, seed_v, s_i % 2, t_v, t_idx == len(t_seq) - 1, won))
        ep_counter += 1
    n = len(rows)
    wf = rng.normal(0.0, 0.2, size=(n, l_w, bm.D_WORLD_IN)).astype(np.float32)
    wt = rng.integers(0, 8, size=(n, l_w), dtype=np.uint8)
    wm = np.ones((n, l_w), dtype=np.bool_)
    wqr = rng.integers(0, 16, size=(n, l_w, 2), dtype=np.int16)
    wrel_p = np.zeros((n, l_w * l_w // 4), dtype=np.uint8)
    mp = np.zeros((n, model.d_mem), dtype=np.float32)
    af = rng.normal(0.0, 0.2, size=(n, bm.D_ACT_IN)).astype(np.float32)
    aqr = rng.integers(0, 16, size=(n, 2), dtype=np.int16)
    sid = rng.integers(0, bm.N_SUBSYSTEMS, size=(n,), dtype=np.uint8)
    cf = rng.normal(0.0, 0.2, size=(n, k_c, bm.D_CAND_IN)).astype(np.float32)
    cv = rng.integers(0, bm.N_VERBS, size=(n, k_c), dtype=np.uint8)
    cp = rng.integers(-1, l_w, size=(n, k_c), dtype=np.int16)
    cr = rng.integers(-2, 3, size=(n, k_c, 2), dtype=np.int16)
    cm = np.ones((n, k_c), dtype=np.bool_)
    ep_id = np.array([r[0] for r in rows], dtype=np.int64)
    seed_arr = np.array([r[1] for r in rows], dtype=np.int64)
    diff_id = np.array([r[2] for r in rows], dtype=np.int64)
    turn_arr = np.array([r[3] for r in rows], dtype=np.int64)
    done_arr = np.array([r[4] for r in rows], dtype=np.bool_)
    oo_arr = np.array([r[5] for r in rows], dtype=np.float32)
    turn_rew = np.where(done_arr, np.where(oo_arr > 0.5, 1.2, 0.2), 0.01).astype(np.float32)
    returns = np.where(oo_arr > 0.5, 1.2, 0.2).astype(np.float32)

    # Populate exact sequential mem_prev & old_logp with current model weights
    model.eval()
    chosen = np.zeros((n,), dtype=np.int64)
    old_lp = np.zeros((n,), dtype=np.float32)
    with torch.no_grad():
        cur_mem = torch.zeros((1, model.d_mem), dtype=torch.float32)
        prev_ep = -1
        for i in range(n):
            if ep_id[i] != prev_ep:
                cur_mem = torch.zeros((1, model.d_mem), dtype=torch.float32)
                prev_ep = int(ep_id[i])
            if turn_gap and i > 0 and ep_id[i] == ep_id[i - 1] and turn_arr[i] > turn_arr[i - 1] + 1:
                # Simulate unrecorded intermediate turn shifts in C++
                cur_mem = cur_mem + 1.5
            mp[i] = cur_mem[0].numpy()
            wrel = _unpack_rel_2bit_gpu(torch.from_numpy(wrel_p[i : i + 1]))
            hw, mem_n, _ = model.encode_world(
                torch.from_numpy(wf[i : i + 1]),
                torch.from_numpy(wt[i : i + 1]),
                torch.from_numpy(wm[i : i + 1]),
                torch.from_numpy(wqr[i : i + 1]),
                world_rel=wrel,
                mem_prev=cur_mem,
                map_w=66,
                use_sdpa=True,
            )
            lg = model.score_actions(
                hw,
                torch.from_numpy(wm[i : i + 1]),
                torch.from_numpy(wqr[i : i + 1]),
                torch.from_numpy(af[i : i + 1]),
                torch.from_numpy(aqr[i : i + 1]),
                torch.from_numpy(sid[i : i + 1]),
                torch.from_numpy(cf[i : i + 1]),
                torch.from_numpy(cv[i : i + 1]),
                torch.from_numpy(cp[i : i + 1]),
                torch.from_numpy(cr[i : i + 1]),
                torch.from_numpy(cm[i : i + 1]),
                map_w=66,
                use_sdpa=True,
            ).float()
            lp_all = torch.log_softmax(lg, dim=-1)
            ch = int(rng.integers(0, k_c))
            chosen[i] = ch
            old_lp[i] = float(lp_all[0, ch].item())
            cur_mem = mem_n

    out = tmp_path / "batch.npz"
    np.savez(
        out,
        world_feat=wf,
        world_type=wt,
        world_mask=wm,
        world_hex_qr=wqr,
        world_rel_packed=wrel_p,
        mem_prev=mp,
        act_feat=af,
        act_qr=aqr,
        sub_id=sid,
        cand_feat=cf,
        cand_verb=cv,
        cand_ptr=cp,
        cand_rel_qr=cr,
        cand_mask=cm,
        chosen_idx=chosen,
        old_logp=old_lp,
        returns=returns,
        turn_reward=turn_rew,
        done=done_arr,
        episode_id=ep_id,
        seed=seed_arr,
        diff_id=diff_id,
        turn=turn_arr,
        decision_id=np.arange(n, dtype=np.int64),
        official_outcome=oo_arr,
        map_w=np.full((n,), 66, dtype=np.int64),
    )
    return out


def test_bptt_turn_gap_resync_keeps_mem_drift_near_zero(tmp_path: Path) -> None:
    torch.manual_seed(0)
    model = bm.PureCivFormer(world_layers=1, action_layers=1, n_plans=bm.N_PLANS)
    batch_path = _make_tiny_varlen_batch(tmp_path, model, n_seeds=4, turns_per_ep=6, turn_gap=True)
    d = np.load(batch_path)
    chunks = build_recurrent_turn_chunks(
        d["episode_id"], d["turn"], np.arange(len(d["turn"]), dtype=np.int64), bptt_len=6, burn_in=0
    )
    dev = torch.device("cpu")
    model.eval()
    with torch.no_grad():
        out = bnw_rl.unroll_bptt_chunk_minibatch(
            model,
            chunks,
            np.arange(chunks["n_chunks"], dtype=np.int64),
            wf=torch.from_numpy(d["world_feat"]),
            wt=torch.from_numpy(d["world_type"]),
            wm=torch.from_numpy(d["world_mask"]),
            wqr=torch.from_numpy(d["world_hex_qr"]),
            wrel_p=torch.from_numpy(d["world_rel_packed"]),
            mp=torch.from_numpy(d["mem_prev"]),
            plan_probs_override_t=None,
            map_w=66,
            dev=dev,
            use_bf16=False,
            freeze_backbone=True,
            unpack_rel_fn=_unpack_rel_2bit_gpu,
            autocast_ctx_fn=_autocast_ctx,
        )
    assert out["mem_gap_resync_cnt"] >= 4
    mean_drift = out["mem_drift_sum"] / max(1, out["mem_drift_cnt"])
    assert mean_drift < 1e-4, f"Turn-gap resync failed; mean mem_drift={mean_drift}"


def test_cmd_train_oof_cold_start_then_sidecar_skip_and_bptt_val_unroll(tmp_path: Path) -> None:
    torch.manual_seed(1)
    model = bm.PureCivFormer(world_layers=1, action_layers=1, n_plans=bm.N_PLANS)
    init_cvfc = tmp_path / "pi_0000.cvfc"
    bm.export_cvfc_binary(model, init_cvfc)
    batch_path = _make_tiny_varlen_batch(tmp_path, model, n_seeds=20, turns_per_ep=10, turn_gap=False)

    # Iter 1: cold start (no critic sidecar) -> runs 2-fold OOF warmfit + BPTT step-0 check + val unroll
    out1 = tmp_path / "pi_0001.cvfc"
    m1_path = tmp_path / "m1.json"
    rc1 = bnw_rl.main(
        [
            "train",
            "--init-cvfc", str(init_cvfc),
            "--rl-batch", str(batch_path),
            "--crn-grpo",
            "--use-behavior-logp",
            "--bptt-len", "4",
            "--bptt-burn-in", "2",
            "--val-frac", "0.20",
            "--epochs", "1",
            "--minibatch-size", "64",
            "--lr", "1e-5",
            "--out-cvfc", str(out1),
            "--metrics-json", str(m1_path),
        ]
    )
    assert rc1 == 0
    r1: Dict[str, Any] = json.loads(m1_path.read_text(encoding="utf-8"))
    assert r1["critic_warmfit_mode"] == "oof_2fold_cold_start"
    assert r1["critic_warmfit_info"]["ran"] is True
    assert r1["crn_grpo_fallback_diff_frac"] == pytest.approx(1.0)
    assert r1["step0_bptt_approx_kl"] is not None and r1["step0_bptt_approx_kl"] < 1e-3
    assert r1["step0_bptt_mem_drift"] is not None and r1["step0_bptt_mem_drift"] < 1e-3
    assert r1["bptt_mean_turns_per_chunk"] > 0
    assert r1["bptt_mean_decisions_per_chunk"] > 0
    ov1 = r1["offline_val"]
    assert ov1 is not None
    assert ov1["val_bptt_unrolled"] is True
    assert ov1["val_n_seeds"] >= 4
    assert ov1["val_target_std"] is not None and math.isfinite(ov1["val_target_std"])
    assert ov1["val_explained_variance"] is not None and math.isfinite(ov1["val_explained_variance"])

    # Iter 2: sidecar exists -> skips pre-GAE warm-fit completely!
    out2 = tmp_path / "pi_0002.cvfc"
    m2_path = tmp_path / "m2.json"
    rc2 = bnw_rl.main(
        [
            "train",
            "--init-cvfc", str(out1),
            "--rl-batch", str(batch_path),
            "--crn-grpo",
            "--bptt-len", "4",
            "--bptt-burn-in", "2",
            "--val-frac", "0.20",
            "--epochs", "1",
            "--minibatch-size", "64",
            "--lr", "1e-5",
            "--out-cvfc", str(out2),
            "--metrics-json", str(m2_path),
        ]
    )
    assert rc2 == 0
    r2: Dict[str, Any] = json.loads(m2_path.read_text(encoding="utf-8"))
    assert r2["critic_sidecar_loaded"] is True
    assert r2["critic_warmfit_mode"] == "skipped_sidecar_loaded"
    assert r2["critic_target_mode"] == "realized_mc_returns"
    assert r2["old_val_ev_train"] is not None and math.isfinite(r2["old_val_ev_train"])
    assert r2["old_val_ev_val"] is not None and math.isfinite(r2["old_val_ev_val"])


def test_build_gpu_learner_command_forwards_gae_lambda_and_scales_kl_min(tmp_path: Path) -> None:
    cmd = online_rl.build_gpu_learner_command(
        init_cvfc=tmp_path / "init.cvfc",
        anchor_cvfc=tmp_path / "anc.cvfc",
        rl_batch=str(tmp_path / "b.npz"),
        out_cvfc=tmp_path / "out.cvfc",
        metrics_json=tmp_path / "m.json",
        ema_kl_coef=0.04,
        gae_lambda=0.99,
    )
    assert cmd[cmd.index("--gae-lambda") + 1] == "0.99"
    assert cmd[cmd.index("--ema-kl-coef") + 1] == "0.04"
    # Adaptive KL floor MUST NOT clamp a low ema_kl_coef up to 0.18!
    assert float(cmd[cmd.index("--kl-min") + 1]) <= 0.04


# ============================================================================
# 4. Statistical Kill-Switch, Stream Post-Rollback Guard & King Curriculum
# ============================================================================

def test_statistical_kill_switch_ignores_small_sample_noise_but_trips_on_real_collapse() -> None:
    # 11pp Prince drop on 50 vs 50 games -> z ~ 1.10 (< 2.33): MUST NOT roll back!
    noisy = online_rl.OnlineTelemetry(
        games_completed=120,
        t100_cities=3.55,
        prince_wr=0.45,
        baseline_prince_wr=0.56,
        prince_games=50,
        baseline_prince_games=50,
        archipelago_wr=0.35,
        baseline_archipelago_wr=0.50,
        archipelago_games=20,
        baseline_archipelago_games=20,
    )
    ks_noisy = online_rl.evaluate_inner_kill_switch(
        noisy, baseline_t100_cities=4.0, iteration=2
    )
    assert not ks_noisy.tripped, f"Small-sample noise falsely tripped kill-switch: {ks_noisy.reasons}"
    assert "prince_wr_z" in ks_noisy.metrics
    assert ks_noisy.metrics["prince_wr_z"] < 2.33

    # Real collapse: 56% -> 24% on 50 vs 50 games (z ~ 3.27 >= 2.33): MUST trip!
    real_drop = online_rl.OnlineTelemetry(
        games_completed=120,
        t100_cities=3.6,
        prince_wr=0.24,
        baseline_prince_wr=0.56,
        prince_games=50,
        baseline_prince_games=50,
    )
    ks_real = online_rl.evaluate_inner_kill_switch(real_drop, iteration=2)
    assert ks_real.tripped
    assert any("prince_wr_drop_pp" in r for r in ks_real.reasons)


def test_stream_post_rollback_attribution_skips_rollout_noise_keeps_hard_guards() -> None:
    tel = online_rl.OnlineTelemetry(
        games_completed=120,
        t100_cities=2.1,
        prince_wr=0.10,
        baseline_prince_wr=0.60,
        val_max_sub_kl=0.02,
    )
    ks_skip = online_rl.evaluate_inner_kill_switch(
        tel, iteration=4, skip_rollout_regression_checks=True
    )
    assert not ks_skip.tripped
    assert ks_skip.metrics.get("post_rollback_rollout_attribution_skipped") is True

    # Hard guards (cp_leak > 0, val_max_sub_kl > 0.15) MUST STILL TRIP!
    tel_kl = online_rl.OnlineTelemetry(
        games_completed=120, cp_leak=1, val_max_sub_kl=0.22, t100_cities=4.0
    )
    ks_hard = online_rl.evaluate_inner_kill_switch(
        tel_kl, iteration=4, skip_rollout_regression_checks=True
    )
    assert ks_hard.tripped
    assert any("cp_leak" in r for r in ks_hard.reasons)
    assert any("val_max_sub_kl" in r for r in ks_hard.reasons)


def test_king_breakthrough_curriculum_weights_and_promotion() -> None:
    sched = online_rl.CurriculumScheduler(initial_stage="king_breakthrough")
    mix = sched.current_mix()
    assert mix.stage == "king_breakthrough"
    assert sum(mix.difficulty_weights.values()) == pytest.approx(1.0)
    assert mix.difficulty_weights["king"] == pytest.approx(0.55)
    assert mix.difficulty_weights["prince"] >= 0.20

    mix2 = sched.update(prince_wr=0.62, king_wr=0.22, iteration=3)
    assert mix2.stage == "king_emperor"


def test_prince_archipelago_separation_prevents_simpsons_paradox() -> None:
    import fc_online_actor_worker as worker

    # 10 Prince Archipelago (6 wins = 60%) + 30 King Archipelago (0 wins = 0%)
    games = [
        {"rc": 0, "difficulty": "prince", "map": "Archipelago", "official_win": i < 6, "t100_cities": 3.5}
        for i in range(10)
    ] + [
        {"rc": 0, "difficulty": "king", "map": "Archipelago", "official_win": False, "t100_cities": 3.0}
        for _ in range(30)
    ]
    tel = worker.aggregate_telemetry(
        games, rl_batch_path="b.npz", decisions=10000, engine_profile="v26_varlen"
    )
    assert tel["archipelago_n"] == 40
    assert tel["archipelago_wr"] == pytest.approx(0.15)
    assert tel["prince_archipelago_n"] == 10
    assert tel["prince_archipelago_wins"] == 6
    assert tel["prince_archipelago_wr"] == pytest.approx(0.60)


def test_stream_zero_current_policy_chunks_skips_rollout_regression_keeps_hard_guards(tmp_path: Path) -> None:
    init_cvfc = tmp_path / "pi_0000.cvfc"
    init_cvfc.write_bytes(b"CVFC" + b"\x00" * 2048)
    cfg = online_rl.OnlineRLConfig(
        lineage_id="t_stream_attr",
        work_dir=tmp_path / "run",
        init_cvfc=init_cvfc,
        actor_mode="stream",
        dry_run=True,
        min_decisions_per_update=100,
    )
    ctrl = online_rl.OnlineRLLineage(cfg)

    def _collect(iteration: int, _cvfc: Path, _mix: Any) -> online_rl.OnlineTelemetry:
        if iteration == 1:
            return online_rl.OnlineTelemetry(
                decisions=1000,
                games_completed=100,
                t100_cities=3.5,
                prince_wr=0.60,
                prince_games=50,
                archipelago_wr=0.60,
                archipelago_games=50,
                extra={"stream_freshness": {"ref_policy_iter": 0, "policy_iter_hist": {"0": 1000}}},
            )
        # Iter 2: ALL chunks are still from pi_0 while ref_policy_iter=1!
        return online_rl.OnlineTelemetry(
            decisions=1000,
            games_completed=100,
            t100_cities=3.5,
            prince_wr=0.20,
            prince_games=50,
            archipelago_wr=0.10,
            archipelago_games=50,
            extra={"stream_freshness": {"ref_policy_iter": 1, "policy_iter_hist": {"0": 1000}}},
        )

    def _train(
        iteration: int,
        _init: Path,
        _anchor: Path,
        out: Path,
        tel: online_rl.OnlineTelemetry,
        _cfg: online_rl.OnlineRLConfig,
    ):
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"CVFC" + bytes([iteration]) * 2048)
        return out, tel

    ctrl.collect_batch_fn = _collect
    ctrl.train_step_fn = _train

    r1 = ctrl.run_single_iteration()
    assert r1["decision"] == "advance"
    r2 = ctrl.run_single_iteration()
    assert r2["decision"] == "advance", f"pi_0-only batch falsely rolled back pi_1: {r2['kill_switch']}"
    assert r2["kill_switch"]["metrics"].get("post_rollback_rollout_attribution_skipped") is True


def test_gpu_train_step_recovers_automatically_from_spot_preemption(tmp_path: Path) -> None:
    init_cvfc = tmp_path / "pi_0000.cvfc"
    init_cvfc.write_bytes(b"CVFC" + b"\x00" * 2048)
    out_cvfc = tmp_path / "pi_0001.cvfc"
    cfg = online_rl.OnlineRLConfig(
        lineage_id="t_gpu_preempt",
        work_dir=tmp_path / "run",
        init_cvfc=init_cvfc,
        dry_run=False,
    )
    ctrl = online_rl.OnlineRLLineage(cfg)
    node = online_rl.VMNode(name="civ5-rl-learner", zone="us-central1-a", kind="gpu", hourly_usd=1.10)
    ctrl.fleet.active_gpu_vm = {"node": node, "name": node.name, "zone": node.zone, "ip": "10.128.0.6"}
    ctrl._gpu_python_exe["10.128.0.6"] = "/usr/bin/python3"
    ctrl._staged_gpu_banks["10.128.0.6:space:x"] = "/tmp/x"

    recovered_calls: List[str] = []

    def _fake_recover(*, note: str = "") -> Dict[str, Any]:
        recovered_calls.append(note)
        ctrl.fleet.active_gpu_vm = {"node": node, "name": node.name, "zone": node.zone, "ip": "10.128.0.99"}
        return ctrl.fleet.active_gpu_vm

    attempts = {"n": 0}

    def _fake_once(iteration, ic, ac, oc, tel, c):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise RuntimeError("Failed creating remote GPU train dir on civ5-rl-learner: ssh: connect to host 10.128.0.6 port 22: Connection timed out")
        assert ctrl.fleet.active_gpu_vm["ip"] == "10.128.0.99"
        assert "10.128.0.6" not in ctrl._gpu_python_exe
        assert not any(k.startswith("10.128.0.6:") for k in ctrl._staged_gpu_banks)
        return oc, tel

    ctrl.fleet.recover_preempted_gpu_vm = _fake_recover  # type: ignore[method-assign]
    ctrl._run_gpu_train_step_once = _fake_once  # type: ignore[method-assign]

    tel = online_rl.OnlineTelemetry(decisions=1000, games_completed=10)
    produced, _ = ctrl._default_train_step(4, init_cvfc, init_cvfc, out_cvfc, tel, cfg)
    assert produced == out_cvfc
    assert attempts["n"] == 2
    assert recovered_calls == ["t_gpu_preempt:iter4"]


def test_reward_v5_surv_dominates_suicide_macro_and_uses_ss_adds() -> None:
    import fc_online_actor_worker as worker

    greedy_suicide = {
        "end_turn": 330,
        "cap_lost": True,
        "cap_loss_turn": 240,
        "term_alive": False,
        "alive_t50": True,
        "alive_t100": True,
        "alive_t150": True,
        "alive_t200": True,
        "t200_sci": 300.0,
        "apollo_done_turn": 235,
        "ss_parts_picked": 4,
        "ss_parts_added": 0,
        "bankrupt_turns": 10,
        "official_win": False,
        "non_time_win": False,
    }
    cautious_survivor = {
        "end_turn": 330,
        "cap_lost": False,
        "term_alive": True,
        "alive_t50": True,
        "alive_t100": True,
        "alive_t150": True,
        "alive_t200": True,
        "t200_sci": 220.0,
        "apollo_done_turn": 280,
        "ss_parts_picked": 2,
        "ss_parts_added": 2,
        "bankrupt_turns": 20,
        "official_win": False,
        "non_time_win": False,
    }
    # Under R5, survivor cleanly dominates greedy capital-loss suicide by a wide margin
    r_suic = worker.compute_deity_v4_monotone_episode_reward({**greedy_suicide, "reward_v5_surv": True})
    r_surv = worker.compute_deity_v4_monotone_episode_reward({**cautious_survivor, "reward_v5_surv": True})
    assert r_surv > r_suic + 0.40, f"Expected survivor ({r_surv:.3f}) >> suicide ({r_suic:.3f})"

    # Under R5, ss_parts_picked alone gives 0 bonus; ss_parts_added gives real bonus
    base_s = {**cautious_survivor, "ss_parts_picked": 5, "ss_parts_added": 0, "reward_v5_surv": True}
    add_s = {**cautious_survivor, "ss_parts_picked": 5, "ss_parts_added": 3, "reward_v5_surv": True}
    assert worker.compute_deity_v4_monotone_episode_reward(add_s) > worker.compute_deity_v4_monotone_episode_reward(base_s) + 0.10

    # Under R5, 97 vs 108 bankrupt turns retains continuous slope
    b97 = {**cautious_survivor, "bankrupt_turns": 97, "reward_v5_surv": True}
    b108 = {**cautious_survivor, "bankrupt_turns": 108, "reward_v5_surv": True}
    assert worker.compute_deity_v4_monotone_episode_reward(b97) > worker.compute_deity_v4_monotone_episode_reward(b108) + 0.02


def test_king_push_pinned_ent_coef_override_and_interleaved_seed_jobs(tmp_path: Path) -> None:
    import fc_online_actor_worker as worker

    sched = online_rl.CurriculumScheduler(initial_stage="king_push")
    mix = sched.update(prince_wr=0.42, king_wr=0.05, emperor_wr=0.0, iteration=2)
    assert mix.stage == "king_push"
    assert mix.difficulty_weights["king"] == pytest.approx(0.55)
    assert mix.difficulty_weights["emperor"] == pytest.approx(0.20)

    cmd = online_rl.build_gpu_learner_command(
        init_cvfc=tmp_path / "init.cvfc",
        anchor_cvfc=tmp_path / "anc.cvfc",
        rl_batch=str(tmp_path / "b.npz"),
        out_cvfc=tmp_path / "out.cvfc",
        metrics_json=tmp_path / "m.json",
        ent_coef=0.0008,
    )
    assert cmd[cmd.index("--ent-coef") + 1] == "0.0008"

    jobs = worker.build_jobs_from_mix_spec(
        json.loads(mix.to_mix_spec_json()),
        total_games=48,
        group_k=4,
        seed_start=2100001,
    )
    first_3_diffs = {jobs[0]["difficulty"], jobs[4]["difficulty"], jobs[8]["difficulty"]}
    assert "king" in first_3_diffs and "emperor" in first_3_diffs and "prince" in first_3_diffs


# ============================================================================
# 5. R6 Event-Timed Defense, Win-Dominant Discounted Returns, Causal Siege
#    Retention, Episode-Boundary Merge & Signal-Health Telemetry
# ============================================================================


def test_r6_event_timed_capital_and_city_loss_conserves_total_reward() -> None:
    import fc_online_actor_worker as worker

    g = {
        "end_turn": 280,
        "cap_lost": True,
        "cap_loss_turn": 110,
        "term_alive": True,
        "alive_t50": True,
        "alive_t100": True,
        "alive_t150": True,
        "alive_t200": True,
        "t200_sci": 180.0,
        "cities_lost": 2,  # 1 capital + 1 non-capital city
        "bankrupt_turns": 5,
        "official_win": False,
        "non_time_win": False,
        "reward_v6_event": True,
    }
    comps = worker.compute_deity_v4_monotone_episode_reward_components(g)
    r_tot = comps["total"]
    assert comps["cap_loss_event"] == pytest.approx(-0.36, abs=1e-9)

    turns = [0, 50, 90, 110, 140, 200, 280]
    seat_rows = {
        0: {"cities": 1, "population": 1, "science": 4, "production": 4, "techs": 1, "workers": 0, "military_might": 10, "alive": 1, "gold": 20, "gpt": 2, "happiness": 9},
        50: {"cities": 3, "population": 12, "science": 20, "production": 25, "techs": 8, "workers": 2, "military_might": 40, "alive": 1, "gold": 100, "gpt": 5, "happiness": 6},
        90: {"cities": 4, "population": 25, "science": 45, "production": 45, "techs": 16, "workers": 3, "military_might": 60, "alive": 1, "gold": 120, "gpt": 6, "happiness": 4},
        110: {"cities": 3, "population": 18, "science": 30, "production": 30, "techs": 18, "workers": 2, "military_might": 30, "alive": 1, "gold": 80, "gpt": 2, "happiness": 3},
        140: {"cities": 2, "population": 12, "science": 25, "production": 22, "techs": 21, "workers": 1, "military_might": 20, "alive": 1, "gold": 60, "gpt": 1, "happiness": 2},
        200: {"cities": 2, "population": 15, "science": 40, "production": 25, "techs": 28, "workers": 1, "military_might": 25, "alive": 1, "gold": 60, "gpt": 1, "happiness": 2},
        280: {"cities": 2, "population": 16, "science": 45, "production": 28, "techs": 34, "workers": 1, "military_might": 25, "alive": 1, "gold": 60, "gpt": 1, "happiness": 2},
    }
    diag: Dict[str, Any] = {}
    turn_r = worker.compute_causal_deity_v4_turn_rewards(
        turns,
        r_tot,
        seat_rows=seat_rows,
        cap_loss_turn=110,
        reward_v6_event=True,
        diag_out=diag,
    )
    # 1. Exact total episode reward conservation (zero double-counting!)
    assert sum(turn_r.values()) == pytest.approx(r_tot, abs=1e-9)
    # 2. Capital-loss -0.36 penalty lands ON T110 (exact capture turn), NOT dumped onto T280!
    assert turn_r[110] <= -0.35, f"Expected -0.36 cap-loss penalty on T110, got {turn_r[110]}"
    assert turn_r[280] > -0.15, f"Capital-loss penalty leaked onto end_turn T280: {turn_r[280]}"
    # 3. Non-capital city loss on T140 receives immediate -0.04 penalty
    assert turn_r[140] <= -0.039, f"Expected -0.04 city-drop penalty on T140, got {turn_r[140]}"
    assert diag["cap_loss_pen_turn"] == 110
    assert diag["cap_loss_on_capture_turn"] is True

    # 4. Nearest-turn fallback when cap_loss_turn is between recorded turns
    diag_fb: Dict[str, Any] = {}
    turn_r_fb = worker.compute_causal_deity_v4_turn_rewards(
        turns,
        r_tot,
        seat_rows=seat_rows,
        cap_loss_turn=112,
        reward_v6_event=True,
        diag_out=diag_fb,
    )
    assert sum(turn_r_fb.values()) == pytest.approx(r_tot, abs=1e-9)
    assert diag_fb["cap_loss_pen_turn"] == 110
    assert turn_r_fb[110] <= -0.35


def test_r6_no_zombie_survival_milestones_gates_on_capital_intact() -> None:
    import fc_online_actor_worker as worker

    # Lost capital at T85, stayed alive in a 2nd city through T260 with high T200 sci
    zombie_alive = {
        "end_turn": 260,
        "cap_lost": True,
        "cap_loss_turn": 85,
        "term_alive": True,
        "alive_t50": True,
        "alive_t100": True,
        "alive_t150": True,
        "alive_t200": True,
        "t200_sci": 280.0,
        "t100_cities": 4,
        "t100_mil": 11,
        "t100_workers": 3,
        "bankrupt_turns": 0,
        "official_win": False,
        "non_time_win": False,
        "reward_v6_event": True,
    }
    zombie_no_milestones = {
        **zombie_alive,
        "alive_t100": False,
        "alive_t150": False,
        "alive_t200": False,
        "t200_sci": 0.0,
    }
    r_z1 = worker.compute_deity_v4_monotone_episode_reward(zombie_alive)
    r_z2 = worker.compute_deity_v4_monotone_episode_reward(zombie_no_milestones)
    assert r_z1 == pytest.approx(r_z2, abs=1e-9), "Zombie T100/T200 survival milestones must be strictly gated on capital intact"

    # Capital held past T100 (lost at T130) earns T100 milestone, but NOT T200 milestone
    cap_t130_a = {**zombie_alive, "cap_loss_turn": 130}
    cap_t130_no_t200 = {**zombie_alive, "cap_loss_turn": 130, "alive_t150": False, "alive_t200": False, "t200_sci": 0.0}
    r_130_a = worker.compute_deity_v4_monotone_episode_reward(cap_t130_a)
    r_130_b = worker.compute_deity_v4_monotone_episode_reward(cap_t130_no_t200)
    assert r_130_a == pytest.approx(r_130_b, abs=1e-9)
    assert r_130_a > r_z1 + 0.05


def test_r6_win_dominates_shaping_raw_and_discounted_g0() -> None:
    import fc_online_actor_worker as worker

    # Worst-case 300-science, 6-SS-part, 3-captured-city, 0-bankrupt T330 surviving loser
    max_loser = {
        "end_turn": 330,
        "cap_lost": False,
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
        "apollo_done_turn": 220,
        "ss_parts_added": 6,
        "bankrupt_turns": 0,
        "unhappy_turns": 0,
        "official_win": False,
        "non_time_win": False,
        "reward_v6_event": True,
    }
    slow_nt_winner = {
        "end_turn": 330,
        "cap_lost": False,
        "term_alive": True,
        "alive_t50": True,
        "alive_t100": True,
        "alive_t150": True,
        "alive_t200": True,
        "t200_sci": 80.0,
        "bankrupt_turns": 40,
        "official_win": True,
        "non_time_win": True,
        "reward_v6_event": True,
    }
    time_winner = {
        **slow_nt_winner,
        "non_time_win": False,
        "official_win": True,
    }
    fast_max_winner = {
        **max_loser,
        "end_turn": 160,
        "official_win": True,
        "non_time_win": True,
    }

    c_lose = worker.compute_deity_v4_monotone_episode_reward_components(max_loser)
    c_nt = worker.compute_deity_v4_monotone_episode_reward_components(slow_nt_winner)
    c_time = worker.compute_deity_v4_monotone_episode_reward_components(time_winner)
    c_fast = worker.compute_deity_v4_monotone_episode_reward_components(fast_max_winner)

    assert c_lose["shaping_total"] <= 1.0, f"Max non-winning shaping exceeded 1.0: {c_lose['shaping_total']}"
    assert c_nt["win_bonus"] >= 2.2, f"Non-time win bonus < 2.2: {c_nt['win_bonus']}"
    assert c_nt["win_bonus"] >= 2.0 * c_lose["shaping_total"], "Non-time win bonus must be >= 2x max shaping"
    assert c_time["win_bonus"] >= 1.6, f"TIME win bonus < 1.6: {c_time['win_bonus']}"
    assert c_time["total"] > c_lose["total"] + 0.8
    assert c_fast["total"] < online_rl.DEFAULT_RL_V_WIN_MAX, "Max R6 reward must stay below HL-Gauss v_win_max=3.3"

    # Verify ACTUAL DISCOUNTED RETURN G_0 = sum(gamma^t * r_t) at gamma=0.9985 across 330 turns!
    turns_330 = list(range(331))
    dense_loser_rows = {
        t: {
            "cities": min(8, 1 + t // 25),
            "population": min(180, 1 + t // 2),
            "science": min(600, 4 + 2 * t),
            "production": min(300, 4 + t),
            "techs": min(80, 1 + t // 4),
            "workers": min(6, t // 20),
            "military_might": min(400, 10 + t),
            "alive": 1,
            "gold": 500,
            "gpt": 40,
            "happiness": 15,
        }
        for t in turns_330
    }
    modest_winner_rows = {
        t: {
            "cities": min(4, 1 + t // 60),
            "population": min(60, 1 + t // 5),
            "science": min(150, 4 + t // 2),
            "production": min(90, 4 + t // 4),
            "techs": min(55, 1 + t // 6),
            "workers": min(3, t // 40),
            "military_might": min(120, 10 + t // 3),
            "alive": 1,
            "gold": 50,
            "gpt": 2,
            "happiness": 2,
        }
        for t in turns_330
    }
    gamma = worker.DEFAULT_GAMMA_TURN
    tr_lose = worker.compute_causal_deity_v4_turn_rewards(
        turns_330, c_lose["total"], seat_rows=dense_loser_rows, reward_v6_event=True, gamma_turn=gamma
    )
    tr_nt = worker.compute_causal_deity_v4_turn_rewards(
        turns_330, c_nt["total"], seat_rows=modest_winner_rows, reward_v6_event=True, gamma_turn=gamma
    )
    tr_time = worker.compute_causal_deity_v4_turn_rewards(
        turns_330, c_time["total"], seat_rows=modest_winner_rows, reward_v6_event=True, gamma_turn=gamma
    )
    g0_lose = float(worker.compute_discounted_turn_returns(np.array([tr_lose[t] for t in turns_330]), gamma=gamma)[0])
    g0_nt = float(worker.compute_discounted_turn_returns(np.array([tr_nt[t] for t in turns_330]), gamma=gamma)[0])
    g0_time = float(worker.compute_discounted_turn_returns(np.array([tr_time[t] for t in turns_330]), gamma=gamma)[0])

    assert g0_nt >= 1.5 * g0_lose, f"Discounted G_0 non-time win ({g0_nt:.4f}) must be >= 1.5x max loser ({g0_lose:.4f})"
    assert g0_time > g0_lose, f"Discounted G_0 TIME win ({g0_time:.4f}) must strictly dominate max loser ({g0_lose:.4f})"


def _write_synthetic_fct1(
    path: Path,
    epochs: list[Dict[str, Any]],
) -> None:
    """Write a minimal valid legacy-L64 fp16 `.fct1` file for causal sampling unit tests."""
    import fc_build_preserve_bank as pb

    buf = bytearray()
    buf.extend(pb._HDR.pack(pb.FCT1_MAGIC, pb.FCT1_VERSION, pb.D_WORLD_IN, pb.D_CAND_IN, pb.FCT1_DTYPE_FP16, 0))
    l_w = pb.L_WORLD
    rel_bytes = (l_w * l_w + 3) // 4
    for ep in epochs:
        w_epoch = int(ep["w_epoch"])
        turn = int(ep["turn"])
        feat = np.zeros((l_w, pb.D_WORLD_IN), dtype=np.float16)
        type_id = np.zeros((l_w,), dtype=np.uint8)
        mask = np.zeros((l_w,), dtype=np.uint8)
        mask[0] = 1
        type_id[0] = 0
        if ep.get("at_war"):
            feat[0, 15] = np.float16(0.25)  # EF_AT_WAR_COUNT = 1 war
        if ep.get("near_enemy"):
            mask[46] = 1
            type_id[46] = 8  # TOK_ENEMY_UNIT
            feat[46, 2] = np.float16(1.0)       # is_combat
            feat[46, 7] = np.float16(4.0 / 25.0)  # 4 hexes from own city (<= 8)
        n_active = int(np.count_nonzero(mask))
        buf.extend(pb._FTYPE.pack(pb.FCT1_FRAME_WORLD))
        buf.extend(pb._WMETA.pack(w_epoch, turn, 0, 66, 42, 1, n_active, 0, l_w))
        buf.extend(type_id.tobytes())
        buf.extend(mask.tobytes())
        buf.extend(np.zeros((l_w, 2), dtype="<i2").tobytes())
        buf.extend(np.zeros((rel_bytes,), dtype=np.uint8).tobytes())
        buf.extend(feat[mask != 0].astype("<f2").tobytes())
        for sub_id in ep["decisions"]:
            k = 2
            buf.extend(pb._FTYPE.pack(pb.FCT1_FRAME_DECISION))
            buf.extend(pb._DMETA.pack(turn, 0, int(sub_id), 0, 0, k, w_epoch, 5, 5, 0, 0, -0.6931, 0.0))
            buf.extend(np.zeros((pb.D_ACT_IN,), dtype="<f2").tobytes())
            buf.extend(np.zeros((k,), dtype=np.uint8).tobytes())
            buf.extend(np.full((k,), -1, dtype=np.int8).tobytes())
            buf.extend(np.zeros((k, 2), dtype="<i2").tobytes())
            buf.extend(np.zeros((k, pb.D_CAND_IN), dtype="<f2").tobytes())
    path.write_bytes(bytes(buf))


def test_r6_causal_war_retention_and_keep_prob_passthrough(tmp_path: Path) -> None:
    import inspect
    import fc_online_actor_worker as worker

    # Confirm zero outcome-dependent sampling parameter (no future cap_loss_turn in parser!)
    sig = inspect.signature(worker.parse_fct1_with_returns)
    assert "cap_loss_turn" not in sig.parameters

    fct1_p = tmp_path / "causal_war.fct1"
    _write_synthetic_fct1(
        fct1_p,
        [
            {"w_epoch": 1, "turn": 10, "at_war": False, "near_enemy": False, "decisions": [11] * 40 + [2] * 40},
            {"w_epoch": 2, "turn": 80, "at_war": True, "near_enemy": False, "decisions": [11] * 40 + [2] * 40 + [1] * 5 + [4] * 5},
            {"w_epoch": 3, "turn": 90, "at_war": False, "near_enemy": True, "decisions": [11] * 30 + [9] * 30},
        ],
    )
    g_map = {10: 0.1, 80: 0.2, 90: 0.3}

    # 1. Under v26_space_conv_r6 defaults (unit_keep=1.0, micro_keep=0.25, siege_keep_all=True):
    u_r6, m_r6 = worker.resolve_keep_probs("v26_space_conv_r6")
    assert u_r6 == pytest.approx(1.0)
    assert m_r6 == pytest.approx(0.25)
    recs_r6 = worker.parse_fct1_with_returns(
        fct1_p, g_map, seed=1, unit_order_keep_prob=u_r6, micro_keep_prob=m_r6,
        rng=np.random.default_rng(7), siege_keep_all=True,
    )
    sub11_all = [r for r in recs_r6 if r["sub_id"] == 11]
    assert len(sub11_all) == 110, "R6 must retain 100% of unit orders unconditionally"
    war_micro = [r for r in recs_r6 if r["turn"] in (80, 90) and r["sub_id"] in (2, 9)]
    peace_micro = [r for r in recs_r6 if r["turn"] == 10 and r["sub_id"] == 2]
    assert len(war_micro) == 70, "Causal war/threat turns must retain 100% of micro decisions"
    assert len(peace_micro) < 30, "Peaceful turns still subsample micro decisions at 0.25"

    # 2. Even if unit_keep_prob is lowered explicitly, causal war/threat turns retain 100% of sub-11
    recs_low = worker.parse_fct1_with_returns(
        fct1_p, g_map, seed=1, unit_order_keep_prob=0.10, micro_keep_prob=0.10,
        rng=np.random.default_rng(7), siege_keep_all=True,
    )
    war_sub11 = [r for r in recs_low if r["turn"] in (80, 90) and r["sub_id"] == 11]
    peace_sub11 = [r for r in recs_low if r["turn"] == 10 and r["sub_id"] == 11]
    assert len(war_sub11) == 70
    assert len(peace_sub11) < 20

    # 3. CLI & remote command pass-through in fc_online_rl
    ap = online_rl.build_arg_parser()
    args_r6 = ap.parse_args(["plan", "--lineage-id", "r6_test", "--engine-profile", "v26_space_conv_r6"])
    cfg_r6 = online_rl._config_from_args(args_r6)
    assert cfg_r6.unit_keep_prob == pytest.approx(1.0)
    assert cfg_r6.micro_keep_prob == pytest.approx(0.25)

    args_custom = ap.parse_args([
        "plan", "--lineage-id", "r6_custom", "--engine-profile", "v26_space_conv_r6",
        "--unit-keep-prob", "0.75", "--micro-keep-prob", "0.35",
    ])
    cfg_custom = online_rl._config_from_args(args_custom)
    assert cfg_custom.unit_keep_prob == pytest.approx(0.75)
    assert cfg_custom.micro_keep_prob == pytest.approx(0.35)

    cmd_stream = online_rl.build_remote_stream_actor_command(
        worker_script="/tmp/w.py", binary=online_rl.ENGINE_PROFILES["v26_space_conv_r6"]["remote_binary"],
        checkpoint="/tmp/c.cvfc", hot_reload_dir="/tmp/hr", out_dir="/tmp/out", stop_file="/tmp/stop",
        worker_cap=8, mix_spec_json="{}", lineage_id="r6_custom", iteration=1,
        engine_profile="v26_space_conv_r6", unit_keep_prob=0.75, micro_keep_prob=0.35,
    )
    assert "--unit-keep-prob 0.75" in cmd_stream
    assert "--micro-keep-prob 0.35" in cmd_stream
    assert "CIV5_FC_REWARD_V6_EVENT=1" in cmd_stream
    assert "CIV5_FC_SIEGE_KEEP_ALL=1" in cmd_stream


def test_merge_shards_cuts_on_complete_episode_boundaries_no_fake_done(tmp_path: Path) -> None:
    def _write_ep_shard(path: Path, eps: list[tuple[int, int]], dec_start: int) -> None:
        ep_ids, turns, dones, sids = [], [], [], []
        for ep_id, length in eps:
            for t in range(length):
                ep_ids.append(ep_id)
                turns.append(t)
                dones.append(t == length - 1)
                sids.append(11 if t % 2 == 0 else 1)
        n = len(ep_ids)
        np.savez(
            path,
            episode_id=np.array(ep_ids, dtype=np.int64),
            turn=np.array(turns, dtype=np.int16),
            done=np.array(dones, dtype=np.bool_),
            sub_id=np.array(sids, dtype=np.uint8),
            decision_id=np.arange(dec_start, dec_start + n, dtype=np.int64),
        )

    s1 = tmp_path / "s1.npz"
    s2 = tmp_path / "s2.npz"
    _write_ep_shard(s1, [(101, 4), (102, 4)], dec_start=100)
    _write_ep_shard(s2, [(201, 4), (202, 4)], dec_start=200)

    # Cap=10 lands mid-episode in ep 201 -> MUST cut cleanly at episode boundary (8 rows, 2 complete episodes)
    out_cut = tmp_path / "merged_cut.npz"
    meta = online_rl.merge_and_validate_npz_shards([s1, s2], out_cut, max_decisions=10)
    assert meta["n_samples"] == 8
    assert meta["n_episodes"] == 2
    assert meta["decisions_capped_from"] == 16
    assert meta["episode_boundary_cut"] is True
    assert meta["truncated_last_episode"] is False
    assert meta["subsystem_row_share"]["SUB_UNIT_ORDER"] == pytest.approx(0.5)
    assert meta["subsystem_row_share"]["SUB_CITY_PRODUCTION"] == pytest.approx(0.5)
    with np.load(out_cut, allow_pickle=False) as z:
        assert z["episode_id"].tolist() == [101, 101, 101, 101, 102, 102, 102, 102]
        assert z["done"].tolist() == [False, False, False, True, False, False, False, True]

    # Single episode alone exceeds cap=3 -> MUST keep complete 6-row episode without forging done[2]=True!
    s_big = tmp_path / "s_big.npz"
    _write_ep_shard(s_big, [(901, 6), (902, 6)], dec_start=900)
    out_big = tmp_path / "merged_big.npz"
    meta_big = online_rl.merge_and_validate_npz_shards([s_big], out_big, max_decisions=3)
    assert meta_big["n_samples"] == 6
    assert meta_big["n_episodes"] == 1
    assert meta_big["single_episode_exceeded_cap"] is True
    assert meta_big["truncated_last_episode"] is False
    with np.load(out_big, allow_pickle=False) as z:
        assert z["done"].tolist() == [False, False, False, False, False, True]


def test_v26_space_conv_r6_profile_registration_and_signal_health_telemetry(tmp_path: Path) -> None:
    import fc_online_actor_worker as worker

    assert "v26_space_conv_r6" in worker.VALID_ENGINE_PROFILES
    assert "v26_space_conv_r6" in online_rl.VALID_ENGINE_PROFILES
    base_8 = worker.ENGINE_PROFILES["v26_space_conv"]["env"]
    r6_w_env = worker.ENGINE_PROFILES["v26_space_conv_r6"]["env"]
    r6_c_env = online_rl.ENGINE_PROFILES["v26_space_conv_r6"]["env"]
    for k, v in base_8.items():
        assert r6_w_env[k] == v
        assert r6_c_env[k] == v
    for req_flag in ("CIV5_FC_REWARD_V5_SURV", "CIV5_FC_REWARD_V6_EVENT", "CIV5_FC_SIEGE_KEEP_ALL"):
        assert r6_w_env[req_flag] == "1"
        assert r6_c_env[req_flag] == "1"

    built_env = worker.build_engine_env("v26_space_conv_r6", include_mimalloc=False)
    for k, v in r6_w_env.items():
        assert built_env[k] == v

    fake_bin = tmp_path / "civ5-headless-fc-pure-v26_varlen-avx2"
    fake_bin.write_bytes(b"ELF_FAKE")
    resolved = online_rl.resolve_local_binary_path(str(fake_bin), "v26_space_conv_r6", required=True)
    assert resolved == fake_bin

    # Signal-health telemetry & stale_dropped_by_turn pooling
    games = [
        {
            "rc": 0, "difficulty": "king", "map": "Pangaea.lua", "official_win": True, "end_turn": 270,
            "cap_lost": False, "cap_loss_on_capture_turn": None,
            "reward_components": {"win_bonus": 2.28, "shaping_total": 0.60, "cap_loss_event": 0.0, "space_shaping": 0.20},
            "sub_counts": {"SUB_UNIT_ORDER": 60, "SUB_CITY_PRODUCTION": 30, "SUB_RESEARCH": 10},
        },
        {
            "rc": 0, "difficulty": "king", "map": "Continents.lua", "official_win": False, "end_turn": 190,
            "cap_lost": True, "cap_loss_on_capture_turn": True,
            "reward_components": {"win_bonus": 0.0, "shaping_total": 0.30, "cap_loss_event": -0.36, "space_shaping": 0.0},
            "sub_counts": {"SUB_UNIT_ORDER": 40, "SUB_CITY_PRODUCTION": 10},
        },
    ]
    tel = worker.aggregate_telemetry(games, rl_batch_path="b.npz", decisions=150, engine_profile="v26_space_conv_r6")
    assert tel["games_by_turn"] == {"t_lt_150": 0, "t_150_249": 1, "t_ge_250": 1}
    assert tel["subsystem_row_share"]["SUB_UNIT_ORDER"] == pytest.approx(100 / 150, abs=1e-5)
    assert tel["reward_component_means"]["win_bonus"] == pytest.approx(1.14, abs=1e-5)
    assert tel["reward_component_means"]["cap_loss_event"] == pytest.approx(-0.18, abs=1e-5)
    assert tel["cap_loss_on_capture_turn_frac"] == pytest.approx(1.0)

    stale_b = {"t_lt_150": 0, "t_150_249": 0, "t_ge_250": 0}
    online_rl._accumulate_stale_by_turn(stale_b, tel)
    online_rl._accumulate_stale_by_turn(stale_b, {"mean_end_turn": 120.0, "games_completed": 3})
    assert stale_b == {"t_lt_150": 3, "t_150_249": 1, "t_ge_250": 1}

    pooled = online_rl._pool_signal_health_telemetry([tel])
    assert pooled["subsystem_row_share"]["SUB_UNIT_ORDER"] == pytest.approx(100 / 150, abs=1e-5)
    assert pooled["reward_component_means"]["win_bonus"] == pytest.approx(1.14, abs=1e-5)
    assert pooled["cap_loss_on_capture_turn_frac"] == pytest.approx(1.0)


# ============================================================================
# Autonomous-Lab Improvements:
# 1. A100 Startup Stockout Fallback (civ5-rl-learner -> civ5-rl-gpu-v2 -> burst_l4)
# 2. Live Per-Batch Signal-Health Guard Quarantine (manifest.json + telemetry.jsonl)
# 3. Per-Subsystem Learning Health + Pure-Victory Episode-Level Brier Telemetry
# ============================================================================

def test_a100_startup_stockout_falls_back_to_l4_v2_then_burst_l4(tmp_path: Path) -> None:
    """Spot A100 stockout must try warm L4 `civ5-rl-gpu-v2` first, then multi-zone `burst_l4`."""
    claims_dir = tmp_path / "claims"
    claims_dir.mkdir(parents=True, exist_ok=True)
    a100 = online_rl.DEFAULT_GPU_VMS["civ5-rl-learner"]

    # Case 1: A100 stocked out, warm L4 `civ5-rl-gpu-v2` starts cleanly
    attempts_1: list[str] = []
    burst_calls_1: list[str] = []

    def _start_v2_ok(vm: online_rl.VMNode):
        attempts_1.append(vm.name)
        if vm.name == "civ5-rl-learner":
            return False, "", "ZONE_RESOURCE_POOL_EXHAUSTED"
        if vm.name == "civ5-rl-gpu-v2":
            return True, "10.128.0.22", ""
        return False, "", "unexpected"

    def _burst_unused(name: str):
        burst_calls_1.append(name)
        return False, None, "", "should_not_be_called"

    fleet1 = online_rl.SpotFleetManager(
        owner="online_rl:a100_fb_case1",
        claims_dir=claims_dir,
        vm_start_fn=_start_v2_ok,
        vm_stop_fn=lambda _vm: True,
        burst_l4_create_fn=_burst_unused,
    )
    gpu1 = fleet1.acquire_and_start_gpu(a100, note="case1")
    assert gpu1 is not None
    assert gpu1["name"] == "civ5-rl-gpu-v2"
    assert gpu1["ip"] == "10.128.0.22"
    assert gpu1["is_burst"] is False
    assert gpu1["fallback_from"] == "civ5-rl-learner"
    assert attempts_1 == ["civ5-rl-learner", "civ5-rl-gpu-v2"]
    assert burst_calls_1 == []
    active_claims_1 = online_rl.fc_lab_coord.list_active_claims(claims_dir)
    assert "civ5-rl-learner" not in active_claims_1
    assert "civ5-rl-gpu-v2" in active_claims_1
    fleet1.stop_and_release_all()

    # Case 2: BOTH A100 and `civ5-rl-gpu-v2` stocked out -> falls back to multi-zone `burst_l4`
    attempts_2: list[str] = []
    burst_calls_2: list[str] = []

    def _start_all_stockout(vm: online_rl.VMNode):
        attempts_2.append(vm.name)
        return False, "", "ZONE_RESOURCE_POOL_EXHAUSTED"

    def _burst_ok(name: str):
        burst_calls_2.append(name)
        b_node = online_rl.VMNode(
            name=name,
            zone="us-east4-a",
            vcpus=12,
            threads_per_core=2,
            hourly_usd=0.38,
            kind="gpu",
            machine_type="g2-standard-12",
            is_burst=True,
        )
        return True, b_node, "10.150.0.44", ""

    fleet2 = online_rl.SpotFleetManager(
        owner="online_rl:a100_fb_case2",
        claims_dir=claims_dir,
        vm_start_fn=_start_all_stockout,
        vm_stop_fn=lambda _vm: True,
        burst_l4_create_fn=_burst_ok,
    )
    gpu2 = fleet2.acquire_and_start_gpu(a100, note="case2")
    assert gpu2 is not None
    assert gpu2["is_burst"] is True
    assert gpu2["zone"] == "us-east4-a"
    assert gpu2["ip"] == "10.150.0.44"
    assert gpu2["fallback_from"] == "civ5-rl-learner"
    assert attempts_2 == ["civ5-rl-learner", "civ5-rl-gpu-v2"]
    assert len(burst_calls_2) == 1 and gpu2["name"] == burst_calls_2[0]
    assert gpu2["name"] in fleet2.burst_nodes
    active_claims_2 = online_rl.fc_lab_coord.list_active_claims(claims_dir)
    assert "civ5-rl-learner" not in active_claims_2
    assert "civ5-rl-gpu-v2" not in active_claims_2
    assert gpu2["name"] in active_claims_2


@pytest.mark.parametrize(
    "case_name,bad_extra,expected_reason",
    [
        (
            "false_terminal_flags",
            {
                "false_terminal_flags": 2,
                "subsystem_row_share": {"SUB_UNIT_ORDER": 0.45, "SUB_CITY_PRODUCTION": 0.20},
                "cap_loss_on_capture_turn_frac": 1.0,
            },
            "false_terminal_flags",
        ),
        (
            "unit_order_collapse",
            {
                "false_terminal_flags": 0,
                "subsystem_row_share": {"SUB_UNIT_ORDER": 0.09, "SUB_CITY_PRODUCTION": 0.50},
                "cap_loss_on_capture_turn_frac": 1.0,
            },
            "unit_order_row_share",
        ),
        (
            "r6_cap_loss_delayed",
            {
                "false_terminal_flags": 0,
                "subsystem_row_share": {"SUB_UNIT_ORDER": 0.42, "SUB_CITY_PRODUCTION": 0.18},
                "cap_loss_on_capture_turn_frac": 0.60,
            },
            "cap_loss_on_capture_turn_frac",
        ),
    ],
)
def test_live_signal_health_guard_quarantines_corrupted_batch_before_train(
    tmp_path: Path,
    case_name: str,
    bad_extra: Dict[str, Any],
    expected_reason: str,
) -> None:
    """Live Signal-Health Guard must quarantine bad batches before `_default_train_step` and log to manifest + telemetry.jsonl."""
    work_dir = tmp_path / f"run_{case_name}"
    init_cvfc = tmp_path / f"pi_0000_{case_name}.cvfc"
    init_cvfc.write_bytes(b"CVFC" + b"\x00" * 2048)

    cfg = online_rl.OnlineRLConfig(
        lineage_id=f"guard_{case_name}",
        work_dir=work_dir,
        claims_dir=tmp_path / "claims",
        queue_path=tmp_path / "queue.json",
        ledger_path=tmp_path / "ledger.jsonl",
        init_cvfc=str(init_cvfc),
        engine_profile="v26_space_conv_r6",
        cpu_vms="0",
        gpu_vm="none",
        min_decisions_per_update=100,
        max_iterations=3,
        dry_run=False,
    )

    train_calls = {"n": 0}

    def _collect_bad(_iter: int, _cvfc: Path, _mix: Any) -> online_rl.OnlineTelemetry:
        return online_rl.OnlineTelemetry(
            decisions=500,
            games_completed=12,
            cp_leak=0,
            extra=dict(bad_extra),
        )

    def _train_must_not_run(iteration, ic, ac, oc, tel, c):
        train_calls["n"] += 1
        return oc, tel

    lineage = online_rl.OnlineRLLineage(
        cfg,
        collect_batch_fn=_collect_bad,
        train_step_fn=_train_must_not_run,
        enable_remote_staging=False,
    )
    res = lineage.run()

    assert train_calls["n"] == 0, "Quarantined batch must NEVER reach the GPU trainer!"
    assert res["status"] == "QUARANTINED_SIGNAL_HEALTH"
    assert expected_reason in res["halt_reason"]

    manifest = json.loads((work_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "QUARANTINED_SIGNAL_HEALTH"
    assert manifest["signal_health_quarantine"] is not None
    assert "[online_rl] QUARANTINED by live Signal-Health Guard" in manifest["signal_health_quarantine"]["message"]
    assert any(expected_reason in r for r in manifest["signal_health_quarantine"]["reasons"])

    tel_lines = [
        json.loads(line)
        for line in (work_dir / "telemetry.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(tel_lines) == 1
    assert "[online_rl] QUARANTINED by live Signal-Health Guard" in tel_lines[0]["message"]
    assert tel_lines[0]["quarantined"] is True

    # Also verify a healthy live batch passes straight through to training!
    work_ok = tmp_path / f"run_ok_{case_name}"
    cfg_ok = online_rl.OnlineRLConfig(
        lineage_id=f"guard_ok_{case_name}",
        work_dir=work_ok,
        claims_dir=tmp_path / "claims",
        queue_path=tmp_path / "queue.json",
        ledger_path=tmp_path / "ledger.jsonl",
        init_cvfc=str(init_cvfc),
        engine_profile="v26_space_conv_r6",
        cpu_vms="0",
        gpu_vm="none",
        min_decisions_per_update=100,
        max_iterations=1,
        dry_run=False,
    )
    ok_train_calls = {"n": 0}

    def _collect_ok(_iter: int, _cvfc: Path, _mix: Any) -> online_rl.OnlineTelemetry:
        return online_rl.OnlineTelemetry(
            decisions=500,
            games_completed=12,
            cp_leak=0,
            extra={
                "false_terminal_flags": 0,
                "subsystem_row_share": {"SUB_UNIT_ORDER": 0.44, "SUB_CITY_PRODUCTION": 0.22},
                "cap_loss_on_capture_turn_frac": 1.0,
            },
        )

    def _train_ok(iteration, ic, ac, oc, tel, c):
        ok_train_calls["n"] += 1
        oc.parent.mkdir(parents=True, exist_ok=True)
        oc.write_bytes(b"CVFC_UPDATED" + b"\x01" * 2048)
        # A live candidate cannot advance without all three replay diagnostics.
        tel.extra["train_metrics"] = {
            "step0_approx_kl": .001, "step0_bptt_approx_kl": .002, "mean_ema_kl": .003,
        }
        return oc, tel

    lineage_ok = online_rl.OnlineRLLineage(
        cfg_ok,
        collect_batch_fn=_collect_ok,
        train_step_fn=_train_ok,
        enable_remote_staging=False,
    )
    res_ok = lineage_ok.run()
    assert ok_train_calls["n"] == 1
    assert res_ok["status"] == "completed"


def test_episode_win_calibration_and_per_subsystem_policy_health_helpers(tmp_path: Path) -> None:
    """Verify episode-equal win Brier/AUROC/sep, per-subsystem flip-rate/entropy, and per-head grad norms."""
    # 1. Episode-level win calibration MUST weight every episode equally (long 330-row loser != 330 short games!)
    # Ep 1 (330 rows, loss=0.0, pred=0.10) vs Ep 2 (10 rows, win=1.0, pred=0.80) vs Ep 3 (10 rows, win=1.0, pred=0.90)
    win_probs = np.concatenate([np.full(330, 0.10), np.full(10, 0.80), np.full(10, 0.90)])
    win_labels = np.concatenate([np.zeros(330), np.ones(10), np.ones(10)])
    ep_ids = np.concatenate([np.full(330, 101), np.full(10, 102), np.full(10, 103)])

    row_brier = float(np.mean((win_probs - win_labels) ** 2))
    ep_cal = bnw_rl.compute_episode_win_calibration(win_probs, win_labels, ep_ids)

    expected_ep_brier = ((0.10 - 0.0) ** 2 + (0.80 - 1.0) ** 2 + (0.90 - 1.0) ** 2) / 3.0
    assert ep_cal["val_win_ep_n"] == 3
    assert ep_cal["val_win_ep_pos"] == 2
    assert ep_cal["val_win_ep_neg"] == 1
    assert ep_cal["val_win_brier_episode"] == pytest.approx(expected_ep_brier, abs=1e-5)
    assert abs(ep_cal["val_win_brier_episode"] - row_brier) > 0.005  # strictly distinct from row-weighted Brier!
    assert ep_cal["val_win_auroc_episode"] == pytest.approx(1.0, abs=1e-5)
    assert ep_cal["val_win_auc_or_sep"] == pytest.approx(1.0, abs=1e-5)
    assert ep_cal["val_win_sep_episode"] == pytest.approx(0.75, abs=1e-5)

    # 2. Per-subsystem effective sample count, mean policy entropy, and parent_vs_child_flip_rate_by_sub
    # Sub 11 (unit_orders): 4 rows -> 3 have >=2 legal cands, 1 has single legal cand; 2 of 4 flip argmax (0.50)
    # Sub 1  (city_prod):   2 rows -> both have 2 legal cands; 0 flip (0.00); uniform logits -> ln(2) entropy
    logits_old = np.array(
        [
            [2.0, 0.0, 0.0],  # sub 11, argmax=0 -> new argmax=1 (FLIP)
            [2.0, 0.0, 0.0],  # sub 11, argmax=0 -> new argmax=0 (NO FLIP)
            [0.0, 2.0, 9.9],  # sub 11, cand 2 masked! old argmax=1 -> new argmax=0 (FLIP)
            [1.0, 9.9, 9.9],  # sub 11, ONLY 1 legal cand (cand 0) -> effective=0, cannot flip
            [1.0, 0.0, 0.0],  # sub 1, argmax=0 -> new argmax=0 (NO FLIP)
            [0.0, 1.0, 0.0],  # sub 1, argmax=1 -> new argmax=1 (NO FLIP)
        ],
        dtype=np.float32,
    )
    logits_new = np.array(
        [
            [0.0, 2.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.0, 0.0, 9.9],
            [1.0, 9.9, 9.9],
            [0.0, 0.0, 9.9],  # uniform over 2 legal cands (tie -> argmax=0, H=ln(2))
            [0.0, 1e-6, 9.9], # near-uniform over 2 legal cands (argmax=1, H~=ln(2))
        ],
        dtype=np.float32,
    )
    cand_mask = np.array(
        [
            [True, True, True],
            [True, True, True],
            [True, True, False],
            [True, False, False],
            [True, True, False],
            [True, True, False],
        ],
        dtype=np.bool_,
    )
    sub_id = np.array([11, 11, 11, 11, 1, 1], dtype=np.int64)
    health = bnw_rl.compute_per_subsystem_policy_health(logits_new, logits_old, cand_mask, sub_id)
    assert health["sample_count_by_sub"] == {1: 2, 11: 4}
    assert health["effective_sample_count_by_sub"] == {1: 2, 11: 3}
    assert health["parent_vs_child_flip_rate_by_sub"][11] == pytest.approx(0.5, abs=1e-5)
    assert health["parent_vs_child_flip_rate_by_sub"][1] == pytest.approx(0.0, abs=1e-5)
    assert health["mean_entropy_by_sub"][1] == pytest.approx(math.log(2.0), abs=1e-4)
    assert health["mean_entropy_by_sub"][11] > 0.0

    # 3. End-to-end presence in `bnw_rl.main(["train", ...])` JSON summary + per-head grad norms
    torch.manual_seed(7)
    model = bm.PureCivFormer(world_layers=1, action_layers=1, n_plans=bm.N_PLANS)
    init_cvfc = tmp_path / "pi_diag_0.cvfc"
    bm.export_cvfc_binary(model, init_cvfc)
    batch_path = _make_tiny_varlen_batch(tmp_path, model, n_seeds=20, turns_per_ep=10, turn_gap=False)
    out_cvfc = tmp_path / "pi_diag_1.cvfc"
    metrics_p = tmp_path / "diag_metrics.json"
    rc = bnw_rl.main(
        [
            "train",
            "--init-cvfc", str(init_cvfc),
            "--rl-batch", str(batch_path),
            "--crn-grpo",
            "--epochs", "1",
            "--minibatch-size", "16",
            "--val-frac", "0.25",
            "--out-cvfc", str(out_cvfc),
            "--metrics-json", str(metrics_p),
        ]
    )
    assert rc == 0
    rep = json.loads(metrics_p.read_text(encoding="utf-8"))
    assert rep["val_win_brier_episode"] is not None
    assert rep["val_win_auc_or_sep"] is not None
    assert isinstance(rep["parent_vs_child_flip_rate_by_sub"], dict) and len(rep["parent_vs_child_flip_rate_by_sub"]) > 0
    assert isinstance(rep["val_sub_effective_sample_count"], dict) and len(rep["val_sub_effective_sample_count"]) > 0
    assert isinstance(rep["val_sub_mean_entropy"], dict) and len(rep["val_sub_mean_entropy"]) > 0
    assert rep["head_grad_norms"]["action_head"] > 0.0
    assert rep["head_grad_norms"]["critic_head"] > 0.0
    assert isinstance(rep["sub_grad_norm_by_sub"], dict) and len(rep["sub_grad_norm_by_sub"]) > 0


# ============================================================================
# P0 Distributed-Ingestion & Learning-Integrity Hardening Tests
# ============================================================================

def test_streaming_ingestion_2x_peak_byte_and_free_disk_backpressure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """2x peak ingestion stress test: 44 concurrent Spot VMs pushing 220 GiB must stay strictly within
    `max_staging_bytes` (24 GiB) and `min_controller_free_bytes` (40 GiB) with ZERO ENOSPC."""
    import collections
    import errno
    import shlex
    import shutil
    import subprocess
    import threading
    import time

    # 0. CLI & OnlineRLConfig wiring for --max-staging-gb / --min-free-disk-gb
    ap = online_rl.build_arg_parser()
    args_def = ap.parse_args(["plan", "--lineage-id", "bp_def"])
    cfg_def = online_rl._config_from_args(args_def)
    assert cfg_def.max_staging_bytes == online_rl.DEFAULT_MAX_STAGING_BYTES == 24 * 1024**3
    assert cfg_def.min_controller_free_bytes == online_rl.DEFAULT_MIN_CONTROLLER_FREE_BYTES == 40 * 1024**3

    args_custom = ap.parse_args(
        ["plan", "--lineage-id", "bp_custom", "--max-staging-gb", "18.5", "--min-free-disk-gb", "55.0"]
    )
    cfg_custom = online_rl._config_from_args(args_custom)
    assert cfg_custom.max_staging_bytes == int(18.5 * (1024**3))
    assert cfg_custom.min_controller_free_bytes == int(55.0 * (1024**3))

    DiskUsage = collections.namedtuple("DiskUsage", ["total", "used", "free"])
    init_cvfc = tmp_path / "pi_bp_0.cvfc"
    init_cvfc.write_bytes(b"CVFC_BP_V0" + b"\x00" * 1024)
    init_sha = online_rl.sha256_file_full(init_cvfc)
    local_bin = tmp_path / "civ5-headless-fc-pure-v26_varlen-avx2"
    local_bin.write_bytes(b"BIN_BP_TEST")
    bin_sha = online_rl.sha256_file_full(local_bin)

    def _run_44vm_stress(
        case_tag: str,
        *,
        initial_free_gb: float,
        chunk_size_gb: float,
        max_staging_gb: float = 24.0,
        min_free_gb: float = 40.0,
    ) -> Dict[str, Any]:
        work_dir = tmp_path / f"work_{case_tag}"
        remote_root = tmp_path / f"rem_{case_tag}"
        claims_dir = tmp_path / f"claims_{case_tag}"
        vm_names = [f"civ5-rl-train-{i}" for i in range(1, 45)]
        cfg = online_rl.OnlineRLConfig(
            lineage_id=f"stress_{case_tag}",
            actor_mode="stream",
            engine_profile="v26_space_conv_r6",
            binary=str(local_bin),
            init_cvfc=str(init_cvfc),
            cpu_vms=",".join(vm_names),
            gpu_vm="none",
            min_decisions_per_update=2_000_000,
            max_decisions_per_update=2_000_000,
            stream_poll_sec=0.01,
            max_staging_bytes=int(max_staging_gb * (1024**3)),
            min_controller_free_bytes=int(min_free_gb * (1024**3)),
            claims_dir=claims_dir,
            work_dir=work_dir,
            remote_work_root=str(remote_root),
            vgs_every=0,
        )
        fleet = online_rl.SpotFleetManager(owner=f"online_rl:stress_{case_tag}", claims_dir=claims_dir)
        fleet.active_cpu_vms = {
            vn: {"name": vn, "zone": "us-central1-a", "ip": f"10.10.0.{idx + 1}", "worker_cap": 48}
            for idx, vn in enumerate(vm_names)
        }

        ip_to_cdir: Dict[str, Path] = {}
        chunk_bytes = int(round(chunk_size_gb * (1024**3)))
        # Pre-create 1 valid template .npz and hardlink/copy it across all 44 VMs for speed
        tmpl_npz = tmp_path / f"tmpl_{case_tag}.npz"
        np.savez(
            tmpl_npz,
            episode_id=np.array([1, 1, 1, 1], dtype=np.int64),
            turn=np.array([1, 2, 3, 4], dtype=np.int16),
            done=np.array([False, False, False, True], dtype=np.bool_),
            sub_id=np.array([11, 11, 1, 11], dtype=np.uint8),
            decision_id=np.array([1, 2, 3, 4], dtype=np.int64),
        )

        for idx, vn in enumerate(vm_names):
            ip = f"10.10.0.{idx + 1}"
            cdir = remote_root / f"{cfg.lineage_id}_{init_sha[:8]}" / "stream" / vn / "chunks"
            cdir.mkdir(parents=True, exist_ok=True)
            ip_to_cdir[ip] = cdir
            npz_p = cdir / f"chunk_{idx:02d}_000001.npz"
            shutil.copyfile(tmpl_npz, npz_p)
            meta = {
                "vm_name": vn,
                "decisions": 24_000,
                "games_completed": 16,
                "cp_leak": 0,
                "policy_iter": 0,
                "ckpt_sha256": init_sha,
                "engine_sha256": bin_sha,
                "npz_path": str(npz_p),
                "batch_size_mb": float(chunk_size_gb * 1024.0),
                "batch_size_bytes": chunk_bytes,
            }
            (cdir / f"chunk_{idx:02d}_000001.json").write_text(json.dumps(meta), encoding="utf-8")

        sim_lock = threading.Lock()
        sim_state = {
            "total": int(250 * (1024**3)),
            "free": int(initial_free_gb * (1024**3)),
            "npz_pulls": 0,
            "enospc_hits": 0,
        }

        def fake_disk_usage(_path: Any) -> Any:
            with sim_lock:
                free_b = max(0, sim_state["free"])
                tot_b = sim_state["total"]
                return DiskUsage(total=tot_b, used=max(0, tot_b - free_b), free=free_b)

        monkeypatch.setattr(online_rl.shutil, "disk_usage", fake_disk_usage)

        def fake_cmd(cmd: Sequence[str], **kwargs: Any) -> subprocess.CompletedProcess:
            del kwargs
            cl = list(cmd)
            if cl[0] == "scp":
                s_arg, d_arg = cl[-2], cl[-1]
                src_p = Path(s_arg.split(":", 1)[1])
                dst_p = Path(d_arg)
                if src_p.suffix == ".npz":
                    # Small sleep amplifies concurrent race pressure across all 44 threads
                    time.sleep(0.002)
                    with sim_lock:
                        if sim_state["free"] < chunk_bytes:
                            sim_state["enospc_hits"] += 1
                            raise OSError(errno.ENOSPC, "No space left on device")
                        sim_state["free"] -= chunk_bytes
                        sim_state["npz_pulls"] += 1
                dst_p.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src_p, dst_p)
                return subprocess.CompletedProcess(cl, 0, stdout="", stderr="")

            sh_s = cl[-1]
            # Extract VM IP from ssh args (`guido@10.10.0.X`)
            vm_ip = ""
            for tok in cl:
                if "@" in tok and tok.startswith("guido@"):
                    vm_ip = tok.split("@", 1)[1]
                    break
            if "kill -0 " in sh_s and "echo ALIVE" in sh_s:
                return subprocess.CompletedProcess(cl, 0, stdout="ALIVE\n", stderr="")
            if "ls -1 " in sh_s and "chunk_*.json" in sh_s:
                cdir = ip_to_cdir[vm_ip]
                found = sorted(str(p) for p in cdir.glob("chunk_*.json"))
                return subprocess.CompletedProcess(cl, 0, stdout="\n".join(found) + ("\n" if found else ""), stderr="")
            if "rm -f -- " in sh_s:
                for tok in shlex.split(sh_s.split("rm -f -- ", 1)[1]):
                    p = Path(tok)
                    if p.exists():
                        p.unlink()
                return subprocess.CompletedProcess(cl, 0, stdout="", stderr="")
            return subprocess.CompletedProcess(cl, 0, stdout="", stderr="")

        lineage = online_rl.OnlineRLLineage(
            cfg,
            fleet=fleet,
            run_cmd_fn=fake_cmd,
            transfer_cmd_fn=fake_cmd,
            enable_remote_staging=False,
            sleep_fn=lambda _s: None,
        )
        for idx, vn in enumerate(vm_names):
            lineage._streaming_actors[vn] = {
                "vm_name": vn,
                "ip": f"10.10.0.{idx + 1}",
                "pid": 20000 + idx,
                **lineage._stream_vm_paths(vn),
            }
            lineage._vm_pushed_policy[vn] = (0, init_sha)

        tel = lineage._collect_streaming_iteration_batch(
            1, lineage.curriculum.current_mix(), init_cvfc, current_policy_iter=0
        )
        remaining_remote = sum(len(list(cdir.glob("chunk_*.npz"))) for cdir in ip_to_cdir.values())
        return {
            "tel": tel,
            "sim_state": sim_state,
            "remaining_remote": remaining_remote,
        }

    # Case 1: 44 VMs * 5 GiB = 220 GiB (~2x peak) against 24 GiB staging cap (plenty of disk: 180 GiB free)
    r_cap = _run_44vm_stress("byte_cap_220gb", initial_free_gb=180.0, chunk_size_gb=5.0)
    bp_cap = r_cap["tel"].extra["staging_backpressure"]
    assert r_cap["sim_state"]["enospc_hits"] == 0
    assert r_cap["sim_state"]["npz_pulls"] == 4, "4 * 5 GiB = 20 GiB <= 24 GiB cap; 5th chunk (25 GiB) MUST be blocked"
    assert r_cap["remaining_remote"] == 40, "Unpulled chunks must remain safely on remote VMs"
    assert bp_cap["peak_staged_plus_inflight_bytes"] <= 24 * 1024**3
    assert bp_cap["staged_bytes_at_poll_end"] == 20 * 1024**3
    assert bp_cap["staging_byte_cap_hits"] >= 1
    assert bp_cap["free_disk_floor_hits"] == 0

    # Case 2: Controller free disk already below 40 GiB reservation floor (35 GiB free) -> ZERO .npz pulls!
    r_low = _run_44vm_stress("low_disk_35gb", initial_free_gb=35.0, chunk_size_gb=5.0)
    bp_low = r_low["tel"].extra["staging_backpressure"]
    assert r_low["sim_state"]["enospc_hits"] == 0
    assert r_low["sim_state"]["npz_pulls"] == 0, "Free disk < 40 GiB floor MUST pull ZERO .npz chunks"
    assert r_low["remaining_remote"] == 44
    assert bp_low["free_disk_floor_hits"] >= 1
    captured_out = capsys.readouterr().out
    assert "reservation floor 40.00 GiB" in captured_out

    # Case 3: Controller free disk starts at 52 GiB -> at most 2 * 5 GiB = 10 GiB pulled so free stays >= 42 GiB >= 40 GiB!
    r_tight = _run_44vm_stress("tight_disk_52gb", initial_free_gb=52.0, chunk_size_gb=5.0)
    bp_tight = r_tight["tel"].extra["staging_backpressure"]
    assert r_tight["sim_state"]["enospc_hits"] == 0
    assert r_tight["sim_state"]["npz_pulls"] == 2
    assert r_tight["sim_state"]["free"] == 42 * 1024**3 >= 40 * 1024**3
    assert r_tight["remaining_remote"] == 42
    assert bp_tight["free_disk_floor_hits"] >= 1


def test_direct_unit_order_retention_telemetry_and_r6_exact_cap_loss_gate(tmp_path: Path) -> None:
    """Verify direct generated-vs-retained unit-order counters in parse/aggregate/pool AND strict R6 100% cap-loss gate."""
    import fc_learning_integrity_gate as gate
    import fc_online_actor_worker as worker

    # 1. Direct war vs peace retention counters in parse_fct1_with_returns
    fct1_p = tmp_path / "direct_retention.fct1"
    _write_synthetic_fct1(
        fct1_p,
        [
            {"w_epoch": 1, "turn": 10, "at_war": False, "near_enemy": False, "decisions": [11] * 80 + [2] * 20},
            {"w_epoch": 2, "turn": 80, "at_war": True, "near_enemy": False, "decisions": [11] * 60 + [1] * 10},
            {"w_epoch": 3, "turn": 90, "at_war": False, "near_enemy": True, "decisions": [11] * 40 + [9] * 10},
        ],
    )
    ret_stats: Dict[str, Any] = {}
    recs = worker.parse_fct1_with_returns(
        fct1_p,
        {10: 0.1, 80: 0.2, 90: 0.3},
        seed=42,
        unit_order_keep_prob=0.25,
        micro_keep_prob=0.25,
        rng=np.random.default_rng(123),
        siege_keep_all=True,
        retention_stats=ret_stats,
    )
    assert ret_stats["unit_orders_eligible_total"] == 180
    assert ret_stats["unit_orders_war_eligible"] == 100
    assert ret_stats["unit_orders_war_retained"] == 100
    assert ret_stats["unit_order_war_retention_rate"] == pytest.approx(1.0)
    assert ret_stats["unit_orders_peace_eligible"] == 80
    assert 0 < ret_stats["unit_orders_peace_retained"] < 50
    assert ret_stats["unit_order_peace_retention_rate"] == pytest.approx(
        ret_stats["unit_orders_peace_retained"] / 80.0, abs=1e-5
    )
    assert ret_stats["unit_orders_retained_total"] == 100 + ret_stats["unit_orders_peace_retained"]
    assert ret_stats["unit_order_retention_rate"] == pytest.approx(
        ret_stats["unit_orders_retained_total"] / 180.0, abs=1e-5
    )
    assert sum(1 for r in recs if r["sub_id"] == 11) == ret_stats["unit_orders_retained_total"]

    # 2. Aggregation in fc_online_actor_worker and pooling in fc_online_rl
    g1 = {
        "rc": 0,
        "difficulty": "king",
        "map": "Pangaea.lua",
        "official_win": True,
        "end_turn": 260,
        "cap_lost": False,
        "cap_loss_on_capture_turn": None,
        "sub_counts": {"SUB_UNIT_ORDER": ret_stats["unit_orders_retained_total"], "SUB_CITY_PRODUCTION": 40},
        "unit_orders_eligible_total": ret_stats["unit_orders_eligible_total"],
        "unit_orders_retained_total": ret_stats["unit_orders_retained_total"],
        "unit_orders_war_eligible": ret_stats["unit_orders_war_eligible"],
        "unit_orders_war_retained": ret_stats["unit_orders_war_retained"],
        "unit_orders_peace_eligible": ret_stats["unit_orders_peace_eligible"],
        "unit_orders_peace_retained": ret_stats["unit_orders_peace_retained"],
    }
    g2 = {
        "rc": 0,
        "difficulty": "king",
        "map": "Continents.lua",
        "official_win": False,
        "end_turn": 195,
        "cap_lost": True,
        "cap_loss_on_capture_turn": True,
        "sub_counts": {"SUB_UNIT_ORDER": 80, "SUB_CITY_PRODUCTION": 20},
        "unit_orders_eligible_total": 120,
        "unit_orders_retained_total": 80,
        "unit_orders_war_eligible": 60,
        "unit_orders_war_retained": 60,
        "unit_orders_peace_eligible": 60,
        "unit_orders_peace_retained": 20,
    }
    chunk_tel = worker.aggregate_telemetry([g1, g2], rl_batch_path="c.npz", decisions=300, engine_profile="v26_space_conv_r6")
    assert chunk_tel["unit_orders_war_eligible"] == 160
    assert chunk_tel["unit_orders_war_retained"] == 160
    assert chunk_tel["unit_order_war_retention_rate"] == pytest.approx(1.0)
    assert chunk_tel["unit_orders_peace_eligible"] == 140
    assert chunk_tel["unit_order_peace_retention_rate"] == pytest.approx(
        (ret_stats["unit_orders_peace_retained"] + 20) / 140.0, abs=1e-5
    )

    pooled = online_rl._pool_signal_health_telemetry([chunk_tel])
    assert pooled["unit_order_war_retention_rate"] == pytest.approx(1.0)
    assert pooled["unit_order_peace_retention_rate"] == pytest.approx(
        chunk_tel["unit_order_peace_retention_rate"], abs=1e-6
    )
    assert pooled["unit_order_retention_rate"] == pytest.approx(
        chunk_tel["unit_order_retention_rate"], abs=1e-6
    )

    # 3. check_batch_preflight_health: strict 100% R6 capture-turn invariant (0.96 MUST fail!) + direct war retention check
    healthy = {
        "false_terminal_flags": 0,
        "subsystem_row_share": {"SUB_UNIT_ORDER": 0.45, "SUB_CITY_PRODUCTION": 0.25},
        "unit_orders_war_eligible": 160,
        "unit_orders_war_retained": 160,
        "unit_order_war_retention_rate": 1.0,
        "unit_orders_peace_eligible": 140,
        "unit_orders_peace_retained": 35,
        "unit_order_peace_retention_rate": 0.25,
        "cap_loss_on_capture_turn_frac": 1.0,
    }
    ok_res = gate.check_batch_preflight_health(healthy)
    assert ok_res["ok"] is True
    assert ok_res["metrics"]["unit_order_war_retention_rate"] == pytest.approx(1.0)
    assert ok_res["metrics"]["unit_order_peace_retention_rate"] == pytest.approx(0.25)

    # R6 strict 100% capture-turn invariant: 0.96 MUST be rejected under default min_cap_loss_on_capture_turn_frac=1.0!
    bad_cap96 = {**healthy, "cap_loss_on_capture_turn_frac": 0.96}
    res_cap96 = gate.check_batch_preflight_health(bad_cap96)
    assert res_cap96["ok"] is False
    assert any("cap_loss_on_capture_turn_frac" in r and "1.00" in r for r in res_cap96["reasons"])

    # Direct wartime unit-order retention collapse MUST be rejected even when overall unit_order_row_share is high!
    bad_war_ret = {
        **healthy,
        "unit_orders_war_eligible": 100,
        "unit_orders_war_retained": 88,
        "unit_order_war_retention_rate": 0.88,
    }
    res_war = gate.check_batch_preflight_health(bad_war_ret)
    assert res_war["ok"] is False
    assert any("unit_order_war_retention_rate" in r for r in res_war["reasons"])

    # Backward compatibility: legacy summary without unit_orders_war_eligible still passes cleanly
    legacy_ok = {
        "false_terminal_flags": 0,
        "subsystem_row_share": {"SUB_UNIT_ORDER": 0.42, "SUB_CITY_PRODUCTION": 0.25},
        "cap_loss_on_capture_turn_frac": 1.0,
    }
    assert gate.check_batch_preflight_health(legacy_ok)["ok"] is True

    # Live Signal-Health Guard in OnlineRLLineage on v26_space_conv_r6 MUST also reject cap_loss=0.96!
    init_cvfc = tmp_path / "pi_r6_strict.cvfc"
    init_cvfc.write_bytes(b"CVFC" + b"\x00" * 512)
    cfg_r6 = online_rl.OnlineRLConfig(
        lineage_id="r6_strict_cap",
        work_dir=tmp_path / "work_r6_strict",
        claims_dir=tmp_path / "claims_r6_strict",
        queue_path=tmp_path / "queue_r6_strict.json",
        ledger_path=tmp_path / "ledger_r6_strict.jsonl",
        init_cvfc=str(init_cvfc),
        engine_profile="v26_space_conv_r6",
        cpu_vms="0",
        gpu_vm="none",
        dry_run=False,
    )
    lineage_r6 = online_rl.OnlineRLLineage(cfg_r6, enable_remote_staging=False)
    live_health_96 = lineage_r6._check_live_batch_signal_health(
        1,
        online_rl.OnlineTelemetry(decisions=500, games_completed=12, cp_leak=0, extra=bad_cap96),
    )
    assert live_health_96["ok"] is False
    assert any("cap_loss_on_capture_turn_frac" in r for r in live_health_96["reasons"])


# ============================================================================
# 6. P0-1..P0-4 Permanent Regressions: Episode-Level CRN-GRPO, Plan PG Clamp,
#    SUB 12 KL Max, Streaming Rollback Revert, R6 Solvency & Disk Leak Guards
# ============================================================================


def test_crn_grpo_prevents_mixed_turn_zombie_and_opening_inversion() -> None:
    """P0-3: Episode-level CRN-GRPO MUST give negative adv to zombie turns and positive adv to winning openings."""
    from civ_ai.civ5.models.recurrent_plan import compute_plan_pg_loss

    # Same (diff_id=1, seed=9001):
    #   Ep 1 (WIN): 40 decisions across turns 0..320; T0 discounted return = +1.45, late turns = +2.30
    #   Ep 2 (CAP LOSS @ T90, zombie through T260): 120 decisions (3x rows!); T0 return = -0.30,
    #        post-cap-loss zombie turns T100..260 have remaining return = +0.05 (penalty already in past!)
    n_win = 40
    n_lose_pre = 30
    n_lose_zombie = 90
    n_lose = n_lose_pre + n_lose_zombie

    win_turns = torch.linspace(0, 320, n_win).long()
    lose_turns = torch.cat([torch.linspace(0, 89, n_lose_pre).long(), torch.linspace(100, 260, n_lose_zombie).long()])

    win_ret = torch.linspace(1.45, 2.30, n_win)
    lose_ret = torch.cat([torch.full((n_lose_pre,), -0.30), torch.full((n_lose_zombie,), 0.05)])

    # Small zero-mean per-turn GAE noise so outcome credit drives sign
    raw_adv = torch.cat([torch.full((n_win,), 0.15), torch.full((n_lose_pre,), -0.20), torch.full((n_lose_zombie,), 0.02)])
    ret = torch.cat([win_ret, lose_ret])
    diff_id = torch.ones((n_win + n_lose,), dtype=torch.long)
    seed_t = torch.full((n_win + n_lose,), 9001, dtype=torch.long)
    ep_id = torch.cat([torch.full((n_win,), 10, dtype=torch.long), torch.full((n_lose,), 20, dtype=torch.long)])
    turns = torch.cat([win_turns, lose_turns])

    adv, stats = bnw_rl.compute_normalized_advantages(
        raw_adv, ret, diff_id, seed_t, ep_id, crn_grpo=True, turn_t=turns, min_group_episodes=2, crn_grpo_weight=1.0
    )
    assert stats["crn_grpo_multi_ep_groups"] == 1
    win_opening_adv = float(adv[:5].mean().item())
    zombie_adv = float(adv[n_win + n_lose_pre :].mean().item())
    assert win_opening_adv > 0.4, f"Winning opening inverted/crushed: {win_opening_adv}"
    assert zombie_adv < -0.4, f"Post-cap-loss zombie turns received non-negative advantage: {zombie_adv}"

    # Verify episode-uniform weighting (mean_ep = (1.45 - 0.30)/2, NOT decision-count skewed by 3:1 row ratio!)
    adv_zero_gae, _ = bnw_rl.compute_normalized_advantages(
        torch.zeros_like(raw_adv), ret, diff_id, seed_t, ep_id, crn_grpo=True, turn_t=turns, min_group_episodes=2, crn_grpo_weight=1.0
    )
    assert float(adv_zero_gae[0].item()) == pytest.approx(-float(adv_zero_gae[n_win].item()), abs=1e-5)

    # Verify Plan PG upper clamp fix: adv < 0 with ratio > 1.2 MUST still produce non-zero gradient!
    logits = torch.tensor([[2.0, 0.0, 0.0, 0.0]], dtype=torch.float32, requires_grad=True)
    # log_softmax(logits)[0, 0] ~ -0.34; set old_lp = -1.20 -> ratio = exp(0.86) ~ 2.36 (> 1.2!)
    old_lp = torch.tensor([-1.20], dtype=torch.float32)
    chosen = torch.tensor([0], dtype=torch.long)
    neg_adv = torch.tensor([-1.0], dtype=torch.float32)
    loss = compute_plan_pg_loss(
        logits, chosen, neg_adv, old_log_probs=old_lp, clip_eps=0.2, entropy_coef=0.0, normalize_adv=False
    )
    loss.backward()
    assert logits.grad is not None
    assert float(logits.grad[0, 0].item()) > 0.05, (
        f"Negative-advantage plan with ratio > 1.2 had zero/wrong gradient: {logits.grad}"
    )

    # Verify compute_ema_kl_row_weights uses max(s12_m, peace_m) on SUB 12 instead of 16x product!
    sids_t = torch.tensor([1, 11, 12], dtype=torch.long)
    p_thr_t = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32)
    w_t = bnw_rl.compute_ema_kl_row_weights(
        sids_t,
        n_subsystems=15,
        sub12_kl_mult=4.0,
        threat_kl_peace_mult=4.0,
        threat_kl_threat_mult=1.0,
        p_threat=p_thr_t,
    )
    assert float(w_t[2].item()) == pytest.approx(4.0, abs=1e-5), f"SUB 12 KL exploded to {w_t[2].item()}!"
    w_np = bnw_rl.compute_ema_kl_row_weights(
        sids_t.numpy(),
        n_subsystems=15,
        sub12_kl_mult=4.0,
        threat_kl_peace_mult=4.0,
        threat_kl_threat_mult=1.0,
        p_threat=p_thr_t.numpy(),
    )
    np.testing.assert_allclose(w_np, w_t.numpy(), atol=1e-6)


def test_stream_kill_switch_reverts_to_prev_cvfc_and_never_bypasses_worsening_bkr(tmp_path: Path) -> None:
    """P0-1: Streaming rollback MUST revert current/anchor to prev_cvfc and NEVER bypass bkr 89.4 -> 91.2."""
    init_cvfc = tmp_path / "pi_0000.cvfc"
    init_cvfc.write_bytes(b"CVFC" + b"\x00" * 2048)
    cfg = online_rl.OnlineRLConfig(
        lineage_id="t_stream_rollback_p01",
        work_dir=tmp_path / "run",
        init_cvfc=init_cvfc,
        actor_mode="stream",
        dry_run=True,
        min_decisions_per_update=100,
        max_consecutive_rollbacks=5,
    )
    ctrl = online_rl.OnlineRLLineage(cfg)

    def _collect(iteration: int, _cvfc: Path, _mix: Any) -> online_rl.OnlineTelemetry:
        if iteration == 1:
            return online_rl.OnlineTelemetry(
                decisions=1000, games_completed=100, t100_cities=3.6, bankrupt_turns=60.0,
                extra={"stream_freshness": {"ref_policy_iter": 0, "policy_iter_hist": {"0": 1000}}},
            )
        if iteration == 2:
            return online_rl.OnlineTelemetry(
                decisions=1000, games_completed=100, t100_cities=3.6, bankrupt_turns=62.0,
                extra={"stream_freshness": {"ref_policy_iter": 1, "policy_iter_hist": {"1": 1000}}},
            )
        if iteration == 3:
            # Regression on pi_2: bkr jumps +29.4 (89.4 vs 60.0 baseline) -> MUST rollback AND revert to pi_1!
            return online_rl.OnlineTelemetry(
                decisions=1000, games_completed=100, t100_cities=3.6, bankrupt_turns=89.4,
                extra={"stream_freshness": {"ref_policy_iter": 2, "policy_iter_hist": {"2": 1000}}},
            )
        if iteration == 4:
            # Even worse on next iter: bkr 91.2 (> 89.4) -> MUST NOT bypass & advance!
            return online_rl.OnlineTelemetry(
                decisions=1000, games_completed=100, t100_cities=3.6, bankrupt_turns=91.2,
                extra={"stream_freshness": {"ref_policy_iter": 2, "policy_iter_hist": {"2": 1000}}},
            )
        # Iter 5: strictly pre-regression chunks (policy_iter=1 < reverted_from=2) AND not worse (bkr 84.0 <= 89.4)
        return online_rl.OnlineTelemetry(
            decisions=1000, games_completed=100, t100_cities=3.6, bankrupt_turns=84.0,
            extra={"stream_freshness": {"ref_policy_iter": 2, "policy_iter_hist": {"1": 1000}}},
        )

    def _train(
        iteration: int,
        _init: Path,
        _anchor: Path,
        out: Path,
        tel: online_rl.OnlineTelemetry,
        _cfg: online_rl.OnlineRLConfig,
    ):
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"CVFC" + bytes([iteration]) * 2048)
        return out, tel

    ctrl.collect_batch_fn = _collect
    ctrl.train_step_fn = _train

    r1 = ctrl.run_single_iteration()
    assert r1["decision"] == "advance"
    pi1 = ctrl.current_cvfc
    r2 = ctrl.run_single_iteration()
    assert r2["decision"] == "advance"
    pi2 = ctrl.current_cvfc
    assert pi2 != pi1

    # Iter 3: bkr=89.4 -> rollback & actually revert current_cvfc + anchor_cvfc + hot-reload to pi_1!
    r3 = ctrl.run_single_iteration()
    assert r3["decision"] == "rollback"
    assert ctrl.current_cvfc == pi1, f"Expected revert to {pi1}, got {ctrl.current_cvfc}"
    assert ctrl.anchor_cvfc == pi1
    hr_meta = json.loads((ctrl.work_dir / "hot_reload" / "latest.json").read_text(encoding="utf-8"))
    assert hr_meta["sha256"] == online_rl.sha256_file_full(pi1)

    # Iter 4: bkr=91.2 -> MUST STILL ROLLBACK (NO blanket consecutive_rollbacks bypass!)
    r4 = ctrl.run_single_iteration()
    assert r4["decision"] == "rollback", f"Kill-switch bypassed worsening bkr 89.4 -> 91.2: {r4['kill_switch']}"
    assert ctrl.consecutive_rollbacks == 2
    assert ctrl.current_cvfc == pi1


def test_r6_unhalved_bankruptcy_deterrence_past_125t_and_unshrunk_ss_parts() -> None:
    """P0-2: R6 restores un-halved bankruptcy penalty past 125T, bkr_step_pen=0.0020, and un-shrunk +0.05 SS parts."""
    import fc_learning_integrity_gate as gate
    import fc_online_actor_worker as worker

    base = {
        "end_turn": 330,
        "cap_lost": False,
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
        "apollo_done_turn": 220,
        "ss_parts_added": 0,
        "bankrupt_turns": 0,
        "unhappy_turns": 0,
        "official_win": False,
        "non_time_win": False,
        "reward_v6_event": True,
    }
    # 1. Un-halved bankruptcy penalty: 40T bkr -> r_pen = -0.20 - 0.105 = -0.305 -> penalties = -0.0915 (NOT -0.04575)
    c_b40 = worker.compute_deity_v4_monotone_episode_reward_components({**base, "bankrupt_turns": 40})
    assert c_b40["penalties"] == pytest.approx(-0.30 * 0.305, abs=1e-6)

    # 2. Bankruptcy slope remains active past 125T through 200T!
    c_b125 = worker.compute_deity_v4_monotone_episode_reward_components({**base, "bankrupt_turns": 125})
    c_b160 = worker.compute_deity_v4_monotone_episode_reward_components({**base, "bankrupt_turns": 160})
    c_b200 = worker.compute_deity_v4_monotone_episode_reward_components({**base, "bankrupt_turns": 200})
    assert c_b160["penalties"] < c_b125["penalties"] - 0.05
    assert c_b200["penalties"] < c_b160["penalties"] - 0.05

    # 3. Causal bkr_step_pen == 0.0020 on bankrupt intermediate turn
    flat_row = {
        "cities": 3, "population": 15, "science": 30.0, "production": 25.0,
        "techs": 15, "workers": 2, "military_might": 50.0, "alive": 1,
        "gold": 0.0, "gpt": -10.0, "happiness": 5.0,
    }
    solv_row = {**flat_row, "gold": 100.0, "gpt": 10.0}
    tr_bkr = worker.compute_causal_deity_v4_turn_rewards(
        [0, 1, 2], 0.0, seat_rows={0: solv_row, 1: flat_row, 2: solv_row}, reward_v6_event=True
    )
    tr_solv = worker.compute_causal_deity_v4_turn_rewards(
        [0, 1, 2], 0.0, seat_rows={0: solv_row, 1: solv_row, 2: solv_row}, reward_v6_event=True
    )
    assert (tr_solv[1] - tr_bkr[1]) == pytest.approx(0.0020, abs=1e-6)

    # 4. Un-shrunk +0.05 scaled per added SS part even on a 350-sci maxed empire, capped <= 0.88 scaled!
    c_ss0 = worker.compute_deity_v4_monotone_episode_reward_components({**base, "ss_parts_added": 0})
    c_ss3 = worker.compute_deity_v4_monotone_episode_reward_components({**base, "ss_parts_added": 3})
    c_ss6 = worker.compute_deity_v4_monotone_episode_reward_components({**base, "ss_parts_added": 6})
    assert (c_ss3["shaping_total"] - c_ss0["shaping_total"]) == pytest.approx(0.15, abs=1e-6)
    assert (c_ss6["shaping_total"] - c_ss3["shaping_total"]) == pytest.approx(0.15, abs=1e-6)
    assert c_ss6["shaping_total"] <= 0.88 + 1e-9

    # 5. Full Gate 1 STILL passes 100%!
    rep = gate.run_gate()
    assert rep["all_ok"] is True, rep["failure_reasons"]


def test_worker_stale_chunk_pruning_byte_cap_and_controller_backpressure_stale_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P0-4: Worker prunes stale/over-budget local chunks AND controller backpressure keeps purging remote stale chunks."""
    import collections
    import shlex
    import shutil
    import subprocess
    import fc_online_actor_worker as worker

    # --- Part A: Worker-side prune_local_stream_chunks (stale lag + byte cap + free disk floor) ---
    chunks_dir = tmp_path / "worker_chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    for idx, (p_iter, n_bytes) in enumerate([(0, 2000), (1, 2000), (3, 4000), (4, 4000), (5, 4000)], start=1):
        jp = chunks_dir / f"chunk_0_{idx:06d}.json"
        npzp = chunks_dir / f"chunk_0_{idx:06d}.npz"
        npzp.write_bytes(b"X" * n_bytes)
        jp.write_text(json.dumps({"policy_iter": p_iter, "npz_path": str(npzp)}), encoding="utf-8")

    # cur_policy_iter=5, max_policy_lag=2 -> policy_iter < 3 (chunks 1 & 2) pruned as stale;
    # remaining chunks 3,4,5 total > 12_000 bytes -> max_pending_bytes=9_000 evicts oldest chunk 3!
    res = worker.prune_local_stream_chunks(
        chunks_dir,
        cur_policy_iter=5,
        max_policy_lag=2,
        max_pending_bytes=9_000,
        min_free_disk_bytes=0,
    )
    assert res["stale_pruned"] == 2
    assert res["evicted_for_space"] == 1
    assert res["remaining_chunks"] == 2
    assert not (chunks_dir / "chunk_0_000001.npz").exists()
    assert not (chunks_dir / "chunk_0_000002.npz").exists()
    assert not (chunks_dir / "chunk_0_000003.npz").exists()
    assert (chunks_dir / "chunk_0_000004.npz").exists()
    assert (chunks_dir / "chunk_0_000005.npz").exists()

    # Verify build_remote_stream_actor_command forwards --max-policy-lag
    cmd_str = online_rl.build_remote_stream_actor_command(
        worker_script="/tmp/w.py",
        binary="/home/guido/civ5-work/bin/civ5-headless-fc-pure-v26_varlen-avx2",
        checkpoint="/tmp/latest.cvfc",
        hot_reload_dir="/tmp/hr",
        out_dir="/tmp/out",
        stop_file="/tmp/stop",
        worker_cap=8,
        mix_spec_json="{}",
        lineage_id="t_lag",
        iteration=1,
        vm_index=0,
        max_policy_lag=1,
    )
    assert "--max-policy-lag 1" in cmd_str

    # --- Part B: Controller backpressure MUST continue purging remote stale & foreign chunks ---
    DiskUsage = collections.namedtuple("DiskUsage", ["total", "used", "free"])
    local_bin = tmp_path / "civ5-headless-fc-pure-v26_varlen-avx2"
    local_bin.write_bytes(b"ELF_TEST_BIN")
    bin_sha = online_rl.sha256_file_full(local_bin)
    init_cvfc = tmp_path / "pi_0000.cvfc"
    init_cvfc.write_bytes(b"CVFC" + b"\x01" * 1024)
    init_sha = online_rl.sha256_file_full(init_cvfc)

    remote_root = tmp_path / "remote_root"
    work_dir = tmp_path / "work"
    claims_dir = tmp_path / "claims"
    cfg = online_rl.OnlineRLConfig(
        lineage_id="bp_stale_cleanup",
        actor_mode="stream",
        engine_profile="v26_space_conv_r6",
        binary=str(local_bin),
        init_cvfc=str(init_cvfc),
        cpu_vms="civ5-rl-train-1",
        gpu_vm="none",
        max_policy_lag=1,
        min_decisions_per_update=50_000,
        max_decisions_per_update=50_000,
        stream_poll_sec=0.01,
        max_staging_bytes=1 * 1024**3,
        min_controller_free_bytes=40 * 1024**3,
        claims_dir=claims_dir,
        work_dir=work_dir,
        remote_work_root=str(remote_root),
        vgs_every=0,
    )
    fleet = online_rl.SpotFleetManager(owner="online_rl:bp_stale_cleanup", claims_dir=claims_dir)
    fleet.active_cpu_vms = {
        "civ5-rl-train-1": {"name": "civ5-rl-train-1", "zone": "us-central1-a", "ip": "10.10.0.1", "worker_cap": 8}
    }
    cdir = remote_root / f"{cfg.lineage_id}_{init_sha[:8]}" / "stream" / "civ5-rl-train-1" / "chunks"
    cdir.mkdir(parents=True, exist_ok=True)
    tmpl = tmp_path / "t.npz"
    np.savez(
        tmpl,
        episode_id=np.array([1, 1], dtype=np.int64),
        turn=np.array([1, 2], dtype=np.int16),
        done=np.array([False, True], dtype=np.bool_),
        sub_id=np.array([11, 1], dtype=np.uint8),
        decision_id=np.array([1, 2], dtype=np.int64),
    )
    # Chunk 1: FRESH (policy_iter=3), hits free-disk backpressure (free=30 GiB < 40 GiB floor)
    # Chunk 2: STALE (policy_iter=0 < min_allowed=2) -> MUST still be deleted despite backpressure on Chunk 1!
    # Chunk 3: FOREIGN (unknown sha) -> MUST still be deleted despite backpressure on Chunk 1!
    for seq, p_iter, sha_val in [(1, 3, init_sha), (2, 0, init_sha), (3, 3, "deadbeef" * 8)]:
        npzp = cdir / f"chunk_0_{seq:06d}.npz"
        shutil.copyfile(tmpl, npzp)
        (cdir / f"chunk_0_{seq:06d}.json").write_text(
            json.dumps(
                {
                    "vm_name": "civ5-rl-train-1",
                    "decisions": 1000,
                    "games_completed": 4,
                    "cp_leak": 0,
                    "policy_iter": p_iter,
                    "ckpt_sha256": sha_val,
                    "engine_sha256": bin_sha,
                    "npz_path": str(npzp),
                    "batch_size_bytes": 5 * 1024**3,
                }
            ),
            encoding="utf-8",
        )

    monkeypatch.setattr(
        online_rl.shutil,
        "disk_usage",
        lambda _p: DiskUsage(total=200 * 1024**3, used=170 * 1024**3, free=30 * 1024**3),
    )

    def fake_cmd(cmd: Sequence[str], **kwargs: Any) -> subprocess.CompletedProcess:
        del kwargs
        cl = list(cmd)
        if cl[0] == "scp":
            src_p = Path(cl[-2].split(":", 1)[1])
            dst_p = Path(cl[-1])
            dst_p.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src_p, dst_p)
            return subprocess.CompletedProcess(cl, 0, stdout="", stderr="")
        sh_s = cl[-1]
        if "kill -0 " in sh_s and "echo ALIVE" in sh_s:
            return subprocess.CompletedProcess(cl, 0, stdout="ALIVE\n", stderr="")
        if "ls -1 " in sh_s and "chunk_*.json" in sh_s:
            found = sorted(str(p) for p in cdir.glob("chunk_*.json"))
            return subprocess.CompletedProcess(cl, 0, stdout="\n".join(found) + ("\n" if found else ""), stderr="")
        if "rm -f -- " in sh_s:
            for tok in shlex.split(sh_s.split("rm -f -- ", 1)[1]):
                p = Path(tok)
                if p.exists():
                    p.unlink()
            return subprocess.CompletedProcess(cl, 0, stdout="", stderr="")
        return subprocess.CompletedProcess(cl, 0, stdout="", stderr="")

    lineage = online_rl.OnlineRLLineage(
        cfg,
        fleet=fleet,
        run_cmd_fn=fake_cmd,
        transfer_cmd_fn=fake_cmd,
        enable_remote_staging=False,
        sleep_fn=lambda _s: None,
    )
    lineage._streaming_actors["civ5-rl-train-1"] = {
        "vm_name": "civ5-rl-train-1",
        "ip": "10.10.0.1",
        "pid": 12345,
        **lineage._stream_vm_paths("civ5-rl-train-1"),
    }
    lineage._vm_pushed_policy["civ5-rl-train-1"] = (3, init_sha)

    tel = lineage._collect_streaming_iteration_batch(
        4, lineage.curriculum.current_mix(), init_cvfc, current_policy_iter=3
    )
    assert tel.decisions == 0, "Fresh chunk must NOT be pulled under free-disk floor backpressure"
    assert (cdir / "chunk_0_000001.npz").exists(), "Fresh chunk 1 must remain safely on remote VM"
    assert not (cdir / "chunk_0_000002.npz").exists(), "Stale chunk 2 MUST be purged even during backpressure!"
    assert not (cdir / "chunk_0_000003.npz").exists(), "Foreign chunk 3 MUST be purged even during backpressure!"
    assert tel.extra["stale_chunks_dropped"] >= 1
    assert tel.extra["foreign_chunks_dropped"] >= 1


def test_rollback_future_chunk_pruning_and_stop_actor_waits_before_restart(tmp_path: Path) -> None:
    """Regression: rollback must prune future chunks (p_iter > cur_policy_iter) and stall-restart must kill & wait before releasing actor.lock."""
    import subprocess
    import fc_online_actor_worker as worker

    chunks_dir = tmp_path / "rb_chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    # After rollback 6 -> 5 (max_policy_lag=2):
    #   chunk 1: p_iter=2 (too old -> pruned)
    #   chunk 2: p_iter=5 (valid -> kept)
    #   chunk 3: p_iter=6, cp_leak=0 (rolled-back future -> pruned!)
    #   chunk 4: p_iter=6, cp_leak=3 (rolled-back future WITH cp_leak -> preserved for fatal halt!)
    for idx, (p_iter, c_leak) in enumerate([(2, 0), (5, 0), (6, 0), (6, 3)], start=1):
        jp = chunks_dir / f"chunk_0_{idx:06d}.json"
        npzp = chunks_dir / f"chunk_0_{idx:06d}.npz"
        npzp.write_bytes(b"X" * 1024)
        jp.write_text(json.dumps({"policy_iter": p_iter, "cp_leak": c_leak, "npz_path": str(npzp)}), encoding="utf-8")

    res = worker.prune_local_stream_chunks(
        chunks_dir,
        cur_policy_iter=5,
        max_policy_lag=2,
        max_pending_bytes=1024 * 1024,
        min_free_disk_bytes=0,
    )
    assert res["stale_pruned"] == 2
    assert not (chunks_dir / "chunk_0_000001.npz").exists(), "Stale chunk p_iter=2 must be pruned"
    assert (chunks_dir / "chunk_0_000002.npz").exists(), "Current chunk p_iter=5 must be kept"
    assert not (chunks_dir / "chunk_0_000003.npz").exists(), "Rolled-back future chunk p_iter=6 must be pruned"
    assert (chunks_dir / "chunk_0_000004.npz").exists(), "cp_leak>0 chunk must NEVER be pruned"

    # Verify _stop_single_streaming_actor waits for exit and escalates to SIGKILL before removing stop_file
    captured_cmds: list[str] = []

    def fake_cmd(cmd, **kwargs):
        captured_cmds.append(" ".join(str(x) for x in cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    local_bin = tmp_path / "civ5-headless-fc-pure-v26_varlen-avx2"
    local_bin.write_bytes(b"ELF_TEST_BIN")
    init_cvfc = tmp_path / "pi_0000.cvfc"
    init_cvfc.write_bytes(b"CVFC" + b"\x01" * 128)
    cfg = online_rl.OnlineRLConfig(
        lineage_id="stop_wait_test",
        actor_mode="stream",
        engine_profile="v26_space_conv_r6",
        binary=str(local_bin),
        init_cvfc=str(init_cvfc),
        cpu_vms="civ5-rl-train-1",
        gpu_vm="none",
        claims_dir=tmp_path / "claims",
        work_dir=tmp_path / "work",
        dry_run=False,
    )
    fleet = online_rl.SpotFleetManager(owner="test:stop_wait", claims_dir=tmp_path / "claims", dry_run=True)
    fleet.active_cpu_vms = {"civ5-rl-train-1": {"ip": "10.10.0.1", "zone": "us-central1-a", "worker_cap": 8}}
    lineage = online_rl.OnlineRLLineage(cfg, fleet=fleet, run_cmd_fn=fake_cmd, transfer_cmd_fn=fake_cmd, enable_remote_staging=False)
    lineage._streaming_actors["civ5-rl-train-1"] = {
        "vm_name": "civ5-rl-train-1",
        "ip": "10.10.0.1",
        "pid": 9999,
        **lineage._stream_vm_paths("civ5-rl-train-1"),
    }
    assert lineage._stop_single_streaming_actor("civ5-rl-train-1") is True
    assert captured_cmds, "Expected SSH stop command"
    stop_cmd = captured_cmds[-1]
    assert "kill -TERM" in stop_cmd
    assert "kill -KILL" in stop_cmd
    assert "pkill -KILL" in stop_cmd
    assert stop_cmd.index("kill -KILL") < stop_cmd.index("rm -f")


def test_build_jobs_from_mix_spec_proportional_prefix_balance() -> None:
    """Regression: hot-reload queue resets must NOT starve King/Pangaea in favor of Prince/Archipelago."""
    import fc_online_actor_worker as worker

    mix = {
        "difficulty_weights": {"prince": 0.25, "king": 0.55, "emperor": 0.20, "deity": 0.0},
        "map_weights": {"Pangaea": 0.33, "Continents": 0.33, "Archipelago": 0.34},
        "peaceful_anchor": {"difficulty": "prince", "map_script": "Archipelago", "share": 0.20},
        "peaceful_archipelago_share": 0.20,
    }
    jobs = worker.build_jobs_from_mix_spec(mix, total_games=56, group_k=4, seed_start=2800001)
    # First 6 seeds (24 jobs): must have >= 3 King seeds covering all 3 map types, and <= 2 Prince seeds!
    first_6_seeds = jobs[:24:4]
    king_first_6 = [j for j in first_6_seeds if j["difficulty"] == "king"]
    prince_first_6 = [j for j in first_6_seeds if j["difficulty"] == "prince"]
    assert len(king_first_6) >= 3, f"Expected >=3 King seeds in first 6, got {first_6_seeds}"
    assert len(prince_first_6) <= 2, f"Prince starved King in prefix! got {first_6_seeds}"
    assert len({j["map"] for j in king_first_6}) == 3, (
        f"First 3 King seeds must cover Pangaea, Continents, and Archipelago! got {[j['map'] for j in king_first_6]}"
    )


def test_bug18_streaming_diff_row_quota_prevents_prince_flooding(tmp_path: Path) -> None:
    """Bug #18 regression: fast/long Prince episodes must not flood >=65% of PPO rows under king_push."""
    def _make_shard(path: Path, episodes: Sequence[tuple[int, int, int]]) -> None:
        # episodes: list of (ep_id, diff_id, n_rows)
        ep_ids, dec_ids, diff_ids, sub_ids, done_arr = [], [], [], [], []
        dec_cursor = int(episodes[0][0]) * 10000
        for ep_id, diff_id, n_rows in episodes:
            ep_ids.append(np.full(n_rows, ep_id, dtype=np.int64))
            dec_ids.append(np.arange(dec_cursor, dec_cursor + n_rows, dtype=np.int64))
            dec_cursor += n_rows
            diff_ids.append(np.full(n_rows, diff_id, dtype=np.uint8))
            sub_ids.append(np.full(n_rows, 11, dtype=np.int16))
            d = np.zeros(n_rows, dtype=np.bool_)
            d[-1] = True
            done_arr.append(d)
        np.savez(
            path,
            episode_id=np.concatenate(ep_ids),
            decision_id=np.concatenate(dec_ids),
            diff_id=np.concatenate(diff_ids),
            sub_id=np.concatenate(sub_ids),
            done=np.concatenate(done_arr),
        )

    # Shard 1: 75% Prince rows (3 long Prince eps @ 20 rows each = 60 rows) + 2 King eps @ 10 rows = 20 rows
    s1 = tmp_path / "shard_1.npz"
    _make_shard(s1, [(101, 0, 20), (102, 0, 20), (103, 1, 10), (104, 0, 20), (105, 1, 10)])
    # Shard 2: 2 King eps @ 10 rows + 2 Emperor eps @ 10 rows + 1 Prince ep @ 20 rows = 60 rows
    s2 = tmp_path / "shard_2.npz"
    _make_shard(s2, [(201, 1, 10), (202, 2, 10), (203, 0, 20), (204, 1, 10), (205, 2, 10)])

    # Without quota (control): cap=80 takes shard 1 completely -> 75% Prince!
    out_unbal = tmp_path / "unbal.npz"
    meta_unbal = online_rl.merge_and_validate_npz_shards([s1, s2], out_unbal, max_decisions=80)
    assert meta_unbal["diff_row_share"]["prince"] == pytest.approx(0.75, abs=1e-6)

    # With Bug #18 causal Turn-0 diff_id quota (max Prince share = 0.33, cap = 80):
    # Must keep ALL 60 King+Emperor rows (6 complete eps) + 1 complete Prince ep (20 rows) = 80 rows (25% Prince, 75% King+Emperor)!
    out_bal = tmp_path / "bal.npz"
    meta_bal = online_rl.merge_and_validate_npz_shards(
        [s1, s2], out_bal, max_decisions=80, max_diff_row_shares={0: 0.33}
    )
    assert meta_bal["diff_quota_applied"] is True
    assert meta_bal["false_terminal_flags"] == 0
    assert meta_bal["truncated_last_episode"] is False
    assert meta_bal["diff_row_share"]["prince"] <= 0.33 + 1e-6
    assert (meta_bal["diff_row_share"]["king"] + meta_bal["diff_row_share"]["emperor"]) >= 0.67 - 1e-6
    assert meta_bal["n_samples"] == 80
    assert meta_bal["n_episodes"] == 7

    # Verify every retained episode in bal.npz is complete and contiguous (last row has done=True, no mid-ep cuts)
    with np.load(out_bal, allow_pickle=False) as z:
        ep_col = z["episode_id"]
        done_col = z["done"]
        uniq_eps = np.unique(ep_col)
        assert len(uniq_eps) == 7
        for eid in uniq_eps:
            idx = np.where(ep_col == eid)[0]
            assert idx[-1] - idx[0] + 1 == len(idx), f"Episode {eid} was fragmented!"
            assert bool(done_col[idx[-1]]) is True
            assert not np.any(done_col[idx[:-1]])


def test_bug19_bptt_mid_turn_reencode_mem_parity_and_autograd() -> None:
    """Bug #19 regression: mid-turn re-encoded decisions (~78% of rows) must receive live M_t (not stale M_{t-1}) with autograd attached."""
    import torch
    import fc_real_bnw_rl as bnw_rl
    from civ_ai.civ5.models.pure_civformer import PureCivFormer
    from civ_ai.civ5.training import rl_methodology_fixes as rl_fix
    from civ_ai.civ5.training.fc_gpu_rl_trainer import _autocast_ctx, _unpack_rel_2bit_gpu

    torch.manual_seed(19)
    model = PureCivFormer(world_layers=1, action_layers=1, n_plans=10)
    model.eval()
    d_mem = model.d_mem
    L = 64
    # Build 1 episode of 4 turns, 3 decisions per turn (1 pre-reencode anchor + 2 mid-turn post-reencode)
    # matching exact C++ CivFullControlNet.h::EncodeWorldWithScratch semantics:
    #   dec 0 (isNewTurn=true) reads M_{t-1} and commits M_t = GRU(world_anc, M_{t-1});
    #   decs 1..2 (isNewTurn=false) read M_t!
    n_turns = 4
    decs_per_turn = 3
    N = n_turns * decs_per_turn
    wf = torch.randn((N, L, 24), dtype=torch.float32) * 0.2
    wt = torch.zeros((N, L), dtype=torch.uint8)
    wt[:, 1] = 1
    wt[:, 2] = 2
    wm = torch.zeros((N, L), dtype=torch.bool)
    wm[:, :6] = True
    wqr = torch.zeros((N, L, 2), dtype=torch.int16)
    wrel_p = torch.zeros((N, (L * L + 3) // 4), dtype=torch.uint8)
    mp = torch.zeros((N, d_mem), dtype=torch.float32)

    cur_m = torch.zeros((1, d_mem), dtype=torch.float32)
    with torch.no_grad():
        for t in range(n_turns):
            anc = t * decs_per_turn
            mp[anc] = cur_m[0]
            wrel_a = _unpack_rel_2bit_gpu(wrel_p[anc : anc + 1])
            _, m_next, _ = model.encode_world(
                wf[anc : anc + 1], wt[anc : anc + 1], wm[anc : anc + 1], wqr[anc : anc + 1],
                world_rel=wrel_a, mem_prev=cur_m, map_w=66, use_sdpa=True,
            )
            cur_m = m_next.detach()
            for j in range(1, decs_per_turn):
                mp[anc + j] = cur_m[0]

    ep_ids = np.zeros((N,), dtype=np.int64)
    turns = np.repeat(np.arange(n_turns, dtype=np.int64), decs_per_turn)
    dec_idx = np.arange(N, dtype=np.int64)
    chunks = rl_fix.build_recurrent_turn_chunks(ep_ids, turns, dec_idx, bptt_len=4, burn_in=0, decision_order=dec_idx)

    model.train()
    out = bnw_rl.unroll_bptt_chunk_minibatch(
        model, chunks, np.array([0], dtype=np.int64),
        wf=wf, wt=wt, wm=wm, wqr=wqr, wrel_p=wrel_p, mp=mp,
        plan_probs_override_t=None, map_w=66, dev=torch.device("cpu"),
        use_bf16=False, freeze_backbone=False,
        unpack_rel_fn=_unpack_rel_2bit_gpu, autocast_ctx_fn=_autocast_ctx,
    )
    # 1. Exact 1:1 C++ parity: ZERO mem drift on BOTH pre-reencode and post-reencode decisions!
    assert float(out["mem_drift_mse"].item()) < 1e-8
    assert (out["mem_drift_sum"] / max(1, out["mem_drift_cnt"])) < 1e-5
    # 2. Every decision visited exactly once!
    assert sorted(out["idx"].tolist()) == list(range(N))
    # 3. Autograd flows through Phase-2 post-reencode outputs back into mem_gru!
    post_mask = torch.tensor([int(i) % decs_per_turn != 0 for i in out["idx"].tolist()], dtype=torch.bool)
    model.zero_grad(set_to_none=True)
    loss_post = out["H_w"][post_mask].pow(2).mean()
    loss_post.backward()
    gru_gn = float(model.mem_gru.weight_ih.grad.norm().item()) if model.mem_gru.weight_ih.grad is not None else 0.0
    assert gru_gn > 1e-6, "Phase-2 post-reencode rows must backprop live gradients into mem_gru!"


def test_bug20_l4_bptt_bucket_scaling_and_diff_stratified_val_split() -> None:
    """Bug #20 + val split regression: <=28 GiB GPUs scale L=192 BPTT minibatches 0.5x, set expandable_segments, and stratify val by diff_id."""
    import fc_real_bnw_rl as bnw_rl

    # 1. VRAM-aware BPTT bucket scaling: L4 (22 GB) scales L=192 -> 0.5x; A100 (40 GB) leaves untouched
    l4_scales = bnw_rl.resolve_bptt_bucket_target_scales(22.03, bptt_len=8)
    assert l4_scales is not None and l4_scales[192] == pytest.approx(0.50) and l4_scales[128] == pytest.approx(0.75)
    assert bnw_rl.resolve_bptt_bucket_target_scales(40.0, bptt_len=8) is None
    assert bnw_rl.resolve_bptt_bucket_target_scales(22.03, bptt_len=1) is None

    counts = np.full((12,), 256, dtype=np.int64)
    buckets = np.array([64] * 4 + [192] * 8, dtype=np.int64)
    batches_l4 = bnw_rl.build_length_bucketed_bptt_minibatches(
        counts, buckets, minibatch_size=1024, bucket_target_scales=l4_scales
    )
    # L=192 bucket (8 chunks @ 256 = 2048 decs) must pack at target <= 512 decs (<=2 chunks/mb -> 4 mbs),
    # while L=64 bucket (4 chunks @ 256 = 1024 decs) packs into 1 mb of 4 chunks!
    l192_mbs = [mb for mb in batches_l4 if int(buckets[mb[0]]) == 192]
    l64_mbs = [mb for mb in batches_l4 if int(buckets[mb[0]]) == 64]
    assert len(l64_mbs) == 1
    assert len(l192_mbs) == 4
    assert all(int(counts[mb].sum()) <= 512 for mb in l192_mbs)

    # 2. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True in learner env
    env = online_rl.build_learner_env(sub12_kl_mult=4.0, gamma=0.9985, target_kl=0.025)
    assert env.get("PYTORCH_CUDA_ALLOC_CONF") == "expandable_segments:True"

    # 3. Difficulty-stratified validation split ensures ALL difficulties appear in val (never 95% Prince / 0% Emperor!)
    seeds = np.concatenate([np.full(50, s, dtype=np.int64) for s in range(1, 31)])
    diffs = np.concatenate([
        np.full(50 * 15, 0, dtype=np.int64),
        np.full(50 * 10, 1, dtype=np.int64),
        np.full(50 * 5, 2, dtype=np.int64),
    ])
    outcomes = np.zeros(len(seeds), dtype=np.float32)
    outcomes[: 50 * 5] = 1.0  # 5 winning Prince seeds
    tr_idx, va_idx, info = bnw_rl.build_stratified_seed_val_split(
        seeds, val_frac=0.20, rng_seed=42, official_outcome=outcomes, diff_ids=diffs
    )
    assert info["diff_stratified"] is True
    assert set(np.unique(diffs[va_idx]).tolist()) == {0, 1, 2}
    assert len(set(seeds[tr_idx].tolist()) & set(seeds[va_idx].tolist())) == 0


def test_bug21_bptt_consecutive_post_only_turns_and_turn0_nocommit_parity_and_autograd() -> None:
    """Bug #21 regression: C++ Turn-0 no-commit + consecutive post-only turns (TurnPre emitted 0 decisions)
    must advance mem_state = M_t BEFORE scoring (zero 1-turn lag, autograd attached, 0 resyncs)."""
    import torch
    import fc_real_bnw_rl as bnw_rl
    from civ_ai.civ5.models.pure_civformer import PureCivFormer
    from civ_ai.civ5.training import rl_methodology_fixes as rl_fix
    from civ_ai.civ5.training.fc_gpu_rl_trainer import _autocast_ctx, _unpack_rel_2bit_gpu

    torch.manual_seed(21)
    model = PureCivFormer(world_layers=1, action_layers=1, n_plans=10)
    model.eval()
    d_mem = model.d_mem
    L = 64

    # Simulate exact C++ CivFullControlPlayer.h + CvPlayer::doTurn() semantics over 5 turns (3 decisions/turn = 15 rows):
    #   T=0: CvPlayer::doTurn() not called -> cache.mem stays 0 on all 3 decisions (turn0_nocommit)
    #   T=1: post-only (TurnPre committed M_1 = GRU(world_TurnPre_1, 0) BEFORE pLoopCity->doTurn() mutated world;
    #        TurnPre emitted 0 decisions so .fct1 only contains post-doCities world_Cities_1 != world_TurnPre_1!)
    #   T=2: post-only (consecutive! TurnPre committed M_2 = GRU(world_TurnPre_2, M_1); .fct1 only has world_Cities_2)
    #   T=3: pre+post (dec 0 IS world_TurnPre_3 reading M_2, commits M_3 = GRU(world_TurnPre_3, M_2); decs 1..2 read M_3)
    #   T=4: post-only final turn (TurnPre committed M_4 = GRU(world_TurnPre_4, M_3); .fct1 only has world_Cities_4)
    n_turns = 5
    decs_per_turn = 3
    N = n_turns * decs_per_turn
    wf = torch.randn((N, L, 24), dtype=torch.float32) * 0.25
    # Distinct unrecorded TurnPre snapshots for post-only turns (matching C++ pLoopCity->doTurn() state delta)
    wf_turnpre_unrecorded = torch.randn((N, L, 24), dtype=torch.float32) * 0.45
    wt = torch.zeros((N, L), dtype=torch.uint8)
    wt[:, 1] = 1
    wt[:, 2] = 2
    wm = torch.zeros((N, L), dtype=torch.bool)
    wm[:, :6] = True
    wqr = torch.zeros((N, L, 2), dtype=torch.int16)
    wrel_p = torch.zeros((N, (L * L + 3) // 4), dtype=torch.uint8)
    mp = torch.zeros((N, d_mem), dtype=torch.float32)

    cur_m = torch.zeros((1, d_mem), dtype=torch.float32)
    with torch.no_grad():
        # T=0: no commit, all rows read 0
        mp[0:3] = 0.0
        for t in (1, 2):
            anc = t * decs_per_turn
            _, cur_m, _ = model.encode_world(
                wf_turnpre_unrecorded[anc : anc + 1], wt[anc : anc + 1], wm[anc : anc + 1], wqr[anc : anc + 1],
                world_rel=_unpack_rel_2bit_gpu(wrel_p[anc : anc + 1]), mem_prev=cur_m, map_w=66, use_sdpa=True,
            )
            cur_m = cur_m.detach()
            mp[anc : anc + decs_per_turn] = cur_m[0]
        # T=3: pre+post (TurnPre IS recorded at anc3)
        anc3 = 3 * decs_per_turn
        mp[anc3] = cur_m[0]
        _, cur_m, _ = model.encode_world(
            wf[anc3 : anc3 + 1], wt[anc3 : anc3 + 1], wm[anc3 : anc3 + 1], wqr[anc3 : anc3 + 1],
            world_rel=_unpack_rel_2bit_gpu(wrel_p[anc3 : anc3 + 1]), mem_prev=cur_m, map_w=66, use_sdpa=True,
        )
        cur_m = cur_m.detach()
        mp[anc3 + 1 : anc3 + decs_per_turn] = cur_m[0]
        # T=4: post-only final turn (TurnPre unrecorded)
        anc4 = 4 * decs_per_turn
        _, cur_m, _ = model.encode_world(
            wf_turnpre_unrecorded[anc4 : anc4 + 1], wt[anc4 : anc4 + 1], wm[anc4 : anc4 + 1], wqr[anc4 : anc4 + 1],
            world_rel=_unpack_rel_2bit_gpu(wrel_p[anc4 : anc4 + 1]), mem_prev=cur_m, map_w=66, use_sdpa=True,
        )
        cur_m = cur_m.detach()
        mp[anc4 : anc4 + decs_per_turn] = cur_m[0]

    ep_ids = np.zeros((N,), dtype=np.int64)
    turns = np.repeat(np.arange(n_turns, dtype=np.int64), decs_per_turn)
    dec_idx = np.arange(N, dtype=np.int64)
    chunks = rl_fix.build_recurrent_turn_chunks(ep_ids, turns, dec_idx, bptt_len=5, burn_in=0, decision_order=dec_idx)

    model.train()
    out = bnw_rl.unroll_bptt_chunk_minibatch(
        model, chunks, np.array([0], dtype=np.int64),
        wf=wf, wt=wt, wm=wm, wqr=wqr, wrel_p=wrel_p, mp=mp,
        plan_probs_override_t=None, map_w=66, dev=torch.device("cpu"),
        use_bf16=False, freeze_backbone=False,
        unpack_rel_fn=_unpack_rel_2bit_gpu, autocast_ctx_fn=_autocast_ctx,
    )
    # 1. Exact 1:1 C++ parity across Turn 0, consecutive post-only T=1/T=2 (missing world_TurnPre resync),
    #    pre+post T=3 (zero cascade drift!), and final post-only T=4!
    assert float(out["mem_drift_mse"].item()) < 1e-8
    assert (out["mem_drift_sum"] / max(1, out["mem_drift_cnt"])) < 1e-5
    assert int(out["mem_gap_resync_cnt"]) == 3, "All 3 post-only turns with missing world_TurnPre must cleanly resync!"
    assert sorted(out["idx"].tolist()) == list(range(N))

    # 2. Autograd flows through mem_gru on BOTH pre+post Phase 1->Phase 2 (T=3) AND live post-only encoding (T=4)!
    t3_post_mask = torch.tensor([(anc3 < int(i) < anc4) for i in out["idx"].tolist()], dtype=torch.bool)
    model.zero_grad(set_to_none=True)
    out["H_w"][t3_post_mask].pow(2).mean().backward()
    gru_gn = float(model.mem_gru.weight_ih.grad.norm().item()) if model.mem_gru.weight_ih.grad is not None else 0.0
    assert gru_gn > 1e-6, "Pre+post turns must keep full autograd attached through mem_gru!"


def test_bug22_decoupled_actor_critic_grad_clipping_and_bptt_critic_grad_scale() -> None:
    """Bug #22: Decoupled per-group clipping isolates policy weights from HL-Gauss critic spikes & scales BPTT critic trunk grad."""
    import torch
    from civ_ai.civ5.models.pure_civformer import PureCivFormer

    # 1. resolve_rl_critic_grad_scale: bptt=1 keeps 0.1, bptt>1 scales down to 0.015, explicit override honored
    assert bnw_rl.resolve_rl_critic_grad_scale(1) == pytest.approx(0.1)
    assert bnw_rl.resolve_rl_critic_grad_scale(8) == pytest.approx(bnw_rl.DEFAULT_RL_CRITIC_GRAD_SCALE_BPTT)
    assert bnw_rl.resolve_rl_critic_grad_scale(8) < 0.025
    assert bnw_rl.resolve_rl_critic_grad_scale(8, explicit_scale=0.05) == pytest.approx(0.05)
    assert bnw_rl.resolve_rl_critic_grad_scale(1, explicit_scale=0.0) == pytest.approx(0.0)

    # 2. Decoupled clipping: large critic gradient (norm ~ 20.0) MUST NOT attenuate actor/action/mem_gru gradients!
    torch.manual_seed(220)
    model = PureCivFormer(world_layers=1, action_layers=1, n_plans=10)
    param_groups, _trainable, _ = bnw_rl.build_ppo_optimizer_param_groups(model, base_lr=1e-5, bptt_len=8)
    # Assign small clean gradients to actor + mem_gru (total norm < 0.5) and huge gradient to critic_heads (norm ~ 20)
    for p in model.parameters():
        if p.requires_grad:
            p.grad = torch.zeros_like(p)
    model.logit_out.weight.grad.fill_(0.02)          # norm = 0.02 * sqrt(128) ~ 0.226
    model.mem_gru.weight_ih.grad.fill_(0.001)        # norm ~ 0.222
    model.training_heads.critic_fc1.weight.grad.fill_(0.08)  # norm ~ 22.9

    pre_act_grad = model.logit_out.weight.grad.detach().clone()
    pre_gru_grad = model.mem_gru.weight_ih.grad.detach().clone()
    clip_stats = bnw_rl.clip_ppo_param_group_grads(param_groups, actor_max_norm=1.0, critic_max_norm=1.0)

    assert clip_stats["actor_clip_scale"] == pytest.approx(1.0, abs=1e-6)
    assert clip_stats["critic_grad_norm_pre_clip"] > 15.0
    assert clip_stats["critic_clip_scale"] < 0.1
    # Exported actor & mem_gru gradients MUST be 100% unattenuated!
    torch.testing.assert_close(model.logit_out.weight.grad, pre_act_grad, atol=1e-7, rtol=1e-6)
    torch.testing.assert_close(model.mem_gru.weight_ih.grad, pre_gru_grad, atol=1e-7, rtol=1e-6)
    # Critic head gradient MUST be cleanly clipped to <= 1.0!
    post_crit_norm = float(
        torch.sqrt(
            sum(
                (p.grad.detach().float() ** 2).sum()
                for p in model.training_heads.parameters()
                if p.requires_grad and p.grad is not None
            )
        ).item()
    )
    assert post_crit_norm == pytest.approx(1.0, abs=1e-4)

    # 3. BPTT critic grad_scale cuts critic-to-world-trunk gradient while keeping critic head gradient at 100%!
    hw_a = torch.randn((4, 8, model.d_model), requires_grad=True)
    wm_b = torch.ones((4, 8), dtype=torch.bool)
    mn_a = torch.randn((4, model.d_mem), requires_grad=True)
    model.zero_grad(set_to_none=True)
    out_b1 = model.compute_critic_and_aux(
        hw_a, wm_b, mn_a, grad_scale_factor=bnw_rl.resolve_rl_critic_grad_scale(1), rl_critic_only=True
    )
    out_b1["v_win"].sum().backward()
    g_hw_b1 = float(hw_a.grad.norm().item())
    g_ch_b1 = float(model.training_heads.v_win_head.weight.grad.norm().item())

    hw_b = hw_a.detach().clone().requires_grad_(True)
    mn_b = mn_a.detach().clone().requires_grad_(True)
    model.zero_grad(set_to_none=True)
    out_b8 = model.compute_critic_and_aux(
        hw_b, wm_b, mn_b, grad_scale_factor=bnw_rl.resolve_rl_critic_grad_scale(8), rl_critic_only=True
    )
    out_b8["v_win"].sum().backward()
    g_hw_b8 = float(hw_b.grad.norm().item())
    g_ch_b8 = float(model.training_heads.v_win_head.weight.grad.norm().item())
    assert g_hw_b8 == pytest.approx(g_hw_b1 * (bnw_rl.DEFAULT_RL_CRITIC_GRAD_SCALE_BPTT / bnw_rl.DEFAULT_RL_CRITIC_GRAD_SCALE), rel=1e-4)
    assert g_ch_b8 == pytest.approx(g_ch_b1, rel=1e-4)


def test_bug23_behavior_temp_entropy_bonus_king_only_stage_and_gpu_stall_pause(tmp_path: Path) -> None:
    """Bug #23 + Wave 12 infra regression:
    1. `compute_behavior_entropy_bonus` vanishes on sharp `gap=8.4` states at `T=0.25` (zero ghost
       ratchet on SUB_CITY_PURCHASE/SUB_CITY_CITIZENS) while staying temperature-invariant and alive
       on genuinely uncertain states.
    2. `CurriculumScheduler(initial_stage='king_only')` + `build_jobs_from_mix_spec` allocates 100%
       King jobs balanced across Pangaea/Continents/Archipelago with 0 Prince anchors.
    3. `OnlineRLLoop._run_gpu_train_step` advances `_vm_last_usable_chunk_ts` by GPU training wall
       time so a >900s Spot GPU preemption recovery never spuriously restarts healthy CPU workers.
    """
    import time as _time
    import torch
    import fc_real_bnw_rl as bnw_rl
    import fc_online_actor_worker as worker

    # 1. Sharp state (SUB_CITY_PURCHASE-like gap=8.4) vs uncertain state (gap=0.4) at behavior_temp=0.25
    lg_sharp = torch.tensor([[8.4, 0.0, -2.0, -5.0]], dtype=torch.float32, requires_grad=True)
    cm_4 = torch.tensor([[True, True, True, True]], dtype=torch.bool)
    bt_25 = torch.tensor([0.25], dtype=torch.float32)

    ent_bonus_s, raw_beh_s = bnw_rl.compute_behavior_entropy_bonus(lg_sharp, cm_4, bt_25)
    g_sharp = torch.autograd.grad(-0.005 * ent_bonus_s, lg_sharp)[0]
    assert float(raw_beh_s.item()) < 1e-6
    assert float(g_sharp.norm().item()) < 1e-10

    # Uncertain state stays alive and has matching gradient scale across T in (0.15, 0.25, 0.35)
    # when logits scale proportionally with T (i.e. same behavior policy distribution pi_T)!
    norms = []
    for tv in (0.15, 0.25, 0.35):
        lg_u = torch.tensor([[0.8 * tv, 0.0, -0.5 * tv, -1.0 * tv]], dtype=torch.float32, requires_grad=True)
        eb, rbe = bnw_rl.compute_behavior_entropy_bonus(lg_u, cm_4, torch.tensor([tv], dtype=torch.float32))
        gu = torch.autograd.grad(-0.005 * eb, lg_u)[0]
        assert float(rbe.item()) > 0.5
        norms.append(float(gu.norm().item()))
    assert norms[0] == pytest.approx(norms[1], rel=1e-5)
    assert norms[1] == pytest.approx(norms[2], rel=1e-5)

    # 2. `king_only` stage produces 100% King jobs with 0 Prince anchors and balanced maps
    sched = online_rl.CurriculumScheduler(initial_stage="king_only")
    mix = sched.update(prince_wr=0.0, king_wr=0.05, emperor_wr=0.0, iteration=2)
    assert mix.stage == "king_only"
    assert mix.difficulty_weights == {"prince": 0.0, "king": 1.0, "emperor": 0.0, "deity": 0.0}
    assert mix.peaceful_archipelago_share == pytest.approx(0.0)
    jobs = worker.build_jobs_from_mix_spec(
        json.loads(mix.to_mix_spec_json()),
        total_games=36,
        group_k=3,
        seed_start=7300001,
    )
    assert len(jobs) == 36
    assert all(j["difficulty"] == "king" for j in jobs)
    maps = {j["map"] for j in jobs}
    assert maps == {"Pangaea.lua", "Continents.lua", "Archipelago.lua"}

    # 3. GPU train step advances streaming VM stall timestamps across train/recovery wall time
    cfg = online_rl.OnlineRLConfig(
        lineage_id="test_gpu_stall_pause",
        work_dir=tmp_path / "run",
        init_cvfc=str(tmp_path / "init.cvfc"),
        binary=str(tmp_path / "bin"),
        dry_run=False,
    )
    loop = online_rl.OnlineRLLineage(cfg)
    t_before = _time.monotonic() - 890.0
    loop._vm_last_usable_chunk_ts["civ5-rl-train-1"] = t_before

    def _fake_train_once(iteration, init_cvfc, anchor_cvfc, out_cvfc, telemetry, config):
        _time.sleep(0.05)
        return out_cvfc, telemetry

    loop._run_gpu_train_step_once = _fake_train_once  # type: ignore[method-assign]
    loop._default_train_step(
        1,
        tmp_path / "init.cvfc",
        tmp_path / "init.cvfc",
        tmp_path / "out.cvfc",
        online_rl.OnlineTelemetry(),
        cfg,
    )
    assert loop._vm_last_usable_chunk_ts["civ5-rl-train-1"] >= t_before + 0.04


def test_bug28_lag1_backpressure_unblock_newest_first_and_diff_floor(tmp_path: Path) -> None:
    """Bug #28 regression:
    1. Worker-side `prune_local_stream_chunks(..., max_pending_chunks=8)` evicts excess lagged
       (`p_iter < cur_policy_iter`) chunks down to `max(1, max_pending_chunks // 4)` on hot-reload
       so workers never deadlock on lag-1 backpressure and skip odd policy iterations.
    2. `merge_and_validate_npz_shards` with `min_diff_row_shares` reserves a causal Turn-0 floor
       for Prince so King/Emperor chunks never starve Prince down to 0%.
    3. Controller `_chunk_sort_key` prioritizes newest `policy_iter` (`-p_it`) and `_poll_one_vm`
       lists remote chunks newest-first (`sort -r`).
    """
    import fc_online_actor_worker as worker

    # 1. Worker lag-1 backpressure unblocker
    cdir = tmp_path / "lag1_chunks"
    cdir.mkdir(parents=True, exist_ok=True)
    for seq in range(1, 11):
        jp = cdir / f"chunk_0_{seq:06d}.json"
        npzp = cdir / f"chunk_0_{seq:06d}.npz"
        npzp.write_bytes(b"X" * 1024)
        jp.write_text(json.dumps({"policy_iter": 0, "npz_path": str(npzp)}), encoding="utf-8")

    # Hot-reload arrives: cur_policy_iter=1, max_policy_lag=1 -> all 10 pi_0 chunks are lag-1
    # (not stale!), yet max_pending_chunks=8 MUST evict 8 oldest lagged chunks leaving 2 (< 8)
    # so the worker immediately unblocks and generates fresh pi_1 games!
    res = worker.prune_local_stream_chunks(
        cdir,
        cur_policy_iter=1,
        max_policy_lag=1,
        max_pending_bytes=5 * 1024**3,
        min_free_disk_bytes=0,
        max_pending_chunks=8,
    )
    assert res["stale_pruned"] == 0
    assert res["lagged_evicted"] == 8
    assert res["remaining_chunks"] == 2
    assert (cdir / "chunk_0_000009.npz").exists()
    assert (cdir / "chunk_0_000010.npz").exists()
    assert not (cdir / "chunk_0_000001.npz").exists()

    # 2. Causal Turn-0 difficulty floor in merge_and_validate_npz_shards
    shard = tmp_path / "diff_floor_shard.npz"
    ep_ids = np.concatenate([
        np.full(400, 101, dtype=np.int64),  # King
        np.full(400, 102, dtype=np.int64),  # King
        np.full(400, 103, dtype=np.int64),  # Emperor
        np.full(150, 201, dtype=np.int64),  # Prince
    ])
    diff_ids = np.concatenate([
        np.full(400, 1, dtype=np.uint8),
        np.full(400, 1, dtype=np.uint8),
        np.full(400, 2, dtype=np.uint8),
        np.full(150, 0, dtype=np.uint8),
    ])
    np.savez(
        shard,
        episode_id=ep_ids,
        decision_id=np.arange(len(ep_ids), dtype=np.int64),
        diff_id=diff_ids,
        turn=np.zeros(len(ep_ids), dtype=np.int16),
        done=np.zeros(len(ep_ids), dtype=np.bool_),
        sub_id=np.ones(len(ep_ids), dtype=np.uint8),
    )
    out_npz = tmp_path / "merged_floor.npz"
    meta = online_rl.merge_and_validate_npz_shards(
        [shard],
        out_npz,
        max_decisions=1000,
        max_diff_row_shares={0: 0.30},
        min_diff_row_shares={0: 0.15},
    )
    assert meta["diff_row_share"]["prince"] >= 0.14
    assert meta["diff_row_share"]["prince"] <= 0.30

    # 3. Source check: newest-first chunk sort and remote chunk listing
    src = (Path(__file__).resolve().parents[1] / "scripts/fc_online_rl.py").read_text(encoding="utf-8")
    assert "return (-p_it, -float(_npd) / float(_tot), cid)" in src
    assert "chunk_*.json 2>/dev/null | sort -r || true" in src
    assert 'snap_tgz = self.work_dir / "gpu_code_snapshot.tar.gz"' in src


def test_wave13_causal_scenario_bank_interleaving_and_truncated_reward_bootstrap(tmp_path: Path) -> None:
    """Wave 13 scenario-bank contract:
    1. `build_jobs_from_mix_spec` with `scenario_share=0.35` interleaves CRN-grouped scenario
       jobs with strictly disjoint episode_ids and exact `load_save` + `horizon_turns`.
    2. `compute_causal_deity_v4_turn_rewards(..., truncated=True)` does NOT dump full-game `r_tot`
       onto the last turn of an alive truncated scenario, while still paying exact `-0.36` on `cap_loss_turn`.
    3. `build_remote_stream_actor_command` forwards `--scenario-bank-dir` and `--scenario-share`.
    """
    import fc_online_actor_worker as worker

    # 1. Scenario bank loading & CRN job interleaving
    bdir = tmp_path / "siege_bank"
    (bdir / "saves").mkdir(parents=True)
    entries = []
    for i in range(4):
        sf = bdir / "saves" / f"s{i}.Civ5Save"
        sf.write_bytes(b"CIV5SAVE")
        entries.append(
            {
                "save_rel": f"saves/s{i}.Civ5Save",
                "seed": 8500001 + i,
                "difficulty": "king" if i < 3 else "emperor",
                "map": "Pangaea.lua",
                "save_turn": 100 + i * 10,
                "horizon_turns": 40,
            }
        )
    (bdir / "manifest.json").write_text(json.dumps({"entries": entries}), encoding="utf-8")
    loaded = worker.load_scenario_bank_entries(bdir)
    assert len(loaded) == 4

    mix = {
        "difficulty_weights": {"prince": 0.25, "king": 0.55, "emperor": 0.20, "deity": 0.0},
        "map_weights": {"Pangaea": 0.33, "Continents": 0.33, "Archipelago": 0.34},
        "peaceful_archipelago_share": 0.20,
    }
    jobs = worker.build_jobs_from_mix_spec(
        mix,
        total_games=40,
        group_k=4,
        seed_start=7600001,
        turns=360,
        scenario_entries=loaded,
        scenario_share=0.35,
    )
    assert len(jobs) == 40
    assert len({j["episode_id"] for j in jobs}) == 40, "All episode_ids must be strictly unique"
    scen_jobs = [j for j in jobs if j.get("is_scenario")]
    full_jobs = [j for j in jobs if not j.get("is_scenario")]
    assert len(scen_jobs) == 16  # 4 of 10 seed groups * group_k=4
    assert len(full_jobs) == 24
    assert all(j["turns"] == 40 and str(j.get("load_save", "")).endswith(".Civ5Save") for j in scen_jobs)
    assert all(j["turns"] == 360 and not j.get("load_save") for j in full_jobs)

    # 2. Truncated scenario reward MUST NOT dump r_tot onto last_t (GAE bootstraps V(s_last)!)
    turns = list(range(100, 141))
    r_trunc = worker.compute_causal_deity_v4_turn_rewards(
        turns,
        r_tot=1.25,
        cap_loss_turn=None,
        reward_v6_event=True,
        truncated=True,
    )
    assert abs(r_trunc[140]) < 0.05, f"Truncated episode must not dump r_tot onto last turn, got {r_trunc[140]}"

    r_trunc_cap = worker.compute_causal_deity_v4_turn_rewards(
        turns,
        r_tot=-0.50,
        cap_loss_turn=115,
        reward_v6_event=True,
        truncated=True,
    )
    assert r_trunc_cap[115] == pytest.approx(-0.36, abs=0.02)
    assert abs(r_trunc_cap[140]) < 0.05

    # 3. Remote command forwards scenario flags
    cmd = online_rl.build_remote_stream_actor_command(
        worker_script="/tmp/w.py",
        binary="/home/guido/civ5-work/bin/civ5-headless-fc-pure-v26_varlen-avx2",
        checkpoint="/tmp/latest.cvfc",
        hot_reload_dir="/tmp/hr",
        out_dir="/tmp/out",
        stop_file="/tmp/stop",
        worker_cap=8,
        mix_spec_json="{}",
        lineage_id="w13_scen",
        iteration=1,
        scenario_bank_dir="/tmp/scen_bank",
        scenario_share=0.35,
    )
    assert "--scenario-bank-dir /tmp/scen_bank" in cmd
    assert "--scenario-share 0.35" in cmd


def test_bug32_t100_cities_kill_switch_requires_z_score_guard_unless_catastrophic() -> None:
    """Bug #32 regression: relative `effective_min_t100_cities` must respect `min_rollout_z_score`
    so small-n Prince variance (wave13a iter3 n=7 z=0.83, iter4 n=14 z=1.44) never causes false
    rollbacks, while statistically significant drops (z>=1.645) and catastrophic 1-city lockups (<1.75) still trip."""
    # 1. Exact wave13a iter 3 (n=7, t100=2.571 vs base 3.043 n=47 -> z=0.83): MUST ADVANCE
    ks3 = online_rl.evaluate_inner_kill_switch(
        {
            "games_completed": 54,
            "cp_leak": 0,
            "dow_rate": 0.0,
            "bankrupt_turns_delta": -4.65,
            "t100_cities": 2.5714,
            "val_max_sub_kl": 0.022,
            "policy_entropy": 0.68,
            "prince_games": 7,
            "baseline_prince_games": 47,
            "prince_wr": 0.2857,
            "baseline_prince_wr": 0.3617,
        },
        iteration=3,
        baseline_t100_cities=3.0426,
    )
    assert not ks3.tripped, f"Small-n z=0.83 noise must NOT rollback: {ks3.reasons}"

    # 2. Exact wave13a iter 4 (n=14, t100=2.429 vs base 3.043 n=47 -> z=1.44): MUST ADVANCE
    ks4 = online_rl.evaluate_inner_kill_switch(
        {
            "games_completed": 38,
            "cp_leak": 0,
            "dow_rate": 0.026,
            "bankrupt_turns_delta": 0.32,
            "t100_cities": 2.4286,
            "val_max_sub_kl": 0.011,
            "policy_entropy": 0.67,
            "prince_games": 14,
            "baseline_prince_games": 47,
            "prince_wr": 0.5714,
            "baseline_prince_wr": 0.3617,
        },
        iteration=4,
        baseline_t100_cities=3.0426,
    )
    assert not ks4.tripped, f"Small-n z=1.44 noise must NOT rollback: {ks4.reasons}"

    # 3. Genuine statistically significant drop (n=25, t100=2.20 vs base 3.043 -> z=2.43 >= 1.645): MUST ROLLBACK
    ks_sig = online_rl.evaluate_inner_kill_switch(
        {
            "games_completed": 60,
            "cp_leak": 0,
            "dow_rate": 0.02,
            "bankrupt_turns_delta": 0.0,
            "t100_cities": 2.20,
            "val_max_sub_kl": 0.02,
            "policy_entropy": 0.68,
            "prince_games": 25,
            "baseline_prince_games": 47,
        },
        iteration=4,
        baseline_t100_cities=3.0426,
    )
    assert ks_sig.tripped and any("t100_cities" in r for r in ks_sig.reasons)

    # 4. Catastrophic 1-city lockup (< 1.75) even at small n=5: MUST ROLLBACK IMMEDIATELY
    ks_cat = online_rl.evaluate_inner_kill_switch(
        {
            "games_completed": 30,
            "cp_leak": 0,
            "dow_rate": 0.0,
            "bankrupt_turns_delta": 0.0,
            "t100_cities": 1.50,
            "val_max_sub_kl": 0.02,
            "policy_entropy": 0.68,
            "prince_games": 5,
            "baseline_prince_games": 47,
        },
        iteration=4,
        baseline_t100_cities=3.0426,
    )
    assert ks_cat.tripped and any("t100_cities" in r for r in ks_cat.reasons)


def test_bug33_scenario_bank_baseline_isolation_and_causal_merge_quota(tmp_path: Path) -> None:
    """Bug #33 regression: 40T scenario episodes must NEVER poison Turn-0 full-game baselines
    (t100_cities, t200_sci, bankrupt_turns, prince_wr), and merge_and_validate_npz_shards must
    causally cap scenario rows (turn[ep_start] > 0) while preserving full games and Prince floor."""
    import fc_online_actor_worker as worker

    # 1. Baseline telemetry isolation: mix 20 truncated 40T scenarios (t200_sci=0, bankrupt=3) with 4 full games
    games = [
        {
            "rc": 0, "cp_leak": 0, "difficulty": "king", "map": "Pangaea.lua",
            "is_scenario": True, "official_win": False, "seat_dows": 0,
            "bankrupt_turns": 3.0, "t100_cities": 2.0, "alive_t100": True, "t200_sci": 0.0, "end_turn": 120,
        }
        for _ in range(20)
    ] + [
        {
            "rc": 0, "cp_leak": 0, "difficulty": "prince", "map": "Archipelago.lua",
            "is_scenario": False, "official_win": True, "seat_dows": 0,
            "bankrupt_turns": 30.0, "t100_cities": 3.5, "alive_t100": True, "t200_sci": 160.0, "end_turn": 300,
        },
        {
            "rc": 0, "cp_leak": 0, "difficulty": "king", "map": "Pangaea.lua",
            "is_scenario": False, "official_win": False, "seat_dows": 0,
            "bankrupt_turns": 34.0, "t100_cities": 3.0, "alive_t100": True, "t200_sci": 140.0, "end_turn": 280,
        },
    ]
    tel = worker.aggregate_telemetry(games, rl_batch_path="", decisions=1000, engine_profile="v26_space_conv_r6")
    assert tel["scenario_games"] == 20 and tel["full_games"] == 2
    assert tel["rolling_t200_sci"] == pytest.approx(150.0), f"Scenarios poisoned t200_sci: {tel['rolling_t200_sci']}"
    assert tel["bankrupt_turns"] == pytest.approx(32.0), f"Scenarios poisoned bankrupt_turns: {tel['bankrupt_turns']}"
    assert tel["t100_cities"] == pytest.approx(3.5)
    assert tel["prince_wr"] == pytest.approx(1.0) and tel["prince_n"] == 1

    # Scenario-only chunk reports n=0 for full-game baselines so pooling skips it cleanly
    tel_sc_only = worker.aggregate_telemetry(games[:10], rl_batch_path="", decisions=500, engine_profile="v26_space_conv_r6")
    assert tel_sc_only["scenario_games"] == 10 and tel_sc_only["full_games"] == 0
    assert tel_sc_only["t200_sci_n"] == 0 and tel_sc_only["bankrupt_turns_n"] == 0 and tel_sc_only["all_t100_n"] == 0

    # 2. Strictly causal merge-time scenario quota (turn[ep_start] > 0) + Prince floor
    def _write_shard(path: Path, eps_spec: list[tuple[int, int, int, int]]) -> None:
        # eps_spec: list of (ep_id, diff_id, start_turn, n_rows)
        ep_ids, diff_ids, turns, dec_ids, dones, sub_ids = [], [], [], [], [], []
        for eid, did, t0, n_r in eps_spec:
            ep_ids.append(np.full(n_r, eid, dtype=np.int64))
            diff_ids.append(np.full(n_r, did, dtype=np.int64))
            turns.append(np.arange(t0, t0 + n_r, dtype=np.int32))
            dec_ids.append(np.arange(eid * 10000, eid * 10000 + n_r, dtype=np.int64))
            d = np.zeros(n_r, dtype=np.bool_)
            d[-1] = (t0 == 0)
            dones.append(d)
            sub_ids.append(np.full(n_r, 11, dtype=np.int32))
        np.savez(
            path,
            episode_id=np.concatenate(ep_ids),
            diff_id=np.concatenate(diff_ids),
            turn=np.concatenate(turns),
            decision_id=np.concatenate(dec_ids),
            done=np.concatenate(dones),
            sub_id=np.concatenate(sub_ids),
        )

    s_scen = tmp_path / "shard_scen.npz"
    s_full = tmp_path / "shard_full.npz"
    # 10 scenario episodes (100 rows each = 1000 rows, turn starts at 80) put FIRST
    _write_shard(s_scen, [(100 + i, 1, 80, 100) for i in range(10)])
    # 3 Prince full eps (100 rows each) + 8 King full eps (100 rows each)
    _write_shard(s_full, [(200 + i, 0, 0, 100) for i in range(3)] + [(300 + i, 1, 0, 100) for i in range(8)])

    out_npz = tmp_path / "merged.npz"
    meta = online_rl.merge_and_validate_npz_shards(
        [s_scen, s_full],
        out_npz,
        observed_cp_leak=0,
        max_decisions=1000,
        max_diff_row_shares={0: 0.33},
        min_diff_row_shares={0: 0.15},
        max_scenario_row_share=0.45,
    )
    assert meta["scenario_quota_applied"] is True
    assert 0.35 <= meta["scenario_row_share"] <= 0.45, f"Scenario share out of bounds: {meta}"
    assert meta["diff_row_share"]["prince"] >= 0.15
    assert meta["full_episodes"] >= 5 and meta["scenario_episodes"] == 4
    assert meta["false_terminal_flags"] == 0


def test_bug34_vram_safe_bptt_world_checkpoint_and_chunked_score_actions_exact_parity() -> None:
    """Bug #34 regression: <=28 GiB GPUs (e.g. L4 22 GB) enable checkpoint_world + chunked score_actions
    with 100% mathematically identical forward logits and backward gradients across world_blocks, mem_gru,
    and action_head (preventing L4 OOM on single oversized L=192 8-turn chunks)."""
    import torch
    import fc_real_bnw_rl as bnw_rl
    from civ_ai.civ5.models.pure_civformer import PureCivFormer

    cfg_l4 = bnw_rl.resolve_vram_checkpoint_config(22.03, bptt_len=8)
    assert cfg_l4["checkpoint_world"] is True
    assert cfg_l4["max_score_rows"][192] == 256
    cfg_a100 = bnw_rl.resolve_vram_checkpoint_config(40.0, bptt_len=8)
    assert cfg_a100["checkpoint_world"] is False and cfg_a100["max_score_rows"] == {}

    torch.manual_seed(1337)
    from civ_ai.civ5.training import pure_civformer_bc as bm
    model_ref = PureCivFormer(world_layers=1, action_layers=1, n_plans=10)
    model_ckpt = PureCivFormer(world_layers=1, action_layers=1, n_plans=10)
    model_ckpt.load_state_dict(model_ref.state_dict())
    model_ref.train()
    model_ckpt.train()

    n_dec = 10
    l_w = 64
    k_c = 8
    d_w_in = bm.D_WORLD_IN
    d_a_in = bm.D_ACT_IN
    d_c_in = bm.D_CAND_IN
    d_mem = model_ref.d_mem
    wf = torch.randn(n_dec, l_w, d_w_in)
    wt = torch.randint(0, 6, (n_dec, l_w), dtype=torch.uint8)
    wm = torch.zeros(n_dec, l_w, dtype=torch.bool)
    wm[:, :12] = True
    wqr = torch.randint(0, 10, (n_dec, l_w, 2), dtype=torch.int16)
    wrel_p = torch.zeros(n_dec, (l_w * l_w + 3) // 4, dtype=torch.uint8)
    mp = torch.randn(n_dec, d_mem) * 0.1
    af = torch.randn(n_dec, d_a_in)
    aqr = torch.randint(0, 10, (n_dec, 2), dtype=torch.int16)
    sid = torch.randint(0, 15, (n_dec,), dtype=torch.int64)
    cf = torch.randn(n_dec, k_c, d_c_in)
    cv = torch.randint(0, 16, (n_dec, k_c), dtype=torch.int64)
    cp = torch.randint(0, 12, (n_dec, k_c), dtype=torch.int64)
    cr = torch.randint(-3, 4, (n_dec, k_c, 2), dtype=torch.int16)
    cm = torch.ones(n_dec, k_c, dtype=torch.bool)

    ep_ids = np.ones(n_dec, dtype=np.int64)
    turns = np.array([1, 1, 2, 2, 3, 3, 4, 4, 5, 5], dtype=np.int64)
    chunks = bnw_rl.build_recurrent_turn_chunks(ep_ids, turns, np.arange(n_dec, dtype=np.int64), bptt_len=4, burn_in=1)
    cids = np.arange(chunks["n_chunks"], dtype=np.int64)

    def _unpack_dummy(packed, l_w_arg: int = 64):
        return torch.zeros((packed.shape[0], l_w_arg, l_w_arg), dtype=torch.long)

    def _no_amp(_dev, _bf16):
        import contextlib
        return contextlib.nullcontext()

    out_ref = bnw_rl.unroll_bptt_chunk_minibatch(
        model_ref, chunks, cids,
        wf=wf, wt=wt, wm=wm, wqr=wqr, wrel_p=wrel_p, mp=mp,
        plan_probs_override_t=None, map_w=64, dev=torch.device("cpu"),
        use_bf16=False, freeze_backbone=False,
        unpack_rel_fn=_unpack_dummy, autocast_ctx_fn=_no_amp,
        l_stored=l_w, checkpoint_world=False,
    )
    idx_r = out_ref["idx"]
    lg_ref = bnw_rl.score_actions_vram_safe(
        model_ref, out_ref["H_w"], wm[idx_r], wqr[idx_r], af[idx_r], aqr[idx_r], sid[idx_r],
        cf[idx_r], cv[idx_r], cp[idx_r], cr[idx_r], cm[idx_r],
        map_w=64, use_sdpa=True, max_chunk_rows=0,
    )
    loss_ref = (lg_ref ** 2).mean() + 0.1 * (out_ref["mem_n"] ** 2).mean()
    loss_ref.backward()

    out_ck = bnw_rl.unroll_bptt_chunk_minibatch(
        model_ckpt, chunks, cids,
        wf=wf, wt=wt, wm=wm, wqr=wqr, wrel_p=wrel_p, mp=mp,
        plan_probs_override_t=None, map_w=64, dev=torch.device("cpu"),
        use_bf16=False, freeze_backbone=False,
        unpack_rel_fn=_unpack_dummy, autocast_ctx_fn=_no_amp,
        l_stored=l_w, checkpoint_world=True,
    )
    idx_c = out_ck["idx"]
    lg_ck = bnw_rl.score_actions_vram_safe(
        model_ckpt, out_ck["H_w"], wm[idx_c], wqr[idx_c], af[idx_c], aqr[idx_c], sid[idx_c],
        cf[idx_c], cv[idx_c], cp[idx_c], cr[idx_c], cm[idx_c],
        map_w=64, use_sdpa=True, max_chunk_rows=3, use_checkpoint=True,
    )
    loss_ck = (lg_ck ** 2).mean() + 0.1 * (out_ck["mem_n"] ** 2).mean()
    loss_ck.backward()

    assert torch.allclose(lg_ref, lg_ck, atol=1e-5, rtol=1e-5), f"Max logit diff: {(lg_ref - lg_ck).abs().max()}"
    checked_params = 0
    for (n1, p1), (n2, p2) in zip(model_ref.named_parameters(), model_ckpt.named_parameters()):
        assert n1 == n2
        if p1.grad is not None:
            assert p2.grad is not None, f"Missing grad for {n2}"
            max_gd = float((p1.grad - p2.grad).abs().max().item())
            assert max_gd < 1e-5, f"Grad mismatch on {n1}: max_diff={max_gd}"
            checked_params += 1
    assert checked_params >= 20


def test_bug35_dynamic_gpu_train_timeout_and_l4_min_l_checkpointing() -> None:
    """Regression test (Bug #35): L4 BPTT=8 gets >=2700s SSH timeout (never killed at 900s),
    A100 BPTT=8 gets >=1800s, civ5-rl-learner-e1 is in GPU catalogs, and L4 skips redundant
    encode_world recomputation on L=64/96 while still checkpointing L>=128."""
    import fc_online_rl as online_rl
    import fc_fleet_catalog as catalog
    import fc_real_bnw_rl as bnw_rl

    assert "civ5-rl-learner-e1" in catalog.GPU_VMS
    assert "civ5-rl-learner-e1" in online_rl.DEFAULT_GPU_VMS
    assert online_rl.DEFAULT_GPU_VMS["civ5-rl-learner-e1"].machine_type == "a2-highgpu-1g"

    assert online_rl.resolve_gpu_train_timeout_sec("civ5-rl-l4-burst-e240dd", bptt_len=8, machine_type="g2-standard-12") >= 2700.0
    assert online_rl.resolve_gpu_train_timeout_sec("civ5-rl-gpu-v2", bptt_len=8, machine_type="g2-standard-16") >= 2700.0
    assert online_rl.resolve_gpu_train_timeout_sec("civ5-rl-learner", bptt_len=8, machine_type="a2-highgpu-1g") >= 1800.0
    assert online_rl.resolve_gpu_train_timeout_sec("civ5-rl-learner", bptt_len=1, machine_type="a2-highgpu-1g") >= 1200.0

    cfg_l4 = bnw_rl.resolve_vram_checkpoint_config(22.03, bptt_len=8)
    assert cfg_l4["checkpoint_world"] is True
    assert cfg_l4["checkpoint_world_min_l"] == 128
    cfg_a100 = bnw_rl.resolve_vram_checkpoint_config(40.0, bptt_len=8)
    assert cfg_a100["checkpoint_world"] is False
    assert cfg_a100["checkpoint_world_min_l"] == 0


def test_bug36_scenario_cold_start_grace_and_two_pool_chunk_selection() -> None:
    """Regression test (Bug #36): dedicated 420s cold-start grace waits past 90s for Turn-0 full games,
    and 2-pool selection prevents both 100%-scenario floods and 0%-scenario starvation."""
    import fc_online_rl as online_rl

    t0 = 1000.0
    deadline = t0 + 900.0
    np_grace, sc_grace = online_rl.compute_stream_grace_deadlines(t0, deadline, max_scenario_row_share=0.45)
    assert np_grace == pytest.approx(t0 + 90.0)
    assert sc_grace >= t0 + 420.0

    def _diff_fn(e):
        return (int(e["meta"].get("p_dec", 0)), int(e["meta"].get("np_dec", e["decisions"])))

    def _scen_fn(e):
        return (int(e["meta"].get("sc_dec", 0)), int(e["meta"].get("fu_dec", 0)))

    # At t0 + 95s (past 90s Prince grace!), 300k pure-scenario rows with 0 full games MUST NOT merge!
    scen_only = [
        {"chunk_id": f"sc_{i:02d}", "decisions": 10000, "meta": {"policy_iter": 0, "sc_dec": 10000, "fu_dec": 0, "p_dec": 0, "np_dec": 10000}}
        for i in range(30)
    ]
    assert not online_rl.is_staged_stream_ready_for_merge(
        now_ts=t0 + 95.0,
        accumulated_decisions=300000,
        poll_target_decisions=220000,
        staged_entries=scen_only,
        max_scenario_row_share=0.45,
        max_prince_row_share=0.33,
        non_prince_grace_deadline=np_grace,
        scenario_full_game_grace_deadline=sc_grace,
        entry_diff_fn=_diff_fn,
        entry_scen_fn=_scen_fn,
    )

    # Once full games arrive at t0 + 190s (150k full + 300k scenario), ready becomes True AND 2-pool
    # selection picks balanced full-game + scenario chunks (never 100% scenario, never 0% scenario!).
    full_chunks = [
        {"chunk_id": f"fu_{i:02d}", "decisions": 50000, "meta": {"policy_iter": 0, "sc_dec": 0, "fu_dec": 50000, "p_dec": 10000, "np_dec": 40000}}
        for i in range(6)  # 300k full games (even exceeding 260k target!)
    ]
    combined = scen_only + full_chunks
    assert online_rl.is_staged_stream_ready_for_merge(
        now_ts=t0 + 190.0,
        accumulated_decisions=600000,
        poll_target_decisions=220000,
        staged_entries=combined,
        max_scenario_row_share=0.45,
        max_prince_row_share=0.33,
        non_prince_grace_deadline=np_grace,
        scenario_full_game_grace_deadline=sc_grace,
        entry_diff_fn=_diff_fn,
        entry_scen_fn=_scen_fn,
    )
    sel, exc = online_rl.select_streaming_chunks_for_merge(
        combined,
        select_target_decisions=260000,
        max_prince_row_share=0.33,
        max_scenario_row_share=0.45,
        entry_diff_fn=_diff_fn,
        entry_scen_fn=_scen_fn,
    )
    sel_fu = sum(e["meta"]["fu_dec"] for e in sel)
    sel_sc = sum(e["meta"]["sc_dec"] for e in sel)
    assert sel_fu >= 140000, f"Expected full games selected, got {sel_fu}"
    assert 90000 <= sel_sc <= 140000, f"Expected balanced scenario chunks selected (not 0 or 300k), got {sel_sc}"
    assert len(exc) > 0


def test_bug37_two_pool_pull_budget_prevents_scenario_starvation_of_full_games() -> None:
    """Regression test (Bug #37): 2-pool streaming pull budget caps pure-scenario pulls, purges
    excess remote pure-scenario chunks so workers never deadlock at max_pending_chunks, and ALWAYS
    admits full-game-bearing chunks up to full_cap even after scenario pulls saturate."""
    import fc_online_rl as online_rl

    poll_cap, full_cap, scen_cap = online_rl.compute_stream_pull_budget_caps(
        220000, max_prince_row_share=0.33, max_scenario_row_share=0.45
    )
    assert poll_cap == 550000
    assert full_cap >= 440000
    assert 130000 <= scen_cap <= 180000

    # Simulate wave13b_v3 cold start: 50 pure-scenario chunks (12k each = 600k) arrive BEFORE full games!
    dec_claimed = 0
    full_claimed = 0
    scen_claimed = 0
    scen_fresh_claimed = 0
    pulled_scen = 0
    purged_scen = 0
    for _ in range(50):
        act, reason = online_rl.decide_stream_chunk_pull_action(
            c_scen_dec=12000,
            c_full_dec=0,
            c_policy_iter=0,
            ref_policy_iter=0,
            max_scenario_row_share=0.45,
            poll_dec_claimed=dec_claimed,
            poll_dec_budget_cap=poll_cap,
            poll_full_dec_claimed=full_claimed,
            poll_full_dec_budget_cap=full_cap,
            poll_scen_dec_claimed=scen_claimed,
            poll_scen_dec_claimed_fresh=scen_fresh_claimed,
            poll_scen_dec_budget_cap=scen_cap,
        )
        if act == "pull":
            pulled_scen += 1
            dec_claimed += 12000
            scen_claimed += 12000
            scen_fresh_claimed += 12000
        elif act == "purge_remote":
            assert reason == "excess_scenario_cap"
            purged_scen += 1
        else:
            pytest.fail(f"Unexpected action {act!r} ({reason}) for pure-scenario burst")

    # Staging never bloats to 554k; excess pure-scenario chunks are purged on workers cleanly.
    assert 12 <= pulled_scen <= 15
    assert purged_scen == 50 - pulled_scen
    assert scen_claimed < 200000

    # Now full-game-bearing chunks arrive (even if total dec_claimed were somehow >= poll_cap!).
    for c_sc, c_fu in [(5000, 35000), (0, 69000)]:
        act, reason = online_rl.decide_stream_chunk_pull_action(
            c_scen_dec=c_sc,
            c_full_dec=c_fu,
            c_policy_iter=0,
            ref_policy_iter=0,
            max_scenario_row_share=0.45,
            poll_dec_claimed=max(dec_claimed, poll_cap + 10000),
            poll_dec_budget_cap=poll_cap,
            poll_full_dec_claimed=full_claimed,
            poll_full_dec_budget_cap=full_cap,
            poll_scen_dec_claimed=scen_claimed,
            poll_scen_dec_claimed_fresh=scen_fresh_claimed,
            poll_scen_dec_budget_cap=scen_cap,
        )
        assert act == "pull", f"Full-game chunk MUST be pulled regardless of scenario saturation, got {act} ({reason})"
        full_claimed += c_fu

    # Fresh cur_policy pure-scenario chunk still admitted when staged scenarios are lag-1 (fresh=0).
    act_fresh, _ = online_rl.decide_stream_chunk_pull_action(
        c_scen_dec=12000,
        c_full_dec=0,
        c_policy_iter=2,
        ref_policy_iter=2,
        max_scenario_row_share=0.45,
        poll_dec_claimed=scen_cap + 5000,
        poll_dec_budget_cap=poll_cap,
        poll_full_dec_claimed=0,
        poll_full_dec_budget_cap=full_cap,
        poll_scen_dec_claimed=scen_cap + 5000,
        poll_scen_dec_claimed_fresh=0,
        poll_scen_dec_budget_cap=scen_cap,
    )
    assert act_fresh == "pull"

    # Legacy non-scenario behavior preserved when max_scenario_row_share is None.
    act_leg, reason_leg = online_rl.decide_stream_chunk_pull_action(
        c_scen_dec=0,
        c_full_dec=50000,
        c_policy_iter=0,
        ref_policy_iter=0,
        max_scenario_row_share=None,
        poll_dec_claimed=550000,
        poll_dec_budget_cap=550000,
        poll_full_dec_claimed=550000,
        poll_full_dec_budget_cap=550000,
        poll_scen_dec_claimed=0,
        poll_scen_dec_claimed_fresh=0,
        poll_scen_dec_budget_cap=0,
    )
    assert (act_leg, reason_leg) == ("stop_vm", "decision_budget_cap")


def test_bug38_truncated_scenario_decision_gae_smdp_and_oof_warmfit_bootstrap() -> None:
    """Bug #38 regression:
    1. `compute_decision_level_turn_gae` bootstraps V(s_{T_end}) on truncated non-terminal episodes
       (`done[-1]==False`, e.g. 40T siege scenarios), preventing advantage sign inversion and critic
       target collapse vs dead terminal episodes.
    2. `compute_smdp_plan_advantages` bootstraps V(s_{T_end}) on the final option of truncated episodes.
    3. `run_oof_cold_start_critic_warmfit` excludes truncated rows from OOF fit targets while still
       predicting leak-free OOF `old_val` for truncated episodes.
    """
    import torch
    from civ_ai.civ5.models.pure_civformer import PureCivFormer, hl_gauss_loss
    from civ_ai.civ5.models.recurrent_plan import compute_smdp_plan_advantages
    from civ_ai.civ5.training.rl_methodology_fixes import compute_decision_level_turn_gae
    import fc_real_bnw_rl as bnw_rl

    # 1. Surviving 40T truncated siege scenario (V=+0.25, r=0, done=False) vs dead terminal scenario (V=-0.35, r=-0.36, done=True)
    n_surv = 40
    n_dead = 20
    r = np.concatenate([np.zeros(n_surv, dtype=np.float64), np.concatenate([np.zeros(n_dead - 1), [-0.36]])])
    v = np.concatenate([np.full(n_surv, 0.25, dtype=np.float64), np.full(n_dead, -0.35, dtype=np.float64)])
    t = np.concatenate([np.arange(100, 100 + n_surv, dtype=np.int64), np.arange(100, 100 + n_dead, dtype=np.int64)])
    d = np.concatenate([np.zeros(n_surv, dtype=np.bool_), np.concatenate([np.zeros(n_dead - 1, dtype=np.bool_), [True]])])
    ep = np.concatenate([np.full(n_surv, 1001, dtype=np.int64), np.full(n_dead, 1002, dtype=np.int64)])

    adv_fix, ret_fix = compute_decision_level_turn_gae(r, v, t, d, episode_ids=ep, gamma=0.9985, lam=0.99, normalize=False)
    # Truncated survivor return MUST stay near +0.25 (bootstrapped), NOT collapse to 0.0!
    assert float(ret_fix[n_surv - 1]) == pytest.approx(0.9985 * 0.25, abs=1e-9)
    assert float(ret_fix[:n_surv].mean()) > 0.20
    # Advantage on surviving truncated episode must NOT suffer huge negative -0.25 zero-bootstrap shock!
    assert float(adv_fix[n_surv - 1]) == pytest.approx((0.9985 - 1.0) * 0.25, abs=1e-9)
    assert float(adv_fix[:n_surv].mean()) > -0.02

    # 2. SMDP plan advantages also bootstrap final truncated option!
    opt_adv, opt_ret, rev_m = compute_smdp_plan_advantages(
        r, v, t, d, episode_ids=ep, commit_interval=10, gamma=0.9985, lam_opt=0.0
    )
    surv_revs = np.flatnonzero(rev_m[:n_surv])
    assert surv_revs.size >= 2
    last_surv_rev = int(surv_revs[-1])
    k_last = n_surv - last_surv_rev
    assert float(opt_ret[last_surv_rev]) == pytest.approx((0.9985 ** k_last) * 0.25, abs=1e-9)
    assert float(opt_adv[last_surv_rev]) == pytest.approx(((0.9985 ** k_last) - 1.0) * 0.25, abs=1e-9)

    # 3. OOF cold-start warmfit excludes truncated episodes from fit targets while predicting OOF old_val for them
    torch.manual_seed(7)
    model = PureCivFormer(world_layers=1, action_layers=1, n_plans=10)
    # 4 complete episodes (ret=+1.2) + 4 truncated episodes (unbootstrapped ret=-0.5)
    n_tot = 32
    ep_ids = np.repeat(np.arange(1, 9, dtype=np.int64), 4)
    comp_mask = ep_ids <= 4  # first 4 eps complete, last 4 eps truncated
    ret_t = torch.where(torch.from_numpy(comp_mask), torch.full((n_tot,), 1.2), torch.full((n_tot,), -0.5))
    old_val_in = torch.zeros((n_tot,), dtype=torch.float32)
    train_idx = torch.arange(n_tot, dtype=torch.long)
    wf = torch.zeros((n_tot, 64, int(model.world_in_fc1.in_features)), dtype=torch.float32)
    wt = torch.zeros((n_tot, 64), dtype=torch.long)
    wm = torch.zeros((n_tot, 64), dtype=torch.bool)
    wm[:, :4] = True
    wqr = torch.zeros((n_tot, 64, 2), dtype=torch.long)
    wrel_p = torch.zeros((n_tot, 64 * 64 // 4), dtype=torch.uint8)
    mp = torch.zeros((n_tot, int(model.mem_to_tok.in_features)), dtype=torch.float32)
    wl = torch.full((n_tot,), 64, dtype=torch.long)

    import contextlib
    oof_v, info = bnw_rl.run_oof_cold_start_critic_warmfit(
        model,
        train_idx,
        ep_ids,
        old_val_in,
        ret_t,
        v_win_min_eff=-1.5,
        v_win_max_eff=3.8,
        wf=wf,
        wt=wt,
        wm=wm,
        wqr=wqr,
        wrel_p=wrel_p,
        mp=mp,
        plan_probs_override_t=None,
        world_len_t=wl,
        l_world_stored=64,
        map_w=40,
        minibatch_size=8,
        dev=torch.device("cpu"),
        use_bf16=False,
        autocast_ctx_fn=lambda *a, **kw: contextlib.nullcontext(),
        hl_gauss_loss_fn=hl_gauss_loss,
        max_steps_per_fold=8,
        lr=5e-3,
        complete_row_mask_np=comp_mask,
    )
    assert info["ran"] is True
    assert info["n_complete_episodes"] == 4
    assert info["n_truncated_episodes"] == 4
    # Because OOF fit ONLY trained on complete episodes (ret=+1.2), predicted OOF old_val for
    # truncated episodes MUST move strongly positive (> +0.5), NOT down toward unbootstrapped -0.5!
    assert float(oof_v[~comp_mask].mean().item()) > 0.5


def test_bug39_archipelago_wr_never_falls_back_to_king_emperor_when_prince_n_is_zero() -> None:
    """Bug #39 regression: when a lineage tracks Prince-only Archipelago baselines (`require_prince_only=True`)
    and a batch happens to contain 0 Prince Archipelago games (`prince_arch_n=0`) alongside 14 King/Emperor
    Archipelago losses (`all_arch_wr=0.0`), `resolve_pooled_archipelago_wr` MUST return `(None, 0)` so
    `evaluate_inner_kill_switch` skips `archipelago_wr_ratio` instead of tripping a false rollback."""
    import fc_online_rl as online_rl

    # Repro exact wave13b_v5 Iter 3 state: baseline Prince Arch 6/16 (0.375), cur Prince Arch 0/0, King Arch 0/14
    wr, n_g = online_rl.resolve_pooled_archipelago_wr(
        prince_arch_n=0,
        prince_arch_wr=None,
        all_arch_n=14,
        all_arch_wr=0.0,
        require_prince_only=True,
    )
    assert wr is None and n_g == 0

    ks = online_rl.evaluate_inner_kill_switch(
        online_rl.OnlineTelemetry(
            decisions=258818,
            games_completed=197,
            cp_leak=0,
            dow_rate=0.0,
            t100_cities=2.94,
            val_max_sub_kl=0.0158,
            policy_entropy=0.68,
            prince_wr=None,
            prince_games=0,
            archipelago_wr=wr,
            archipelago_games=n_g,
        ),
        baseline_prince_wr=0.375,
        baseline_prince_games=16,
        baseline_archipelago_wr=0.375,
        baseline_archipelago_games=16,
        baseline_t100_cities=2.75,
    )
    assert not ks.tripped, f"Unexpected false rollback: {ks.reasons}"

    # When Prince Archipelago games ARE present, Prince-only WR is returned
    wr_p, n_p = online_rl.resolve_pooled_archipelago_wr(
        prince_arch_n=6,
        prince_arch_wr=0.5,
        all_arch_n=20,
        all_arch_wr=0.15,
        require_prince_only=True,
    )
    assert wr_p == pytest.approx(0.5) and n_p == 6

    # Non-Prince lineage (`require_prince_only=False`) still falls back to pooled all-difficulty WR
    wr_all, n_all = online_rl.resolve_pooled_archipelago_wr(
        prince_arch_n=0,
        prince_arch_wr=None,
        all_arch_n=14,
        all_arch_wr=0.25,
        require_prince_only=False,
    )
    assert wr_all == pytest.approx(0.25) and n_all == 14


def test_bug40_scenario_readiness_floor_and_balanced_lagged_chunk_pruning(tmp_path: Path) -> None:
    """Bug #40 regression:
    1) `is_staged_stream_ready_for_merge` MUST NOT merge a 0%-scenario full-game backlog before
       `scenario_full_game_grace_deadline` when `max_scenario_row_share` is active.
    2) `prune_local_stream_chunks` MUST preserve at least 1 newest scenario-bearing AND 1 newest
       full-game-bearing lagged chunk when capping lagged chunks (`max_lagged_keep >= 2`), preventing
       late t>=250 full-game chunks from evicting all lagged scenario chunks."""
    import os
    import fc_online_rl as online_rl
    import fc_online_actor_worker as worker

    t0 = 1000.0
    np_grace, sc_grace = online_rl.compute_stream_grace_deadlines(t0, t0 + 1800.0, max_scenario_row_share=0.45)
    _diff = lambda e: (int(e["meta"].get("p_dec", 0)), int(e["meta"].get("np_dec", 0)))
    _scen = lambda e: (int(e["meta"].get("sc_dec", 0)), int(e["meta"].get("fu_dec", 0)))

    # 300k lag-1 full-game rows with 0 scenarios MUST NOT trigger instant merge at t0 + 5s!
    full_only = [
        {"chunk_id": f"fu_{i:02d}", "decisions": 50000, "meta": {"policy_iter": 1, "sc_dec": 0, "fu_dec": 50000, "p_dec": 10000, "np_dec": 40000}}
        for i in range(6)
    ]
    assert not online_rl.is_staged_stream_ready_for_merge(
        now_ts=t0 + 5.0,
        accumulated_decisions=300000,
        poll_target_decisions=220000,
        staged_entries=full_only,
        max_scenario_row_share=0.45,
        max_prince_row_share=0.33,
        non_prince_grace_deadline=np_grace,
        scenario_full_game_grace_deadline=sc_grace,
        entry_diff_fn=_diff,
        entry_scen_fn=_scen,
    )

    # Once >= 50% of scenario quota (~50k+ rows) arrives, merge becomes ready immediately!
    scen_chunks = [
        {"chunk_id": f"sc_{i:02d}", "decisions": 12000, "meta": {"policy_iter": 2, "sc_dec": 12000, "fu_dec": 0, "p_dec": 0, "np_dec": 12000}}
        for i in range(5)  # 60k scenario decisions >= floor(220000 * 0.45 * 0.5) = 49500
    ]
    assert online_rl.is_staged_stream_ready_for_merge(
        now_ts=t0 + 35.0,
        accumulated_decisions=360000,
        poll_target_decisions=220000,
        staged_entries=full_only + scen_chunks,
        max_scenario_row_share=0.45,
        max_prince_row_share=0.33,
        non_prince_grace_deadline=np_grace,
        scenario_full_game_grace_deadline=sc_grace,
        entry_diff_fn=_diff,
        entry_scen_fn=_scen,
    )

    # Worker-side lagged eviction: 3 earlier scenario chunks + 3 later full-game chunks at policy_iter=1,
    # hot-reloaded to cur_policy_iter=2 with max_pending_chunks=8 (max_lagged_keep=2).
    chunks_dir = tmp_path / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    for idx in range(6):
        is_scen = idx < 3
        jp = chunks_dir / f"chunk_0_{idx:06d}.json"
        npz_p = chunks_dir / f"chunk_0_{idx:06d}.npz"
        npz_p.write_bytes(b"NPZ")
        jp.write_text(
            json.dumps({
                "policy_iter": 1,
                "cp_leak": 0,
                "scenario_decisions": 15000 if is_scen else 0,
                "full_decisions": 0 if is_scen else 30000,
                "npz_path": str(npz_p),
            }),
            encoding="utf-8",
        )
        os.utime(jp, (1000 + idx * 10, 1000 + idx * 10))

    stats = worker.prune_local_stream_chunks(
        chunks_dir,
        cur_policy_iter=2,
        max_policy_lag=1,
        max_pending_chunks=8,
    )
    assert stats["lagged_evicted"] == 4
    remaining = sorted(p.name for p in chunks_dir.glob("*.json"))
    # Must preserve newest scenario chunk (chunk_0_000002.json) AND newest full chunk (chunk_0_000005.json)!
    assert remaining == ["chunk_0_000002.json", "chunk_0_000005.json"]


def test_bug41_full_game_only_stale_drop_bias_avoids_scenario_false_quarantine() -> None:
    """Bug #41 regression: 40T reloaded siege scenarios (which end <T150 in ~23s with 0 stale drops)
    MUST NOT dilute `t_lt_150` to 0.0 and falsely quarantine healthy mixed waves, while genuine
    long-game drop bias on Turn-0 full games is still strictly rejected."""
    import fc_learning_integrity_gate as gate
    import fc_online_actor_worker as worker

    # Worker aggregate_telemetry separates full_games_by_turn from scenario-inflated games_by_turn
    tel = worker.aggregate_telemetry(
        [
            {"rc": 0, "cp_leak": 0, "end_turn": 110, "is_scenario": True, "difficulty": "king", "map": "Pangaea.lua"},
            {"rc": 0, "cp_leak": 0, "end_turn": 120, "is_scenario": True, "difficulty": "king", "map": "Pangaea.lua"},
            {"rc": 0, "cp_leak": 0, "end_turn": 130, "is_scenario": False, "difficulty": "king", "map": "Pangaea.lua"},
            {"rc": 0, "cp_leak": 0, "end_turn": 280, "is_scenario": False, "difficulty": "king", "map": "Pangaea.lua"},
        ],
        rl_batch_path="/tmp/b.npz",
        decisions=5000,
        engine_profile="v26_space_conv_r6",
    )
    assert tel["games_by_turn"] == {"t_lt_150": 3, "t_150_249": 0, "t_ge_250": 1}
    assert tel["full_games_by_turn"] == {"t_lt_150": 1, "t_150_249": 0, "t_ge_250": 1}

    # Mixed wave where 98 t_lt_150 games are scenarios (0 drops) while full games have proportional drop rate
    healthy_mixed = {
        "false_terminal_flags": 0,
        "unit_order_row_share": 0.33,
        "unit_orders_war_eligible": 1000,
        "unit_orders_war_retained": 1000,
        "cap_loss_games": 20,
        "cap_loss_on_capture_turn_hits": 20,
        "games_by_turn": {"t_lt_150": 108, "t_150_249": 46, "t_ge_250": 35},
        "stale_dropped_by_turn": {"t_lt_150": 3, "t_150_249": 2, "t_ge_250": 15},
        "full_games_by_turn": {"t_lt_150": 10, "t_150_249": 12, "t_ge_250": 35},
        "full_stale_dropped_by_turn": {"t_lt_150": 3, "t_150_249": 2, "t_ge_250": 15},
    }
    res_ok = gate.check_batch_preflight_health(healthy_mixed)
    assert res_ok["ok"] is True, f"Healthy mixed wave falsely quarantined: {res_ok['reasons']}"

    # True long-game bias on full games MUST still be quarantined!
    biased_full = {
        **healthy_mixed,
        "full_stale_dropped_by_turn": {"t_lt_150": 1, "t_150_249": 2, "t_ge_250": 30},
    }
    res_bad = gate.check_batch_preflight_health(biased_full)
    assert res_bad["ok"] is False
    assert any("policy_lag_long_game_drop_bias" in r for r in res_bad["reasons"])


def test_bug42_double_spot_gpu_preemption_recovers_via_fallback_burst(tmp_path: Path) -> None:
    """Bug #42 regression: when a Spot GPU VM is preempted TWICE in the same iteration (repro of
    wave13c_v3 Iter 3 crash on civ5-rl-learner), `_default_train_step` MUST attempt a 3rd try and
    pass `prefer_fallback_burst=True` on the 2nd preemption instead of crashing the wave."""
    import fc_online_rl as online_rl

    init_cvfc = tmp_path / "init.cvfc"
    init_cvfc.write_bytes(b"CVFC_INIT")
    out_cvfc = tmp_path / "pi_0003.cvfc"
    cfg = online_rl.OnlineRLConfig(
        lineage_id="t_bug42_double_preempt",
        work_dir=tmp_path / "run",
        init_cvfc=init_cvfc,
        dry_run=False,
    )
    ctrl = online_rl.OnlineRLLineage(cfg)
    node_a100 = online_rl.VMNode(name="civ5-rl-learner", zone="us-central1-a", kind="gpu", hourly_usd=1.10)
    node_l4 = online_rl.VMNode(name="civ5-rl-l4-burst-abc123", zone="us-east1-b", kind="gpu", hourly_usd=0.35, is_burst=True)
    ctrl.fleet.active_gpu_vm = {"node": node_a100, "name": node_a100.name, "zone": node_a100.zone, "ip": "10.128.0.6"}

    rec_calls: List[Tuple[str, bool]] = []

    def _fake_recover(*, note: str = "", prefer_fallback_burst: bool = False) -> Dict[str, Any]:
        rec_calls.append((note, bool(prefer_fallback_burst)))
        if not prefer_fallback_burst:
            ctrl.fleet.active_gpu_vm = {"node": node_a100, "name": node_a100.name, "zone": node_a100.zone, "ip": "10.128.0.6"}
        else:
            ctrl.fleet.active_gpu_vm = {"node": node_l4, "name": node_l4.name, "zone": node_l4.zone, "ip": "10.142.0.55"}
        return ctrl.fleet.active_gpu_vm

    attempts = {"n": 0}

    def _fake_once(iteration, ic, ac, oc, tel, c):
        attempts["n"] += 1
        if attempts["n"] in (1, 2):
            raise RuntimeError("GPU train step failed on civ5-rl-learner (rc=255): Connection timed out")
        assert ctrl.fleet.active_gpu_vm["name"] == "civ5-rl-l4-burst-abc123"
        return oc, tel

    ctrl.fleet.recover_preempted_gpu_vm = _fake_recover  # type: ignore[method-assign]
    ctrl._run_gpu_train_step_once = _fake_once  # type: ignore[method-assign]

    tel = online_rl.OnlineTelemetry(decisions=250000, games_completed=200)
    produced, _ = ctrl._default_train_step(3, init_cvfc, init_cvfc, out_cvfc, tel, cfg)
    assert produced == out_cvfc
    assert attempts["n"] == 3
    assert rec_calls == [
        ("t_bug42_double_preempt:iter3", False),
        ("t_bug42_double_preempt:iter3", True),
    ]


def test_bug72_select_streaming_chunks_honors_prince_floor_under_king_surplus() -> None:
    """Regression test (Bug #72): when pure King/Emperor chunks exceed `select_target_decisions`,
    `select_streaming_chunks_for_merge` MUST reserve newest-policy Prince-bearing chunks up to
    `min_prince_row_share` first so `merge_and_validate_npz_shards`'s floor is never starved to 0%."""
    import fc_online_rl as online_rl

    def _diff_fn(e):
        m = e["meta"]
        return int(m["p_dec"]), int(m["np_dec"])

    def _scen_fn(e):
        m = e["meta"]
        return int(m["sc_dec"]), int(m["fu_dec"])

    # Exact live pattern from realbnw_w14a_w7_ppo iter 3/4: >300k pure King/Emperor chunks + 72k Prince chunks
    # all at the same newest policy_iter=2.
    king_only = [
        {
            "chunk_id": f"ke_{i:02d}",
            "decisions": 26000,
            "meta": {"policy_iter": 2, "p_dec": 0, "np_dec": 26000, "sc_dec": 0, "fu_dec": 26000},
        }
        for i in range(13)  # 338k pure King/Emperor
    ]
    prince_bearing = [
        {
            "chunk_id": f"pr_{i:02d}",
            "decisions": 24000,
            "meta": {"policy_iter": 2, "p_dec": 15000, "np_dec": 9000, "sc_dec": 0, "fu_dec": 24000},
        }
        for i in range(4)  # 60k Prince + 36k non-Prince
    ]
    stale_prince = [
        {
            "chunk_id": "pr_stale",
            "decisions": 30000,
            "meta": {"policy_iter": 1, "p_dec": 30000, "np_dec": 0, "sc_dec": 0, "fu_dec": 30000},
        }
    ]
    staged = king_only + prince_bearing + stale_prince

    # Without min_prince_row_share (legacy behavior), pure King/Emperor chunks starve Prince to 0.
    sel_legacy, _ = online_rl.select_streaming_chunks_for_merge(
        staged,
        select_target_decisions=260000,
        max_prince_row_share=0.33,
        max_scenario_row_share=None,
        entry_diff_fn=_diff_fn,
        entry_scen_fn=_scen_fn,
    )
    assert sum(e["meta"]["p_dec"] for e in sel_legacy) == 0

    # With min_prince_row_share=0.15 (target floor = 39,000), newest-policy Prince chunks are reserved
    # AND enough non-Prince decisions are still included to fill the 260k target!
    sel_fixed, exc_fixed = online_rl.select_streaming_chunks_for_merge(
        staged,
        select_target_decisions=260000,
        max_prince_row_share=0.33,
        max_scenario_row_share=None,
        entry_diff_fn=_diff_fn,
        entry_scen_fn=_scen_fn,
        min_prince_row_share=0.15,
    )
    sel_p = sum(e["meta"]["p_dec"] for e in sel_fixed)
    sel_np = sum(e["meta"]["np_dec"] for e in sel_fixed)
    assert sel_p >= 39000, f"Expected >= 39k Prince rows reserved, got {sel_p}"
    assert sel_np >= 174200, f"Expected >= 67% non-Prince rows alongside Prince floor, got {sel_np}"
    assert all(e["chunk_id"] != "pr_stale" for e in sel_fixed), "Must prefer newest policy_iter=2 over stale iter=1"
    assert len(sel_fixed) + len(exc_fixed) == len(staged)

    # Also verify scenario-bank 2-pool mode reserves full-game Prince chunks without starving scenarios.
    scen_chunks = [
        {
            "chunk_id": f"sc_{i:02d}",
            "decisions": 20000,
            "meta": {"policy_iter": 2, "p_dec": 0, "np_dec": 20000, "sc_dec": 20000, "fu_dec": 0},
        }
        for i in range(8)
    ]
    sel_sc_mode, exc_sc_mode = online_rl.select_streaming_chunks_for_merge(
        staged + scen_chunks,
        select_target_decisions=260000,
        max_prince_row_share=0.33,
        max_scenario_row_share=0.35,
        entry_diff_fn=_diff_fn,
        entry_scen_fn=_scen_fn,
        min_prince_row_share=0.15,
    )
    assert sum(e["meta"]["p_dec"] for e in sel_sc_mode) >= 39000
    assert sum(e["meta"]["sc_dec"] for e in sel_sc_mode) >= 80000
    assert sum(e["meta"]["fu_dec"] for e in sel_sc_mode) >= 160000
    assert len(sel_sc_mode) + len(exc_sc_mode) == len(staged) + len(scen_chunks)


def test_bug73_prince_archipelago_baseline_refuses_zero_or_tiny_latch_and_warns_inert() -> None:
    """Bug #73 (Council F1): `_maybe_latch_wr_baseline` must never permanently latch a 0.0
    or tiny-n (<8 games) Prince/Archipelago win-rate baseline, must upgrade a legacy 0.0
    baseline when a valid positive reference arrives, and `evaluate_inner_kill_switch` must
    flag inert 0.0 baselines instead of silently pretending the guardrail is active."""
    import fc_online_rl as online_rl

    # 1. Refuses 0.0 latch even at n=17 (Arm B iter 2 repro)
    base, n = online_rl._maybe_latch_wr_baseline(None, None, 0.0, 17, min_games=8)
    assert base is None and n is None

    # 2. Refuses tiny-sample positive latch (n=2 < 8, Arm A iter 8 repro)
    base, n = online_rl._maybe_latch_wr_baseline(None, None, 1.0, 2, min_games=8)
    assert base is None and n is None

    # 3. Upgrades legacy manifest 0.0 baseline once valid positive sample arrives (n>=8)
    base, n = online_rl._maybe_latch_wr_baseline(0.0, 17, 0.55, 20, min_games=8)
    assert base == pytest.approx(0.55) and n == 20

    # 4. Once valid positive baseline is latched, does not overwrite it on later iterations
    base2, n2 = online_rl._maybe_latch_wr_baseline(base, n, 0.20, 20, min_games=8)
    assert base2 == pytest.approx(0.55) and n2 == 20

    # 5. evaluate_inner_kill_switch flags inert 0.0 baselines explicitly in telemetry_warnings
    tel = online_rl.OnlineTelemetry(
        decisions=250000, games_completed=49, cp_leak=0, dow_rate=0.0, t100_cities=3.6,
        val_max_sub_kl=0.04, policy_entropy=0.65,
        prince_wr=0.0, prince_games=17, archipelago_wr=0.0, archipelago_games=17,
    )
    ks_zero_base = online_rl.evaluate_inner_kill_switch(
        tel, iteration=2,
        baseline_prince_wr=0.0, baseline_prince_games=17,
        baseline_archipelago_wr=0.0, baseline_archipelago_games=17,
    )
    assert ks_zero_base.metrics.get("prince_guard_inert") is True
    assert ks_zero_base.metrics.get("archipelago_guard_inert") is True
    warns = ks_zero_base.metrics.get("telemetry_warnings", [])
    assert "prince_baseline_zero_guard_inert" in warns
    assert "archipelago_baseline_zero_guard_inert" in warns

    # 6. With valid positive baseline latched, real collapse trips BOTH Prince & Archipelago guards
    ks_active = online_rl.evaluate_inner_kill_switch(
        tel, iteration=3,
        baseline_prince_wr=0.55, baseline_prince_games=20,
        baseline_archipelago_wr=0.55, baseline_archipelago_games=20,
    )
    assert ks_active.tripped is True
    assert any("prince_wr_drop_pp" in r for r in ks_active.reasons)
    assert any("archipelago_wr_ratio" in r for r in ks_active.reasons)




















def test_sparse_gae_discounts_elapsed_time_and_preserves_truncation():
    from civ_ai.civ5.training.rl_methodology_fixes import compute_decision_level_turn_gae
    adv, ret = compute_decision_level_turn_gae(
        [0., 0., 1., 0.], [0., 0., .4, .5], [3, 3, 9, 1], [False, False, True, False],
        episode_ids=[1, 1, 1, 2], gamma=.9, lam=.8, normalize=False)
    expected = .9 ** 6 * .4 + (.9 * .8) ** 6 * .6
    assert adv[:2] == pytest.approx([expected, expected])
    assert ret[2:] == pytest.approx([1., .45])


def test_r6_accrued_debt_monotone_across_survival_gates():
    import fc_online_actor_worker as w
    for debt in (0, 30, 60, 100):
        scores = []
        for c in range(145, 206):
            rows = {t: dict(cities=3 - (t >= c), science=100, population=36,
                            gold=0, gpt=-6 if 30 <= t < 30 + debt else 0) for t in range(301)}
            game = dict(end_turn=300, cap_loss_turn=c, cap_lost=True, term_alive=True, cities_lost=1,
                        bankrupt_turns=debt, reward_v6_event=True,
                        snapshots={f"t{t}": rows[t] for t in (50, 100, 150, 200)})
            total = w.compute_deity_v4_monotone_episode_reward(game)
            rewards = w.compute_causal_deity_v4_turn_rewards(
                rows, total, seat_rows=rows, cap_loss_turn=c, reward_v6_event=True)
            scores.append(sum(.9985 ** t * r for t, r in rewards.items()))
        assert min(np.diff(scores)) >= -1e-9


def test_critic_free_crn_grpo_weight_and_vf_coef_wiring(tmp_path: Path) -> None:
    """Verify crn_grpo_weight=1.0 produces 100% critic-free exact same-seed group advantages and CLI forwards --vf-coef / --crn-grpo-weight."""
    # 4 episodes on the same (diff=1, seed=42): 1 winner (ret=3.0) and 3 losers (ret=0.0),
    # with deliberately adversarial raw_adv (critic noise opposite to real outcome!)
    n_ep = 4
    turns_per_ep = 3
    n = n_ep * turns_per_ep
    train_idx = torch.arange(n, dtype=torch.long)
    raw_adv = torch.tensor(
        [-9.0, -9.0, -9.0, +5.0, +5.0, +5.0, +2.0, +2.0, +2.0, +2.0, +2.0, +2.0],
        dtype=torch.float32,
    )
    ret = torch.tensor(
        [3.0, 2.9, 2.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        dtype=torch.float32,
    )
    diff_id = torch.ones(n, dtype=torch.long)
    seed_t = torch.full((n,), 42, dtype=torch.long)
    ep_id = torch.tensor([1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4], dtype=torch.long)
    turn_t = torch.tensor([0, 1, 2] * n_ep, dtype=torch.long)

    adv_cf, stats_cf = bnw_rl.normalize_training_advantages(
        train_idx, raw_adv, ret, diff_id, seed_t, ep_id,
        crn_grpo=True, crn_grpo_weight=1.0, min_group_episodes=4, min_group_decisions=4,
        turn_t=turn_t,
    )
    assert stats_cf["crn_grpo_multi_ep_groups"] == 1
    assert stats_cf["crn_grpo_multi_ep_frac"] == pytest.approx(1.0)
    # Critic noise (-9.0 on winner) MUST be 100% ignored when crn_grpo_weight=1.0!
    assert (adv_cf[:3] > 1.0).all()
    assert (adv_cf[3:] < 0.0).all()
    assert torch.allclose(adv_cf[:3], adv_cf[0].expand(3))

    # CLI & OnlineRLConfig pass-through for --crn-grpo-weight and --vf-coef
    ap = online_rl.build_arg_parser()
    args = ap.parse_args(["plan", "--lineage-id", "grpo_cf", "--loss", "cispo", "--crn-grpo-weight", "1.0", "--vf-coef", "0.0"])
    cfg = online_rl._config_from_args(args)
    assert cfg.crn_grpo_weight == pytest.approx(1.0)
    assert cfg.vf_coef == pytest.approx(0.0)
    cmd = online_rl.build_gpu_learner_command(
        init_cvfc=tmp_path / "in.cvfc",
        anchor_cvfc=tmp_path / "anc.cvfc",
        rl_batch=str(tmp_path / "b.npz"),
        out_cvfc=tmp_path / "out.cvfc",
        metrics_json=tmp_path / "m.json",
        loss="cispo",
        vf_coef=0.0,
        crn_grpo_weight=1.0,
    )
    assert "--vf-coef" in cmd and cmd[cmd.index("--vf-coef") + 1] == "0"
    assert "--crn-grpo-weight" in cmd and cmd[cmd.index("--crn-grpo-weight") + 1] == "1"


@pytest.mark.parametrize("flags, expected", [
    ([], True),
    (["--crn-grpo-weight", "0"], False),
    (["--crn-grpo-weight", ".6"], True),
    (["--no-hold-complete-crn-groups"], False),
    (["--crn-grpo-weight", "0", "--hold-complete-crn-groups"], True),
    (["--group-k", "1"], False),
])
def test_stream_buffer_matches_learner_default(flags, expected, tmp_path, monkeypatch):
    args = online_rl.build_arg_parser().parse_args(
        ["plan", "--lineage-id", "crn_defaults", "--actor-mode", "stream", *flags]
    )
    cfg = online_rl._config_from_args(args)
    cmd = online_rl.build_gpu_learner_command(
        init_cvfc=tmp_path / "in.cvfc", anchor_cvfc=tmp_path / "ref.cvfc",
        rl_batch=str(tmp_path / "batch.npz"), out_cvfc=tmp_path / "out.cvfc",
        metrics_json=tmp_path / "metrics.json", crn_grpo_weight=cfg.crn_grpo_weight,
    )
    # Exercise the real learner parser without loading a model or starting training.
    monkeypatch.setattr(bnw_rl, "cmd_train", lambda parsed: parsed)
    learner = bnw_rl.main(cmd[2:])
    assert learner.crn_grpo
    assert learner.crn_grpo_weight == (
        bnw_rl.DEFAULT_CRN_GRPO_WEIGHT if args.crn_grpo_weight is None else args.crn_grpo_weight
    )
    assert cfg.hold_complete_crn_groups is expected, learner.crn_grpo_weight


def test_fast_backend_does_not_inherit_real_bnw_crn_default():
    cfg = online_rl.OnlineRLConfig(
        lineage_id="fast_defaults", actor_mode="stream", trainer_backend="fast_single_process",
    )
    assert cfg.crn_grpo_weight is None
    assert not cfg.hold_complete_crn_groups


def test_merged_rl_batch_no_copy_and_exact_relation_staging():
    import fc_real_bnw_rl as trainer
    import torch
    import numpy as np

    rng = np.random.default_rng(12)
    shard = dict(sub_id=np.arange(6), world_feat=rng.normal(size=(6, 192, 24)).astype(np.float16),
                 world_rel_packed=rng.integers(256, size=(6, 9216), dtype=np.uint8))
    joined = trainer._join_rl_shards([shard])
    for k in shard:
        assert np.shares_memory(joined[k], shard[k])
    more = trainer._join_rl_shards([shard, dict(sub_id=np.arange(6, 8))])
    assert list(more) == ["sub_id"] and np.array_equal(more["sub_id"], np.arange(8))
    features = torch.from_numpy(joined["world_feat"])
    assert torch.equal(features.bfloat16(), features.float().bfloat16())
    packed = torch.from_numpy(joined["world_rel_packed"])
    staged = trainer._HostRelations(packed, torch.device("cpu"))
    idx = torch.tensor([3, 0, 4, 3])
    assert torch.equal(staged[1:4], packed[1:4])
    assert torch.equal(staged.index_select(0, idx), packed[idx])
    for width in (64, 96, 128, 192):
        unpack = trainer._unpack_rel_2bit_varlen_gpu
        assert torch.equal(unpack(staged[idx], 192, width), unpack(packed[idx], 192, width))


def test_host_tensor_and_plan_regime_zero_full_world_cast():
    """Bug #153 regression: _HostTensor matches dense indexing and plan targets slice token 0 first."""
    import fc_real_bnw_rl as trainer
    import torch
    import numpy as np

    rng = np.random.default_rng(153)
    wf_np = rng.normal(size=(8, 192, 24)).astype(np.float16)
    wf_t = torch.from_numpy(wf_np)
    ht = trainer._HostTensor(wf_t, torch.device("cpu"), dtype=torch.bfloat16)
    idx = torch.tensor([5, 1, 7, 1])
    assert ht.shape == wf_t.shape
    assert ht.nbytes == wf_t.nbytes
    assert torch.equal(ht[1:5, :64], wf_t[1:5, :64].to(torch.bfloat16))
    assert torch.equal(ht[idx, :96], wf_t[idx, :96].to(torch.bfloat16))
    assert torch.equal(ht[idx, 0, :], wf_t[idx, 0, :].to(torch.bfloat16))
    assert torch.equal(ht.index_select(0, idx), wf_t[idx].to(torch.bfloat16))

    # Plan regime soft targets must slice [:, 0, :] BEFORE converting to float32 (no 38 GiB full cast)
    class _SpyWorldFeat:
        ndim = 3
        shape = wf_np.shape

        def __init__(self, arr):
            self._arr = arr
            self.sliced = False

        def __getitem__(self, key):
            assert isinstance(key, tuple) and key[1] == 0
            self.sliced = True
            return self._arr[key]

        def __array__(self, dtype=None):
            raise AssertionError("Must slice [:, 0, :] before full-array conversion")

    spy = _SpyWorldFeat(wf_np)
    q_spy = trainer.resolve_plan_regime_soft_targets(spy)
    q_ref = trainer.resolve_plan_regime_soft_targets(wf_np[:, 0, :])
    assert spy.sliced is True
    assert np.allclose(q_spy, q_ref, atol=1e-6)
    q_emp = trainer.resolve_plan_regime_targets_from_batch({"world_feat_emp": wf_np[:, 0, :]})
    assert np.allclose(q_emp, q_ref, atol=1e-6)


def test_gpu_learner_fail_closed_when_cuda_unavailable(monkeypatch, tmp_path):
    """Regression test for Bug #158: GPU learner must fail closed when CUDA is unavailable."""
    import subprocess
    import types
    import fc_online_rl
    import fc_real_bnw_rl as trainer

    # 1) build_learner_env enforces CIV5_REQUIRE_CUDA=1
    env = fc_online_rl.build_learner_env(lineage_id="test_cuda", iteration=1)
    assert env.get("CIV5_REQUIRE_CUDA") == "1"

    # 2) _resolve_gpu_python_once raises RuntimeError instead of silently falling back to "python3"
    cfg = fc_online_rl.OnlineRLConfig(lineage_id="test_cuda", work_dir=tmp_path, dry_run=True)
    lineage = fc_online_rl.OnlineRLLineage(cfg)
    lineage.transfer_cmd_fn = lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, stdout="", stderr="no nvidia")
    with pytest.raises(RuntimeError, match="refusing silent CPU fallback"):
        lineage._resolve_gpu_python_once("10.0.0.99", "civ5-rl-learner", force_probe=True)

    # 3) _resolve_gpu_python_once succeeds when CUDA python is found
    lineage.transfer_cmd_fn = lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, stdout="/usr/bin/python3\n", stderr="")
    assert lineage._resolve_gpu_python_once("10.0.0.99", "civ5-rl-learner", force_probe=True) == "/usr/bin/python3"

    # 4) cmd_train fails closed when CIV5_REQUIRE_CUDA=1 and torch.cuda.is_available() is False
    monkeypatch.setenv("CIV5_REQUIRE_CUDA", "1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    fake_args = types.SimpleNamespace(seed=0, require_cuda=False)
    with pytest.raises(RuntimeError, match="CUDA required"):
        trainer.cmd_train(fake_args)


def test_fleet_binary_upload_falls_back_to_writable_worker_dir(monkeypatch, tmp_path):
    """Regression test for Bug #164: fallback to /home/guido/civ5-work/bin when /home/guido/civ is root-owned."""
    import hashlib
    import subprocess
    import fc_eval_fleet

    local_bin = tmp_path / "v15-jobs-avx2"
    local_bin.write_bytes(b"fake-elf-binary")
    expected_sha = hashlib.sha256(local_bin.read_bytes()).hexdigest()

    cands = fc_eval_fleet._candidate_remote_binary_paths("/home/guido/civ/runs/bin/v15-jobs-avx2")
    assert cands == [
        "/home/guido/civ/runs/bin/v15-jobs-avx2",
        "/home/guido/civ5-work/bin/v15-jobs-avx2",
        "/tmp/fc_fleet_bin/v15-jobs-avx2",
    ]

    # 1) Upload falls back when primary mkdir fails with Permission denied
    scp_targets = []

    def fake_run(cmd, **kw):
        remote_cmd = cmd[-1]
        if "mkdir -p /home/guido/civ/runs/bin" in remote_cmd:
            raise subprocess.CalledProcessError(1, cmd, stderr="mkdir: cannot create directory '/home/guido/civ/runs': Permission denied")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(fc_eval_fleet.subprocess, "run", fake_run)
    monkeypatch.setattr(fc_eval_fleet, "_scp_to", lambda files, ip, dest, timeout=0: scp_targets.append(dest))

    chosen = fc_eval_fleet._upload_verified_binary_with_fallback(
        "10.0.0.1", "civ5-rl-big-w4", local_bin, cands, expected_sha, "missing"
    )
    assert chosen == "/home/guido/civ5-work/bin/v15-jobs-avx2"
    assert len(scp_targets) == 1 and scp_targets[0].startswith("/home/guido/civ5-work/bin/v15-jobs-avx2.tmp.")

    # 2) Subsequent probe finds the cached fallback binary immediately without re-uploading
    def fake_probe_run(cmd, **kw):
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout=f"FOUND /home/guido/civ5-work/bin/v15-jobs-avx2 {expected_sha}\n",
            stderr="",
        )

    monkeypatch.setattr(fc_eval_fleet.subprocess, "run", fake_probe_run)
    rc, matched, reason = fc_eval_fleet._probe_remote_binary(
        "10.0.0.1", cands, expected_sha, connect_timeout=5, cmd_timeout=10.0
    )
    assert rc == 0 and matched == "/home/guido/civ5-work/bin/v15-jobs-avx2" and reason == "ok"


def test_bug205_eval_fleet_preempt_retry_falls_back_to_warm_sibling_vm(tmp_path: Path) -> None:
    """Bug #205 regression: when all 44 fleet VMs are claimed by concurrent eval arms,
    acquire_backfill returns None on a mid-run Spot preemption (rc=255). Instead of
    aborting the arm (as happened on arb1045/eval_emperor_tact6 shard 3), wait for a
    healthy sibling VM from the same arm to finish and retry ONCE on it (deadlock-free
    when all shards fail, and never retrying non-preemption errors)."""
    import time
    import fc_eval_fleet

    # Case 1: 2 of 3 shards preempted, 0 unclaimed backfill VMs -> both serialize onto vm0 cleanly.
    chunks = [(100, 10), (110, 10), (120, 10)]
    vms = [
        {"name": "vm0", "zone": "z0"},
        {"name": "vm1", "zone": "z1"},
        {"name": "vm2", "zone": "z2"},
    ]
    retired: list[str] = []
    acquired: list[tuple[int, str, bool]] = []
    runs: list[tuple[int, str]] = []

    def fake_run(vm, shard_idx, s0, cnt):
        runs.append((shard_idx, vm["name"]))
        if vm["name"] in ("vm1", "vm2"):
            raise fc_eval_fleet.ShardExecutionError(
                f"Shard {shard_idx} failed on {vm['name']} (rc=255)",
                returncode=255,
                shard_idx=shard_idx,
                vm_name=vm["name"],
            )
        time.sleep(0.02)
        p = tmp_path / f"shard_{shard_idx}.jsonl"
        p.write_text("{}\n")
        return p

    paths, durs, retries = fc_eval_fleet._dispatch_shards_with_preempt_retry(
        chunks,
        list(vms),
        run_shard_fn=fake_run,
        retire_vm_fn=lambda vm: retired.append(vm["name"]),
        acquire_backfill_fn=lambda: None,
        on_backfill_acquired=lambda idx, vm, reused: acquired.append((idx, vm["name"], reused)),
    )
    assert len(paths) == 3 and len(durs) == 3 and retries == 2
    assert set(retired) == {"vm1", "vm2"}
    assert all(vm_name == "vm0" and reused is True for _idx, vm_name, reused in acquired)
    assert {(idx, v) for idx, v in runs if v == "vm0"} == {(0, "vm0"), (1, "vm0"), (2, "vm0")}

    # Case 2: All shards preempted with 0 backfill VMs -> wakes cleanly without deadlock and raises.
    def all_preempt(vm, shard_idx, s0, cnt):
        raise fc_eval_fleet.ShardExecutionError("preempt", returncode=255, shard_idx=shard_idx, vm_name=vm["name"])

    with pytest.raises(fc_eval_fleet.ShardExecutionError):
        fc_eval_fleet._dispatch_shards_with_preempt_retry(
            chunks[:2],
            list(vms[:2]),
            run_shard_fn=all_preempt,
            retire_vm_fn=lambda vm: None,
            acquire_backfill_fn=lambda: None,
        )

    # Case 3: Non-preemption failure (rc=1) is NOT retried even when sibling VMs finish.
    non_preempt_calls = 0

    def non_preempt(vm, shard_idx, s0, cnt):
        nonlocal non_preempt_calls
        non_preempt_calls += 1
        if shard_idx == 1:
            raise fc_eval_fleet.ShardExecutionError("crash", returncode=1, shard_idx=1, vm_name=vm["name"])
        return tmp_path / f"ok_{shard_idx}.jsonl"

    with pytest.raises(fc_eval_fleet.ShardExecutionError):
        fc_eval_fleet._dispatch_shards_with_preempt_retry(
            chunks[:2],
            list(vms[:2]),
            run_shard_fn=non_preempt,
            retire_vm_fn=lambda vm: None,
            acquire_backfill_fn=lambda: {"name": "spare", "zone": "z9"},
        )
    assert non_preempt_calls == 2


def test_bug206_eval_fleet_caps_workers_to_vcpus_and_raises_deity_timeout() -> None:
    """Bug #206 regression: fc_eval_fleet ran workers=96 on 60-vCPU c2-standard-60 with
    default 900s timeout on Deity, causing 14 rc=-9 timeouts on arb1045/eval_deity_off shard 3."""
    import fc_eval_fleet

    assert fc_eval_fleet.compute_vm_workers(96, physical_cores=False, machine_type="c2-standard-60") == 60
    assert fc_eval_fleet.compute_vm_workers(96, physical_cores=False, vm_name="civ5-rl-c2-e5a") == 60
    assert fc_eval_fleet.compute_vm_workers(96, physical_cores=False, machine_type="c2d-highcpu-56") == 56
    assert fc_eval_fleet.compute_vm_workers(96, physical_cores=False, machine_type="n2d-highcpu-128") == 96
    assert fc_eval_fleet.compute_vm_workers(96, physical_cores=True, machine_type="c2-standard-60") == 30

    assert fc_eval_fleet.effective_eval_game_timeout("king") == 900
    assert fc_eval_fleet.effective_eval_game_timeout("emperor") == 900
    assert fc_eval_fleet.effective_eval_game_timeout("immortal") == 1500
    assert fc_eval_fleet.effective_eval_game_timeout("deity") == 1500
    assert fc_eval_fleet.effective_eval_game_timeout("king,deity") == 1500
    assert fc_eval_fleet.effective_eval_game_timeout("deity", requested_timeout=1800) == 1800


def test_bug213_eval_fleet_passes_valid_timeout_flag_to_fc_eval() -> None:
    """Bug #213 regression: fc_eval_fleet forwarded `--game-timeout` to remote `fc_eval.py`,
    which only accepted `--timeout`, causing every shard to fail with argparse rc=2."""
    import subprocess
    import sys

    fleet_src = Path("scripts/fc_eval_fleet.py").read_text(encoding="utf-8")
    assert 'f"--timeout {eff_game_timeout}"' in fleet_src
    assert 'f"--game-timeout {eff_game_timeout}"' not in fleet_src

    eval_src = Path("scripts/fc_eval.py").read_text(encoding="utf-8")
    assert '"--timeout", "--game-timeout"' in eval_src
    # Verify fc_eval.py CLI help advertises both flags cleanly
    proc = subprocess.run(
        [sys.executable, "scripts/fc_eval.py", "--help"],
        capture_output=True, text=True, check=True,
    )
    assert "--timeout" in proc.stdout
    assert "--game-timeout" in proc.stdout


def test_bug230_a100_40gb_bptt_large_minibatch_vram_guard() -> None:
    """Bug #230 regression: 40 GiB A100 GPUs running BPTT (bptt_len>1) with large minibatch_size (>1536)
    must enable L>=128 activation checkpointing and L=128/192 bucket scaling to avoid L=192 VRAM OOM
    while leaving default mb<=1536 and bptt_len=1 untouched."""
    import fc_real_bnw_rl as bnw_rl

    # Default mb=1024 on 40 GB A100 stays uncheckpointed/unscaled
    assert bnw_rl.resolve_bptt_bucket_target_scales(39.49, bptt_len=8, minibatch_size=1024) is None
    cfg_default = bnw_rl.resolve_vram_checkpoint_config(39.49, bptt_len=8, minibatch_size=1024)
    assert cfg_default["checkpoint_world"] is False and cfg_default["max_score_rows"] == {}

    # Large mb=3072 on 40 GB A100 with bptt_len=8 enables L>=96 checkpointing & all-bucket score chunking (Bugs #230, #293)
    scales_a100_lg = bnw_rl.resolve_bptt_bucket_target_scales(39.49, bptt_len=8, minibatch_size=3072)
    assert scales_a100_lg == {128: 0.75, 192: 0.50}
    cfg_a100_lg = bnw_rl.resolve_vram_checkpoint_config(39.49, bptt_len=8, minibatch_size=3072)
    assert cfg_a100_lg["checkpoint_world"] is True
    assert cfg_a100_lg["checkpoint_world_min_l"] == 96
    assert cfg_a100_lg["max_score_rows"] == {64: 1536, 96: 1024, 128: 768, 192: 384}

    # bptt_len=1 or 80 GB A100 stays untouched
    assert bnw_rl.resolve_bptt_bucket_target_scales(39.49, bptt_len=1, minibatch_size=3072) is None
    assert bnw_rl.resolve_vram_checkpoint_config(39.49, bptt_len=1, minibatch_size=3072)["checkpoint_world"] is False
    assert bnw_rl.resolve_bptt_bucket_target_scales(79.2, bptt_len=8, minibatch_size=3072) is None
    assert bnw_rl.resolve_vram_checkpoint_config(79.2, bptt_len=8, minibatch_size=3072)["checkpoint_world"] is False


def test_bug345_immortal_deity_diff_id_telemetry_mapping(tmp_path: Path) -> None:
    """Bug #345 regression: DIFF_TO_ID (0=prince,1=king,2=emperor,3=immortal,4=deity) must decode
    identically in fc_online_rl.merge_and_validate_npz_shards and fc_online_actor_worker without
    mislabeling immortal (3) as deity or dropping deity (4) as diff_4."""
    import numpy as np
    import fc_online_actor_worker as worker
    import fc_online_rl as online_rl

    assert worker.DIFF_TO_ID == {
        "prince": 0,
        "king": 1,
        "emperor": 2,
        "immortal": 3,
        "deity": 4,
    }
    worker_src = Path("scripts/fc_online_actor_worker.py").read_text(encoding="utf-8")
    assert '_id_to_diff = {0: "prince", 1: "king", 2: "emperor", 3: "deity"}' not in worker_src
    assert '"immortal": 0, "deity": 0' in worker_src

    shard = tmp_path / "shard_0.npz"
    out = tmp_path / "merged.npz"
    n = 10
    np.savez(
        shard,
        episode_id=np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4], dtype=np.int64),
        diff_id=np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4], dtype=np.uint8),
        sub_id=np.zeros((n,), dtype=np.uint8),
        done=np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1], dtype=np.uint8),
    )
    meta = online_rl.merge_and_validate_npz_shards([shard], out, observed_cp_leak=0)
    shares = meta["diff_row_share"]
    assert set(shares.keys()) == {"prince", "king", "emperor", "immortal", "deity"}
    assert "diff_4" not in shares
    for k in ("prince", "king", "emperor", "immortal", "deity"):
        assert abs(shares[k] - 0.2) < 1e-5


def test_bug350_prince_flood_pull_budget_never_starves_non_prince_chunks() -> None:
    """Bug #350 regression (arb1270/arb1271 stream-stall deadlock):
    When `max_prince_row_share` is active (e.g. `emperor_immortal` with `hold_complete_crn_groups`),
    fast pure-Prince Archipelago chunks must be capped tightly and excess remote pure-Prince chunks
    purged cleanly (`excess_prince_cap`), while Emperor/Immortal/Deity (`c_non_prince_dec > 0`)
    chunks are ALWAYS pulled up to `non_prince_cap` even if total `poll_dec_claimed >= poll_dec_cap`.
    """
    import fc_online_rl as online_rl

    poll_target = 220000
    max_prince = 0.30
    poll_cap, full_cap, scen_cap = online_rl.compute_stream_pull_budget_caps(
        poll_target,
        max_prince_row_share=max_prince,
        max_scenario_row_share=None,
    )
    prince_cap, non_prince_cap = online_rl.compute_stream_prince_pull_budget_caps(
        poll_target,
        max_prince_row_share=max_prince,
    )
    assert prince_cap == 106000
    assert non_prince_cap >= 300000

    # Flood 20 fast pure-Prince chunks (30k each = 600k > poll_cap=550k):
    dec_claimed = 0
    prince_claimed = 0
    prince_fresh_claimed = 0
    non_prince_claimed = 0
    pulled_prince = 0
    purged_prince = 0
    for _ in range(20):
        act, reason = online_rl.decide_stream_chunk_pull_action(
            c_scen_dec=0,
            c_full_dec=30000,
            c_policy_iter=0,
            ref_policy_iter=0,
            max_scenario_row_share=None,
            poll_dec_claimed=dec_claimed,
            poll_dec_budget_cap=poll_cap,
            poll_full_dec_claimed=dec_claimed,
            poll_full_dec_budget_cap=full_cap,
            poll_scen_dec_claimed=0,
            poll_scen_dec_claimed_fresh=0,
            poll_scen_dec_budget_cap=scen_cap,
            c_prince_dec=30000,
            c_non_prince_dec=0,
            max_prince_row_share=max_prince,
            poll_prince_dec_claimed=prince_claimed,
            poll_prince_dec_claimed_fresh=prince_fresh_claimed,
            poll_prince_dec_budget_cap=prince_cap,
            poll_non_prince_dec_claimed=non_prince_claimed,
            poll_non_prince_dec_budget_cap=non_prince_cap,
        )
        if act == "pull":
            pulled_prince += 1
            dec_claimed += 30000
            prince_claimed += 30000
            prince_fresh_claimed += 30000
        elif act == "purge_remote":
            assert reason == "excess_prince_cap"
            purged_prince += 1
        else:
            raise AssertionError(f"Unexpected action on pure-Prince flood: {act} ({reason})")

    assert pulled_prince == 4
    assert purged_prince == 16
    assert prince_claimed == 120000

    # Even if legacy carryover put poll_dec_claimed > poll_cap (exact arb1270 570k state),
    # mixed and pure Emperor/Immortal/Deity chunks MUST still pull!
    for c_p, c_np in [(28000, 16000), (0, 40000), (0, 45000)]:
        act, reason = online_rl.decide_stream_chunk_pull_action(
            c_scen_dec=0,
            c_full_dec=c_p + c_np,
            c_policy_iter=0,
            ref_policy_iter=0,
            max_scenario_row_share=None,
            poll_dec_claimed=max(dec_claimed, poll_cap + 20000),
            poll_dec_budget_cap=poll_cap,
            poll_full_dec_claimed=max(dec_claimed, full_cap + 20000),
            poll_full_dec_budget_cap=full_cap,
            poll_scen_dec_claimed=0,
            poll_scen_dec_claimed_fresh=0,
            poll_scen_dec_budget_cap=scen_cap,
            c_prince_dec=c_p,
            c_non_prince_dec=c_np,
            max_prince_row_share=max_prince,
            poll_prince_dec_claimed=max(prince_claimed, 500000),
            poll_prince_dec_claimed_fresh=max(prince_fresh_claimed, 500000),
            poll_prince_dec_budget_cap=prince_cap,
            poll_non_prince_dec_claimed=non_prince_claimed,
            poll_non_prince_dec_budget_cap=non_prince_cap,
        )
        assert act == "pull", f"Non-Prince chunk MUST pull despite Prince saturation, got {act} ({reason})"
        non_prince_claimed += c_np

    # Once BOTH non-Prince and fresh Prince budgets are full, stop_vm fires cleanly.
    act_done, reason_done = online_rl.decide_stream_chunk_pull_action(
        c_scen_dec=0,
        c_full_dec=40000,
        c_policy_iter=0,
        ref_policy_iter=0,
        max_scenario_row_share=None,
        poll_dec_claimed=poll_cap + 50000,
        poll_dec_budget_cap=poll_cap,
        poll_full_dec_claimed=full_cap + 50000,
        poll_full_dec_budget_cap=full_cap,
        poll_scen_dec_claimed=0,
        poll_scen_dec_claimed_fresh=0,
        poll_scen_dec_budget_cap=scen_cap,
        c_prince_dec=0,
        c_non_prince_dec=40000,
        max_prince_row_share=max_prince,
        poll_prince_dec_claimed=prince_cap,
        poll_prince_dec_claimed_fresh=prince_cap,
        poll_prince_dec_budget_cap=prince_cap,
        poll_non_prince_dec_claimed=non_prince_cap,
        poll_non_prince_dec_budget_cap=non_prince_cap,
    )
    assert (act_done, reason_done) == ("stop_vm", "decision_budget_cap")


def test_bug351_pbrs_snapshots_after_data_pop_bf16_host_and_d32(tmp_path):
    """Bug #351: PBRS critic snapshot extraction must work after cmd_train pops
    world/memory arrays from `data` into bfloat16/HostTensor tensors and must
    slice d_world_in=32 down to pbrs_dw=24 before calling `_predict_all`."""
    import torch
    import fc_real_bnw_rl as rl
    import fc_train_value_critic as vc
    from civ_ai.civ5.models.pure_civformer import PureCivFormer

    n, l_max, d_w = 12, 64, 32
    rel_bytes = (l_max * l_max + 3) // 4
    rng = np.random.default_rng(351)
    raw_wf = rng.normal(size=(n, l_max, d_w)).astype(np.float32)
    raw_mp = rng.normal(size=(n, 64)).astype(np.float32)
    raw_wt = np.zeros((n, l_max), dtype=np.uint8)
    raw_wm = np.ones((n, l_max), dtype=np.bool_)
    raw_wqr = np.zeros((n, l_max, 2), dtype=np.int16)
    raw_wrel = np.zeros((n, rel_bytes), dtype=np.uint8)

    # Simulate cmd_train popping large world arrays out of `data`
    data = {
        "turn": np.arange(n, dtype=np.int16),
        "diff_id": np.full(n, 2, dtype=np.uint8),
        "world_len": np.full(n, l_max, dtype=np.int16),
        "map_w": np.full(n, 66, dtype=np.int64),
    }
    fidx = np.array([0, 3, 7, 10], dtype=np.int64)

    # Test 1: bfloat16 tensors directly (A100 CUDA path)
    snaps_bf16 = rl.build_pbrs_turn_snapshots(
        data,
        fidx,
        wf=torch.from_numpy(raw_wf).to(torch.bfloat16),
        wt=torch.from_numpy(raw_wt),
        wm=torch.from_numpy(raw_wm),
        wqr=torch.from_numpy(raw_wqr),
        wrel_p=torch.from_numpy(raw_wrel),
        mp=torch.from_numpy(raw_mp).to(torch.bfloat16),
        pbrs_dw=24,
    )
    assert snaps_bf16["world_feat"].shape == (4, l_max, 24)
    assert snaps_bf16["world_feat"].dtype == np.float32
    assert snaps_bf16["mem_prev"].shape == (4, 64)
    assert snaps_bf16["mem_prev"].dtype == np.float32

    # Test 2: _HostTensor + _HostRelations wrapper path (large-batch staging path)
    snaps_host = rl.build_pbrs_turn_snapshots(
        data,
        fidx,
        wf=rl._HostTensor(torch.from_numpy(raw_wf).to(torch.float16), torch.device("cpu"), dtype=torch.bfloat16),
        wt=torch.from_numpy(raw_wt),
        wm=torch.from_numpy(raw_wm),
        wqr=torch.from_numpy(raw_wqr),
        wrel_p=rl._HostRelations(torch.from_numpy(raw_wrel), torch.device("cpu")),
        mp=torch.from_numpy(raw_mp).to(torch.bfloat16),
        pbrs_dw=24,
    )
    assert snaps_host["world_feat"].shape == (4, l_max, 24)
    assert snaps_host["world_rel_packed"].shape == (4, rel_bytes)

    # Test 3: End-to-end `_predict_all` call with real PureCivFormerValueCritic (d_world_in=24)
    base = PureCivFormer(d_model=128, n_heads=4, world_layers=4, action_layers=2, d_world_in=24)
    critic = vc.PureCivFormerValueCritic(base, use_cap_risk_50t=True)
    wl, cl20, cl50 = vc._predict_all(critic, snaps_bf16, device=torch.device("cpu"), batch_size=2, use_bf16=False, return_cap50=True)
    assert wl.shape == (4,) and cl20.shape == (4,) and cl50 is not None and cl50.shape == (4,)
    assert np.all(np.isfinite(wl)) and np.all(np.isfinite(cl20)) and np.all(np.isfinite(cl50))


def test_v26_plan_macro_r6_profile_and_smdp_plan_cli():
    """BM2 Island #5: v26_plan_macro_r6 uses discrete interval [PLAN] (EMA=0, INTERVAL=15),
    preserves R6 1.0 tactical retention, and forwards SMDP plan PG args cleanly."""
    import fc_online_actor_worker as worker
    import fc_online_rl as online_rl

    assert "v26_plan_macro_r6" in online_rl.VALID_ENGINE_PROFILES
    assert "v26_plan_macro_r6" in worker.VALID_ENGINE_PROFILES
    assert online_rl.resolve_keep_probs("v26_plan_macro_r6") == online_rl.resolve_keep_probs("v26_space_conv_r6") == (1.0, 0.25)
    assert worker.resolve_keep_probs("v26_plan_macro_r6") == worker.resolve_keep_probs("v26_space_conv_r6") == (1.0, 0.25)
    assert worker._is_reward_v6_event_enabled(engine_profile="v26_plan_macro_r6")
    assert worker._is_siege_keep_all_enabled(engine_profile="v26_plan_macro_r6")

    w_env = worker.build_engine_env("v26_plan_macro_r6", include_mimalloc=False)
    assert w_env["CIV5_FC_V24_PLAN_PERSIST"] == "1"
    assert w_env["CIV5_FC_V24_PLAN_EMA"] == "0"
    assert w_env["CIV5_FC_V24_PLAN_INTERVAL"] == "15"
    assert w_env["CIV5_FC_REWARD_V6_EVENT"] == "1"

    cmd = online_rl.build_gpu_learner_command(
        init_cvfc="/tmp/init.cvfc",
        anchor_cvfc="/tmp/init.cvfc",
        rl_batch="/tmp/batch.npz",
        out_cvfc="/tmp/out.cvfc",
        metrics_json="/tmp/m.json",
        plan_pg_coef=0.20,
        plan_pg_ent_coef=0.03,
        plan_commit_interval=15,
        plan_aux_coef=0.0,
    )
    assert "--plan-pg-smdp" in cmd
    assert cmd[cmd.index("--plan-pg-coef") + 1] == "0.2"
    assert cmd[cmd.index("--plan-pg-ent-coef") + 1] == "0.03"
    assert cmd[cmd.index("--plan-commit-interval") + 1] == "15"
    assert cmd[cmd.index("--plan-aux-coef") + 1] == "0"












def test_macro_exploration_replays_actor_distribution_and_gradients():
    # Rare legal action, a padded action with a high score, and a non-macro row.
    lg = torch.tensor([[1., -2., 50.], [1., -2., 50.]], requires_grad=True)
    mask = torch.tensor([[True, True, False]] * 2)
    act = torch.ones(2, dtype=torch.long)
    temp = torch.full((2,), .25)
    eps = torch.tensor([.08, 0.])
    probs = (lg[:, :2].double() / .25).softmax(-1)
    target = (1 - eps[:, None].double()) * probs + eps[:, None].double() / 2
    expected = target[:, 1].log()
    plain = bnw_rl.compute_behavior_log_probs(lg, mask, act, temp)
    assert abs((plain - expected)[0].item()) > 8
    actual = bnw_rl.compute_behavior_log_probs(lg, mask, act, temp, eps)
    bonus, raw = bnw_rl.compute_behavior_entropy_bonus(lg, mask, temp, eps)
    entropy = -(target * target.log()).sum(1).mean()
    torch.testing.assert_close(actual.double(), expected, atol=1e-6, rtol=1e-6)
    assert raw.item() == pytest.approx(entropy.item(), abs=1e-6)
    grad = torch.autograd.grad(actual.sum() + bonus, lg)[0]
    ref = torch.autograd.grad(expected.sum() + entropy * .25, lg)[0]
    torch.testing.assert_close(grad, ref, atol=1e-6, rtol=1e-6)


def test_collector_cap_and_gap_preserve_terminal_credit():
    rows = [{"turn": t} for t in (0, 0, 10)]
    bnw_rl.assign_turn_rewards_to_decisions(rows, {5: 1., 12: 2.}, episode_id=1)
    gamma = bnw_rl.DEFAULT_GAMMA_TURN
    assert sum(r["turn_reward"] * gamma**r["turn"] for r in rows) == pytest.approx(gamma**5 + 2 * gamma**12)
    with pytest.raises(ValueError, match="max-samples"):
        bnw_rl.cap_collection_episodes(rows, 2, np.random.default_rng(1))
    kept = bnw_rl.cap_collection_episodes(rows + [dict(r, episode_id=2) for r in rows], 5, np.random.default_rng(1))
    assert [r["done"] for r in kept] == [False, False, True]
    assert len({r["episode_id"] for r in kept}) == 1


@pytest.mark.parametrize("map_name", ["Continents", "Archipelago"])
def test_map_collapse_blocks_scaling_even_with_healthy_pooled_combat(map_name):
    import fc_eval

    rows = [
        dict(map=m, cp_leak=0, cap_lost=i < losses, combat_kd_ratio=.8,
             shaping_score=float(i >= losses), official_win=False)
        for m, losses in (("Pangaea", 6), (map_name, 9))
        for i in range(12)
    ]
    result = fc_eval.compute_reward_quality_and_routing(rows)
    assert result["triggered_audits"] == ["map_specific_collapse"]
    assert result["recommended_track"] == "tactical_combat"
    halted = fc_eval.compute_reward_quality_and_routing(rows, circuit_breaker_tripped=True)
    assert halted["recommended_track"] == "methodology_research_audit"
    rows[-4]["cap_lost"] = False
    rows[-4]["shaping_score"] = 1.
    assert fc_eval.compute_reward_quality_and_routing(rows)["recommended_track"] == "scale_up"


def test_deity_anchor_excludes_competing_non_prince_chunks() -> None:
    """A full non-Prince quota of Emperor games must be impossible in this stage."""
    import fc_online_actor_worker as actor

    scheduler = online_rl.CurriculumScheduler(initial_stage="deity_anchor")
    for wr in (0.0, 1.0):
        mix = scheduler.update(prince_wr=wr, emperor_wr=wr, king_wr=wr)
        assert mix.stage == "deity_anchor"
        assert mix.difficulty_weights["deity"] == pytest.approx(.8)
        spec = json.loads(mix.to_mix_spec_json())
        for groups in (4, 8, 10, 14):
            jobs = actor.build_jobs_from_mix_spec(
                spec, total_games=8 * groups, group_k=8, seed_start=2153001, map_shard=3,
            )
            anchors = [j for j in jobs if j["difficulty"] == "prince"]
            assert len(anchors) == 8 * math.ceil(.2 * groups)
            assert all(j["map"] == "Archipelago.lua" for j in anchors)
            target = [j for j in jobs if j["difficulty"] != "prince"]
            assert len(target) == 8 * groups - len(anchors)
            assert all(j["diff_id"] == 4 and j["opp_handicap"] == "HANDICAP_DEITY"
                       for j in target)
            assert {j["map"] for j in target} == {"Pangaea.lua", "Continents.lua", "Archipelago.lua"}
            for seed in {j["seed"] for j in target}:
                replicas = [j for j in target if j["seed"] == seed]
                assert len({j["fc_seed"] for j in replicas}) == len(replicas) == 8
                assert sorted(j["temp"] for j in replicas) == sorted([.15, .22, .28, .35] * 2)


@pytest.mark.parametrize("anchor_wins", [True, False])
@pytest.mark.parametrize("n_openings, n_val", [(5, 1), (8, 1), (9, 1), (11, 4)])
def test_validation_preserves_singleton_curriculum_anchor(anchor_wins, n_openings, n_val):
    # One Prince opening and several Deity openings. Outcome balancing must
    # not transfer the sole opening of a difficulty to validation.
    seeds = np.repeat(np.arange(n_openings), 48)
    diffs = np.where(seeds == 0, 0, 4)
    outcomes = (diffs == (0 if anchor_wins else 4)).astype(np.float32)
    for rng_seed in [42, *range(20)]:
        train, val, info = bnw_rl.build_stratified_seed_val_split(
            seeds, val_frac=.15, rng_seed=rng_seed, official_outcome=outcomes, diff_ids=diffs
        )
        assert set(diffs[train]) == {0, 4}
        assert set(diffs[val]) == {4}
        assert set(seeds[train]).isdisjoint(seeds[val])
        assert info["val_n_seeds"] == n_val
        assert info["val_pos_seeds"] == (0 if anchor_wins else n_val)
        assert len(train) + len(val) == len(seeds)


@pytest.mark.parametrize("quota", ["difficulty", "scenario", "uncapped"])
def test_held_crn_merge_keeps_replicas_together(tmp_path, quota):
    # A complete octet fits, followed by room for just three of the next eight.
    # Interleave the replicas to make row adjacency insufficient.
    path = tmp_path / "replicas.npz"
    out = tmp_path / "batch.npz"
    seeds = np.array([100] * 8 + [101, 102] * 8)
    diff = np.where(seeds == 100, 4, 0)
    turns = (diff == 0).astype(int) if quota == "scenario" else np.zeros(24, int)
    np.savez(path, episode_id=np.arange(24), decision_id=np.arange(24),
             diff_id=diff, seed=seeds, turn=turns, done=np.ones(24, bool))
    opts = {}
    if quota == "difficulty":
        opts.update(max_diff_row_shares={0: .60}, min_diff_row_shares={0: .25})
    if quota == "scenario":
        opts.update(max_scenario_row_share=.60)
    meta = online_rl.merge_and_validate_npz_shards(
        [path], out, max_decisions=19, hold_complete_crn_groups=True, **opts)
    with np.load(out) as z:
        assert z["episode_id"].tolist() == list(range(8)) + list(range(8, 24, 2))
        assert z["done"].all()
    assert meta["n_episodes"] == meta["n_samples"] == 16
    if quota == "scenario":
        assert meta["scenario_episodes"] == meta["full_episodes"] == 8


def test_held_crn_merge_never_overflows_or_splits_first_group(tmp_path):
    path = tmp_path / "replicas.npz"
    out = tmp_path / "batch.npz"
    np.savez(path, episode_id=np.arange(8), seed=np.ones(8, int),
             diff_id=np.full(8, 4), done=np.ones(8, bool))
    with pytest.raises(ValueError, match="complete CRN group"):
        online_rl.merge_and_validate_npz_shards(
            [path], out, max_decisions=7, hold_complete_crn_groups=True)
    assert not out.exists()


@pytest.mark.parametrize("audit", [{}, {"cp_leak": None}, {"cp_leak": False},
                                   {"cp_leak": .5}, {"cp_leak": float("inf")}])
def test_reward_routing_excludes_unknown_audit_counts(audit):
    import fc_eval

    rows = [dict(rc=0, cp_leak=0, official_win=False), dict(rc=0, official_win=True, **audit)]
    result = fc_eval.compute_reward_quality_and_routing(rows)
    assert result["n_games"] == 1
    assert result["official_wins"] == 0
    assert result["recommended_track"] == "infra_debug"
