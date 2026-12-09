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
        raw_adv, ret, diff_id, seed_t, ep_id, crn_grpo=True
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
