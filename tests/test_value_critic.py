"""Unit tests for calibrated pairwise Win-Value + 20T Cap-Risk Critic (`scripts/fc_train_value_critic.py`)."""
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

import fc_train_value_critic as vc  # noqa: E402
from civ_ai.civ5.models.pure_civformer import PureCivFormer, export_cvfc_binary  # noqa: E402


def _make_synthetic_shard(path: Path, group_start: int, n_groups: int = 4, l_world: int = 64) -> None:
    rows = []
    rng = np.random.default_rng(group_start * 17 + 3)
    for g_off in range(n_groups):
        gid = group_start + g_off
        for rep in range(4):
            ep = gid * 10 + rep
            win = 1 if rep < 2 else 0
            for t in (20, 50, 100, 150, 200):
                # 3 decisions per turn to verify turn-level deduplication
                for _d in range(3):
                    wf = np.zeros((l_world, 24), dtype=np.float16)
                    wf[0, 0] = 1.0 if win else -1.0
                    wf[0, 1] = float(t) / 330.0
                    wt = np.zeros((l_world,), dtype=np.uint8)
                    wm = np.zeros((l_world,), dtype=bool)
                    wm[:4] = True
                    wqr = np.zeros((l_world, 2), dtype=np.int16)
                    wrel_p = np.zeros(((l_world * l_world + 3) // 4,), dtype=np.uint8)
                    mp = np.zeros((64,), dtype=np.float16)
                    pp = np.full((10,), 0.1, dtype=np.float32)
                    rows.append((wf, wt, wm, wqr, wrel_p, l_world, mp, pp, 66, t, 5, ep, gid, gid, win, 0.0 if win else 1.0, True))
    n = len(rows)
    np.savez(
        str(path),
        world_feat=np.stack([r[0] for r in rows]),
        world_type=np.stack([r[1] for r in rows]),
        world_mask=np.stack([r[2] for r in rows]),
        world_hex_qr=np.stack([r[3] for r in rows]),
        world_rel_packed=np.stack([r[4] for r in rows]),
        world_len=np.array([r[5] for r in rows], dtype=np.int16),
        mem_prev=np.stack([r[6] for r in rows]),
        plan_probs=np.stack([r[7] for r in rows]),
        map_w=np.array([r[8] for r in rows], dtype=np.int16),
        turn=np.array([r[9] for r in rows], dtype=np.int16),
        diff_id=np.array([r[10] for r in rows], dtype=np.uint8),
        episode_id=np.array([r[11] for r in rows], dtype=np.int64),
        cf_group_id=np.array([r[12] for r in rows], dtype=np.int64),
        source_seed=np.array([r[13] for r in rows], dtype=np.int64),
        official_outcome=np.array([r[14] for r in rows], dtype=np.int8),
        cap_risk_20t_label=np.array([r[15] for r in rows], dtype=np.float32),
        cap_risk_20t_valid=np.array([r[16] for r in rows], dtype=bool),
    )


def test_turn_dedup_disjoint_openings_and_perm_control(tmp_path):
    s0 = tmp_path / "shard_00.npz"
    s1 = tmp_path / "shard_01.npz"
    _make_synthetic_shard(s0, group_start=100, n_groups=4, l_world=64)
    _make_synthetic_shard(s1, group_start=200, n_groups=3, l_world=96)

    tr = vc.extract_turn_snapshots_from_shards([s0])
    va = vc.extract_turn_snapshots_from_shards([s1])
    # 4 groups * 4 reps * 5 turns = 80 unique (ep, turn) snapshots (deduped from 240 rows)
    assert len(tr["turn"]) == 80
    assert len(va["turn"]) == 60
    vc.assert_disjoint_openings(tr, va)

    # Overlapping opening fails closed
    with pytest.raises(ValueError, match="leakage"):
        vc.assert_disjoint_openings(tr, tr)

    # Mixed L64 + L96 shards pad cleanly to L96
    both = vc.extract_turn_snapshots_from_shards([s0, s1])
    assert both["world_feat"].shape == (140, 96, 24)
    assert both["world_rel_packed"].shape == (140, (96 * 96 + 3) // 4)

    # Within-opening permutation preserves exact group win counts
    perm_tr, meta = vc.permute_episode_outcomes_within_group(tr, seed=123)
    assert meta["n_mixed_groups"] == 4
    assert int(perm_tr["official_outcome"].sum()) == int(tr["official_outcome"].sum())


def test_pairwise_loss_within_opening_metrics_and_smoke_train(tmp_path):
    # Pairwise loss activates only on same cf_group_id + same turn bucket + win>loss
    wl = torch.tensor([1.0, -1.0, 0.5, -0.5], requires_grad=True)
    cl = torch.tensor([-1.0, 1.0, -0.5, 0.5], requires_grad=True)
    yw = torch.tensor([1.0, 0.0, 1.0, 0.0])
    cy = torch.tensor([0.0, 1.0, 0.0, 1.0])
    cv = torch.tensor([True, True, True, True])
    grp = torch.tensor([7, 7, 8, 8])
    trn = torch.tensor([100, 102, 100, 150])  # grp 7 shares bucket 20; grp 8 splits buckets 20 vs 30
    loss, st = vc.compute_pairwise_and_bce_loss(wl, cl, yw, cy, cv, grp, trn)
    assert st["n_pairs"] == 1.0
    loss.backward()
    assert wl.grad is not None and torch.isfinite(wl.grad).all()

    # Exact within-opening ranking & Go/No-Go gate check
    scores = np.array([2.0, -2.0, 1.5, -1.5] * 25, dtype=np.float32)
    outcomes = np.array([1, 0, 1, 0] * 25, dtype=np.int8)
    groups = np.repeat(np.arange(25, dtype=np.int64), 4)
    eps = np.arange(100, dtype=np.int64)
    turns = np.full(100, 150, dtype=np.int32)
    m = vc.compute_within_opening_ranking_metrics(scores, outcomes, groups, eps, turns, turn_min=100, turn_max=199)
    assert m["n_mixed_openings"] == 25
    assert m["within_opening_acc"] == 1.0
    assert m["pooled_auroc"] == 1.0

    # End-to-end 1-epoch CPU smoke test on synthetic shards
    ckpt = tmp_path / "base.cvfc"
    export_cvfc_binary(PureCivFormer(), str(ckpt))
    s0, s1 = tmp_path / "s0.npz", tmp_path / "s1.npz"
    _make_synthetic_shard(s0, group_start=1, n_groups=3, l_world=64)
    _make_synthetic_shard(s1, group_start=10, n_groups=2, l_world=64)
    tr = vc.extract_turn_snapshots_from_shards([s0])
    va = vc.extract_turn_snapshots_from_shards([s1])
    res = vc.train_one_arm(
        base_checkpoint=ckpt,
        train_data=tr,
        val_data=va,
        out_pt=tmp_path / "critic_real.pt",
        device=torch.device("cpu"),
        epochs=1,
        batch_size=32,
        unfreeze_top_blocks=0,
        use_bf16=False,
    )
    assert Path(res["checkpoint_pt"]).is_file()
    assert res["final_eval"]["by_phase"]["t100_199"]["n_mixed_openings"] == 2


def test_bug234_varlen_l192_source_seed_grouping_and_cap_risk_sentinel_safety(tmp_path):
    """Bug #234: real shards have L=192 world_rel_packed, decision-level cf_group_id (~7k/shard) vs
    opening-level source_seed (12/shard), and cap_risk_20t_label=-1.0 sentinels on invalid rows."""
    # 1. Varlen 2-bit relation unpacking for L=64, 96, 128, 192
    for l_w in (64, 96, 128, 192):
        raw = torch.randint(0, 4, (3, l_w, l_w), dtype=torch.uint8)
        flat = raw.reshape(3, l_w * l_w)
        n_bytes = (l_w * l_w + 3) // 4
        reshaped = flat.reshape(3, n_bytes, 4)
        packed = (
            (reshaped[:, :, 0] & 0x3)
            | ((reshaped[:, :, 1] & 0x3) << 2)
            | ((reshaped[:, :, 2] & 0x3) << 4)
            | ((reshaped[:, :, 3] & 0x3) << 6)
        ).to(dtype=torch.uint8)
        unpacked = vc._unpack_rel_2bit_varlen(packed, l_w)
        assert unpacked.shape == (3, l_w, l_w)
        assert torch.equal(unpacked, raw)

    # 2. Decision-level cf_group_id (distinct per row) must NOT break source_seed opening grouping,
    #    and -1.0 cap_risk_20t_label sentinels must stay paired with cap_risk_20t_valid==False after perm.
    s_tr = tmp_path / "real_like_tr.npz"
    s_va = tmp_path / "real_like_va.npz"
    for path, seed_start, n_seeds, l_w in ((s_tr, 5000, 3, 192), (s_va, 6000, 2, 128)):
        rows = []
        cf_counter = seed_start * 1000
        for s_off in range(n_seeds):
            src_seed = seed_start + s_off
            for rep in range(4):
                ep = src_seed * 10 + rep
                win = 2 if rep < 2 else -1
                turns_ep = (20, 100, 150) if rep % 2 == 0 else (20, 100, 150, 200)
                for ti, t in enumerate(turns_ep):
                    cf_counter += 1  # every turn/decision gets a distinct cf_group_id like real shards
                    wf = np.zeros((l_w, 24), dtype=np.float16)
                    wf[0, 0] = 1.0 if win > 0 else -1.0
                    wt = np.zeros((l_w,), dtype=np.uint8)
                    wm = np.zeros((l_w,), dtype=bool)
                    wm[:8] = True
                    wqr = np.zeros((l_w, 2), dtype=np.int16)
                    wrel_p = np.zeros(((l_w * l_w + 3) // 4,), dtype=np.uint8)
                    mp = np.zeros((64,), dtype=np.float16)
                    pp = np.full((10,), 0.1, dtype=np.float32)
                    # Final turn has invalid cap_risk (-1.0 sentinel, valid=False)
                    cap_v = ti < len(turns_ep) - 1
                    cap_l = (0.0 if win > 0 else 1.0) if cap_v else -1.0
                    rows.append((wf, wt, wm, wqr, wrel_p, min(l_w, 96 if t < 150 else l_w), mp, pp, 66, t, 1, ep, cf_counter, src_seed, win, cap_l, cap_v))
        np.savez(
            str(path),
            world_feat=np.stack([r[0] for r in rows]),
            world_type=np.stack([r[1] for r in rows]),
            world_mask=np.stack([r[2] for r in rows]),
            world_hex_qr=np.stack([r[3] for r in rows]),
            world_rel_packed=np.stack([r[4] for r in rows]),
            world_len=np.array([r[5] for r in rows], dtype=np.int16),
            mem_prev=np.stack([r[6] for r in rows]),
            plan_probs=np.stack([r[7] for r in rows]),
            map_w=np.array([r[8] for r in rows], dtype=np.int16),
            turn=np.array([r[9] for r in rows], dtype=np.int16),
            diff_id=np.array([r[10] for r in rows], dtype=np.uint8),
            episode_id=np.array([r[11] for r in rows], dtype=np.int64),
            cf_group_id=np.array([r[12] for r in rows], dtype=np.int64),
            source_seed=np.array([r[13] for r in rows], dtype=np.int64),
            official_outcome=np.array([r[14] for r in rows], dtype=np.int8),
            cap_risk_20t_label=np.array([r[15] for r in rows], dtype=np.float32),
            cap_risk_20t_valid=np.array([r[16] for r in rows], dtype=bool),
        )

    tr = vc.extract_turn_snapshots_from_shards([s_tr])
    va = vc.extract_turn_snapshots_from_shards([s_va])
    assert tr["world_feat"].shape[1] == 192
    assert va["world_feat"].shape[1] == 128
    # Mixed L128 + L192 shards pad cleanly to L192 via _unpack_rel_2bit_varlen
    both = vc.extract_turn_snapshots_from_shards([s_tr, s_va])
    assert both["world_feat"].shape[1] == 192
    assert both["world_rel_packed"].shape[1] == 9216

    perm_tr, pmeta = vc.permute_episode_outcomes_within_group(tr, seed=99)
    assert pmeta["n_groups"] == 3
    assert pmeta["n_mixed_groups"] == 3
    valid_mask = perm_tr["cap_risk_20t_valid"]
    assert np.all((perm_tr["cap_risk_20t_label"][valid_mask] >= 0.0) & (perm_tr["cap_risk_20t_label"][valid_mask] <= 1.0))

    # Fail closed if -1.0 sentinel ever reaches BCE on a valid row
    with pytest.raises(ValueError, match="Invalid cap_risk_20t_label"):
        vc.compute_pairwise_and_bce_loss(
            torch.zeros(2), torch.zeros(2), torch.tensor([1.0, 0.0]),
            torch.tensor([-1.0, 0.0]), torch.tensor([True, True]),
            torch.tensor([1, 1]), torch.tensor([100, 100]),
        )

    # End-to-end 1-epoch L=192/128 train_one_arm smoke on both real and permuted data
    ckpt = tmp_path / "base.cvfc"
    export_cvfc_binary(PureCivFormer(), str(ckpt))
    res_r = vc.train_one_arm(
        base_checkpoint=ckpt, train_data=tr, val_data=va,
        out_pt=tmp_path / "cr.pt", device=torch.device("cpu"),
        epochs=1, batch_size=32, unfreeze_top_blocks=0, use_bf16=False,
    )
    res_p = vc.train_one_arm(
        base_checkpoint=ckpt, train_data=perm_tr, val_data=va,
        out_pt=tmp_path / "cp.pt", device=torch.device("cpu"),
        epochs=1, batch_size=32, unfreeze_top_blocks=0, use_bf16=False,
    )
    assert res_r["final_eval"]["by_phase"]["t100_199"]["n_mixed_openings"] == 2
    assert res_p["final_eval"]["by_phase"]["t100_199"]["n_mixed_openings"] == 2
    assert np.isfinite(res_p["history"][0]["train"]["cap_loss"]) and res_p["history"][0]["train"]["cap_loss"] >= 0.0
    assert res_r["save_best_epoch"] is True
    assert res_r["best_epoch"] == 1
    saved = torch.load(tmp_path / "cr.pt", map_location="cpu", weights_only=False)
    assert saved["best_epoch"] == 1 and saved["save_best_epoch"] is True


def test_critic_val_selection_score_prefers_higher_ranking_and_cap_risk():
    ev_peak = {
        "by_phase": {
            "t100_199": {"within_opening_acc": 0.7628, "pooled_auroc": 0.7420},
            "t60_99": {"within_opening_acc": 0.6923, "pooled_auroc": 0.6970},
        },
        "cap_risk_20t_auroc": 0.9148,
    }
    ev_overfit = {
        "by_phase": {
            "t100_199": {"within_opening_acc": 0.6667, "pooled_auroc": 0.7378},
            "t60_99": {"within_opening_acc": 0.6795, "pooled_auroc": 0.6900},
        },
        "cap_risk_20t_auroc": 0.9152,
    }
    assert vc._critic_val_selection_score(ev_peak) > vc._critic_val_selection_score(ev_overfit)


def test_bug258_within_difficulty_perm_eliminates_non_mixed_opening_leak():
    """Bug #258: when >50% of openings are non-mixed (all-win or all-loss across replicas),
    within-opening permutation leaves those episodes 100% unchanged (+0.458 real-win correlation
    and ~0.90 cap_risk_20t AUROC leak). Default within_difficulty permutation breaks both leaks
    while preserving exact per-difficulty win counts and cap_risk_20t_valid alignment."""
    rows_ep, rows_seed, rows_diff, rows_out, rows_cap, rows_val = [], [], [], [], [], []
    # 60 openings x 4 replicas = 240 episodes: 20 all-win, 20 all-loss (66.7% non-mixed), 20 mixed (2W/2L)
    ep_id = 0
    for g in range(60):
        for rep in range(4):
            ep_id += 1
            if g < 20:
                win = 1
            elif g < 40:
                win = 0
            else:
                win = 1 if rep < 2 else 0
            for ti in range(4):
                rows_ep.append(ep_id)
                rows_seed.append(1000 + g)
                rows_diff.append(5)
                rows_out.append(win)
                # Final row is invalid (-1.0 sentinel); earlier rows encode opening-correlated cap_risk
                valid = ti < 3
                rows_val.append(valid)
                rows_cap.append((0.0 if win else 1.0) if valid else -1.0)
    data = {
        "episode_id": np.array(rows_ep, dtype=np.int64),
        "source_seed": np.array(rows_seed, dtype=np.int64),
        "cf_group_id": np.array(rows_seed, dtype=np.int64),
        "diff_id": np.array(rows_diff, dtype=np.uint8),
        "official_outcome": np.array(rows_out, dtype=np.int8),
        "cap_risk_20t_label": np.array(rows_cap, dtype=np.float32),
        "cap_risk_20t_valid": np.array(rows_val, dtype=bool),
    }

    # Reproduce Bug #258 leak under legacy within_opening scope
    _, meta_open = vc.permute_episode_outcomes_within_group(data, seed=20261213, scope="within_opening")
    assert meta_open["perm_scope"] == "within_opening"
    assert meta_open["n_mixed_groups"] == 20
    assert meta_open["episode_win_corr_real_vs_perm"] > 0.45

    # Default within_difficulty eliminates the real-win & cap_risk correlation leak
    perm_diff, meta_diff = vc.permute_episode_outcomes_within_group(data, seed=20261213)
    assert meta_diff["perm_scope"] == "within_difficulty"
    assert meta_diff["n_perm_buckets"] == 1
    assert meta_diff["n_mixed_groups"] == 20
    assert abs(meta_diff["episode_win_corr_real_vs_perm"]) < 0.15
    assert int(perm_diff["official_outcome"].sum()) == int(data["official_outcome"].sum())
    v_mask = perm_diff["cap_risk_20t_valid"]
    assert np.all((perm_diff["cap_risk_20t_label"][v_mask] >= 0.0) & (perm_diff["cap_risk_20t_label"][v_mask] <= 1.0))
    # Cap-risk correlation against true opening labels is also broken (<0.10 vs >0.60 within-opening),
    # including on terminal-turn-aligned losing traces
    assert abs(meta_diff["cap_risk_corr_real_vs_perm"]) < 0.10
    cap_corr = float(np.corrcoef(data["cap_risk_20t_label"][v_mask], perm_diff["cap_risk_20t_label"][v_mask])[0, 1])
    assert abs(cap_corr) < 0.10
    assert np.isclose(data["cap_risk_20t_label"][v_mask].mean(), perm_diff["cap_risk_20t_label"][v_mask].mean())


def test_derive_cap_risk_50t_labels_and_within_difficulty_perm_zero_leak(tmp_path):
    """Multi-horizon -50T capital-risk derivation reconstructs exact t_cap = max_pos20 + 1,
    aligns with -50T turning-point forks, breaks correlation cleanly under within_difficulty
    permutation without -1.0 sentinel leaks, and trains end-to-end when cap_risk_50t_weight > 0."""
    rows_ep, rows_t, rows_seed, rows_diff, rows_out, rows_c20, rows_v20 = [], [], [], [], [], [], []
    # Ep 1: cap loss at T200 -> pos20 on T180..T199, invalid >= T200; expects pos50 on T150..T199, 0 on T100..T149
    for ep_id, seed, cap_t in [(1, 5001, 200), (2, 5001, None), (3, 5002, 160), (4, 5002, None)]:
        win = 2 if cap_t is None else -1
        for t in range(80, 215, 5):
            rows_ep.append(ep_id)
            rows_t.append(t)
            rows_seed.append(seed)
            rows_diff.append(5)
            rows_out.append(win)
            if cap_t is not None:
                if t >= cap_t:
                    rows_v20.append(False)
                    rows_c20.append(-1.0)
                else:
                    rows_v20.append(True)
                    rows_c20.append(1.0 if (cap_t - t) <= 20 else 0.0)
            else:
                rows_v20.append(True)
                rows_c20.append(0.0)
    data = {
        "episode_id": np.array(rows_ep, dtype=np.int64),
        "turn": np.array(rows_t, dtype=np.int32),
        "source_seed": np.array(rows_seed, dtype=np.int64),
        "cf_group_id": np.array(rows_seed, dtype=np.int64),
        "diff_id": np.array(rows_diff, dtype=np.uint8),
        "official_outcome": np.array(rows_out, dtype=np.int8),
        "cap_risk_20t_label": np.array(rows_c20, dtype=np.float32),
        "cap_risk_20t_valid": np.array(rows_v20, dtype=bool),
    }
    c50, v50 = vc.derive_cap_risk_50t_labels(data, horizon=50)
    # Ep 1: max_pos20 is T195 (step 5) -> t_cap = 196; T150 (196-150=46<=50) is 1.0, T140 (56>50) is 0.0, T200 invalid
    ep1 = data["episode_id"] == 1
    assert c50[ep1 & (data["turn"] == 150)][0] == 1.0 and bool(v50[ep1 & (data["turn"] == 150)][0]) is True
    assert c50[ep1 & (data["turn"] == 140)][0] == 0.0 and bool(v50[ep1 & (data["turn"] == 140)][0]) is True
    assert c50[ep1 & (data["turn"] == 200)][0] == -1.0 and bool(v50[ep1 & (data["turn"] == 200)][0]) is False
    # Winning episode: all valid and 0.0
    ep2 = data["episode_id"] == 2
    assert bool(np.all(v50[ep2])) and bool(np.all(c50[ep2] == 0.0))

    # Within-difficulty permutation preserves exact valid mask and positive count, zero -1.0 sentinel leak
    data["cap_risk_50t_label"] = c50
    data["cap_risk_50t_valid"] = v50
    perm_d, meta = vc.permute_episode_outcomes_within_group(data, seed=12345, scope="within_difficulty")
    assert "cap_risk_50t_corr_real_vs_perm" in meta
    assert np.array_equal(perm_d["cap_risk_50t_valid"], v50)
    assert float(perm_d["cap_risk_50t_label"][v50].sum()) == float(c50[v50].sum())
    assert bool(np.all((perm_d["cap_risk_50t_label"][v50] >= 0.0) & (perm_d["cap_risk_50t_label"][v50] <= 1.0)))
    assert bool(np.all(perm_d["cap_risk_50t_label"][~v50] == -1.0))

    # Fail closed if -1.0 leaks into cap_risk_50t BCE
    with pytest.raises(ValueError, match="Invalid cap_risk_50t_label"):
        vc.compute_pairwise_and_bce_loss(
            torch.zeros(2), torch.zeros(2), torch.tensor([1.0, 0.0]),
            torch.tensor([0.0, 0.0]), torch.tensor([True, True]),
            torch.tensor([1, 1]), torch.tensor([100, 100]),
            cap50_logits=torch.zeros(2), cap50_label=torch.tensor([-1.0, 0.0]),
            cap50_valid=torch.tensor([True, True]), cap_risk_50t_weight=0.5,
        )

    # End-to-end forward_all & train_one_arm smoke with cap_risk_50t_weight=0.5
    s_tr = tmp_path / "sh50_tr.npz"
    s_va = tmp_path / "sh50_va.npz"
    _make_synthetic_shard(s_tr, group_start=6100, n_groups=3)
    _make_synthetic_shard(s_va, group_start=6200, n_groups=2)
    tr = vc.extract_turn_snapshots_from_shards([s_tr])
    va = vc.extract_turn_snapshots_from_shards([s_va])
    assert "cap_risk_50t_label" in tr and "cap_risk_50t_valid" in tr
    ckpt = tmp_path / "base50.cvfc"
    export_cvfc_binary(PureCivFormer(), str(ckpt))
    res = vc.train_one_arm(
        base_checkpoint=ckpt, train_data=tr, val_data=va,
        out_pt=tmp_path / "c50.pt", device=torch.device("cpu"),
        epochs=1, batch_size=32, unfreeze_top_blocks=0, cap_risk_50t_weight=0.5, use_bf16=False,
    )
    assert res["final_eval"]["cap_risk_50t_auroc"] is not None
    assert np.isfinite(res["history"][0]["train"]["cap50_loss"])
    saved = torch.load(tmp_path / "c50.pt", map_location="cpu", weights_only=False)
    assert saved["use_cap_risk_50t"] is True
    assert "cap_risk_50t_head.weight" in saved["state_dict"]


def test_bug263_within_difficulty_perm_decorrelates_episode_length_and_early_mid_weights(tmp_path):
    """Bug #263: (1) unconstrained single permutation of episodes can draw large chance correlation
    with episode_length (+0.070 in arb1099) aligning Epoch-1 gradients along the frozen trunk's 1D
    survival axis; orthogonal multi-draw selection drives |ep_win_corr|, |ep_len_corr|, |row_win_corr|
    near 0 and isolates RNG streams across win/cap20/cap50. (2) select_epoch matches null control to
    real best_epoch without real-val cherry-picking. (3) early_mid turn weighting upweights T50-150."""
    rows_ep, rows_t, rows_seed, rows_diff, rows_out, rows_c20, rows_v20 = [], [], [], [], [], [], []
    # 200 episodes with strong length-win correlation (winners=10 turns, losers=3 turns)
    for ep_id in range(1, 201):
        win = 1 if (ep_id % 4 == 0) else 0
        n_t = 10 if win else 3
        for ti in range(n_t):
            rows_ep.append(ep_id)
            rows_t.append(20 + ti * 20)
            rows_seed.append(7000 + (ep_id - 1) // 4)
            rows_diff.append(5)
            rows_out.append(win)
            rows_v20.append(True)
            rows_c20.append(0.0 if win else (1.0 if ti == n_t - 1 else 0.0))
    data = {
        "episode_id": np.array(rows_ep, dtype=np.int64),
        "turn": np.array(rows_t, dtype=np.int32),
        "source_seed": np.array(rows_seed, dtype=np.int64),
        "cf_group_id": np.array(rows_seed, dtype=np.int64),
        "diff_id": np.array(rows_diff, dtype=np.uint8),
        "official_outcome": np.array(rows_out, dtype=np.int8),
        "cap_risk_20t_label": np.array(rows_c20, dtype=np.float32),
        "cap_risk_20t_valid": np.array(rows_v20, dtype=bool),
    }
    perm_no50, meta_no50 = vc.permute_episode_outcomes_within_group(data, seed=20269924, scope="within_difficulty")
    assert abs(meta_no50["episode_win_corr_real_vs_perm"]) < 0.05
    assert abs(meta_no50["episode_len_corr_real_vs_perm"]) < 0.05
    assert abs(meta_no50["row_win_corr_real_vs_perm"]) < 0.05

    # Adding cap_risk_50t must NOT change the win permutation (independent spawned RNG streams)
    c50, v50 = vc.derive_cap_risk_50t_labels(data, horizon=50)
    data50 = dict(data, cap_risk_50t_label=c50, cap_risk_50t_valid=v50)
    perm_w50, _ = vc.permute_episode_outcomes_within_group(data50, seed=20269924, scope="within_difficulty")
    assert np.array_equal(perm_no50["official_outcome"], perm_w50["official_outcome"])

    # early_mid turn weighting puts strictly more weight on T100 than T260 (opposite of late_heavy)
    wl_early_bad = torch.tensor([-2.0, 2.0, 2.0, -2.0])  # wrong at T100 (grp 1), right at T260 (grp 2)
    yw = torch.tensor([1.0, 0.0, 1.0, 0.0])
    cy = torch.zeros(4)
    cv = torch.ones(4, dtype=torch.bool)
    grp = torch.tensor([1, 1, 2, 2])
    trn = torch.tensor([100, 100, 260, 260])
    loss_late, _ = vc.compute_pairwise_and_bce_loss(
        wl_early_bad, torch.zeros(4), yw, cy, cv, grp, trn, turn_weight_mode="late_heavy"
    )
    loss_early, _ = vc.compute_pairwise_and_bce_loss(
        wl_early_bad, torch.zeros(4), yw, cy, cv, grp, trn, turn_weight_mode="early_mid"
    )
    assert float(loss_early.item()) > float(loss_late.item())

    # select_epoch saves exact matched epoch when save_best_epoch=False
    s_tr, s_va = tmp_path / "b263_tr.npz", tmp_path / "b263_va.npz"
    _make_synthetic_shard(s_tr, group_start=7100, n_groups=3)
    _make_synthetic_shard(s_va, group_start=7200, n_groups=2)
    tr = vc.extract_turn_snapshots_from_shards([s_tr])
    va = vc.extract_turn_snapshots_from_shards([s_va])
    ckpt = tmp_path / "b263.cvfc"
    export_cvfc_binary(PureCivFormer(), str(ckpt))
    res = vc.train_one_arm(
        base_checkpoint=ckpt, train_data=tr, val_data=va,
        out_pt=tmp_path / "b263_perm.pt", device=torch.device("cpu"),
        epochs=2, batch_size=32, unfreeze_top_blocks=0, turn_weight_mode="early_mid",
        use_bf16=False, save_best_epoch=False, select_epoch=1,
    )
    assert res["best_epoch"] == 1
    assert res["history"][0]["is_best_epoch"] is True
    assert res["history"][1]["is_best_epoch"] is False




