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
