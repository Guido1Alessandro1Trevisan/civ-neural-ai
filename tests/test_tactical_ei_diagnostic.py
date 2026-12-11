"""Unit tests for Stage-1 Tactical Capacity Diagnostic & FoW-Legal Expert Iteration."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import fc_tactical_ei_diagnostic as ei  # noqa: E402


def test_split_king_siege_saves_zero_overlap_and_map_balanced() -> None:
    manifest = {
        "entries": [
            {"difficulty": "king", "map": "Pangaea.lua", "seed": 8500001 + i, "save_turn": 80 + i, "save_rel": f"p{i}.Civ5Save"}
            for i in range(44)
        ] + [
            {"difficulty": "king", "map": "Continents.lua", "seed": 8600001 + i, "save_turn": 90 + i, "save_rel": f"c{i}.Civ5Save"}
            for i in range(28)
        ] + [
            {"difficulty": "emperor", "map": "Pangaea.lua", "seed": 8700001 + i, "save_turn": 70 + i, "save_rel": f"e{i}.Civ5Save"}
            for i in range(20)
        ]
    }
    train, test = ei.split_king_siege_saves(manifest, difficulty="king", n_train=50)
    assert len(train) == 50
    assert len(test) == 22
    assert all(e["difficulty"] == "king" for e in train + test)
    train_seeds = {e["seed"] for e in train}
    test_seeds = {e["seed"] for e in test}
    assert len(train_seeds & test_seeds) == 0
    # Both splits contain both map types
    assert len({e["map"] for e in train}) == 2
    assert len({e["map"] for e in test}) == 2


def test_tactical_ranking_rejects_cp_leak_and_prioritizes_survival_then_kd() -> None:
    leaked = {"ok": True, "cp_leak": 1, "cap_lost": False, "cities_lost": 0, "kills_total": 50, "losses_total": 0, "recs": [{"a": 1}]}
    lost_high_kd = {"ok": True, "cp_leak": 0, "cap_lost": True, "cities_lost": 2, "kills_total": 30, "losses_total": 5, "recs": [{"a": 2}]}
    surv_low_kd = {"ok": True, "cp_leak": 0, "cap_lost": False, "cities_lost": 1, "kills_total": 8, "losses_total": 10, "recs": [{"a": 3}]}
    surv_clean_kd = {"ok": True, "cp_leak": 0, "cap_lost": False, "cities_lost": 0, "kills_total": 14, "losses_total": 4, "recs": [{"a": 4}]}

    best = ei.select_best_tactical_rollout([leaked, lost_high_kd, surv_low_kd, surv_clean_kd])
    assert best is surv_clean_kd
    # If only leaked exists, returns None
    assert ei.select_best_tactical_rollout([leaked]) is None
    # Greedy baseline wins if strictly better than all stochastic samples
    greedy_better = {"ok": True, "cp_leak": 0, "cap_lost": False, "cities_lost": 0, "kills_total": 20, "losses_total": 2, "recs": [{"a": 9}]}
    best2 = ei.select_best_tactical_rollout([surv_low_kd, surv_clean_kd], greedy_baseline=greedy_better, require_beat_or_tie_greedy=True)
    assert best2 is greedy_better


def test_summarize_rollout_group_pooled_kd() -> None:
    rows = [
        {"cap_lost": False, "cities_lost": 0, "kills_total": 12, "losses_total": 4, "major_kills": 10, "major_losses": 4, "cp_leak": 0},
        {"cap_lost": True, "cities_lost": 2, "kills_total": 3, "losses_total": 11, "major_kills": 2, "major_losses": 10, "cp_leak": 0},
    ]
    s = ei.summarize_rollout_group(rows)
    assert s["n"] == 2
    assert s["cap_lost"] == 1
    assert s["cap_lost_pct"] == 50.0
    assert s["pooled_kd"] == 1.0  # 15 / 15 pooled, NOT mean-of-ratios!
    assert s["major_kd"] == round(12 / 14, 3)
    assert s["cp_leak"] == 0


def test_worker_helpers_exist_and_load_save_turns_is_relative_horizon(tmp_path, monkeypatch) -> None:
    """Regression: the first two Phase-1 launches died on nonexistent worker helpers, and a third
    would have run 132T instead of 40T because `--turns` is relative under `--load-save`."""
    for name in ("_discover_lua_flags", "build_engine_env", "parse_fct1_with_returns", "pack_31key_batch_npz"):
        assert hasattr(ei.worker_mod, name), name
    for name in ("parse_audit_json", "parse_summary_csv", "parse_events_csv"):
        assert hasattr(ei.fc_eval, name), name

    captured = {}

    class _Proc:
        returncode = 1
        stdout = ""
        stderr = ""

    def _fake_run(cmd, **kw):
        captured["cmd"] = list(cmd)
        return _Proc()

    monkeypatch.setattr(ei.subprocess, "run", _fake_run)
    db = tmp_path / "equal.db"
    db.write_bytes(b"x")
    entry = {"save_rel": "s.Civ5Save", "seed": 8500001, "difficulty": "king", "map": "Pangaea.lua", "save_turn": 92, "horizon_turns": 40}
    res = ei.run_one_siege_rollout(
        entry, bank_dir=tmp_path, binary="/bin/false", checkpoint="w.cvfc", db_path=str(db),
        lua_path=str(tmp_path), lua_flags=[], temp=0.35, rep=1, record_fct1=True,
    )
    cmd = captured["cmd"]
    assert cmd[cmd.index("--turns") + 1] == "40"
    assert "--load-save" in cmd
    assert res["ok"] is False


def test_masked_forward_kl_handles_neg_inf_without_nan() -> None:
    torch = pytest.importorskip("torch")
    logits_ref = torch.tensor([[2.0, 0.5, float("-inf"), float("-inf")], [1.0, -1.0, 0.0, float("-inf")]])
    logits_cur = torch.tensor([[1.0, 1.5, float("-inf"), float("-inf")], [1.0, -1.0, 0.0, float("-inf")]])
    mask = torch.tensor([[True, True, False, False], [True, True, True, False]])
    kl = ei.compute_masked_forward_kl(logits_cur, logits_ref, mask)
    assert torch.isfinite(kl).all()
    assert float(kl[0].item()) > 0.0
    assert abs(float(kl[1].item())) < 1e-6


def test_split_train_val_by_group_zero_overlap() -> None:
    import numpy as np

    n = 100
    data = {
        "sub_id": np.full(n, 11, dtype=np.int32),
        "cf_group_id": np.repeat(np.arange(10), 10),
        "episode_id": np.repeat(np.arange(10), 10),
    }
    tr, va = ei.split_train_val_by_group(data, 0.2, seed=42)
    assert va is not None
    tr_g = set(tr["cf_group_id"].tolist())
    va_g = set(va["cf_group_id"].tolist())
    assert len(tr_g & va_g) == 0
    assert len(tr["sub_id"]) + len(va["sub_id"]) == n


def test_merge_npz_files_preserves_exact_rows(tmp_path) -> None:
    import numpy as np

    p1 = tmp_path / "a.npz"
    p2 = tmp_path / "b.npz"
    out = tmp_path / "merged.npz"
    np.savez_compressed(p1, sub_id=np.array([11, 4], dtype=np.int32), chosen_idx=np.array([0, 1], dtype=np.int32))
    np.savez_compressed(p2, sub_id=np.array([11, 11, 12], dtype=np.int32), chosen_idx=np.array([2, 0, 1], dtype=np.int32))
    n = ei.merge_npz_files([p1, p2], out)
    assert n == 5
    with np.load(out) as z:
        assert z["sub_id"].tolist() == [11, 4, 11, 11, 12]
        assert z["chosen_idx"].tolist() == [0, 1, 2, 0, 1]


def test_bug48_same_seed_rollouts_get_distinct_work_dirs() -> None:
    """Bug #48: six eval arms replaying one save shared a /dev/shm dir and deleted each other's files."""
    names = {ei.unique_rollout_dir_name(8500004, 0, 0.0) for _ in range(64)}
    assert len(names) == 64
    assert all(n.startswith("fc_ei_w") and "_s8500004_r0_t0_" in n for n in names)


def test_bug49_released_spare_vms_are_not_stopped_at_teardown() -> None:
    """Bug #49: a launcher stopped a spare VM at teardown after another job had claimed it."""
    import inspect

    import fc_eval_fleet as fleet
    import fc_h10_teacher_diagnostic as h10
    import fc_track14_diagnostic as t14
    import fc_track2_cf_search as t2

    started = [("vm-a", "z1"), ("vm-b", "z2"), ("vm-c", "z1")]
    assert fleet.without_released_vms(started, [("vm-b", "z2")]) == [("vm-a", "z1"), ("vm-c", "z1")]
    assert fleet.without_released_vms(started, []) == started
    for mod in (h10, t14, t2):
        src = inspect.getsource(mod)
        assert "started = fleet.without_released_vms(started, spare)" in src, mod.__name__
        assert "claimed = fleet.without_released_vms(claimed, spare)" in src, mod.__name__


def test_bug66_distill_unpack_world_rel_uses_stored_stride_not_bucket_len() -> None:
    """Bug #66: train-distill passed (wrel_p, L, L) instead of (wrel_p, l_stored, L), scrambling
    the 2-bit pairwise relation matrix on every L < l_stored row (87%+ of varlen batches)."""
    import inspect
    import numpy as np

    torch = pytest.importorskip("torch")
    l_stored, l_trim = 192, 64
    mat = np.zeros((1, l_stored, l_stored), dtype=np.uint8)
    for i in range(l_trim):
        for j in range(l_trim):
            mat[0, i, j] = (i * 3 + j) & 0x03
    flat = mat.reshape(1, l_stored * l_stored)
    packed = (
        flat[:, 0::4]
        | (flat[:, 1::4] << 2)
        | (flat[:, 2::4] << 4)
        | (flat[:, 3::4] << 6)
    ).astype(np.uint8)
    unpacked = ei.unpack_distill_world_rel(torch.from_numpy(packed), l_stored=l_stored, l_trim=l_trim)
    assert tuple(unpacked.shape) == (1, l_trim, l_trim)
    assert np.array_equal(unpacked.numpy(), mat[:, :l_trim, :l_trim])
    # Source-level guard: run_train_distill must call unpack_distill_world_rel, never (wrel_p, L, L).
    src = inspect.getsource(ei.run_train_distill)
    assert "unpack_distill_world_rel(" in src
    assert "_unpack_rel_2bit_varlen_gpu(wrel_p, L, L)" not in src


def test_disagree_only_distill_loss_has_zero_grad_on_self_imitation_and_ties() -> None:
    """Self-imitation (teacher == ref argmax or tie) must have zero gradient; disagreement gets CE."""
    torch = pytest.importorskip("torch")
    logits_ref = torch.tensor(
        [
            [2.0, 1.5, 0.0, -1e9],  # argmax=0, chosen=0 -> agree (KL=0, grad=0)
            [1.0, 1.0, 0.0, -1e9],  # exact tie 0/1, chosen=1 -> agree (KL=0, grad=0)
            [2.0, 0.5, 0.0, -1e9],  # argmax=0, chosen=1 -> disagree (CE > 0, non-zero grad)
        ],
        dtype=torch.float32,
    )
    logits_cur = logits_ref.clone().detach().requires_grad_(True)
    chosen = torch.tensor([0, 1, 1], dtype=torch.long)
    mask = torch.tensor([[True, True, True, False]] * 3)
    loss_row, disagree = ei.compute_disagree_only_distill_loss(logits_cur, logits_ref, chosen, mask)
    assert disagree.tolist() == [False, False, True]
    assert abs(float(loss_row[0].item())) < 1e-6
    assert abs(float(loss_row[1].item())) < 1e-6
    assert float(loss_row[2].item()) > 1.0
    loss_row.sum().backward()
    assert torch.allclose(logits_cur.grad[0], torch.zeros(4), atol=1e-6)
    assert torch.allclose(logits_cur.grad[1], torch.zeros(4), atol=1e-6)
    assert float(logits_cur.grad[2, 1].item()) < -0.5  # pushes chosen=1 logit up


def test_bug67_p1_student_binary_uses_remote_civ5_work_and_safe_vm_prep() -> None:
    """Bug #67: default binary pointed at controller symlink /home/guido/civ/runs/bin and
    uncaught SSH prep errors aborted the whole 20-VM eval."""
    import inspect

    import fc_p1_student_train_eval as p1

    assert p1.DEFAULT_PINNED_BINARY.startswith("/home/guido/civ5-work/bin/")
    src = inspect.getsource(p1.run_cpu_eval)
    assert "_safe_start_vm" in src
    assert "except Exception" in src
