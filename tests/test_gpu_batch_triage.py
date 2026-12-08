#!/usr/bin/env python3
"""Fast CPU unit tests for `scripts/fc_gpu_batch_triage.py` (Offline GPU 100x Idea Filter)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pytest
import torch

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _PROJECT_ROOT / "src"
_SCRIPTS_ROOT = _PROJECT_ROOT / "scripts"
for _p in (str(_SRC_ROOT), str(_SCRIPTS_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fc_depth_expansion as depth_exp  # noqa: E402
import fc_gpu_batch_triage as triage  # noqa: E402
from civ_ai.civ5.models.pure_civformer import (  # noqa: E402
    D_ACT_IN,
    D_CAND_IN,
    D_MEM,
    D_WORLD_IN,
    L_WORLD,
    N_SUBSYSTEMS,
    N_VERBS,
    PureCivFormer,
    export_cvfc_binary,
    load_cvfc_binary,
)


def _pack_world_rel_2bit(world_rel: np.ndarray) -> np.ndarray:
    """Pack `[N, 64, 64]` uint8 values in `0..3` into exact `[N, 1024]` uint8 2-bit layout."""
    n = int(world_rel.shape[0])
    flat = (world_rel.reshape(n, -1).astype(np.uint8) & 0x03).reshape(n, 1024, 4)
    return (flat[:, :, 0] | (flat[:, :, 1] << 2) | (flat[:, :, 2] << 4) | (flat[:, :, 3] << 6)).astype(np.uint8)


def _make_tiny_model(seed: int = 0) -> PureCivFormer:
    torch.manual_seed(seed)
    return PureCivFormer(
        d_model=32,
        n_heads=2,
        world_layers=1,
        action_layers=1,
        d_ffn_world=64,
        d_ffn_action=64,
    )


def _make_synthetic_bnw_npz(
    path: Path,
    *,
    n_maps: int = 6,
    samples_per_map: int = 8,
    k_cands: int = 4,
    seed_offset: int = 1000,
    include_map_id: bool = True,
    rng_seed: int = 7,
) -> Path:
    rng = np.random.default_rng(rng_seed)
    n = n_maps * samples_per_map
    wf = rng.uniform(-0.5, 0.5, size=(n, L_WORLD, D_WORLD_IN)).astype(np.float16)
    wt = np.zeros((n, L_WORLD), dtype=np.uint8)
    wt[:, 1] = 1
    wt[:, 2] = 2
    wt[:, 3:15] = 3
    wm = np.zeros((n, L_WORLD), dtype=np.bool_)
    wm[:, :12] = True
    wqr = np.full((n, L_WORLD, 2), -1, dtype=np.int16)
    wqr[:, 3:12, :] = rng.integers(0, 20, size=(n, 9, 2), dtype=np.int16)
    wrel = rng.integers(0, 4, size=(n, L_WORLD, L_WORLD), dtype=np.uint8)
    wrel_p = _pack_world_rel_2bit(wrel)
    mp = rng.uniform(-0.2, 0.2, size=(n, D_MEM)).astype(np.float16)
    af = rng.uniform(-0.5, 0.5, size=(n, D_ACT_IN)).astype(np.float16)
    aqr = rng.integers(0, 20, size=(n, 2), dtype=np.int16)

    sid = np.array([i % 6 for i in range(n)], dtype=np.uint8)
    cf = rng.uniform(-0.5, 0.5, size=(n, k_cands, D_CAND_IN)).astype(np.float16)
    cv = rng.integers(0, N_VERBS, size=(n, k_cands), dtype=np.uint8)
    cp = np.full((n, k_cands), -1, dtype=np.int8)
    cr = rng.integers(-3, 4, size=(n, k_cands, 2), dtype=np.int16)
    cm = np.ones((n, k_cands), dtype=np.bool_)
    cm[:, -1] = False  # Keep 3 legal actions + 1 masked slot

    chosen = np.zeros((n,), dtype=np.int16)
    returns = np.zeros((n,), dtype=np.float32)
    cf_scores = np.zeros((n,), dtype=np.float32)
    cf_gid = np.zeros((n,), dtype=np.int64)
    seeds = np.zeros((n,), dtype=np.int32)
    map_ids = np.zeros((n,), dtype=np.int32)
    turns = np.zeros((n,), dtype=np.int16)
    diff_ids = np.zeros((n,), dtype=np.uint8)
    cap_lbl = np.full((n,), -1.0, dtype=np.float32)
    cap_val = np.zeros((n,), dtype=np.bool_)
    is_space = np.zeros((n,), dtype=np.bool_)

    # Construct clear peaceful vs threatened states, paired CF groups, and cap_risk labels
    for m in range(n_maps):
        for j in range(samples_per_map):
            i = m * samples_per_map + j
            seeds[i] = seed_offset + m
            map_ids[i] = seed_offset + m
            diff_ids[i] = m % 3
            turns[i] = 50 + (j // 2) * 10
            # Pairs (0,1), (2,3), ... share a counterfactual group
            cf_gid[i] = (seed_offset + m) * 100 + (j // 2)
            is_winner = (j % 2) == 0
            chosen[i] = 0 if is_winner else 1
            returns[i] = 0.75 if is_winner else -0.65
            cf_scores[i] = 1.20 if is_winner else -0.80
            # Half peaceful (EF_AT_WAR_COUNT=0), half threatened (EF_AT_WAR_COUNT=0.5)
            is_threat = (j >= samples_per_map // 2)
            wf[i, 0, triage.EF_AT_WAR_COUNT] = np.float16(0.50 if is_threat else 0.0)
            # Clear learnable signal for cap_risk_20t on feature channel 11
            wf[i, 0, 11] = np.float16(2.0 if is_threat else -2.0)
            if j < samples_per_map - 1:
                cap_val[i] = True
                cap_lbl[i] = 1.0 if is_threat else 0.0
            else:
                # Right-censored sample
                cap_val[i] = False
                cap_lbl[i] = -1.0
            # Mark a subset as Space decisions
            if j == 0:
                is_space[i] = True
                cf[i, 0, 0] = np.float16(2.5)
                cf[i, 1, 0] = np.float16(-2.5)

    save_kwargs: Dict[str, np.ndarray] = dict(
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
        old_logp=np.full((n,), -1.09, dtype=np.float32),
        returns=returns,
        cf_score=cf_scores,
        cf_group_id=cf_gid,
        map_w=np.full((n,), 66, dtype=np.int16),
        seed=seeds,
        turn=turns,
        diff_id=diff_ids,
        cap_risk_20t_label=cap_lbl,
        cap_risk_20t_valid=cap_val,
        is_space_decision=is_space,
    )
    if include_map_id:
        save_kwargs["map_id"] = map_ids
    np.savez(path, **save_kwargs)
    return path


def test_preset_sweeps_and_custom_json(tmp_path: Path) -> None:
    v8 = triage.build_preset_sweep("fast_8")
    v12 = triage.build_preset_sweep("default_12")
    v16 = triage.build_preset_sweep("wide_16")
    assert len(v8) == 8
    assert len(v12) == 12
    assert len(v16) == 16
    assert len({v.name for v in v16}) == 16
    assert any(v.depth_expand_stack == "world" for v in v12)
    assert any(v.depth_expand_stack == "action" for v in v16)

    custom_json = tmp_path / "sweep.json"
    custom_json.write_text(
        json.dumps({"variants": [{"name": "c1", "lr": 1e-4, "epochs": 1}, {"name": "c2", "loss_type": "cispo"}]}),
        encoding="utf-8",
    )
    loaded = triage.load_sweep_variants(sweep_json=custom_json)
    assert [v.name for v in loaded] == ["c1", "c2"]


def test_strict_map_disjoint_split_and_leakage_guard(tmp_path: Path) -> None:
    npz_path = _make_synthetic_bnw_npz(tmp_path / "batch.npz", n_maps=10, samples_per_map=4)
    data = triage.load_concat_npz_batches([npz_path])

    tr_idx, va_idx, audit = triage.split_train_val_by_map(data, val_frac=0.30, split_seed=11)
    assert audit["map_leakage_verified"] is True
    assert audit["overlap_count"] == 0
    assert audit["n_train_maps"] + audit["n_val_maps"] == 10
    assert set(data["map_id"][tr_idx].tolist()).isdisjoint(set(data["map_id"][va_idx].tolist()))

    # Direct leakage MUST raise ValueError
    with pytest.raises(ValueError, match="Map leakage detected"):
        triage.verify_map_disjointness([1001, 1002, 1003], [1003, 1004])

    # External --val-batch sharing a map_id with --rl-batch MUST raise ValueError
    model = _make_tiny_model(seed=1)
    init_cvfc = tmp_path / "init.cvfc"
    export_cvfc_binary(model, init_cvfc)
    leaky_val = _make_synthetic_bnw_npz(tmp_path / "leaky_val.npz", n_maps=3, samples_per_map=4, seed_offset=1008)
    with pytest.raises(ValueError, match="Map leakage detected"):
        triage.run_gpu_batch_triage(
            init_cvfc=init_cvfc,
            rl_batch_paths=[npz_path],
            val_batch_paths=[leaky_val],
            out_dir=tmp_path / "out_leaky",
            variants=[triage.TriageVariant(name="v1", epochs=1, minibatch_size=16)],
            device="cpu",
        )


def test_pairwise_cf_rank_acc_and_sub_drift_ratio() -> None:
    # Two groups: group 10 has 1 ordered pair (correct); group 20 has 1 ordered pair (wrong)
    acc, n_pairs, n_groups = triage.compute_pairwise_cf_rank_accuracy(
        log_probs=np.array([-0.2, -1.5, -2.0, -0.3]),
        scores=np.array([1.0, 0.0, 1.0, 0.0]),
        group_ids=np.array([10, 10, 20, 20]),
    )
    assert n_groups == 2
    assert n_pairs == 2
    assert abs(acc - 0.5) < 1e-9

    drift = triage.compute_subsystem_drift_balance({0: 0.002, 1: 0.004, 2: 0.006, 3: 0.040, 4: None})
    # Active sorted: [0.002, 0.004, 0.006, 0.040], median = 0.005, max = 0.040 -> ratio = 8.0
    assert drift["sub_drift_worst_sub"] == 3
    assert abs(drift["sub_drift_ratio"] - 8.0) < 1e-4


def test_pareto_dominance_and_hard_gate_precedence() -> None:
    def _mk(name: str, cf: float, auroc: float, pkl: float, sp: float, dr: float, passed: bool = True) -> Dict:
        return {
            "variant": {"name": name},
            "val_metrics": {
                "cf_rank_acc": cf,
                "cap_risk_20t_auroc": auroc,
                "peaceful_preserve_kl": pkl,
                "space_top1_acc": sp,
                "sub_drift_ratio": dr,
                "gate_passed": passed,
                "gate_failures": [] if passed else ["peaceful_preserve_kl"],
            },
        }

    entries = [
        _mk("breaker_high_cf", 0.99, 0.99, 0.50, 0.99, 1.0, passed=False),  # Killed by hard gate!
        _mk("pareto_a", 0.90, 0.80, 0.01, 0.85, 2.0, passed=True),          # Front 0
        _mk("pareto_b", 0.80, 0.95, 0.005, 0.90, 1.5, passed=True),         # Front 0 (better auroc/pkl/sp/dr)
        _mk("dominated_c", 0.75, 0.70, 0.02, 0.80, 3.0, passed=True),       # Dominated by both a and b!
    ]
    ranked = triage.rank_pareto_variants(entries, top_k=2)
    by_name = {r["variant"]["name"]: r for r in ranked}
    assert by_name["pareto_a"]["is_pareto_optimal"] is True
    assert by_name["pareto_b"]["is_pareto_optimal"] is True
    assert by_name["dominated_c"]["is_pareto_optimal"] is False
    assert by_name["dominated_c"]["pareto_front_layer"] == 1
    assert by_name["breaker_high_cf"]["selected_for_export"] is False
    assert by_name["breaker_high_cf"]["rank"] == 4
    selected = [r["variant"]["name"] for r in ranked if r["selected_for_export"]]
    assert set(selected) == {"pareto_a", "pareto_b"}


def test_end_to_end_warm_triage_real_grad_steps_depth_expand_and_top_k_export(tmp_path: Path) -> None:
    model = _make_tiny_model(seed=42)
    init_cvfc = tmp_path / "arm_d_tiny.cvfc"
    export_cvfc_binary(model, init_cvfc)

    rl_npz = _make_synthetic_bnw_npz(tmp_path / "rl_batch.npz", n_maps=6, samples_per_map=8, seed_offset=2000)
    pres_npz = _make_synthetic_bnw_npz(tmp_path / "preserve.npz", n_maps=2, samples_per_map=6, seed_offset=5000, rng_seed=19)
    space_npz = _make_synthetic_bnw_npz(tmp_path / "space.npz", n_maps=2, samples_per_map=6, seed_offset=6000, rng_seed=23)

    variants = [
        triage.TriageVariant(
            name="safe_balanced",
            lr=1e-4, epochs=2, minibatch_size=16,
            peaceful_solvency_weight=0.25, peaceful_kl_ratio=4.0,
            ema_kl_coef=0.30, preserve_coef=0.60, cf_rank_coef=0.50,
            cap_risk_aux_coef=0.40, space_ce_coef=0.40, seed=1,
        ),
        triage.TriageVariant(
            name="safe_depth_world_plus1",
            lr=1e-4, epochs=2, minibatch_size=16,
            peaceful_solvency_weight=0.30, peaceful_kl_ratio=3.5,
            ema_kl_coef=0.30, preserve_coef=0.60, cf_rank_coef=0.45,
            cap_risk_aux_coef=0.40, space_ce_coef=0.40,
            depth_expand_stack="world", seed=2,
        ),
        triage.TriageVariant(
            name="safe_cispo",
            loss_type="cispo", lr=8e-5, epochs=2, minibatch_size=16,
            peaceful_solvency_weight=0.30, peaceful_kl_ratio=3.0,
            ema_kl_coef=0.25, preserve_coef=0.50, cf_rank_coef=0.40,
            cap_risk_aux_coef=0.30, space_ce_coef=0.30, seed=3,
        ),
        # Deliberately unanchored huge-LR variant to prove peaceful_preserve_kl hard gate kills it!
        triage.TriageVariant(
            name="peaceful_kl_breaker",
            lr=5e-2, epochs=3, minibatch_size=16,
            peaceful_solvency_weight=1.0, peaceful_kl_ratio=1.0,
            ema_kl_coef=0.0, preserve_coef=0.0, cf_rank_coef=1.0,
            cap_risk_aux_coef=0.1, space_ce_coef=0.0, adaptive_kl=False, seed=4,
        ),
    ]

    out_dir = tmp_path / "triage_out"
    lb = triage.run_gpu_batch_triage(
        init_cvfc=init_cvfc,
        rl_batch_paths=[rl_npz],
        preserve_bank_path=pres_npz,
        space_bank_path=space_npz,
        out_dir=out_dir,
        variants=variants,
        val_frac=0.33,
        split_seed=7,
        top_k=2,
        gates=triage.TriageGates(max_peaceful_kl=0.05, max_sub_drift_ratio=25.0),
        device="cpu",
        eval_batch_size=32,
    )

    assert (out_dir / "triage_leaderboard.json").is_file()
    assert lb["split_audit"]["map_leakage_verified"] is True
    assert lb["n_variants_evaluated"] == 4
    assert lb["n_exported"] <= 2

    by_name = {r["variant"]["name"]: r for r in lb["leaderboard"]}
    # Confirm real gradient updates occurred on every variant
    for name in ("safe_balanced", "safe_depth_world_plus1", "safe_cispo", "peaceful_kl_breaker"):
        assert by_name[name]["train_stats"]["total_steps"] >= 2
        vm = by_name[name]["val_metrics"]
        assert vm["cf_rank_acc"] is not None
        assert vm["cap_risk_20t_auroc"] is not None
        assert vm["peaceful_preserve_kl"] is not None
        assert vm["space_top1_acc"] is not None
        assert vm["sub_drift_ratio"] is not None

    # Confirm peaceful KL breaker was killed by the hard gate and NOT exported!
    assert by_name["peaceful_kl_breaker"]["val_metrics"]["gate_passed"] is False
    assert by_name["peaceful_kl_breaker"]["exported_cvfc"] is None

    # Confirm ONLY top-K (<= 2) .cvfc files were exported and they load cleanly & pass C++ header checks
    exported_files = sorted((out_dir / "survivors").glob("*.cvfc"))
    assert len(exported_files) == lb["n_exported"]
    assert 1 <= len(exported_files) <= 2
    for fpath in exported_files:
        hdr = depth_exp.read_cvfc_header(fpath)
        ok, errs = depth_exp.validate_cpp_cvfc_header(hdr)
        assert ok, f"Invalid .cvfc header on {fpath}: {errs}"
        reloaded = load_cvfc_binary(fpath, device="cpu")
        assert isinstance(reloaded, PureCivFormer)
        if "depth_world_plus1" in fpath.name:
            assert reloaded.world_layers == 2
        else:
            assert reloaded.world_layers == 1


def test_gpu_batch_triage_cli_entrypoint(tmp_path: Path) -> None:
    model = _make_tiny_model(seed=9)
    init_cvfc = tmp_path / "init.cvfc"
    export_cvfc_binary(model, init_cvfc)
    rl_npz = _make_synthetic_bnw_npz(tmp_path / "batch.npz", n_maps=4, samples_per_map=6, seed_offset=3000)
    sweep_json = tmp_path / "sweep.json"
    sweep_json.write_text(
        json.dumps(
            {
                "variants": [
                    {"name": "cli_v1", "lr": 1e-4, "epochs": 1, "minibatch_size": 16, "ema_kl_coef": 0.3},
                    {"name": "cli_v2", "lr": 1e-4, "epochs": 1, "minibatch_size": 16, "depth_expand_stack": "world"},
                ]
            }
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "cli_out"
    rc = triage.main(
        [
            "--init-cvfc", str(init_cvfc),
            "--rl-batch", str(rl_npz),
            "--sweep-json", str(sweep_json),
            "--out-dir", str(out_dir),
            "--top-k", "1",
            "--device", "cpu",
            "--eval-batch-size", "16",
        ]
    )
    assert rc == 0
    lb = json.loads((out_dir / "triage_leaderboard.json").read_text(encoding="utf-8"))
    assert lb["n_variants_evaluated"] == 2
    assert lb["n_exported"] <= 1

