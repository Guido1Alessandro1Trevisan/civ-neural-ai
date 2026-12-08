#!/usr/bin/env python3
"""Unit & integration tests for the 5x-8x Compiled Single-Process A100/L4 Trainer Engine.

Covers:
  1. Exact numerical parity (`< 1e-5`) between vectorized `compute_per_subsystem_kl_vectorized`
     and naive Python loop across all 15 subsystems (including empty, NaN, out-of-range, and
     multi-step `EpochMetricAccumulator` accumulation).
  2. Exact numerical parity (`< 1e-5`) between `fused_policy_forward` (1 concatenated pass)
     and 3 separate forward passes (RL + preserve + space), including mixed `K` candidate
     widths, mixed `map_w`, critic heads, and backward gradients.
  3. `SharedTrainingContext` loads dataset and computes `ref_logp` EXACTLY ONCE across 3
     sweep variants (`dataset_load_calls == 1`, `ref_prepass_calls == 1`,
     `hex_bias_precompute_calls == 1`).
  4. `SUB 12` (`sub12_kl_mult=4.0`) scales SUB 12 KL loss & gradients by exact 4.0x
     without altering any other subsystem (`max_abs_diff < 1e-7`).
  5. `select_gpu_train_preset` returns clean A100 / L4 (`civ5-rl-gpu-v2`) / CPU configs
     with graceful `torch.compile` fallback on CPU/macOS.
  6. Clean `--fast-single-process` integration in `scripts/fc_gpu_batch_triage.py` with
     `moving_prev` anchor support, strict map-leakage guard, and valid `.cvfc v1` exports.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Dict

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
from civ_ai.civ5.training.fast_gpu_trainer import (  # noqa: E402
    DEFAULT_REF_PREPASS_BATCH_SIZE,
    DEFAULT_SUB12_KL_MULT,
    SUB_DIPLOMACY_PROACTIVE,
    EpochMetricAccumulator,
    FastSingleProcessSweepRunner,
    FastVariantConfig,
    FusedPolicyValueModule,
    PolicyBatchSlice,
    SharedTensorBank,
    SharedTrainingContext,
    compute_per_subsystem_kl_vectorized,
    compute_weighted_kl_loss,
    fused_policy_forward,
    maybe_compile_module,
    precompute_ca_hex_bias_indices,
    precompute_world_hex_bias_indices,
    select_gpu_train_preset,
    sub_kl_tensors_to_dict,
)


def _pack_world_rel_2bit(world_rel: np.ndarray) -> np.ndarray:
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


def _make_slice(
    batch_size: int,
    k_cands: int,
    *,
    map_w: int = 66,
    seed: int = 0,
    with_precomputed_hex: bool = False,
) -> PolicyBatchSlice:
    g = torch.Generator().manual_seed(seed)
    wf = torch.randn((batch_size, L_WORLD, D_WORLD_IN), generator=g) * 0.4
    wt = torch.zeros((batch_size, L_WORLD), dtype=torch.uint8)
    wt[:, 1] = 1
    wt[:, 2] = 2
    wt[:, 3:12] = 3
    wm = torch.zeros((batch_size, L_WORLD), dtype=torch.bool)
    wm[:, :12] = True
    wqr = torch.full((batch_size, L_WORLD, 2), -1, dtype=torch.int16)
    wqr[:, 3:12, :] = torch.randint(0, 24, (batch_size, 9, 2), generator=g, dtype=torch.int16)
    wrel = torch.randint(0, 4, (batch_size, L_WORLD, L_WORLD), generator=g, dtype=torch.uint8)
    mp = torch.randn((batch_size, D_MEM), generator=g) * 0.2
    af = torch.randn((batch_size, D_ACT_IN), generator=g) * 0.4
    aqr = torch.randint(0, 24, (batch_size, 2), generator=g, dtype=torch.int16)
    sid = torch.randint(0, N_SUBSYSTEMS, (batch_size,), generator=g, dtype=torch.uint8)
    cf = torch.randn((batch_size, k_cands, D_CAND_IN), generator=g) * 0.4
    cv = torch.randint(0, N_VERBS, (batch_size, k_cands), generator=g, dtype=torch.uint8)
    cp = torch.randint(-1, 12, (batch_size, k_cands), generator=g, dtype=torch.int8)
    cr = torch.randint(-4, 5, (batch_size, k_cands, 2), generator=g, dtype=torch.int16)
    cm = torch.ones((batch_size, k_cands), dtype=torch.bool)
    if k_cands > 2:
        cm[:, -1] = False

    wbd = wbdr = cabd = cabdr = None
    if with_precomputed_hex:
        wbd, wbdr = precompute_world_hex_bias_indices(wqr, map_w=map_w)
        cabd, cabdr = precompute_ca_hex_bias_indices(wqr, aqr, cr, map_w=map_w)

    return PolicyBatchSlice(
        world_feat=wf,
        world_type=wt,
        world_mask=wm,
        world_hex_qr=wqr,
        world_rel=wrel,
        mem_prev=mp,
        act_feat=af,
        act_qr=aqr,
        sub_id=sid,
        cand_feat=cf,
        cand_verb=cv,
        cand_ptr=cp,
        cand_rel_qr=cr,
        cand_mask=cm,
        map_w=map_w,
        world_b_dist=wbd,
        world_b_dir=wbdr,
        ca_b_dist=cabd,
        ca_b_dir=cabdr,
    )


def _make_synthetic_bnw_npz(
    path: Path,
    *,
    n_maps: int = 6,
    samples_per_map: int = 8,
    k_cands: int = 4,
    seed_offset: int = 1000,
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

    sid = np.array([i % N_SUBSYSTEMS for i in range(n)], dtype=np.uint8)
    cf = rng.uniform(-0.5, 0.5, size=(n, k_cands, D_CAND_IN)).astype(np.float16)
    cv = rng.integers(0, N_VERBS, size=(n, k_cands), dtype=np.uint8)
    cp = np.full((n, k_cands), -1, dtype=np.int8)
    cr = rng.integers(-3, 4, size=(n, k_cands, 2), dtype=np.int16)
    cm = np.ones((n, k_cands), dtype=np.bool_)
    if k_cands > 2:
        cm[:, -1] = False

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

    for m in range(n_maps):
        for j in range(samples_per_map):
            i = m * samples_per_map + j
            seeds[i] = seed_offset + m
            map_ids[i] = seed_offset + m
            diff_ids[i] = m % 3
            turns[i] = 50 + (j // 2) * 10
            cf_gid[i] = (seed_offset + m) * 100 + (j // 2)
            is_winner = (j % 2) == 0
            chosen[i] = 0 if is_winner else 1
            returns[i] = 0.75 if is_winner else -0.65
            cf_scores[i] = 1.20 if is_winner else -0.80
            is_threat = j >= samples_per_map // 2
            wf[i, 0, triage.EF_AT_WAR_COUNT] = np.float16(0.50 if is_threat else 0.0)
            wf[i, 0, 11] = np.float16(2.0 if is_threat else -2.0)
            if j < samples_per_map - 1:
                cap_val[i] = True
                cap_lbl[i] = 1.0 if is_threat else 0.0
            if j == 0:
                is_space[i] = True
                cf[i, 0, 0] = np.float16(2.5)
                cf[i, 1, 0] = np.float16(-2.5)

    np.savez(
        path,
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
        map_id=map_ids,
        turn=turns,
        diff_id=diff_ids,
        cap_risk_20t_label=cap_lbl,
        cap_risk_20t_valid=cap_val,
        is_space_decision=is_space,
    )
    return path


# ============================================================================
# 1. Vectorized Zero-Sync Per-Subsystem KL Parity (All 15 Subsystems)
# ============================================================================

def test_vectorized_per_subsystem_kl_exact_parity_all_15_subsystems() -> None:
    """Exact numerical parity (< 1e-5) between vectorized scatter_add_ and naive Python loop."""
    rng = np.random.default_rng(1234)
    n = 1500
    # Guarantee all 15 subsystems appear, plus inject NaN/Inf and out-of-range IDs
    sids_np = np.concatenate([np.arange(N_SUBSYSTEMS, dtype=np.int64), rng.integers(0, N_SUBSYSTEMS, size=n - N_SUBSYSTEMS)])
    kls_np = rng.exponential(scale=0.04, size=n).astype(np.float32)

    # Inject edge cases: NaN, +Inf, negative sid, >= 15 sid
    kls_np[17] = np.nan
    kls_np[43] = np.inf
    sids_np[99] = -1
    sids_np[100] = N_SUBSYSTEMS

    # Naive Python reference loop (mirrors scripts/fc_real_bnw_rl.py:2233)
    ref_sum = np.zeros((N_SUBSYSTEMS,), dtype=np.float64)
    ref_cnt = np.zeros((N_SUBSYSTEMS,), dtype=np.int64)
    for sid_i, kl_i in zip(sids_np.tolist(), kls_np.tolist()):
        if math.isfinite(kl_i) and 0 <= sid_i < N_SUBSYSTEMS:
            ref_sum[sid_i] += kl_i
            ref_cnt[sid_i] += 1
    ref_mean = ref_sum / np.maximum(ref_cnt, 1)

    # Single-shot vectorized call
    kl_t = torch.from_numpy(kls_np)
    sid_t = torch.from_numpy(sids_np)
    vec_mean, vec_sum, vec_cnt = compute_per_subsystem_kl_vectorized(kl_t, sid_t, n_subsystems=N_SUBSYSTEMS)

    assert vec_mean.shape == (N_SUBSYSTEMS,)
    assert torch.equal(vec_cnt, torch.from_numpy(ref_cnt))
    max_diff = float(np.max(np.abs(vec_mean.numpy() - ref_mean)))
    assert max_diff < 1e-5, f"Vectorized per-subsystem KL drifted by {max_diff}"

    # Multi-step zero-sync EpochMetricAccumulator parity across 5 minibatches
    acc = EpochMetricAccumulator(torch.device("cpu"), n_subsystems=N_SUBSYSTEMS)
    for chunk_s in range(0, n, 300):
        chunk_e = min(n, chunk_s + 300)
        acc.record_step(
            total_loss=torch.tensor(1.0),
            pg_loss=torch.tensor(0.5),
            v_loss=torch.tensor(0.2),
            row_kl=kl_t[chunk_s:chunk_e],
            sub_id=sid_t[chunk_s:chunk_e],
        )
    ep_out = acc.finalize(epoch=1)
    assert ep_out["steps"] == 5
    for sid_i in range(N_SUBSYSTEMS):
        got = ep_out["policy_drift_by_subsystem"][str(sid_i)]
        assert got is not None
        assert abs(got - round(float(ref_mean[sid_i]), 6)) < 1e-5

    # Empty subsystem (sub 7 absent) must produce NaN in tensor and None in dict
    keep = sids_np != 7
    m_no7, s_no7, c_no7 = compute_per_subsystem_kl_vectorized(
        torch.from_numpy(kls_np[keep]),
        torch.from_numpy(sids_np[keep]),
        n_subsystems=N_SUBSYSTEMS,
    )
    assert int(c_no7[7].item()) == 0
    assert math.isnan(float(m_no7[7].item()))
    d_no7 = sub_kl_tensors_to_dict(s_no7, c_no7)
    assert d_no7[7] is None


# ============================================================================
# 2. Fused Forward Pass Parity vs 3 Separate Forward Passes
# ============================================================================

@pytest.mark.parametrize("freeze_backbone", [False, True])
@pytest.mark.parametrize("with_precomputed_hex", [False, True])
def test_fused_policy_forward_exact_parity_vs_3_separate_passes(
    freeze_backbone: bool,
    with_precomputed_hex: bool,
) -> None:
    """Exact numerical parity (< 1e-5) between 1 fused forward pass and 3 separate passes."""
    model = _make_tiny_model(seed=17)
    model.eval()

    # Deliberately test DIFFERENT K candidate widths (6, 4, 8) and DIFFERENT map_w (66 vs 80)!
    rl_s = _make_slice(7, k_cands=6, map_w=66, seed=1, with_precomputed_hex=with_precomputed_hex)
    pres_s = _make_slice(5, k_cands=4, map_w=66, seed=2, with_precomputed_hex=with_precomputed_hex)
    sp_s = _make_slice(4, k_cands=8, map_w=80, seed=3, with_precomputed_hex=with_precomputed_hex)

    def _run_separate(sl: PolicyBatchSlice, want_critic: bool = False):
        if freeze_backbone:
            with torch.no_grad():
                H_w, mem_n, _ = model.encode_world(
                    sl.world_feat, sl.world_type, sl.world_mask, sl.world_hex_qr,
                    world_rel=sl.world_rel, mem_prev=sl.mem_prev, map_w=sl.map_w, use_sdpa=True,
                )
        else:
            H_w, mem_n, _ = model.encode_world(
                sl.world_feat, sl.world_type, sl.world_mask, sl.world_hex_qr,
                world_rel=sl.world_rel, mem_prev=sl.mem_prev, map_w=sl.map_w, use_sdpa=True,
            )
        lg = model.score_actions(
            H_w, sl.world_mask, sl.world_hex_qr, sl.act_feat, sl.act_qr, sl.sub_id,
            sl.cand_feat, sl.cand_verb, sl.cand_ptr, sl.cand_rel_qr, sl.cand_mask,
            map_w=sl.map_w, use_sdpa=True,
        )
        cr = (
            model.compute_critic_and_aux(
                H_w, sl.world_mask, mem_n, rl_critic_only=True, include_cap_risk=True,
                world_summary=getattr(model, "_last_pma_summary", None),
            )
            if want_critic
            else None
        )
        return lg, cr

    # 3 separate forward passes + backward
    model.zero_grad(set_to_none=True)
    lg_rl_sep, cr_rl_sep = _run_separate(rl_s, want_critic=True)
    lg_pres_sep, _ = _run_separate(pres_s, want_critic=False)
    lg_sp_sep, _ = _run_separate(sp_s, want_critic=False)
    assert cr_rl_sep is not None
    loss_sep = (
        lg_rl_sep[rl_s.cand_mask].mean()
        + lg_pres_sep[pres_s.cand_mask].mean()
        + lg_sp_sep[sp_s.cand_mask].mean()
        + cr_rl_sep["v_win"].mean()
        + cr_rl_sep["cap_risk_20t_logit"].mean()
    )
    loss_sep.backward()
    grads_sep = {k: p.grad.detach().clone() for k, p in model.named_parameters() if p.grad is not None}

    # ONE single fused forward pass + backward
    model.zero_grad(set_to_none=True)
    fused_mod = FusedPolicyValueModule(model, freeze_backbone=freeze_backbone, use_sdpa=True)
    fwd = fused_policy_forward(
        model,
        rl_s,
        preserve_batch=pres_s,
        space_batch=sp_s,
        use_bf16=False,
        freeze_backbone=freeze_backbone,
        compute_rl_critic=True,
        include_cap_risk=True,
        use_sdpa=True,
        fused_module=fused_mod,
    )
    assert fwd.fused_batch_size == 7 + 5 + 4
    assert fwd.rl_logits.shape == lg_rl_sep.shape
    assert fwd.preserve_logits is not None and fwd.preserve_logits.shape == lg_pres_sep.shape
    assert fwd.space_logits is not None and fwd.space_logits.shape == lg_sp_sep.shape
    assert fwd.rl_critic is not None

    # Exact forward logit & critic parity (< 1e-5)
    assert float((fwd.rl_logits - lg_rl_sep).abs().max().item()) < 1e-5
    assert float((fwd.preserve_logits - lg_pres_sep).abs().max().item()) < 1e-5
    assert float((fwd.space_logits - lg_sp_sep).abs().max().item()) < 1e-5
    assert float((fwd.rl_critic["v_win"] - cr_rl_sep["v_win"]).abs().max().item()) < 1e-5
    assert float((fwd.rl_critic["v_win_logits"] - cr_rl_sep["v_win_logits"]).abs().max().item()) < 1e-5
    assert float((fwd.rl_critic["cap_risk_20t_logit"] - cr_rl_sep["cap_risk_20t_logit"]).abs().max().item()) < 1e-5

    # Exact backward gradient parity (< 1e-5)
    loss_fused = (
        fwd.rl_logits[rl_s.cand_mask].mean()
        + fwd.preserve_logits[pres_s.cand_mask].mean()
        + fwd.space_logits[sp_s.cand_mask].mean()
        + fwd.rl_critic["v_win"].mean()
        + fwd.rl_critic["cap_risk_20t_logit"].mean()
    )
    loss_fused.backward()
    grads_fused = {k: p.grad.detach().clone() for k, p in model.named_parameters() if p.grad is not None}
    assert set(grads_fused.keys()) == set(grads_sep.keys())
    for k in grads_sep:
        g_diff = float((grads_fused[k] - grads_sep[k]).abs().max().item())
        assert g_diff < 1e-5, f"Gradient mismatch on {k}: max_abs_diff={g_diff}"


# ============================================================================
# 3. SharedTrainingContext: Dataset Load & Ref Prepass EXACTLY ONCE Across 3 Variants
# ============================================================================

def test_shared_training_context_loads_and_prepasses_exactly_once_across_3_variants(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify SharedTrainingContext loads .npz and runs ref prepass ONCE across 3 sweep variants."""
    model = _make_tiny_model(seed=42)
    init_cvfc = tmp_path / "init.cvfc"
    export_cvfc_binary(model, init_cvfc)

    rl_npz = _make_synthetic_bnw_npz(tmp_path / "rl_batch.npz", n_maps=6, samples_per_map=8, seed_offset=2000)
    pres_npz = _make_synthetic_bnw_npz(tmp_path / "preserve.npz", n_maps=2, samples_per_map=6, seed_offset=5000, rng_seed=19)
    space_npz = _make_synthetic_bnw_npz(tmp_path / "space.npz", n_maps=2, samples_per_map=6, seed_offset=6000, rng_seed=23)

    # Spy on actual np.load calls for rl_npz and SharedTensorBank.precompute_reference_bf16
    orig_np_load = np.load
    rl_load_count = 0

    def _spy_np_load(file, *args, **kwargs):
        nonlocal rl_load_count
        if Path(str(file)).resolve() == rl_npz.resolve():
            rl_load_count += 1
        return orig_np_load(file, *args, **kwargs)

    orig_precompute = SharedTensorBank.precompute_reference_bf16
    bank_prepass_calls = 0

    def _spy_precompute(self, *args, **kwargs):
        nonlocal bank_prepass_calls
        bank_prepass_calls += 1
        return orig_precompute(self, *args, **kwargs)

    monkeypatch.setattr(np, "load", _spy_np_load)
    monkeypatch.setattr(SharedTensorBank, "precompute_reference_bf16", _spy_precompute)

    ctx = SharedTrainingContext.from_paths(
        init_cvfc=init_cvfc,
        rl_batch_paths=[rl_npz],
        preserve_bank_path=pres_npz,
        space_bank_path=space_npz,
        val_frac=0.33,
        split_seed=7,
        device="cpu",
        ref_batch_size=32,
    )
    assert ctx.dataset_load_calls == 1
    assert ctx.hex_bias_precompute_calls == 1
    assert ctx.ref_prepass_calls == 1
    assert rl_load_count == 1
    # 3 banks (train, val, preserve) prepassed once during context init
    bank_calls_after_init = bank_prepass_calls
    assert bank_calls_after_init == 3

    runner = FastSingleProcessSweepRunner(ctx, use_compile=False)
    variants = [
        FastVariantConfig(name="v1_ppo", lr=1e-4, epochs=2, minibatch_size=16, seed=1),
        FastVariantConfig(name="v2_cispo", loss_type="cispo", lr=8e-5, epochs=2, minibatch_size=16, seed=2),
        FastVariantConfig(name="v3_awr", loss_type="awr", lr=1e-4, epochs=2, minibatch_size=16, seed=3),
    ]
    out_dir = tmp_path / "sweep_out"
    report = runner.run_sweep(variants, out_dir=out_dir, export_all=True)

    # Strictly 1 dataset load and 1 ref prepass across ALL 3 competing variants!
    assert ctx.dataset_load_calls == 1
    assert ctx.ref_prepass_calls == 1
    assert ctx.hex_bias_precompute_calls == 1
    assert rl_load_count == 1
    assert bank_prepass_calls == bank_calls_after_init
    assert report["ref_prepass_calls"] == 1
    assert report["dataset_load_calls"] == 1
    assert report["n_variants"] == 3
    assert (out_dir / "sweep_metrics.json").is_file()

    for v_rec in report["variants"]:
        assert v_rec["train_stats"]["total_steps"] >= 2
        assert v_rec["train_stats"]["used_fused_forward"] is True
        ckpt = Path(v_rec["exported_cvfc"])
        assert ckpt.is_file()
        reloaded = load_cvfc_binary(ckpt, device="cpu")
        assert isinstance(reloaded, PureCivFormer)


# ============================================================================
# 4. SUB 12 Diplomacy KL Multiplier (4.0x on SUB 12 Only, Zero Change Elsewhere)
# ============================================================================

def test_sub12_diplomacy_kl_mult_scales_sub12_only() -> None:
    """Verify sub12_kl_mult=4.0 scales SUB 12 KL loss & gradients by 4x without altering other subsystems."""
    torch.manual_seed(99)
    b, k = 10, 5
    ref_logits = torch.randn((b, k), dtype=torch.float32)
    base_pol_logits = ref_logits + torch.randn((b, k), dtype=torch.float32) * 0.6
    cand_mask = torch.ones((b, k), dtype=torch.bool)
    cand_mask[:, -1] = False
    sub_id = torch.tensor([0, 1, 12, 4, 12, 6, 11, 12, 13, 14], dtype=torch.long)

    pol_1x = base_pol_logits.clone().detach().requires_grad_(True)
    loss_1x, row_kl_1x = compute_weighted_kl_loss(
        ref_logits, pol_1x, cand_mask, sub_id, sub12_kl_mult=1.0
    )
    loss_1x.backward()
    assert pol_1x.grad is not None

    pol_4x = base_pol_logits.clone().detach().requires_grad_(True)
    loss_4x, row_kl_4x = compute_weighted_kl_loss(
        ref_logits, pol_4x, cand_mask, sub_id, sub12_kl_mult=DEFAULT_SUB12_KL_MULT
    )
    loss_4x.backward()
    assert pol_4x.grad is not None

    is_sub12 = sub_id == SUB_DIPLOMACY_PROACTIVE
    not_sub12 = ~is_sub12
    assert int(is_sub12.sum().item()) == 3

    # Raw per-row KL is identical
    torch.testing.assert_close(row_kl_4x, row_kl_1x, atol=1e-7, rtol=1e-7)

    # Loss increase equals exact (4.0 - 1.0) * sum(row_kl[sub12]) / B
    expected_delta = (4.0 - 1.0) * float(row_kl_1x[is_sub12].sum().item()) / float(b)
    assert float(loss_4x.item() - loss_1x.item()) == pytest.approx(expected_delta, abs=1e-6)

    # SUB 12 gradients scale by exact 4.0x
    torch.testing.assert_close(pol_4x.grad[is_sub12], 4.0 * pol_1x.grad[is_sub12], atol=1e-6, rtol=1e-6)
    # Non-SUB-12 gradients are STRICTLY UNCHANGED!
    torch.testing.assert_close(pol_4x.grad[not_sub12], pol_1x.grad[not_sub12], atol=1e-7, rtol=1e-7)


# ============================================================================
# 5. GPU Auto-Tuning Presets (A100 / L4 / CPU) & Graceful torch.compile Fallback
# ============================================================================

def test_select_gpu_train_preset_a100_l4_cpu_and_compile_fallback() -> None:
    """Verify select_gpu_train_preset returns clean A100, L4 (civ5-rl-gpu-v2), and CPU presets."""
    a100_40 = select_gpu_train_preset("cuda", gpu_name="NVIDIA A100-SXM4-40GB", vram_gb=40.0)
    assert a100_40.tier == "a100"
    assert a100_40.use_bf16 is True
    assert 2048 <= a100_40.minibatch_size <= 4096
    assert a100_40.ref_batch_size == DEFAULT_REF_PREPASS_BATCH_SIZE
    assert a100_40.use_fused_adamw is True

    a100_80 = select_gpu_train_preset("cuda", gpu_name="NVIDIA A100-SXM4-80GB", vram_gb=80.0)
    assert a100_80.tier == "a100"
    assert a100_80.use_bf16 is True
    assert a100_80.minibatch_size == 4096

    l4_preset = select_gpu_train_preset("cuda", gpu_name="NVIDIA L4", vram_gb=24.0)
    assert l4_preset.tier == "l4"
    assert l4_preset.use_bf16 is True
    assert 1024 <= l4_preset.minibatch_size <= 2048
    assert l4_preset.ref_batch_size == DEFAULT_REF_PREPASS_BATCH_SIZE

    l4_vm = select_gpu_train_preset("cuda", gpu_name="civ5-rl-gpu-v2", vram_gb=22.0)
    assert l4_vm.tier == "l4"
    assert l4_vm.use_bf16 is True
    assert 1024 <= l4_vm.minibatch_size <= 2048

    cpu_preset = select_gpu_train_preset("cpu")
    assert cpu_preset.tier == "cpu"
    assert cpu_preset.use_bf16 is False
    assert 64 <= cpu_preset.minibatch_size <= 256
    assert cpu_preset.use_compile is False
    assert cpu_preset.compile_mode is None
    assert cpu_preset.use_fused_adamw is False

    # Graceful fallback on CPU/macOS when torch.compile is requested
    tiny = _make_tiny_model(seed=5)
    mod = FusedPolicyValueModule(tiny)
    wrapped, compiled_ok, reason = maybe_compile_module(
        mod, device=torch.device("cpu"), enable_compile=True, mode="reduce-overhead"
    )
    assert wrapped is mod
    assert compiled_ok is False
    assert reason in ("macos_eager_fallback", "non_cuda_device:cpu", "torch.compile_missing")


# ============================================================================
# 6. End-to-End Integration with scripts/fc_gpu_batch_triage.py --fast-single-process
# ============================================================================

def test_triage_cli_fast_single_process_moving_prev_and_leakage_guard(tmp_path: Path) -> None:
    """Verify --fast-single-process in fc_gpu_batch_triage.py end-to-end with moving_prev + leakage guard."""
    arm_d = _make_tiny_model(seed=10)
    wave1 = _make_tiny_model(seed=20)
    arm_d_cvfc = tmp_path / "arm_d.cvfc"
    wave1_cvfc = tmp_path / "wave1.cvfc"
    export_cvfc_binary(arm_d, arm_d_cvfc)
    export_cvfc_binary(wave1, wave1_cvfc)

    rl_npz = _make_synthetic_bnw_npz(tmp_path / "rl_batch.npz", n_maps=6, samples_per_map=8, seed_offset=2000)
    pres_npz = _make_synthetic_bnw_npz(tmp_path / "preserve.npz", n_maps=2, samples_per_map=6, seed_offset=5000, rng_seed=19)
    space_npz = _make_synthetic_bnw_npz(tmp_path / "space.npz", n_maps=2, samples_per_map=6, seed_offset=6000, rng_seed=23)

    # Map leakage guard MUST still raise ValueError in fast_single_process mode!
    leaky_val = _make_synthetic_bnw_npz(tmp_path / "leaky_val.npz", n_maps=2, samples_per_map=4, seed_offset=2005)
    with pytest.raises(ValueError, match="Map leakage detected"):
        triage.run_gpu_batch_triage(
            init_cvfc=wave1_cvfc,
            rl_batch_paths=[rl_npz],
            val_batch_paths=[leaky_val],
            out_dir=tmp_path / "out_leaky_fast",
            variants=[triage.TriageVariant(name="v1", epochs=1, minibatch_size=16)],
            device="cpu",
            fast_single_process=True,
        )

    sweep_json = tmp_path / "fast_sweep.json"
    sweep_json.write_text(
        json.dumps(
            {
                "variants": [
                    {
                        "name": "fast_balanced",
                        "lr": 1e-4,
                        "epochs": 2,
                        "minibatch_size": 16,
                        "ema_kl_coef": 0.30,
                        "preserve_coef": 0.60,
                        "moving_anchor_refresh_epochs": 1,
                        "seed": 1,
                    },
                    {
                        "name": "fast_depth_world_plus1",
                        "lr": 1e-4,
                        "epochs": 1,
                        "minibatch_size": 16,
                        "ema_kl_coef": 0.30,
                        "depth_expand_stack": "world",
                        "seed": 2,
                    },
                    {
                        "name": "fast_cispo",
                        "loss_type": "cispo",
                        "lr": 8e-5,
                        "epochs": 1,
                        "minibatch_size": 16,
                        "ema_kl_coef": 0.30,
                        "seed": 3,
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "fast_cli_out"
    rc = triage.main(
        [
            "--init-cvfc", str(wave1_cvfc),
            "--ref-cvfc", str(arm_d_cvfc),
            "--anchor-mode", "moving_prev",
            "--rl-batch", str(rl_npz),
            "--preserve-bank", str(pres_npz),
            "--space-bank", str(space_npz),
            "--sweep-json", str(sweep_json),
            "--out-dir", str(out_dir),
            "--top-k", "2",
            "--max-peaceful-kl", "0.50",
            "--max-sub-drift-ratio", "50.0",
            "--device", "cpu",
            "--eval-batch-size", "32",
            "--fast-single-process",
            "--sub12-kl-mult", "4.0",
            "--ref-batch-size", "32",
        ]
    )
    assert rc == 0

    lb = json.loads((out_dir / "triage_leaderboard.json").read_text(encoding="utf-8"))
    assert lb["fast_single_process"] is True
    assert lb["fast_engine"]["dataset_load_calls"] == 1
    assert lb["fast_engine"]["ref_prepass_calls"] == 1
    assert lb["fast_engine"]["hex_bias_precompute_calls"] == 1
    assert lb["fast_engine"]["sub12_kl_mult"] == 4.0
    assert lb["anchor_mode"] == "moving_prev"
    assert Path(lb["effective_anchor_cvfc"]).resolve() == wave1_cvfc.resolve()
    assert lb["baseline_val_metrics"]["peaceful_preserve_kl"] == pytest.approx(0.0, abs=1e-6)
    assert lb["n_variants_evaluated"] == 3
    assert 1 <= lb["n_exported"] <= 2

    by_name = {r["variant"]["name"]: r for r in lb["leaderboard"]}
    assert by_name["fast_balanced"]["train_stats"]["anchor_refreshes"] == 1
    assert by_name["fast_balanced"]["train_stats"]["used_fused_forward"] is True
    assert by_name["fast_balanced"]["train_stats"]["sub12_kl_mult"] == 4.0

    # Verify exported .cvfc v1 survivors pass C++ header checks and reload cleanly
    exported_files = sorted((out_dir / "survivors").glob("*.cvfc"))
    assert len(exported_files) == lb["n_exported"]
    for fpath in exported_files:
        hdr = depth_exp.read_cvfc_header(fpath)
        ok, errs = depth_exp.validate_cpp_cvfc_header(hdr)
        assert ok, f"Invalid .cvfc header on {fpath}: {errs}"
        reloaded = load_cvfc_binary(fpath, device="cpu")
        assert isinstance(reloaded, PureCivFormer)
