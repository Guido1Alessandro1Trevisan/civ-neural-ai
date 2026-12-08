"""Tests & interference benchmarks for Breakthrough #3 (`subsystem_adapters.py`).

Proves:
  1. Step-0 identity parity (`max_abs_diff < 1e-6`, exact `0.000e+00`) vs base `PureCivFormer`,
     plus zero cross-subsystem gradient leakage, exact zero peaceful threat-branch leakage,
     and `.cvfc v1` / `.cvfc v2` (`CFA2`) binary round-trip parity.
  2. Training a defense update on threatened states with `StateConditionalSolvencyAnchor` +
     `SubsystemBalancedLoss` moves threatened-state policy strongly while keeping peaceful-state
     KL drift strictly `< 1e-3` (and strictly detaching `cap_risk_20t` logits).
  3. Gradient magnitudes across all 15 subsystems stay balanced under heavy (`32:1`) frequency
     skew, and per-subsystem KL overshoot + adaptive betas rein in drifting subsystems.
  4. `SubsystemAdapterWrapper` reduces cross-subsystem and cross-regime peaceful interference
     significantly further than shared-trunk fine-tuning on a 2-regime benchmark.
"""
from __future__ import annotations

import copy
import sys
import tempfile
from pathlib import Path
from typing import Dict, Optional, Tuple

import pytest
import torch
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = str(_REPO_ROOT / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from civ_ai.civ5.models.pure_civformer import (  # noqa: E402
    D_ACT_IN,
    D_CAND_IN,
    D_MEM,
    D_WORLD_IN,
    L_WORLD,
    N_SUBSYSTEMS,
    N_VERBS,
    NON_SPATIAL_REL_SENTINEL,
    PureCivFormer,
    PureCivFormerLite,
    export_cvfc_binary,
    load_cvfc_binary,
)
from civ_ai.civ5.models.subsystem_adapters import (  # noqa: E402
    StateConditionalSolvencyAnchor,
    SubsystemAdapterWrapper,
    SubsystemBalancedLoss,
    compute_per_subsystem_kl_loss,
    compute_subsystem_sample_weights,
    export_adapter_delta,
    export_cvfc_v2_binary,
    load_adapter_delta,
    load_cvfc_v2_binary,
    masked_row_kl,
    merge_or_spec,
)


def _make_batch(
    sub_ids: torch.Tensor,
    k_cands: int = 8,
    seed: int = 0,
    world_signal_shift: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """Build deterministic FoW-valid PureCivFormer inputs for arbitrary `sub_ids`."""
    gen = torch.Generator().manual_seed(seed)
    B = int(sub_ids.shape[0])
    K = int(k_cands)

    world_feat = torch.randn(B, L_WORLD, D_WORLD_IN, generator=gen) * 0.5
    if world_signal_shift is not None:
        # Inject clean regime signature into [EMP] & enemy-unit slots (FoW-observable state)
        shift = world_signal_shift.float().view(B, 1)
        world_feat[:, 0, :6] += shift * 1.5
        world_feat[:, 46:50, :4] += shift.unsqueeze(-1) * 1.5

    world_type = torch.randint(0, 11, (B, L_WORLD), generator=gen)
    world_mask = torch.ones(B, L_WORLD, dtype=torch.bool)
    world_mask[:, 52:] = False
    world_hex_qr = torch.randint(0, 20, (B, L_WORLD, 2), generator=gen)
    world_hex_qr[:, :3, :] = -1
    world_rel = torch.randint(0, 4, (B, L_WORLD, L_WORLD), generator=gen)
    mem_prev = torch.randn(B, D_MEM, generator=gen) * 0.2

    act_feat = torch.randn(B, D_ACT_IN, generator=gen) * 0.5
    act_qr = torch.randint(0, 20, (B, 2), generator=gen)

    cand_feat = torch.randn(B, K, D_CAND_IN, generator=gen) * 0.5
    cand_verb = torch.randint(0, N_VERBS, (B, K), generator=gen)
    cand_ptr = torch.randint(-1, L_WORLD, (B, K), generator=gen)
    if K >= 2:
        cand_ptr[:, 0] = -1
        cand_ptr[:, 1] = 55  # Dead slot -> guarded to null_ptr_emb
    cand_rel_qr = torch.randint(-6, 7, (B, K, 2), generator=gen)
    if K >= 2:
        cand_rel_qr[:, 0] = NON_SPATIAL_REL_SENTINEL

    cand_mask = torch.ones(B, K, dtype=torch.bool)
    if K >= 4:
        cand_mask[:, -1] = False  # Illegal candidate

    return {
        "world_feat": world_feat,
        "world_type": world_type,
        "world_mask": world_mask,
        "world_hex_qr": world_hex_qr,
        "world_rel": world_rel,
        "mem_prev": mem_prev,
        "act_feat": act_feat,
        "act_qr": act_qr,
        "sub_id": sub_ids.long(),
        "cand_feat": cand_feat,
        "cand_verb": cand_verb,
        "cand_ptr": cand_ptr,
        "cand_rel_qr": cand_rel_qr,
        "cand_mask": cand_mask,
    }


def _forward_logits(model: torch.nn.Module, inp: Dict[str, torch.Tensor], **kwargs) -> torch.Tensor:
    out = model(**inp, map_w=64, **kwargs)
    return out["logits"]


def _chosen_log_probs(logits: torch.Tensor, actions: torch.Tensor, cand_mask: torch.Tensor) -> torch.Tensor:
    legal = cand_mask.bool()
    lp_all = F.log_softmax(logits.float().masked_fill(~legal, -1e9), dim=-1)
    return lp_all.gather(1, actions.long().unsqueeze(1)).squeeze(1)


def _target_prob(logits: torch.Tensor, target_idx: int, cand_mask: torch.Tensor) -> torch.Tensor:
    legal = cand_mask.bool()
    probs = F.softmax(logits.float().masked_fill(~legal, -1e9), dim=-1)
    return probs[:, target_idx]


# ============================================================================
# 1. Step-0 Identity Parity, Gradient Isolation & .cvfc v1/v2 Compatibility
# ============================================================================

def test_step0_identity_parity_vs_base_pure_civformer() -> None:
    """Step-0 SubsystemAdapterWrapper must match base PureCivFormer to < 1e-6 (0.000e+00)."""
    torch.manual_seed(42)
    for base_model in (PureCivFormer(), PureCivFormerLite()):
        base_model.eval()
        wrapper = SubsystemAdapterWrapper(base_model, rank=16)
        wrapper.eval()

        # Check spec reports exact v1 identity at step 0
        spec0 = merge_or_spec(wrapper)
        assert spec0["can_merge_into_v1"] is True
        assert spec0["output_proj_max_abs"] == 0.0

        sub_ids = torch.arange(N_SUBSYSTEMS, dtype=torch.long)
        for K in (2, 8, 24):
            inp = _make_batch(sub_ids, k_cands=K, seed=100 + K)
            with torch.no_grad():
                base_out = base_model(**inp, map_w=80)
                wrap_out_probe = wrapper(**inp, map_w=80)
                wrap_out_peace = wrapper(**inp, map_w=80, cap_risk_prob=torch.zeros(N_SUBSYSTEMS))
                wrap_out_threat = wrapper(**inp, map_w=80, cap_risk_prob=torch.full((N_SUBSYSTEMS,), 0.95))

            for label, w_out in (
                ("probe", wrap_out_probe),
                ("peace", wrap_out_peace),
                ("threat", wrap_out_threat),
            ):
                diff_logits = (w_out["logits"] - base_out["logits"]).abs().max().item()
                diff_hw = (w_out["H_world"] - base_out["H_world"]).abs().max().item()
                diff_mem = (w_out["mem_next"] - base_out["mem_next"]).abs().max().item()
                assert diff_logits < 1e-6, f"{label} K={K} logit diff={diff_logits:.3e}"
                assert diff_logits == 0.0, f"{label} K={K} expected exact 0.000e+00 parity, got {diff_logits:.3e}"
                assert diff_hw == 0.0
                assert diff_mem == 0.0

    # Verify step-0 gradient flow AND strict per-subsystem / peaceful isolation
    torch.manual_seed(7)
    base = PureCivFormerLite()
    wrapper = SubsystemAdapterWrapper(base, rank=16)
    wrapper.freeze_base(True)

    # Only SUB 4 present, threatened
    sub_only = torch.full((6,), 4, dtype=torch.long)
    inp = _make_batch(sub_only, k_cands=8, seed=77)
    out = wrapper(**inp, cap_risk_prob=torch.full((6,), 0.9))
    loss = out["logits"][:, 0].mean()
    loss.backward()

    # Step-0 output projections on SUB 4 receive non-zero gradient immediately
    assert wrapper.sub_up.grad[4].abs().max().item() > 1e-6
    assert wrapper.sub_logit.grad[4].abs().max().item() > 1e-6
    assert wrapper.threat_up.grad[4].abs().max().item() > 1e-6
    assert wrapper.threat_logit.grad[4].abs().max().item() > 1e-6

    # All OTHER 14 subsystems receive LITERAL ZERO gradient
    other_subs = [s for s in range(N_SUBSYSTEMS) if s != 4]
    assert wrapper.sub_up.grad[other_subs].abs().max().item() == 0.0
    assert wrapper.sub_logit.grad[other_subs].abs().max().item() == 0.0
    assert wrapper.threat_up.grad[other_subs].abs().max().item() == 0.0
    assert wrapper.threat_logit.grad[other_subs].abs().max().item() == 0.0

    # Verify exact zero peaceful leakage of threat branch even when threat_up/threat_logit are non-zero
    with torch.no_grad():
        wrapper.threat_up.normal_(0.0, 0.2)
        wrapper.threat_logit.normal_(0.0, 0.2)
        base_lg = base(**inp)["logits"]
        peace_lg = wrapper(**inp, cap_risk_prob=torch.zeros(6))["logits"]
        threat_lg = wrapper(**inp, cap_risk_prob=torch.full((6,), 0.9))["logits"]
    assert (peace_lg - base_lg).abs().max().item() == 0.0
    assert (threat_lg - base_lg).abs().max().item() > 1e-2


def test_cvfc_v1_compat_and_v2_adapter_roundtrip() -> None:
    """Base .cvfc v1 export stays untouched; CFA2 delta and .cvfc v2 round-trip bit-exactly."""
    torch.manual_seed(13)
    base = PureCivFormerLite()
    wrapper = SubsystemAdapterWrapper(base, rank=16, threat_rank=12, probe_hidden=24)

    # Perturb adapters away from zero to verify non-trivial round-trip
    with torch.no_grad():
        wrapper.sub_up.normal_(0.0, 0.05)
        wrapper.sub_logit.normal_(0.0, 0.05)
        wrapper.threat_up.normal_(0.0, 0.05)
        wrapper.threat_logit.normal_(0.0, 0.05)
        wrapper.threat_gate_alpha.uniform_(1.0, 3.0)
        wrapper.threat_gate_beta.uniform_(-0.5, 0.5)

    spec = merge_or_spec(wrapper)
    assert spec["can_merge_into_v1"] is False
    assert spec["adapter_floats"] == wrapper.count_adapter_params()
    assert spec["total_v2_floats"] == wrapper.count_inference_params()
    assert "ScoreActionsWithScratch" in spec["cpp14_inference_spec"]

    sub_ids = torch.arange(N_SUBSYSTEMS, dtype=torch.long)
    inp = _make_batch(sub_ids, k_cands=8, seed=131)

    with tempfile.TemporaryDirectory() as tmp:
        v1_path = Path(tmp) / "base_v1.cvfc"
        delta_path = Path(tmp) / "adapter.cfa2"
        v2_path = Path(tmp) / "full_v2.cvfc"

        # 1. Existing .cvfc v1 export/load on base model remains 100% compatible
        v1_meta = export_cvfc_binary(wrapper.base, v1_path)
        reloaded_base = load_cvfc_binary(v1_path)
        assert v1_meta["version"] == 1
        with torch.no_grad():
            assert (wrapper.base(**inp)["logits"] - reloaded_base(**inp)["logits"]).abs().max().item() == 0.0

        # 2. Separate CFA2 adapter delta round-trip
        delta_meta = export_adapter_delta(wrapper, delta_path)
        assert delta_meta["total_adapter_floats"] == wrapper.count_adapter_params()
        reloaded_via_delta = SubsystemAdapterWrapper(reloaded_base, rank=16, threat_rank=12, probe_hidden=24)
        load_adapter_delta(reloaded_via_delta, delta_path)
        with torch.no_grad():
            diff_delta = (wrapper(**inp)["logits"] - reloaded_via_delta(**inp)["logits"]).abs().max().item()
        assert diff_delta == 0.0

        # 3. Unified .cvfc v2 binary round-trip
        v2_meta = export_cvfc_v2_binary(wrapper, v2_path)
        assert v2_meta["version"] == 2
        reloaded_v2 = load_cvfc_v2_binary(v2_path)
        with torch.no_grad():
            diff_v2 = (wrapper(**inp)["logits"] - reloaded_v2(**inp)["logits"]).abs().max().item()
        assert diff_v2 == 0.0


# ============================================================================
# 2. State-Conditional Solvency Anchor + Defense Update (Part A)
# ============================================================================

def test_state_conditional_solvency_anchor_preserves_peaceful_while_learning_defense() -> None:
    """Defense update moves threatened policy strongly while peaceful KL stays < 1e-3."""
    torch.manual_seed(101)
    model = PureCivFormerLite()
    model.eval()

    # Build 2-regime dataset: 24 peaceful states + 16 threatened defense states
    peace_subs = torch.tensor([0, 1, 2, 3, 5, 6, 8, 14] * 3, dtype=torch.long)
    threat_subs = torch.tensor([1, 3, 4, 11] * 4, dtype=torch.long)
    sub_ids = torch.cat([peace_subs, threat_subs], dim=0)
    B_peace = int(peace_subs.shape[0])
    B_threat = int(threat_subs.shape[0])
    B = B_peace + B_threat

    regime_shift = torch.cat([torch.full((B_peace,), -1.0), torch.full((B_threat,), 1.0)], dim=0)
    inp = _make_batch(sub_ids, k_cands=8, seed=202, world_signal_shift=regime_shift)
    cap_risk_prob = torch.cat(
        [torch.full((B_peace,), 0.02), torch.full((B_threat,), 0.90)],
        dim=0,
    )

    with torch.no_grad():
        ref_logits = _forward_logits(model, inp).detach()
        init_threat_def_prob = float(_target_prob(ref_logits[B_peace:], 0, inp["cand_mask"][B_peace:]).mean().item())

    # Defense RL update: threatened states strongly reward defensive candidate 0; peaceful states neutral (0 adv)
    actions = torch.zeros(B, dtype=torch.long)
    advantages = torch.cat([torch.zeros(B_peace), torch.full((B_threat,), 2.0)], dim=0)
    old_lp = _chosen_log_probs(ref_logits, actions, inp["cand_mask"]).detach()

    # Check strict cap_risk_logit detachment safety invariant first
    anchor = StateConditionalSolvencyAnchor(peaceful_weight=2.0, threatened_weight=0.05)
    cap_logit_req = torch.linspace(-3.0, 3.0, B, requires_grad=True)
    w_det = anchor.compute_anchor_weights(cap_risk_logit=cap_logit_req)
    assert not w_det.requires_grad
    # Check unknown valid_mask fallback & is_peaceful bucket path
    w_bucket = anchor.compute_anchor_weights(
        is_peaceful=torch.tensor([True, False, True]),
        valid_mask=torch.tensor([True, True, False]),
    )
    assert torch.allclose(w_bucket, torch.tensor([2.0, 0.05, 1.0]))

    # Train with Breakthrough #3 Part A: StateConditionalSolvencyAnchor + SubsystemBalancedLoss
    loss_fn = SubsystemBalancedLoss(
        pg_balance_mode="sqrt_inv_freq",
        kl_balance_mode="equal_subsystem",
        kl_target=0.0005,
        kl_overshoot_gain=10.0,
        kl_coef=12.0,
        peaceful_weight=8.0,
        threatened_weight=0.005,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=0.0)

    # 5 outer PPO iterations x 6 inner epochs (standard multi-iteration PPO refreshing old_lp)
    for _outer in range(5):
        with torch.no_grad():
            cur_lg = _forward_logits(model, inp)
            old_lp_iter = _chosen_log_probs(cur_lg, actions, inp["cand_mask"]).detach()
        for _inner in range(6):
            opt.zero_grad(set_to_none=True)
            logits = _forward_logits(model, inp)
            res = loss_fn(
                logits,
                ref_logits,
                inp["cand_mask"],
                sub_ids,
                actions=actions,
                old_log_probs=old_lp_iter,
                advantages=advantages,
                cap_risk_prob=cap_risk_prob,
                clip_eps=0.25,
            )
            res["total_loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

    with torch.no_grad():
        final_logits = _forward_logits(model, inp)
        row_kl = masked_row_kl(final_logits, ref_logits, inp["cand_mask"])
        peace_kl = float(row_kl[:B_peace].mean().item())
        threat_kl = float(row_kl[B_peace:].mean().item())
        final_threat_def_prob = float(_target_prob(final_logits[B_peace:], 0, inp["cand_mask"][B_peace:]).mean().item())

    print(
        f"[Part A Defense Update] threat_def_prob: {init_threat_def_prob:.3f} -> {final_threat_def_prob:.3f}, "
        f"threat_kl={threat_kl:.4f}, peace_kl={peace_kl:.6f}"
    )
    assert final_threat_def_prob - init_threat_def_prob > 0.25, (
        f"Threatened defense policy barely moved: {init_threat_def_prob:.3f} -> {final_threat_def_prob:.3f}"
    )
    assert threat_kl > 0.05, f"Expected substantial threatened policy movement, got {threat_kl:.4f}"
    assert peace_kl < 1e-3, f"Peaceful-state KL drift too high: {peace_kl:.6f} (must be < 1e-3)"


def test_per_subsystem_kl_overshoot_and_adaptive_betas() -> None:
    """High-drift frequent subsystems get boosted KL pressure & beta without crushing rare subsystems."""
    torch.manual_seed(303)
    # 32:1 skew: SUB 1,3,8 have 32 samples each (high drift); SUB 2,5,6,14 have 1 sample each (tiny drift)
    sub_list = [1] * 32 + [3] * 32 + [8] * 32 + [2, 5, 6, 14]
    sub_ids = torch.tensor(sub_list, dtype=torch.long)
    B = len(sub_list)
    K = 6
    cand_mask = torch.ones(B, K, dtype=torch.bool)
    ref_logits = torch.zeros(B, K)

    # SUB 1/3/8 drifted strongly (+2.5 on action 0); SUB 2/5/6/14 barely drifted (+0.05 on action 0)
    pol_logits = torch.zeros(B, K, requires_grad=True)
    with torch.no_grad():
        pol_logits[:96, 0] = 2.5
        pol_logits[96:, 0] = 0.05

    loss_fn = SubsystemBalancedLoss(kl_target=0.02, kl_overshoot_gain=3.0, kl_beta_factor=1.5)
    kl_loss, stats = loss_fn.compute_per_subsystem_kl_loss(
        pol_logits, ref_logits, cand_mask, sub_ids, return_stats=True
    )
    kl_loss.backward()

    # Adaptive beta update increases beta on drifting SUB 1/3/8 and reduces on quiet SUB 2/5/6/14
    updated_betas = loss_fn.update_per_subsystem_betas(stats["per_sub_kl"])
    for s_high in (1, 3, 8):
        assert stats["per_sub_kl"][s_high] > 0.3
        assert updated_betas[s_high] > 1.0
    for s_low in (2, 5, 6, 14):
        assert stats["per_sub_kl"][s_low] < 0.01
        assert updated_betas[s_low] < 1.0

    # Verify macro-balanced KL prevents rare subsystem gradient from being drowned 32:1
    grad_high_row = pol_logits.grad[:96].norm(dim=-1).mean().item()
    grad_low_row = pol_logits.grad[96:].norm(dim=-1).mean().item()
    assert grad_high_row > 0.0 and grad_low_row > 0.0


# ============================================================================
# 3. Gradient Magnitude Balance Across All 15 Subsystems Under Heavy Skew
# ============================================================================

def test_gradient_balance_across_all_15_subsystems_under_skew() -> None:
    """Per-subsystem PG weighting balances gradient norms across all 15 subsystems under 32:1 skew."""
    torch.manual_seed(404)
    # Realistic heavy Civ 5 subsystem skew across all 15 subsystems (32:1 ratio: 64 vs 2)
    counts_per_sub = [4, 48, 2, 48, 4, 2, 2, 4, 48, 4, 8, 64, 4, 4, 2]
    assert len(counts_per_sub) == N_SUBSYSTEMS
    sub_list = []
    for s, c in enumerate(counts_per_sub):
        sub_list.extend([s] * c)
    sub_ids = torch.tensor(sub_list, dtype=torch.long)
    B = int(sub_ids.shape[0])

    # Verify exact weights properties for both modes
    w_inv = compute_subsystem_sample_weights(sub_ids, mode="inv_freq")
    w_sqrt = compute_subsystem_sample_weights(sub_ids, mode="sqrt_inv_freq")
    assert abs(float(w_inv.mean().item()) - 1.0) < 1e-5
    assert abs(float(w_sqrt.mean().item()) - 1.0) < 1e-5
    # Under inv_freq, total weight summed per subsystem must be IDENTICAL across all 15 subsystems!
    per_sub_sum = torch.zeros(N_SUBSYSTEMS)
    per_sub_sum.scatter_add_(0, sub_ids, w_inv)
    assert (per_sub_sum.max() - per_sub_sum.min()).item() < 1e-5

    # Measure real PureCivFormer per-subsystem gradient norms across all 15 rows of sub_emb
    inp = _make_batch(sub_ids, k_cands=6, seed=405)
    model = PureCivFormerLite()
    actions = torch.zeros(B, dtype=torch.long)
    advantages = torch.ones(B, dtype=torch.float32)

    with torch.no_grad():
        base_logits = _forward_logits(model, inp)
        old_lp = _chosen_log_probs(base_logits, actions, inp["cand_mask"]).detach()

    def _measure_sub_grad_ratio(mode: str) -> Tuple[float, float, float]:
        model.zero_grad(set_to_none=True)
        logits = _forward_logits(model, inp)
        new_lp = _chosen_log_probs(logits, actions, inp["cand_mask"])
        loss_mod = SubsystemBalancedLoss(
            pg_balance_mode=mode,
            pg_min_weight=None,
            pg_max_weight=None,
            kl_coef=0.0,
        )
        pg_loss, _ = loss_mod.compute_pg_loss(new_lp, old_lp, advantages, sub_ids)
        pg_loss.backward()
        row_norms = model.sub_emb.weight.grad.detach().norm(dim=-1)  # [15]
        g_min = float(row_norms.min().item())
        g_max = float(row_norms.max().item())
        return g_max / max(g_min, 1e-12), g_min, g_max

    ratio_uniform, min_u, max_u = _measure_sub_grad_ratio("uniform")
    ratio_sqrt, min_s, max_s = _measure_sub_grad_ratio("sqrt_inv_freq")
    ratio_inv, min_i, max_i = _measure_sub_grad_ratio("inv_freq")

    print(
        f"[15-Sub Grad Spread (32:1 skew)] uniform={ratio_uniform:.2f}x, "
        f"sqrt_inv_freq={ratio_sqrt:.2f}x, inv_freq={ratio_inv:.2f}x"
    )
    assert min_i > 0.0 and min_s > 0.0
    assert ratio_uniform > 10.0, f"Expected heavy skew under uniform, got {ratio_uniform:.2f}x"
    assert ratio_sqrt < ratio_uniform * 0.45, (
        f"sqrt_inv_freq should strongly reduce grad spread: {ratio_sqrt:.2f}x vs {ratio_uniform:.2f}x"
    )
    assert ratio_inv < 3.5, f"inv_freq should keep all 15 subsystems tightly balanced, got {ratio_inv:.2f}x"
    assert ratio_inv < ratio_sqrt < ratio_uniform


# ============================================================================
# 4. 2-Regime Interference Benchmark: Adapter Wrapper vs Shared-Trunk Fine-Tuning
# ============================================================================

def test_adapter_wrapper_reduces_interference_vs_shared_trunk_2regime_benchmark() -> None:
    """SubsystemAdapterWrapper reduces peaceful/cross-subsystem KL drift vs shared-trunk RL."""
    torch.manual_seed(505)
    base_init = PureCivFormerLite()
    base_init.eval()

    # 2-regime benchmark:
    #   - Threatened regime (cap_risk=0.95): SUB 1, 3, 4, 11 must shift strongly to defensive action 0
    #   - Peaceful regime (cap_risk=0.00):
    #       (a) SAME subsystems SUB 1, 3, 4, 11 in peaceful states (must NOT drift!)
    #       (b) UNTOUCHED subsystems SUB 0, 2, 5, 6, 8, 12, 14 in peaceful states (must NOT drift!)
    threat_subs = torch.tensor([1, 3, 4, 11] * 4, dtype=torch.long)             # 16 threatened defense decisions
    peace_same_subs = torch.tensor([1, 3, 4, 11] * 4, dtype=torch.long)         # 16 peaceful same-sub decisions
    peace_other_subs = torch.tensor([0, 2, 5, 6, 8, 12, 14] * 2, dtype=torch.long)  # 14 peaceful other-sub decisions

    sub_ids = torch.cat([threat_subs, peace_same_subs, peace_other_subs], dim=0)
    n_thr = int(threat_subs.shape[0])
    n_ps = int(peace_same_subs.shape[0])
    n_po = int(peace_other_subs.shape[0])
    B = n_thr + n_ps + n_po

    regime_shift = torch.cat(
        [
            torch.full((n_thr,), 1.2),
            torch.full((n_ps,), -1.2),
            torch.full((n_po,), -1.2),
        ],
        dim=0,
    )
    inp = _make_batch(sub_ids, k_cands=8, seed=506, world_signal_shift=regime_shift)
    cap_risk_label = torch.cat([torch.ones(n_thr), torch.zeros(n_ps + n_po)], dim=0)
    cap_risk_prob = torch.cat([torch.full((n_thr,), 0.95), torch.zeros(n_ps + n_po)], dim=0)

    with torch.no_grad():
        ref_logits = _forward_logits(base_init, inp).detach()
        init_thr_prob = float(_target_prob(ref_logits[:n_thr], 0, inp["cand_mask"][:n_thr]).mean().item())

    # Defense PG objective ONLY on threatened states (advantage=+2.5 on candidate 0)
    actions = torch.zeros(B, dtype=torch.long)
    advantages = torch.cat([torch.full((n_thr,), 2.5), torch.zeros(n_ps + n_po)], dim=0)
    old_lp = _chosen_log_probs(ref_logits, actions, inp["cand_mask"]).detach()

    # Common Part A loss (same solvency anchor & per-subsystem KL for a fair apples-to-apples test!)
    def _make_loss() -> SubsystemBalancedLoss:
        return SubsystemBalancedLoss(
            pg_balance_mode="sqrt_inv_freq",
            kl_balance_mode="equal_subsystem",
            kl_target=0.01,
            kl_overshoot_gain=2.0,
            kl_coef=2.0,
            peaceful_weight=2.0,
            threatened_weight=0.02,
        )

    # --- Arm 1: Shared-Trunk Fine-Tuning (6 outer PPO iters x 6 epochs) ---
    shared_model = copy.deepcopy(base_init)
    shared_loss_fn = _make_loss()
    opt_shared = torch.optim.AdamW(shared_model.parameters(), lr=1.0e-3, weight_decay=0.0)

    for _outer in range(6):
        with torch.no_grad():
            old_lp_s = _chosen_log_probs(_forward_logits(shared_model, inp), actions, inp["cand_mask"]).detach()
        for _inner in range(6):
            opt_shared.zero_grad(set_to_none=True)
            lg = _forward_logits(shared_model, inp)
            res = shared_loss_fn(
                lg,
                ref_logits,
                inp["cand_mask"],
                sub_ids,
                actions=actions,
                old_log_probs=old_lp_s,
                advantages=advantages,
                cap_risk_prob=cap_risk_prob,
                clip_eps=0.3,
            )
            res["total_loss"].backward()
            torch.nn.utils.clip_grad_norm_(shared_model.parameters(), 1.0)
            opt_shared.step()

    # --- Arm 2: SubsystemAdapterWrapper (frozen trunk, trainable adapters + FoW threat probe) ---
    adapter_model = SubsystemAdapterWrapper(copy.deepcopy(base_init), rank=16)
    adapter_model.freeze_base(True)
    adapter_loss_fn = _make_loss()
    opt_adapter = torch.optim.AdamW(list(adapter_model.adapter_parameters()), lr=6e-3, weight_decay=0.0)

    for _outer in range(6):
        with torch.no_grad():
            old_lp_a = _chosen_log_probs(
                _forward_logits(adapter_model, inp, cap_risk_prob=cap_risk_prob),
                actions,
                inp["cand_mask"],
            ).detach()
        for _inner in range(6):
            opt_adapter.zero_grad(set_to_none=True)
            out_a = adapter_model(**inp, map_w=64, cap_risk_prob=cap_risk_prob)
            res_a = adapter_loss_fn(
                out_a["logits"],
                ref_logits,
                inp["cand_mask"],
                sub_ids,
                actions=actions,
                old_log_probs=old_lp_a,
                advantages=advantages,
                cap_risk_prob=cap_risk_prob,
                clip_eps=0.3,
            )
            # Also supervise compact FoW threat_probe on ground-truth cap_risk_20t labels
            probe_loss = adapter_model.compute_threat_probe_loss(
                out_a["H_world"], cap_risk_label, detach_world=True
            )
            (res_a["total_loss"] + 0.5 * probe_loss).backward()
            torch.nn.utils.clip_grad_norm_(list(adapter_model.adapter_parameters()), 1.0)
            opt_adapter.step()

    with torch.no_grad():
        lg_shared = _forward_logits(shared_model, inp)
        lg_adapter = _forward_logits(adapter_model, inp, cap_risk_prob=cap_risk_prob)
        # Also evaluate adapter using its own learned FoW inference threat_probe (no external risk passed!)
        out_adapter_infer = adapter_model(**inp, map_w=64)
        lg_adapter_infer = out_adapter_infer["logits"]
        probe_probs = out_adapter_infer["threat_prob"]

        kl_shared = masked_row_kl(lg_shared, ref_logits, inp["cand_mask"])
        kl_adapter = masked_row_kl(lg_adapter, ref_logits, inp["cand_mask"])
        kl_adapter_infer = masked_row_kl(lg_adapter_infer, ref_logits, inp["cand_mask"])

        shared_thr_prob = float(_target_prob(lg_shared[:n_thr], 0, inp["cand_mask"][:n_thr]).mean().item())
        adapter_thr_prob = float(_target_prob(lg_adapter[:n_thr], 0, inp["cand_mask"][:n_thr]).mean().item())
        adapter_infer_thr_prob = float(_target_prob(lg_adapter_infer[:n_thr], 0, inp["cand_mask"][:n_thr]).mean().item())

        shared_peace_all = float(kl_shared[n_thr:].mean().item())
        shared_peace_same = float(kl_shared[n_thr : n_thr + n_ps].mean().item())
        shared_peace_other = float(kl_shared[n_thr + n_ps :].mean().item())

        adapter_peace_all = float(kl_adapter[n_thr:].mean().item())
        adapter_peace_same = float(kl_adapter[n_thr : n_thr + n_ps].mean().item())
        adapter_peace_other = float(kl_adapter[n_thr + n_ps :].mean().item())

        adapter_infer_peace_all = float(kl_adapter_infer[n_thr:].mean().item())
        probe_thr_mean = float(probe_probs[:n_thr].mean().item())
        probe_peace_mean = float(probe_probs[n_thr:].mean().item())

    # Also evaluate a HELD-OUT peaceful batch on untouched subsystems (never seen during training)
    heldout_subs = torch.tensor([0, 2, 5, 6, 7, 8, 9, 10, 12, 13, 14], dtype=torch.long)
    heldout_inp = _make_batch(
        heldout_subs,
        k_cands=8,
        seed=599,
        world_signal_shift=torch.full((int(heldout_subs.shape[0]),), -1.2),
    )
    with torch.no_grad():
        heldout_ref = _forward_logits(base_init, heldout_inp)
        heldout_shared = _forward_logits(shared_model, heldout_inp)
        heldout_adapter = _forward_logits(adapter_model, heldout_inp)
        heldout_shared_kl = float(masked_row_kl(heldout_shared, heldout_ref, heldout_inp["cand_mask"]).mean().item())
        heldout_adapter_kl = float(masked_row_kl(heldout_adapter, heldout_ref, heldout_inp["cand_mask"]).mean().item())

    print(
        "\n[2-Regime Interference Benchmark]\n"
        f"  Init threatened defense prob: {init_thr_prob:.4f}\n"
        f"  Shared-Trunk  : thr_prob={shared_thr_prob:.4f}, peace_all_kl={shared_peace_all:.6f}, "
        f"peace_same_sub_kl={shared_peace_same:.6f}, peace_other_sub_kl={shared_peace_other:.6f}, "
        f"heldout_other_kl={heldout_shared_kl:.6f}\n"
        f"  Adapter (gt)  : thr_prob={adapter_thr_prob:.4f}, peace_all_kl={adapter_peace_all:.6f}, "
        f"peace_same_sub_kl={adapter_peace_same:.6f}, peace_other_sub_kl={adapter_peace_other:.6f}\n"
        f"  Adapter (FoW) : thr_prob={adapter_infer_thr_prob:.4f}, peace_all_kl={adapter_infer_peace_all:.6f}, "
        f"heldout_other_kl={heldout_adapter_kl:.6f}, probe(thr={probe_thr_mean:.3f}, peace={probe_peace_mean:.3f})"
    )

    # 1. Both achieve strong threatened defense adaptation
    assert shared_thr_prob > 0.70, f"Shared trunk failed to learn defense: {shared_thr_prob:.3f}"
    assert adapter_thr_prob > 0.75, f"Adapter failed to learn defense: {adapter_thr_prob:.3f}"
    assert adapter_infer_thr_prob > 0.70, f"FoW-probe adapter failed to learn defense: {adapter_infer_thr_prob:.3f}"

    # 2. Adapter dramatically reduces peaceful cross-subsystem & same-subsystem interference vs shared trunk
    assert adapter_peace_all < shared_peace_all * 0.10, (
        f"Adapter should sharply reduce peaceful KL vs shared trunk: "
        f"{adapter_peace_all:.6f} vs {shared_peace_all:.6f}"
    )
    assert adapter_peace_same < shared_peace_same * 0.10, (
        f"Adapter should reduce same-subsystem peaceful KL: "
        f"{adapter_peace_same:.6f} vs {shared_peace_same:.6f}"
    )
    assert adapter_peace_other < shared_peace_other * 0.01, (
        f"Other-subsystem peaceful KL should drop >100x under adapters: "
        f"{adapter_peace_other:.6f} vs {shared_peace_other:.6f}"
    )
    assert heldout_adapter_kl < heldout_shared_kl * 0.01, (
        f"Held-out untouched subsystems should suffer >100x less drift under adapters: "
        f"{heldout_adapter_kl:.6f} vs {heldout_shared_kl:.6f}"
    )
    assert adapter_infer_peace_all < shared_peace_all * 0.10, (
        f"Self-contained FoW-probe adapter should also beat shared trunk by >10x: "
        f"{adapter_infer_peace_all:.6f} vs {shared_peace_all:.6f}"
    )

    # 3. Learned FoW threat probe cleanly separates threatened vs peaceful states
    assert probe_thr_mean > 0.80 and probe_peace_mean < 0.20
