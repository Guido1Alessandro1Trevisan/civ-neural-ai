"""Per-Subsystem Interference Fix, State-Conditional Solvency Anchoring, and Threat-Gated Adapters.

Implements Breakthrough #3 for PureCivFormer without breaking `.cvfc v1` compatibility or
`PureCivFormer`'s default forward signature:

  Part A — Zero-C++-Rebuild Immediate Interference Fix (100% `.cvfc v1` compatible):
    1. `compute_per_subsystem_kl_loss`: Macro-balanced per-subsystem KL regularization with
       per-subsystem weights, targets, and smooth overshoot barrier so high-frequency
       subsystems (`SUB 1/3/8/11`) cannot drift 50-500x further than low-frequency
       subsystems (`SUB 2/5/6/14`).
    2. `StateConditionalSolvencyAnchor`: Smoothly applies strong `preserve_kl` anchoring on
       peaceful states (low `cap_risk_20t` probability or peaceful bucket) while relaxing
       anchoring on threatened states (high `cap_risk_20t`) so defensive adaptations do not
       corrupt peaceful solvency. Always detaches risk probabilities to prevent reward/anchor
       hacking of the `cap_risk_20t` head.
    3. `compute_subsystem_sample_weights` & `SubsystemBalancedLoss`: Inverse-frequency /
       sqrt-balanced policy-gradient sample weighting + per-subsystem adaptive KL betas so
       all 15 subsystems learn cleanly under heavily skewed decision frequencies.

  Part B — Architectural Upgrade (Threat-Gated + Per-Subsystem Residual Adapters, `.cvfc v2`):
    - `SubsystemAdapterWrapper(nn.Module)`: Wraps any `PureCivFormer` (e.g. Arm D Deep-128
      or `PureCivFormerLite`) with:
        * Lightweight low-rank (`r=16`) per-subsystem residual adapters (`15` independent
          bottlenecks) on decoded candidate representations + direct low-rank logit residual.
        * Learned `cap_risk_20t` threat-gating modulation with a FoW-only compact inference
          `threat_probe` reading `[EMP, MEM, PLAN]` tokens from `H_world[:, :3, :]` (or
          accepting explicit `cap_risk_prob` / `cap_risk_logit` during training).
        * Strict zero-initialization on all residual output projections (`sub_up`,
          `threat_up`, `sub_logit`, `threat_logit`), guaranteeing exact step-0 identity
          parity (`0.000e+00` max abs diff) against the wrapped `PureCivFormer`.
    - `export_adapter_delta` / `load_adapter_delta`, `export_cvfc_v2_binary` /
      `load_cvfc_v2_binary`, and `merge_or_spec`: Deterministic binary export/load and
      exact C++14 inference path specification for `cpp/policy/CivFullControlNet.h`.
"""
from __future__ import annotations

import math
import os
import struct
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from civ_ai.civ5.models.pure_civformer import (
    ARCH_PURE_CIVFORMER,
    CVFC_HEADER_BYTES,
    CVFC_HEADER_FMT,
    CVFC_MAGIC,
    CVFC_VERSION,
    D_MODEL,
    N_SUBSYSTEMS,
    NON_SPATIAL_REL_SENTINEL,
    RMS_EPS,
    SUBSYSTEM_NAMES,
    WORLD_SLOT_EMP,
    WORLD_SLOT_MEM,
    WORLD_SLOT_PLAN,
    PureCivFormer,
    RMSNorm,
    compute_hex_bias_indices,
)

# ============================================================================
# .cvfc v2 / Adapter Delta Binary Format Constants
# ============================================================================

CVFC_V2_VERSION: int = 2
CVFC_ADAPTER_MAGIC: int = 0x32414643  # Little-endian ASCII "CFA2"
CVFC_ADAPTER_VERSION: int = 1
CVFC_ADAPTER_HEADER_FMT: str = "<8I"
CVFC_ADAPTER_HEADER_BYTES: int = 32


# ============================================================================
# Part A: Masked KL, Per-Subsystem Balancing, State-Conditional Solvency Anchor
# ============================================================================

def masked_row_kl(
    policy_logits: torch.Tensor,
    ref_logits: torch.Tensor,
    cand_mask: torch.Tensor,
    *,
    temperature: float = 1.0,
    direction: str = "forward",
) -> torch.Tensor:
    """Compute per-row masked KL divergence in FP32 strictly over legal actions (`cand_mask`).

    Args:
        policy_logits: `[B, K]` current policy logits.
        ref_logits: `[B, K]` reference/anchor logits (always treated as detached target).
        cand_mask: `[B, K]` boolean or 0/1 legal action mask.
        temperature: Softmax temperature (> 0). Scales output by `T^2`.
        direction:
            - `"forward"` (default): `KL(p_ref || p_policy)` (matches `fc_real_bnw_rl.py`)
            - `"reverse"`: `KL(p_policy || p_ref)`
            - `"symmetric"`: `0.5 * (KL(p_ref || p_policy) + KL(p_policy || p_ref))`

    Returns:
        `kl_per_row: Tensor[B]` (FP32, non-negative, 0.0 on all-masked rows, never NaN).
    """
    if policy_logits.ndim != 2 or ref_logits.shape != policy_logits.shape or cand_mask.shape != policy_logits.shape:
        raise ValueError(
            f"Expected matching 2D tensors [B, K] for policy_logits/ref_logits/cand_mask, got "
            f"{tuple(policy_logits.shape)}, {tuple(ref_logits.shape)}, {tuple(cand_mask.shape)}"
        )
    if direction not in ("forward", "reverse", "symmetric"):
        raise ValueError(f"Unsupported KL direction {direction!r}; expected 'forward', 'reverse', or 'symmetric'")

    with torch.amp.autocast(device_type=policy_logits.device.type, enabled=False):
        legal = cand_mask.to(device=policy_logits.device, dtype=torch.bool)
        any_legal = legal.any(dim=-1)
        safe_legal = torch.where(any_legal.unsqueeze(-1), legal, torch.ones_like(legal))

        t = max(float(temperature), 1e-4)
        p_scaled = (policy_logits.float() / t).masked_fill(~safe_legal, -1e9)
        r_scaled = (ref_logits.detach().to(device=policy_logits.device).float() / t).masked_fill(~safe_legal, -1e9)

        p_log_probs = F.log_softmax(p_scaled, dim=-1)
        r_log_probs = F.log_softmax(r_scaled, dim=-1)

        if direction in ("forward", "symmetric"):
            # Use exp(log_softmax) so backward exp(p_log_probs) - r_probs cancels to bit-exact 0.0 when logits == ref
            r_probs = torch.where(legal, r_log_probs.exp(), torch.zeros_like(r_log_probs))
            kl_fwd = torch.where(legal, r_probs * (r_log_probs - p_log_probs), torch.zeros_like(r_probs)).sum(dim=-1)
            kl_fwd = kl_fwd.clamp(min=0.0)
        if direction in ("reverse", "symmetric"):
            p_probs = torch.where(legal, p_log_probs.exp(), torch.zeros_like(p_log_probs))
            kl_rev = torch.where(legal, p_probs * (p_log_probs - r_log_probs), torch.zeros_like(p_probs)).sum(dim=-1)
            kl_rev = kl_rev.clamp(min=0.0)

        if direction == "forward":
            kl_row = kl_fwd
        elif direction == "reverse":
            kl_row = kl_rev
        else:
            kl_row = 0.5 * (kl_fwd + kl_rev)

        kl_row = kl_row * (t * t)
        return torch.where(any_legal, kl_row, torch.zeros_like(kl_row))


def compute_per_subsystem_kl_loss(
    policy_logits: torch.Tensor,
    ref_logits: torch.Tensor,
    cand_mask: torch.Tensor,
    sub_id: torch.Tensor,
    *,
    n_subsystems: int = N_SUBSYSTEMS,
    sub_weights: Optional[torch.Tensor] = None,
    sub_target_kl: Optional[Union[float, torch.Tensor]] = None,
    overshoot_power: float = 1.0,
    overshoot_gain: float = 2.0,
    sample_weights: Optional[torch.Tensor] = None,
    temperature: float = 1.0,
    direction: str = "forward",
    balance_mode: str = "equal_subsystem",
    return_stats: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, Any]]]:
    """Compute per-subsystem balanced KL loss preventing high-frequency subsystem drift skew.

    Under standard uniform batch-mean KL, frequent subsystems (`SUB 1/3/8/11`) can drift
    50-500x more than rare subsystems (`SUB 2/5/6/14`) or vice versa. This function:
      1. Computes exact masked FP32 per-row KL over legal actions.
      2. Applies optional per-sample `sample_weights` (e.g. from `StateConditionalSolvencyAnchor`)
         while normalizing each subsystem by its valid row count `n_s` so sample-level anchor
         relaxation on threatened states is NEVER cancelled out.
      3. Aggregates per subsystem using `balance_mode`:
         - `"equal_subsystem"` (default): macro-average across present subsystems so every
           present subsystem receives equal KL protection weight regardless of batch count.
         - `"sqrt_inv_freq"`: weights each present subsystem by `sqrt(n_s)` (intermediate).
         - `"micro"`: standard row-mean (still supports `sub_weights` & `sample_weights`).
      4. Optionally adds a smooth differentiable overshoot barrier for any subsystem whose
         effective mean KL exceeds `sub_target_kl[s]`, aggressively pulling back runaway
         subsystems without over-constraining well-behaved subsystems.
    """
    device = policy_logits.device
    B = int(policy_logits.shape[0])
    n_sub = int(n_subsystems)

    if sub_id.reshape(-1).shape[0] != B:
        raise ValueError(f"sub_id length {sub_id.reshape(-1).shape[0]} != batch size {B}")
    if balance_mode not in ("equal_subsystem", "sqrt_inv_freq", "micro"):
        raise ValueError(
            f"Unsupported balance_mode {balance_mode!r}; expected 'equal_subsystem', 'sqrt_inv_freq', or 'micro'"
        )

    with torch.amp.autocast(device_type=device.type, enabled=False):
        row_kl = masked_row_kl(
            policy_logits, ref_logits, cand_mask, temperature=temperature, direction=direction
        )  # [B]
        legal_row = cand_mask.to(device=device, dtype=torch.bool).any(dim=-1)  # [B]
        sids = sub_id.to(device=device, dtype=torch.long).reshape(-1)
        valid_sub = (sids >= 0) & (sids < n_sub)
        valid = legal_row & valid_sub

        if sample_weights is not None:
            w_samp = sample_weights.to(device=device, dtype=torch.float32).reshape(-1).clamp(min=0.0)
            if w_samp.shape[0] != B:
                raise ValueError(f"sample_weights length {w_samp.shape[0]} != batch size {B}")
        else:
            w_samp = torch.ones(B, device=device, dtype=torch.float32)

        if sub_weights is not None:
            w_sub = sub_weights.to(device=device, dtype=torch.float32).reshape(-1).clamp(min=0.0)
            if w_sub.shape[0] != n_sub:
                raise ValueError(f"sub_weights length {w_sub.shape[0]} != n_subsystems {n_sub}")
        else:
            w_sub = torch.ones(n_sub, device=device, dtype=torch.float32)

        target_vec: Optional[torch.Tensor] = None
        if sub_target_kl is not None:
            if isinstance(sub_target_kl, torch.Tensor):
                target_vec = sub_target_kl.to(device=device, dtype=torch.float32).reshape(-1).clamp(min=1e-6)
                if target_vec.shape[0] == 1:
                    target_vec = target_vec.expand(n_sub)
                elif target_vec.shape[0] != n_sub:
                    raise ValueError(f"sub_target_kl length {target_vec.shape[0]} != n_subsystems {n_sub}")
            else:
                target_vec = torch.full((n_sub,), max(float(sub_target_kl), 1e-6), device=device, dtype=torch.float32)

        if not bool(valid.any().item()):
            zero_loss = (policy_logits.float() * 0.0).sum()
            if not return_stats:
                return zero_loss
            return zero_loss, {
                "per_sub_kl": {s: None for s in range(n_sub)},
                "per_sub_weighted_kl": {s: None for s in range(n_sub)},
                "per_sub_counts": {s: 0 for s in range(n_sub)},
                "num_active_subsystems": 0,
                "max_sub_kl": 0.0,
                "min_sub_kl": 0.0,
            }

        sids_safe = torch.where(valid, sids, torch.zeros_like(sids))
        valid_f = valid.float()

        # Vectorized per-subsystem accumulation (fully differentiable, zero Python loops over batch)
        counts = torch.zeros(n_sub, device=device, dtype=torch.float32)
        counts.scatter_add_(0, sids_safe, valid_f)

        raw_sums = torch.zeros(n_sub, device=device, dtype=torch.float32)
        raw_sums.scatter_add_(0, sids_safe, row_kl * valid_f)

        eff_sums = torch.zeros(n_sub, device=device, dtype=torch.float32)
        eff_sums.scatter_add_(0, sids_safe, row_kl * w_samp * valid_f)

        present = counts > 0.0
        safe_counts = counts.clamp(min=1.0)
        sub_raw_mean = raw_sums / safe_counts  # [n_sub]
        sub_eff_mean = eff_sums / safe_counts  # [n_sub]

        # Optional smooth differentiable overshoot barrier when effective KL exceeds per-sub target
        sub_penalty = sub_eff_mean
        if target_vec is not None and float(overshoot_gain) > 0.0:
            excess = F.relu(sub_eff_mean - target_vec)
            p = max(float(overshoot_power), 0.0)
            barrier = float(overshoot_gain) * (excess.pow(1.0 + p) / target_vec.pow(p))
            sub_penalty = sub_eff_mean + barrier

        if balance_mode == "equal_subsystem":
            agg_w = torch.where(present, w_sub, torch.zeros_like(w_sub))
        elif balance_mode == "sqrt_inv_freq":
            agg_w = torch.where(present, w_sub * counts.sqrt(), torch.zeros_like(w_sub))
        else:  # "micro"
            agg_w = torch.where(present, w_sub * counts, torch.zeros_like(w_sub))

        denom = agg_w.sum().clamp(min=1e-8)
        loss = (agg_w * sub_penalty).sum() / denom

        if not return_stats:
            return loss

        with torch.no_grad():
            cnt_list = counts.long().cpu().tolist()
            raw_list = sub_raw_mean.detach().cpu().tolist()
            eff_list = sub_eff_mean.detach().cpu().tolist()
            per_sub_kl: Dict[int, Optional[float]] = {}
            per_sub_w_kl: Dict[int, Optional[float]] = {}
            per_sub_cnt: Dict[int, int] = {}
            active_kls: List[float] = []
            for s in range(n_sub):
                c_s = int(cnt_list[s])
                per_sub_cnt[s] = c_s
                if c_s > 0:
                    per_sub_kl[s] = float(raw_list[s])
                    per_sub_w_kl[s] = float(eff_list[s])
                    active_kls.append(float(raw_list[s]))
                else:
                    per_sub_kl[s] = None
                    per_sub_w_kl[s] = None
            stats: Dict[str, Any] = {
                "per_sub_kl": per_sub_kl,
                "per_sub_weighted_kl": per_sub_w_kl,
                "per_sub_counts": per_sub_cnt,
                "num_active_subsystems": len(active_kls),
                "max_sub_kl": max(active_kls) if active_kls else 0.0,
                "min_sub_kl": min(active_kls) if active_kls else 0.0,
                "mean_sub_kl": (sum(active_kls) / float(len(active_kls))) if active_kls else 0.0,
            }
        return loss, stats


class StateConditionalSolvencyAnchor(nn.Module):
    """State-conditional KL anchor preserving peaceful solvency while relaxing on capital threat.

    Maps each decision's `cap_risk_20t` threat probability `p in [0, 1]` (or explicit
    `is_peaceful` bucket) to a smooth anchor multiplier `w(p)`:
      - `p <= peaceful_threshold`: `w = peaceful_weight` (strong anchor locking peaceful policy)
      - `p >= threatened_threshold`: `w = threatened_weight` (relaxed anchor permitting defense)
      - In between: `C^1` cubic Hermite smoothstep interpolation `3t^2 - 2t^3`.

    CRITICAL SAFETY INVARIANT:
      Threat probabilities / logits are ALWAYS detached inside `compute_anchor_weights` so
      policy-KL gradients can NEVER corrupt the `cap_risk_20t` head into exaggerating risk
      to escape the solvency anchor.
    """

    def __init__(
        self,
        peaceful_weight: float = 2.0,
        threatened_weight: float = 0.05,
        peaceful_threshold: float = 0.10,
        threatened_threshold: float = 0.50,
        unknown_weight: float = 1.0,
    ) -> None:
        super().__init__()
        if float(peaceful_weight) < 0.0 or float(threatened_weight) < 0.0 or float(unknown_weight) < 0.0:
            raise ValueError("Anchor weights must be non-negative")
        if float(threatened_threshold) <= float(peaceful_threshold):
            raise ValueError(
                f"threatened_threshold ({threatened_threshold}) must exceed peaceful_threshold ({peaceful_threshold})"
            )
        self.peaceful_weight = float(peaceful_weight)
        self.threatened_weight = float(threatened_weight)
        self.peaceful_threshold = float(peaceful_threshold)
        self.threatened_threshold = float(threatened_threshold)
        self.unknown_weight = float(unknown_weight)

    def threat_gate(
        self,
        *,
        cap_risk_prob: Optional[torch.Tensor] = None,
        cap_risk_logit: Optional[torch.Tensor] = None,
        is_peaceful: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute detached smooth threat gate `g in [0, 1]` (0 = peaceful, 1 = threatened)."""
        if cap_risk_prob is not None:
            p = cap_risk_prob.detach().float().reshape(-1).clamp(0.0, 1.0)
            span = max(self.threatened_threshold - self.peaceful_threshold, 1e-6)
            t = ((p - self.peaceful_threshold) / span).clamp(0.0, 1.0)
            return t * t * (3.0 - 2.0 * t)
        if cap_risk_logit is not None:
            p = torch.sigmoid(cap_risk_logit.detach().float().reshape(-1))
            span = max(self.threatened_threshold - self.peaceful_threshold, 1e-6)
            t = ((p - self.peaceful_threshold) / span).clamp(0.0, 1.0)
            return t * t * (3.0 - 2.0 * t)
        if is_peaceful is not None:
            peace = is_peaceful.detach().to(dtype=torch.bool).reshape(-1)
            return (~peace).float()
        raise ValueError("Provide one of cap_risk_prob, cap_risk_logit, or is_peaceful")

    def compute_anchor_weights(
        self,
        *,
        cap_risk_prob: Optional[torch.Tensor] = None,
        cap_risk_logit: Optional[torch.Tensor] = None,
        is_peaceful: Optional[torch.Tensor] = None,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute detached per-sample solvency anchor weights `[B]`."""
        g = self.threat_gate(
            cap_risk_prob=cap_risk_prob,
            cap_risk_logit=cap_risk_logit,
            is_peaceful=is_peaceful,
        )
        w = (1.0 - g) * self.peaceful_weight + g * self.threatened_weight
        if valid_mask is not None:
            vm = valid_mask.detach().to(device=w.device, dtype=torch.bool).reshape(-1)
            if vm.shape[0] != w.shape[0]:
                raise ValueError(f"valid_mask length {vm.shape[0]} != batch size {w.shape[0]}")
            w = torch.where(vm, w, torch.full_like(w, self.unknown_weight))
        return w

    def compute_loss(
        self,
        policy_logits: torch.Tensor,
        ref_logits: torch.Tensor,
        cand_mask: torch.Tensor,
        sub_id: Optional[torch.Tensor] = None,
        *,
        cap_risk_prob: Optional[torch.Tensor] = None,
        cap_risk_logit: Optional[torch.Tensor] = None,
        is_peaceful: Optional[torch.Tensor] = None,
        valid_mask: Optional[torch.Tensor] = None,
        n_subsystems: int = N_SUBSYSTEMS,
        sub_weights: Optional[torch.Tensor] = None,
        sub_target_kl: Optional[Union[float, torch.Tensor]] = None,
        overshoot_power: float = 1.0,
        overshoot_gain: float = 2.0,
        balance_mode: str = "equal_subsystem",
        temperature: float = 1.0,
        direction: str = "forward",
        return_stats: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, Any]]]:
        """Compute state-conditional solvency-anchored KL loss (optionally per-subsystem balanced)."""
        device = policy_logits.device
        anchor_w = self.compute_anchor_weights(
            cap_risk_prob=cap_risk_prob,
            cap_risk_logit=cap_risk_logit,
            is_peaceful=is_peaceful,
            valid_mask=valid_mask,
        ).to(device=device)

        if sub_id is not None:
            res = compute_per_subsystem_kl_loss(
                policy_logits,
                ref_logits,
                cand_mask,
                sub_id,
                n_subsystems=n_subsystems,
                sub_weights=sub_weights,
                sub_target_kl=sub_target_kl,
                overshoot_power=overshoot_power,
                overshoot_gain=overshoot_gain,
                sample_weights=anchor_w,
                temperature=temperature,
                direction=direction,
                balance_mode=balance_mode,
                return_stats=return_stats,
            )
            if not return_stats:
                return res
            loss, stats = res  # type: ignore[misc]
        else:
            row_kl = masked_row_kl(
                policy_logits, ref_logits, cand_mask, temperature=temperature, direction=direction
            )
            legal_row = cand_mask.to(device=device, dtype=torch.bool).any(dim=-1)
            loss = (row_kl * anchor_w * legal_row.float()).sum() / legal_row.float().sum().clamp(min=1.0)
            if not return_stats:
                return loss
            stats = {}

        # Attach peaceful vs threatened regime drift diagnostics
        with torch.no_grad():
            row_kl_diag = masked_row_kl(
                policy_logits.detach(), ref_logits, cand_mask, temperature=temperature, direction=direction
            )
            legal_row = cand_mask.to(device=device, dtype=torch.bool).any(dim=-1)
            g = self.threat_gate(
                cap_risk_prob=cap_risk_prob,
                cap_risk_logit=cap_risk_logit,
                is_peaceful=is_peaceful,
            ).to(device=device)
            if valid_mask is not None:
                vm = valid_mask.detach().to(device=device, dtype=torch.bool).reshape(-1)
                legal_known = legal_row & vm
            else:
                legal_known = legal_row
            peace_m = legal_known & (g < 0.5)
            threat_m = legal_known & (g >= 0.5)
            n_peace = int(peace_m.sum().item())
            n_threat = int(threat_m.sum().item())
            n_leg = max(int(legal_row.sum().item()), 1)
            stats.update(
                {
                    "peaceful_kl_mean": float(row_kl_diag[peace_m].mean().item()) if n_peace > 0 else 0.0,
                    "threatened_kl_mean": float(row_kl_diag[threat_m].mean().item()) if n_threat > 0 else 0.0,
                    "peaceful_count": n_peace,
                    "threatened_count": n_threat,
                    "peaceful_frac": float(n_peace) / float(n_leg),
                    "threatened_frac": float(n_threat) / float(n_leg),
                    "mean_anchor_weight": float(anchor_w[legal_row].mean().item()) if int(legal_row.sum().item()) > 0 else 0.0,
                }
            )
        return loss, stats


def compute_subsystem_sample_weights(
    sub_id: torch.Tensor,
    valid_mask: Optional[torch.Tensor] = None,
    *,
    n_subsystems: int = N_SUBSYSTEMS,
    mode: str = "sqrt_inv_freq",
    min_weight: Optional[float] = None,
    max_weight: Optional[float] = None,
    ema_counts: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute per-sample policy-gradient balancing weights across all 15 subsystems.

    Args:
        sub_id: `[B]` integer subsystem IDs in `0..n_subsystems-1`.
        valid_mask: Optional `[B]` boolean mask of valid decision rows.
        mode:
            - `"inv_freq"`: `w_i ~ 1 / count(sub_i)` — every present subsystem receives exact
              equal total gradient weight regardless of batch skew.
            - `"sqrt_inv_freq"` (default): `w_i ~ 1 / sqrt(count(sub_i))` — variance-stabilized
              balancing lifting rare subsystems without amplifying single-sample noise.
            - `"uniform"`: `w_i = 1.0`.
        min_weight / max_weight: Optional post-normalization clamp bounds (re-normalized if set).
        ema_counts: Optional `[n_subsystems]` positive running frequency estimate to stabilize
            weighting on small minibatches.

    Returns:
        `weights: Tensor[B]` (FP32, detached, mean = 1.0 over valid rows, 0.0 on invalid rows).
    """
    if mode not in ("inv_freq", "sqrt_inv_freq", "uniform"):
        raise ValueError(f"Unsupported mode {mode!r}; expected 'inv_freq', 'sqrt_inv_freq', or 'uniform'")

    device = sub_id.device
    sids = sub_id.detach().to(dtype=torch.long).reshape(-1)
    B = int(sids.shape[0])
    n_sub = int(n_subsystems)

    valid = (sids >= 0) & (sids < n_sub)
    if valid_mask is not None:
        vm = valid_mask.detach().to(device=device, dtype=torch.bool).reshape(-1)
        if vm.shape[0] != B:
            raise ValueError(f"valid_mask length {vm.shape[0]} != batch size {B}")
        valid = valid & vm

    if B == 0 or not bool(valid.any().item()):
        return torch.zeros(B, device=device, dtype=torch.float32)

    if mode == "uniform":
        return valid.float()

    sids_safe = torch.where(valid, sids, torch.zeros_like(sids))
    if ema_counts is not None:
        freq = ema_counts.detach().to(device=device, dtype=torch.float32).reshape(-1).clamp(min=1e-6)
        if freq.shape[0] != n_sub:
            raise ValueError(f"ema_counts length {freq.shape[0]} != n_subsystems {n_sub}")
        row_freq = freq[sids_safe]
    else:
        batch_counts = torch.zeros(n_sub, device=device, dtype=torch.float32)
        batch_counts.scatter_add_(0, sids_safe, valid.float())
        row_freq = batch_counts[sids_safe].clamp(min=1.0)

    if mode == "inv_freq":
        raw_w = 1.0 / row_freq
    else:  # "sqrt_inv_freq"
        raw_w = torch.rsqrt(row_freq)

    raw_w = torch.where(valid, raw_w, torch.zeros_like(raw_w))
    # Normalize mean over valid rows to 1.0 to preserve global LR scale
    mean_w = raw_w.sum() / valid.float().sum().clamp(min=1.0)
    w = raw_w / mean_w.clamp(min=1e-8)

    if min_weight is not None or max_weight is not None:
        lo = 0.0 if min_weight is None else float(min_weight)
        hi = float("inf") if max_weight is None else float(max_weight)
        w = torch.where(valid, w.clamp(min=lo, max=hi), torch.zeros_like(w))
        mean_w2 = w.sum() / valid.float().sum().clamp(min=1.0)
        w = w / mean_w2.clamp(min=1e-8)

    return w


class SubsystemBalancedLoss(nn.Module):
    """Unified Part A loss module for zero-C++-rebuild cross-subsystem interference control.

    Combines:
      1. Per-subsystem balanced policy gradient (`inv_freq` or `sqrt_inv_freq`) with optional
         running frequency EMA.
      2. Per-subsystem KL balancing (`compute_per_subsystem_kl_loss`) with independent
         per-subsystem adaptive KL multipliers (`sub_kl_beta[15]`) and overshoot barrier.
      3. `StateConditionalSolvencyAnchor` that locks peaceful states (`low cap_risk_20t`)
         while relaxing anchor pressure on threatened states (`high cap_risk_20t`).
    """

    def __init__(
        self,
        *,
        n_subsystems: int = N_SUBSYSTEMS,
        pg_balance_mode: str = "sqrt_inv_freq",
        pg_min_weight: Optional[float] = 0.25,
        pg_max_weight: Optional[float] = 4.0,
        pg_ema_decay: float = 0.0,
        kl_balance_mode: str = "equal_subsystem",
        kl_target: Union[float, Sequence[float]] = 0.02,
        kl_overshoot_power: float = 1.0,
        kl_overshoot_gain: float = 2.0,
        kl_beta_init: float = 1.0,
        kl_beta_min: float = 0.1,
        kl_beta_max: float = 25.0,
        kl_beta_factor: float = 1.5,
        kl_coef: float = 0.25,
        kl_direction: str = "forward",
        peaceful_weight: float = 2.0,
        threatened_weight: float = 0.05,
        peaceful_threshold: float = 0.10,
        threatened_threshold: float = 0.50,
        unknown_weight: float = 1.0,
    ) -> None:
        super().__init__()
        self.n_subsystems = int(n_subsystems)
        self.pg_balance_mode = str(pg_balance_mode)
        self.pg_min_weight = pg_min_weight
        self.pg_max_weight = pg_max_weight
        self.pg_ema_decay = float(pg_ema_decay)

        self.kl_balance_mode = str(kl_balance_mode)
        self.kl_overshoot_power = float(kl_overshoot_power)
        self.kl_overshoot_gain = float(kl_overshoot_gain)
        self.kl_beta_min = float(kl_beta_min)
        self.kl_beta_max = float(kl_beta_max)
        self.kl_beta_factor = float(kl_beta_factor)
        self.kl_coef = float(kl_coef)
        self.kl_direction = str(kl_direction)

        self.solvency_anchor = StateConditionalSolvencyAnchor(
            peaceful_weight=peaceful_weight,
            threatened_weight=threatened_weight,
            peaceful_threshold=peaceful_threshold,
            threatened_threshold=threatened_threshold,
            unknown_weight=unknown_weight,
        )

        if isinstance(kl_target, (int, float)):
            t_vec = torch.full((self.n_subsystems,), max(float(kl_target), 1e-6), dtype=torch.float32)
        else:
            t_vec = torch.tensor(list(kl_target), dtype=torch.float32).clamp(min=1e-6)
            if t_vec.numel() != self.n_subsystems:
                raise ValueError(f"kl_target length {t_vec.numel()} != n_subsystems {self.n_subsystems}")
        self.register_buffer("sub_target_kl", t_vec)
        self.register_buffer(
            "sub_kl_beta",
            torch.full(
                (self.n_subsystems,),
                max(self.kl_beta_min, min(self.kl_beta_max, float(kl_beta_init))),
                dtype=torch.float32,
            ),
        )
        self.register_buffer("sub_freq_ema", torch.ones(self.n_subsystems, dtype=torch.float32))
        self._ema_initialized: bool = False

    def update_freq_ema(self, sub_id: torch.Tensor, valid_mask: Optional[torch.Tensor] = None) -> None:
        """Update running per-subsystem frequency EMA from the current batch."""
        with torch.no_grad():
            sids = sub_id.detach().to(device=self.sub_freq_ema.device, dtype=torch.long).reshape(-1)
            valid = (sids >= 0) & (sids < self.n_subsystems)
            if valid_mask is not None:
                valid = valid & valid_mask.detach().to(device=sids.device, dtype=torch.bool).reshape(-1)
            if not bool(valid.any().item()):
                return
            sids_safe = torch.where(valid, sids, torch.zeros_like(sids))
            batch_counts = torch.zeros(self.n_subsystems, device=sids.device, dtype=torch.float32)
            batch_counts.scatter_add_(0, sids_safe, valid.float())
            batch_frac = batch_counts / valid.float().sum().clamp(min=1.0)
            if not self._ema_initialized or self.pg_ema_decay <= 0.0:
                self.sub_freq_ema.copy_(batch_frac.clamp(min=1e-4))
                self._ema_initialized = True
            else:
                d = min(max(self.pg_ema_decay, 0.0), 0.9999)
                self.sub_freq_ema.mul_(d).add_(batch_frac.clamp(min=1e-5) * (1.0 - d))

    def compute_pg_weights(
        self,
        sub_id: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
        *,
        update_ema: bool = False,
    ) -> torch.Tensor:
        """Compute per-sample policy-gradient balancing weights `[B]`."""
        if update_ema and self.pg_ema_decay > 0.0:
            self.update_freq_ema(sub_id, valid_mask=valid_mask)
        ema_ref = self.sub_freq_ema if (self.pg_ema_decay > 0.0 and self._ema_initialized) else None
        return compute_subsystem_sample_weights(
            sub_id,
            valid_mask=valid_mask,
            n_subsystems=self.n_subsystems,
            mode=self.pg_balance_mode,
            min_weight=self.pg_min_weight,
            max_weight=self.pg_max_weight,
            ema_counts=ema_ref,
        )

    def compute_pg_loss(
        self,
        new_log_probs: torch.Tensor,
        old_log_probs: torch.Tensor,
        advantages: torch.Tensor,
        sub_id: torch.Tensor,
        *,
        valid_mask: Optional[torch.Tensor] = None,
        clip_eps: float = 0.2,
        update_ema: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute subsystem-balanced clipped PPO surrogate loss."""
        device = new_log_probs.device
        with torch.amp.autocast(device_type=device.type, enabled=False):
            new_lp = new_log_probs.float().reshape(-1)
            old_lp = old_log_probs.detach().to(device=device, dtype=torch.float32).reshape(-1)
            adv = advantages.detach().to(device=device, dtype=torch.float32).reshape(-1)
            w = self.compute_pg_weights(sub_id.to(device=device), valid_mask=valid_mask, update_ema=update_ema)

            log_ratio = (new_lp - old_lp).clamp(-20.0, 20.0)
            ratio = torch.exp(log_ratio)
            surr1 = ratio * adv
            surr2 = ratio.clamp(1.0 - float(clip_eps), 1.0 + float(clip_eps)) * adv
            row_pg = -torch.minimum(surr1, surr2)

            if valid_mask is not None:
                vm = valid_mask.detach().to(device=device, dtype=torch.bool).reshape(-1)
            else:
                vm = torch.ones_like(new_lp, dtype=torch.bool)
            denom = w.sum().clamp(min=1e-8)
            pg_loss = (w * row_pg).sum() / denom

            with torch.no_grad():
                clipped = ((ratio - 1.0).abs() > float(clip_eps)) & vm
                approx_kl = ((ratio - 1.0) - log_ratio)
                stats = {
                    "pg_loss": float(pg_loss.item()),
                    "clip_frac": float(clipped.float().sum().item() / max(int(vm.sum().item()), 1)),
                    "approx_kl": float((approx_kl * vm.float()).sum().item() / max(int(vm.sum().item()), 1)),
                    "pg_weight_max": float(w[vm].max().item()) if bool(vm.any().item()) else 0.0,
                    "pg_weight_min": float(w[vm].min().item()) if bool(vm.any().item()) else 0.0,
                }
            return pg_loss, stats

    def compute_per_subsystem_kl_loss(
        self,
        policy_logits: torch.Tensor,
        ref_logits: torch.Tensor,
        cand_mask: torch.Tensor,
        sub_id: torch.Tensor,
        *,
        cap_risk_prob: Optional[torch.Tensor] = None,
        cap_risk_logit: Optional[torch.Tensor] = None,
        is_peaceful: Optional[torch.Tensor] = None,
        cap_risk_valid: Optional[torch.Tensor] = None,
        temperature: float = 1.0,
        return_stats: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, Any]]]:
        """Compute per-subsystem balanced KL loss with optional state-conditional solvency anchor."""
        has_regime = (cap_risk_prob is not None) or (cap_risk_logit is not None) or (is_peaceful is not None)
        if has_regime:
            return self.solvency_anchor.compute_loss(
                policy_logits,
                ref_logits,
                cand_mask,
                sub_id,
                cap_risk_prob=cap_risk_prob,
                cap_risk_logit=cap_risk_logit,
                is_peaceful=is_peaceful,
                valid_mask=cap_risk_valid,
                n_subsystems=self.n_subsystems,
                sub_weights=self.sub_kl_beta,
                sub_target_kl=self.sub_target_kl,
                overshoot_power=self.kl_overshoot_power,
                overshoot_gain=self.kl_overshoot_gain,
                balance_mode=self.kl_balance_mode,
                temperature=temperature,
                direction=self.kl_direction,
                return_stats=return_stats,
            )
        return compute_per_subsystem_kl_loss(
            policy_logits,
            ref_logits,
            cand_mask,
            sub_id,
            n_subsystems=self.n_subsystems,
            sub_weights=self.sub_kl_beta,
            sub_target_kl=self.sub_target_kl,
            overshoot_power=self.kl_overshoot_power,
            overshoot_gain=self.kl_overshoot_gain,
            balance_mode=self.kl_balance_mode,
            temperature=temperature,
            direction=self.kl_direction,
            return_stats=return_stats,
        )

    def update_per_subsystem_betas(self, per_sub_kl: Dict[int, Optional[float]]) -> Dict[int, float]:
        """Adapt each subsystem's KL multiplier independently after an epoch/update."""
        updated: Dict[int, float] = {}
        f = self.kl_beta_factor
        with torch.no_grad():
            for s in range(self.n_subsystems):
                kl_s = per_sub_kl.get(s)
                cur = float(self.sub_kl_beta[s].item())
                tgt = float(self.sub_target_kl[s].item())
                if kl_s is not None and math.isfinite(float(kl_s)):
                    v = float(kl_s)
                    if v > f * tgt:
                        cur = min(self.kl_beta_max, cur * f)
                    elif v < tgt / f:
                        cur = max(self.kl_beta_min, cur / f)
                    self.sub_kl_beta[s] = cur
                updated[s] = cur
        return updated

    def forward(
        self,
        policy_logits: torch.Tensor,
        ref_logits: torch.Tensor,
        cand_mask: torch.Tensor,
        sub_id: torch.Tensor,
        *,
        actions: Optional[torch.Tensor] = None,
        old_log_probs: Optional[torch.Tensor] = None,
        advantages: Optional[torch.Tensor] = None,
        cap_risk_prob: Optional[torch.Tensor] = None,
        cap_risk_logit: Optional[torch.Tensor] = None,
        is_peaceful: Optional[torch.Tensor] = None,
        cap_risk_valid: Optional[torch.Tensor] = None,
        clip_eps: float = 0.2,
        update_ema: bool = False,
    ) -> Dict[str, Any]:
        """Compute total balanced RL + state-conditional solvency KL loss and diagnostics."""
        kl_loss, kl_stats = self.compute_per_subsystem_kl_loss(
            policy_logits,
            ref_logits,
            cand_mask,
            sub_id,
            cap_risk_prob=cap_risk_prob,
            cap_risk_logit=cap_risk_logit,
            is_peaceful=is_peaceful,
            cap_risk_valid=cap_risk_valid,
            return_stats=True,
        )

        pg_loss = policy_logits.float().sum() * 0.0
        pg_stats: Dict[str, float] = {}
        if actions is not None and old_log_probs is not None and advantages is not None:
            legal = cand_mask.to(device=policy_logits.device, dtype=torch.bool)
            any_legal = legal.any(dim=-1)
            safe_legal = torch.where(any_legal.unsqueeze(-1), legal, torch.ones_like(legal))
            lp_all = F.log_softmax(policy_logits.float().masked_fill(~safe_legal, -1e9), dim=-1)
            act_idx = actions.to(device=policy_logits.device, dtype=torch.long).clamp(0, policy_logits.shape[1] - 1)
            act_legal = legal.gather(1, act_idx.unsqueeze(1)).squeeze(1) & any_legal
            new_lp = lp_all.gather(1, act_idx.unsqueeze(1)).squeeze(1)
            pg_loss, pg_stats = self.compute_pg_loss(
                new_lp,
                old_log_probs,
                advantages,
                sub_id,
                valid_mask=act_legal,
                clip_eps=clip_eps,
                update_ema=update_ema,
            )

        total_loss = pg_loss + self.kl_coef * kl_loss
        return {
            "total_loss": total_loss,
            "pg_loss": pg_loss,
            "kl_loss": kl_loss,
            "pg_stats": pg_stats,
            "kl_stats": kl_stats,
        }


# ============================================================================
# Part B: Threat-Gated + Per-Subsystem Residual Adapter Architecture (.cvfc v2)
# ============================================================================

class SubsystemAdapterWrapper(nn.Module):
    """Wraps `PureCivFormer` with zero-init per-subsystem low-rank adapters + threat gating.

    Architecture (post-action-decoder, pre-logit-head, `.cvfc v2` ready):
      1. Compact FoW-only Threat Probe (`threat_probe`):
         Reads `[H_EMP, H_MEM, H_PLAN]` (`H_world[:, :3, :]`, dim `3 * d_model`, already
         cached in `WorldEncodeCache` with live `mem_next` in slot 1) -> `RMSNorm -> Linear(3D, H_p)
         -> SiLU -> Linear(H_p, 1)` producing `p_risk = sigmoid(threat_logit)`.
         During training, callers can also pass explicit `cap_risk_prob` / `cap_risk_logit`
         (e.g. from `base.training_heads.cap_risk_20t_head`), and supervise `threat_probe`
         with `compute_threat_probe_loss(...)` against FoW-exact `cap_risk_20t` labels.
      2. Per-Subsystem Low-Rank Residual Adapter (`rank_sub = 16` default):
         For decision subsystem `s = sub_id`:
           `h_sub = SiLU(RMSNorm(c) @ W_sub_down[s]^T)`          `[B, K, r_sub]`
           `delta_c_sub = h_sub @ W_sub_up[s]^T`                  `[B, K, D]`  (zero-init!)
           `delta_l_sub = h_sub @ w_sub_logit[s]`                 `[B, K]`     (zero-init!)
      3. Threat-Gated Per-Subsystem Residual Adapter (`rank_threat = 16` default):
         Per-subsystem learned threat gate with EXACT zero leakage at `p_risk == 0`:
           `g_s(p_risk) = p_risk * sigmoid(alpha[s] * (p_risk - 0.5) + beta[s])`
           `h_thr = SiLU(RMSNorm(c) @ W_thr_down[s]^T)`           `[B, K, r_thr]`
           `delta_c_thr = g_s * (h_thr @ W_thr_up[s]^T)`          `[B, K, D]`  (zero-init!)
           `delta_l_thr = g_s * (h_thr @ w_thr_logit[s])`         `[B, K]`     (zero-init!)
      4. Final Logits:
           `c_adapted = (c + delta_c_sub + delta_c_thr) * cand_mask`
           `base_logits = base._compute_logits(c_adapted, h_act, sub_id, cand_mask)`
           `logits = where(legal, base_logits + (delta_l_sub + delta_l_thr) * domain_scale, base_logits)`

    Step-0 Identity Guarantee:
      Because `W_sub_up`, `W_thr_up`, `w_sub_logit`, `w_thr_logit` are strictly zero-initialized,
      at step 0 `c_adapted == c` and `delta_l == 0` bit-exactly, yielding `0.000e+00` max abs
      logit diff against the wrapped `PureCivFormer` while keeping non-zero step-0 gradients
      via the randomly initialized `W_sub_down` / `W_thr_down` projections.
    """

    def __init__(
        self,
        base_model: PureCivFormer,
        *,
        rank: int = 16,
        threat_rank: Optional[int] = None,
        probe_hidden: int = 32,
        init_gate_alpha: float = 2.0,
        init_gate_beta: float = 0.0,
    ) -> None:
        super().__init__()
        if not isinstance(base_model, PureCivFormer):
            raise TypeError(f"SubsystemAdapterWrapper expects PureCivFormer, got {type(base_model).__name__}")
        if int(rank) <= 0:
            raise ValueError(f"rank must be > 0, got {rank}")
        r_thr = int(rank) if threat_rank is None else int(threat_rank)
        if r_thr <= 0:
            raise ValueError(f"threat_rank must be > 0, got {r_thr}")
        if int(probe_hidden) <= 0:
            raise ValueError(f"probe_hidden must be > 0, got {probe_hidden}")

        self.base: PureCivFormer = base_model
        self.d_model: int = int(base_model.d_model)
        self.n_subsystems: int = int(base_model.n_subsystems)
        self.rank: int = int(rank)
        self.threat_rank: int = r_thr
        self.probe_hidden: int = int(probe_hidden)

        # Shared Pre-RMSNorm for adapter input (deterministic, tiny)
        self.adapter_norm = RMSNorm(self.d_model, eps=RMS_EPS)

        # Per-subsystem low-rank residual adapter: [N_SUB, r, D] and [N_SUB, D, r]
        inv_sqrt_d = 1.0 / math.sqrt(float(self.d_model))
        self.sub_down = nn.Parameter(torch.empty(self.n_subsystems, self.rank, self.d_model))
        self.sub_up = nn.Parameter(torch.zeros(self.n_subsystems, self.d_model, self.rank))
        self.sub_logit = nn.Parameter(torch.zeros(self.n_subsystems, self.rank))

        # Threat-gated per-subsystem low-rank residual adapter: [N_SUB, r_thr, D] and [N_SUB, D, r_thr]
        self.threat_down = nn.Parameter(torch.empty(self.n_subsystems, self.threat_rank, self.d_model))
        self.threat_up = nn.Parameter(torch.zeros(self.n_subsystems, self.d_model, self.threat_rank))
        self.threat_logit = nn.Parameter(torch.zeros(self.n_subsystems, self.threat_rank))

        # Per-subsystem learned threat gate parameters: g_s(p) = p * sigmoid(alpha[s]*(p - 0.5) + beta[s])
        self.threat_gate_alpha = nn.Parameter(
            torch.full((self.n_subsystems,), float(init_gate_alpha), dtype=torch.float32)
        )
        self.threat_gate_beta = nn.Parameter(
            torch.full((self.n_subsystems,), float(init_gate_beta), dtype=torch.float32)
        )

        # Compact FoW-only inference threat probe reading [H_EMP, H_MEM, H_PLAN] (dim = 3 * d_model)
        probe_in = 3 * self.d_model
        self.threat_probe_norm = RMSNorm(probe_in, eps=RMS_EPS)
        self.threat_probe_fc1 = nn.Linear(probe_in, self.probe_hidden)
        self.threat_probe_fc2 = nn.Linear(self.probe_hidden, 1)

        # Initialize down projections awake (normal), output projections strictly ZERO!
        nn.init.normal_(self.sub_down, mean=0.0, std=inv_sqrt_d)
        nn.init.normal_(self.threat_down, mean=0.0, std=inv_sqrt_d)
        nn.init.zeros_(self.sub_up)
        nn.init.zeros_(self.sub_logit)
        nn.init.zeros_(self.threat_up)
        nn.init.zeros_(self.threat_logit)

        nn.init.xavier_uniform_(self.threat_probe_fc1.weight)
        nn.init.zeros_(self.threat_probe_fc1.bias)
        nn.init.xavier_uniform_(self.threat_probe_fc2.weight)
        # Start prior near low base capital-capture rate (~12%) for well-calibrated step-0 probe
        nn.init.constant_(self.threat_probe_fc2.bias, -2.0)

        # Match base model device/dtype automatically
        base_param = next(base_model.parameters(), None)
        if base_param is not None:
            self._to_adapter_only(device=base_param.device, dtype=base_param.dtype)

    def _to_adapter_only(self, device: torch.device, dtype: torch.dtype) -> None:
        for name, module in self.named_children():
            if name != "base":
                module.to(device=device, dtype=dtype)
        for name, param in self.named_parameters(recurse=False):
            param.data = param.data.to(device=device, dtype=dtype)

    @property
    def training_heads(self) -> nn.Module:
        return self.base.training_heads

    def adapter_parameters(self) -> Iterator[nn.Parameter]:
        """Yield only the adapter + threat-gate + threat-probe parameters (excluding base trunk)."""
        for name, param in self.named_parameters():
            if not name.startswith("base."):
                yield param

    def base_parameters(self) -> Iterator[nn.Parameter]:
        """Yield only the wrapped `PureCivFormer` parameters."""
        return self.base.parameters()

    def freeze_base(self, freeze: bool = True, *, keep_training_heads_trainable: bool = False) -> None:
        """Freeze or unfreeze the wrapped `PureCivFormer` trunk."""
        for name, p in self.base.named_parameters():
            if keep_training_heads_trainable and name.startswith("training_heads."):
                p.requires_grad = True
            else:
                p.requires_grad = not bool(freeze)

    def freeze_sub_adapters(self, freeze: bool = True) -> None:
        """Freeze or unfreeze only the unconditional per-subsystem adapter branch."""
        req = not bool(freeze)
        self.sub_down.requires_grad = req
        self.sub_up.requires_grad = req
        self.sub_logit.requires_grad = req

    def freeze_threat_adapters(self, freeze: bool = True) -> None:
        """Freeze or unfreeze only the threat-gated per-subsystem adapter branch."""
        req = not bool(freeze)
        self.threat_down.requires_grad = req
        self.threat_up.requires_grad = req
        self.threat_logit.requires_grad = req
        self.threat_gate_alpha.requires_grad = req
        self.threat_gate_beta.requires_grad = req

    def count_adapter_params(self) -> int:
        return sum(int(t.numel()) for _, t in self.iter_adapter_tensors())

    def count_inference_params(self) -> int:
        return self.base.count_inference_params() + self.count_adapter_params()

    def iter_adapter_tensors(self) -> List[Tuple[str, torch.Tensor]]:
        """Exact deterministic ordered tensor list for `.cvfc v2` / `CFA2` adapter delta export."""
        return [
            ("adapter_norm.weight", self.adapter_norm.weight),
            ("sub_down", self.sub_down),
            ("sub_up", self.sub_up),
            ("sub_logit", self.sub_logit),
            ("threat_down", self.threat_down),
            ("threat_up", self.threat_up),
            ("threat_logit", self.threat_logit),
            ("threat_gate_alpha", self.threat_gate_alpha),
            ("threat_gate_beta", self.threat_gate_beta),
            ("threat_probe_norm.weight", self.threat_probe_norm.weight),
            ("threat_probe_fc1.weight", self.threat_probe_fc1.weight),
            ("threat_probe_fc1.bias", self.threat_probe_fc1.bias),
            ("threat_probe_fc2.weight", self.threat_probe_fc2.weight),
            ("threat_probe_fc2.bias", self.threat_probe_fc2.bias),
        ]

    def encode_world(self, *args: Any, **kwargs: Any) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.base.encode_world(*args, **kwargs)

    def encode_world_cached(self, *args: Any, **kwargs: Any) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.base.encode_world_cached(*args, **kwargs)

    def compute_critic_and_aux(self, *args: Any, **kwargs: Any) -> Dict[str, torch.Tensor]:
        return self.base.compute_critic_and_aux(*args, **kwargs)

    def _extract_global_world_slots(self, H_world: torch.Tensor) -> torch.Tensor:
        """Extract `[H_EMP, H_MEM, H_PLAN]` concatenated `[B, 3*D]` from `H_world [B, L, D]`."""
        B, L, D = H_world.shape
        h_emp = H_world[:, WORLD_SLOT_EMP, :]
        h_mem = H_world[:, WORLD_SLOT_MEM, :] if L > WORLD_SLOT_MEM else torch.zeros(B, D, device=H_world.device, dtype=H_world.dtype)
        h_plan = H_world[:, WORLD_SLOT_PLAN, :] if L > WORLD_SLOT_PLAN else torch.zeros(B, D, device=H_world.device, dtype=H_world.dtype)
        return torch.cat([h_emp, h_mem, h_plan], dim=-1)

    def predict_threat_logit(self, H_world: torch.Tensor) -> torch.Tensor:
        """Predict FoW-only `cap_risk_20t` threat logit `[B]` from cached `H_world[:, :3, :]`."""
        g_feat = self._extract_global_world_slots(H_world)
        h = F.silu(self.threat_probe_fc1(self.threat_probe_norm(g_feat)))
        return self.threat_probe_fc2(h).squeeze(-1)

    def predict_threat_prob(self, H_world: torch.Tensor) -> torch.Tensor:
        """Predict FoW-only `cap_risk_20t` threat probability `[B]` in `(0, 1)`."""
        return torch.sigmoid(self.predict_threat_logit(H_world).float()).to(dtype=H_world.dtype)

    def compute_threat_probe_loss(
        self,
        H_world: torch.Tensor,
        cap_risk_label: torch.Tensor,
        cap_risk_valid: Optional[torch.Tensor] = None,
        *,
        detach_world: bool = False,
    ) -> torch.Tensor:
        """Masked BCE loss training the compact inference `threat_probe` on FoW `cap_risk_20t` labels."""
        hw = H_world.detach() if detach_world else H_world
        logits = self.predict_threat_logit(hw).float()
        with torch.amp.autocast(device_type=logits.device.type, enabled=False):
            target = cap_risk_label.to(device=logits.device, dtype=torch.float32).reshape(-1).clamp(0.0, 1.0)
            bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
            if cap_risk_valid is not None:
                vm = cap_risk_valid.to(device=logits.device, dtype=torch.bool).reshape(-1)
                if not bool(vm.any().item()):
                    return logits.sum() * 0.0
                return (bce * vm.float()).sum() / vm.float().sum().clamp(min=1.0)
            return bce.mean()

    def _compute_threat_gate(
        self,
        sub_idx: torch.Tensor,
        threat_prob: torch.Tensor,
    ) -> torch.Tensor:
        """Compute per-subsystem threat gate `g_s(p) = p * sigmoid(alpha[s]*(p - 0.5) + beta[s])` `[B]`."""
        p = threat_prob.to(device=sub_idx.device, dtype=torch.float32).reshape(-1).clamp(0.0, 1.0)
        alpha = self.threat_gate_alpha[sub_idx].float()
        beta = self.threat_gate_beta[sub_idx].float()
        return p * torch.sigmoid(alpha * (p - 0.5) + beta)

    def _decode_action_features(
        self,
        H_world: torch.Tensor,
        world_mask: torch.Tensor,
        world_hex_qr: torch.Tensor,
        act_feat: torch.Tensor,
        act_qr: torch.Tensor,
        sub_id: torch.Tensor,
        cand_feat: torch.Tensor,
        cand_verb: torch.Tensor,
        cand_ptr: torch.Tensor,
        cand_rel_qr: torch.Tensor,
        cand_mask: torch.Tensor,
        *,
        map_w: int = 0,
        cand_feat_dropout: float = 0.0,
        capture_attn: bool = False,
        use_sdpa: Optional[bool] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact mirror of `PureCivFormer.score_actions` up to post-decoder `(h_act, c)`."""
        base = self.base
        eff_sdpa = base.use_sdpa if use_sdpa is None else use_sdpa
        B = H_world.shape[0]
        h_act, c = base._encode_act_and_candidates(
            H_world=H_world,
            world_mask=world_mask,
            act_feat=act_feat,
            sub_id=sub_id,
            cand_feat=cand_feat,
            cand_verb=cand_verb,
            cand_ptr=cand_ptr,
            cand_rel_qr=cand_rel_qr,
            cand_mask=cand_mask,
            cand_feat_dropout=cand_feat_dropout,
        )

        kv_tokens = torch.cat([H_world, h_act.unsqueeze(1)], dim=1)
        ones_act = torch.ones(B, 1, device=world_mask.device, dtype=torch.bool)
        kv_mask = torch.cat([world_mask.to(dtype=torch.bool), ones_act], dim=1)
        kv_qr = torch.cat([world_hex_qr.to(dtype=torch.long), act_qr.to(dtype=torch.long).unsqueeze(1)], dim=1)

        act_valid = (act_qr[:, 1] >= 0).unsqueeze(1)
        rel_valid = (
            (cand_rel_qr[..., 0].abs() < NON_SPATIAL_REL_SENTINEL)
            & (cand_rel_qr[..., 1].abs() < NON_SPATIAL_REL_SENTINEL)
        )
        cand_spatial = act_valid & rel_valid
        cand_qr_raw = act_qr.to(dtype=torch.long).unsqueeze(1) + cand_rel_qr.to(dtype=torch.long)
        cand_qr = torch.where(cand_spatial.unsqueeze(-1), cand_qr_raw, torch.full_like(cand_qr_raw, -1))

        ca_b_dist, ca_b_dir = compute_hex_bias_indices(cand_qr, kv_qr, map_w=map_w)

        attns: List[torch.Tensor] = []
        for blk in base.action_blocks:
            c, ca_attn = blk(
                c,
                cand_mask,
                kv_tokens,
                kv_mask,
                ca_b_dist,
                ca_b_dir,
                return_attn=capture_attn,
                use_sdpa=eff_sdpa,
            )
            if capture_attn and ca_attn is not None:
                attns.append(ca_attn)
        base._last_action_attns = attns
        return h_act, c

    def score_actions(
        self,
        H_world: torch.Tensor,
        world_mask: torch.Tensor,
        world_hex_qr: torch.Tensor,
        act_feat: torch.Tensor,
        act_qr: torch.Tensor,
        sub_id: torch.Tensor,
        cand_feat: torch.Tensor,
        cand_verb: torch.Tensor,
        cand_ptr: torch.Tensor,
        cand_rel_qr: torch.Tensor,
        cand_mask: torch.Tensor,
        *,
        map_w: int = 0,
        cand_feat_dropout: float = 0.0,
        capture_attn: bool = False,
        use_sdpa: Optional[bool] = None,
        cap_risk_prob: Optional[torch.Tensor] = None,
        cap_risk_logit: Optional[torch.Tensor] = None,
        return_adapter_info: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
        """Score candidates with per-subsystem + threat-gated low-rank residual adapters.

        When called with `PureCivFormer.score_actions`'s exact signature, returns `logits [B, K]`.
        """
        h_act, c_base = self._decode_action_features(
            H_world=H_world,
            world_mask=world_mask,
            world_hex_qr=world_hex_qr,
            act_feat=act_feat,
            act_qr=act_qr,
            sub_id=sub_id,
            cand_feat=cand_feat,
            cand_verb=cand_verb,
            cand_ptr=cand_ptr,
            cand_rel_qr=cand_rel_qr,
            cand_mask=cand_mask,
            map_w=map_w,
            cand_feat_dropout=cand_feat_dropout,
            capture_attn=capture_attn,
            use_sdpa=use_sdpa,
        )

        dtype = c_base.dtype
        sub_idx = sub_id.to(device=c_base.device, dtype=torch.long).clamp(0, self.n_subsystems - 1)
        legal = cand_mask.to(device=c_base.device, dtype=torch.bool)
        mask_f = legal.to(dtype=dtype).unsqueeze(-1)

        # Resolve threat probability (explicit override during training, else compact FoW probe)
        if cap_risk_prob is not None:
            threat_prob = cap_risk_prob.to(device=c_base.device, dtype=torch.float32).reshape(-1).clamp(0.0, 1.0)
            probe_logit: Optional[torch.Tensor] = None
        elif cap_risk_logit is not None:
            probe_logit = cap_risk_logit.to(device=c_base.device, dtype=torch.float32).reshape(-1)
            threat_prob = torch.sigmoid(probe_logit)
        else:
            probe_logit = self.predict_threat_logit(H_world).float()
            threat_prob = torch.sigmoid(probe_logit)

        gate = self._compute_threat_gate(sub_idx, threat_prob).to(dtype=dtype)  # [B]

        # Apply shared adapter Pre-RMSNorm once
        c_norm = self.adapter_norm(c_base)

        # 1. Per-subsystem low-rank residual adapter
        w_sd = self.sub_down[sub_idx].to(dtype=dtype)     # [B, r, D]
        w_su = self.sub_up[sub_idx].to(dtype=dtype)       # [B, D, r]
        w_sl = self.sub_logit[sub_idx].to(dtype=dtype)    # [B, r]
        h_sub = F.silu(torch.einsum("bkd,brd->bkr", c_norm, w_sd))
        delta_c_sub = torch.einsum("bkr,bdr->bkd", h_sub, w_su)
        delta_l_sub = torch.einsum("bkr,br->bk", h_sub, w_sl)

        # 2. Threat-gated per-subsystem low-rank residual adapter
        w_td = self.threat_down[sub_idx].to(dtype=dtype)  # [B, r_thr, D]
        w_tu = self.threat_up[sub_idx].to(dtype=dtype)    # [B, D, r_thr]
        w_tl = self.threat_logit[sub_idx].to(dtype=dtype) # [B, r_thr]
        h_thr = F.silu(torch.einsum("bkd,brd->bkr", c_norm, w_td))
        gate_3d = gate.view(-1, 1, 1)
        gate_2d = gate.view(-1, 1)
        delta_c_thr = gate_3d * torch.einsum("bkr,bdr->bkd", h_thr, w_tu)
        delta_l_thr = gate_2d * torch.einsum("bkr,br->bk", h_thr, w_tl)

        # Residual feature update (bit-exact identity at step 0 since sub_up=threat_up=0)
        c_adapted = c_base + (delta_c_sub + delta_c_thr) * mask_f
        base_logits = self.base._compute_logits(c_adapted, h_act, sub_id, cand_mask)

        # Direct low-rank logit residual scaled by calibrated domain temperature (0.0 at step 0)
        dom_scale = (
            self.base.domain_temp_scale[sub_idx]
            .clamp(min=0.10, max=4.0)
            .to(dtype=base_logits.dtype)
            .unsqueeze(-1)
        )
        delta_logits = (delta_l_sub + delta_l_thr).to(dtype=base_logits.dtype) * dom_scale
        logits = torch.where(legal, base_logits + delta_logits, base_logits)

        if not return_adapter_info:
            return logits
        info: Dict[str, torch.Tensor] = {
            "threat_prob": threat_prob,
            "threat_gate": gate,
            "delta_c_sub": delta_c_sub,
            "delta_c_threat": delta_c_thr,
            "delta_logit_sub": delta_l_sub,
            "delta_logit_threat": delta_l_thr,
        }
        if probe_logit is not None:
            info["threat_probe_logit"] = probe_logit
        return logits, info

    def forward(
        self,
        world_feat: torch.Tensor,
        world_type: torch.Tensor,
        world_mask: torch.Tensor,
        world_hex_qr: torch.Tensor,
        world_rel: Optional[torch.Tensor],
        mem_prev: Optional[torch.Tensor],
        act_feat: torch.Tensor,
        act_qr: torch.Tensor,
        sub_id: torch.Tensor,
        cand_feat: torch.Tensor,
        cand_verb: torch.Tensor,
        cand_ptr: torch.Tensor,
        cand_rel_qr: torch.Tensor,
        cand_mask: torch.Tensor,
        map_w: int = 0,
        with_training_heads: bool = False,
        grad_scale_factor: float = 1.0,
        *,
        world_side: Optional[torch.Tensor] = None,
        use_sdpa: Optional[bool] = None,
        cap_risk_prob: Optional[torch.Tensor] = None,
        cap_risk_logit: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        H_world, mem_next, plan_probs = self.encode_world(
            world_feat,
            world_type,
            world_mask,
            world_hex_qr,
            world_rel,
            mem_prev,
            world_side=world_side,
            map_w=map_w,
            use_sdpa=use_sdpa,
        )
        logits, adapter_info = self.score_actions(
            H_world,
            world_mask,
            world_hex_qr,
            act_feat,
            act_qr,
            sub_id,
            cand_feat,
            cand_verb,
            cand_ptr,
            cand_rel_qr,
            cand_mask,
            map_w=map_w,
            use_sdpa=use_sdpa,
            cap_risk_prob=cap_risk_prob,
            cap_risk_logit=cap_risk_logit,
            return_adapter_info=True,
        )
        out: Dict[str, torch.Tensor] = {
            "logits": logits,
            "H_world": H_world,
            "mem_next": mem_next,
            "plan_probs": plan_probs,
            "threat_prob": adapter_info["threat_prob"],
            "threat_gate": adapter_info["threat_gate"],
        }
        if "threat_probe_logit" in adapter_info:
            out["threat_probe_logit"] = adapter_info["threat_probe_logit"]
        if with_training_heads:
            out.update(
                self.compute_critic_and_aux(
                    H_world, world_mask, mem_next, grad_scale_factor=grad_scale_factor
                )
            )
        return out


# ============================================================================
# .cvfc v2 Export / Load & C++14 Inference Path Specification Helpers
# ============================================================================

def _pack_adapter_delta_bytes(wrapper: SubsystemAdapterWrapper) -> Tuple[bytes, int, List[Tuple[str, Tuple[int, ...], int]]]:
    tensors = wrapper.iter_adapter_tensors()
    total_floats = sum(int(t.numel()) for _, t in tensors)
    header = struct.pack(
        CVFC_ADAPTER_HEADER_FMT,
        CVFC_ADAPTER_MAGIC,
        CVFC_ADAPTER_VERSION,
        int(wrapper.d_model),
        int(wrapper.n_subsystems),
        int(wrapper.rank),
        int(wrapper.threat_rank),
        int(wrapper.probe_hidden),
        int(total_floats),
    )
    chunks: List[bytes] = [header]
    manifest: List[Tuple[str, Tuple[int, ...], int]] = []
    for name, tensor in tensors:
        arr = tensor.detach().cpu().contiguous().to(dtype=torch.float32)
        if not torch.isfinite(arr).all():
            raise ValueError(f"Cannot export non-finite adapter tensor '{name}'")
        chunks.append(arr.numpy().astype("<f4", copy=False).tobytes())
        manifest.append((name, tuple(int(s) for s in arr.shape), int(arr.numel())))
    return b"".join(chunks), total_floats, manifest


def export_adapter_delta(
    wrapper: SubsystemAdapterWrapper,
    path: Optional[Union[str, os.PathLike[str]]] = None,
) -> Dict[str, Any]:
    """Export compact `CFA2` adapter delta payload (optionally writing atomically to `path`).

    Produces a deterministic 32-byte header + FP32 little-endian weight block that pairs
    directly with an unmodified `.cvfc v1` base model file or appends inside `.cvfc v2`.
    """
    payload, total_floats, manifest = _pack_adapter_delta_bytes(wrapper)
    out: Dict[str, Any] = {
        "magic": CVFC_ADAPTER_MAGIC,
        "adapter_version": CVFC_ADAPTER_VERSION,
        "d_model": int(wrapper.d_model),
        "n_subsystems": int(wrapper.n_subsystems),
        "rank": int(wrapper.rank),
        "threat_rank": int(wrapper.threat_rank),
        "probe_hidden": int(wrapper.probe_hidden),
        "total_adapter_floats": int(total_floats),
        "total_bytes": len(payload),
        "num_tensors": len(manifest),
        "manifest": [
            {"name": n, "shape": list(sh), "numel": cnt}
            for n, sh, cnt in manifest
        ],
    }
    if path is not None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
        with open(tmp_path, "wb") as fp:
            fp.write(payload)
        os.replace(tmp_path, out_path)
        out["path"] = str(out_path)
    else:
        out["bytes"] = payload
    return out


def _load_adapter_delta_from_bytes(wrapper: SubsystemAdapterWrapper, raw: bytes) -> None:
    if len(raw) < CVFC_ADAPTER_HEADER_BYTES:
        raise ValueError(
            f"Truncated CFA2 adapter header: expected {CVFC_ADAPTER_HEADER_BYTES} bytes, got {len(raw)}"
        )
    (
        magic,
        adapter_ver,
        d_model,
        n_subsystems,
        rank,
        threat_rank,
        probe_hidden,
        total_floats,
    ) = struct.unpack(CVFC_ADAPTER_HEADER_FMT, raw[:CVFC_ADAPTER_HEADER_BYTES])

    if magic != CVFC_ADAPTER_MAGIC:
        raise ValueError(f"Invalid CFA2 adapter magic: 0x{magic:08X} (expected 0x{CVFC_ADAPTER_MAGIC:08X})")
    if adapter_ver != CVFC_ADAPTER_VERSION:
        raise ValueError(f"Unsupported CFA2 adapter version: {adapter_ver} (expected {CVFC_ADAPTER_VERSION})")
    if (d_model, n_subsystems, rank, threat_rank, probe_hidden) != (
        wrapper.d_model,
        wrapper.n_subsystems,
        wrapper.rank,
        wrapper.threat_rank,
        wrapper.probe_hidden,
    ):
        raise ValueError(
            f"CFA2 shape mismatch: file={(d_model, n_subsystems, rank, threat_rank, probe_hidden)}, "
            f"wrapper={(wrapper.d_model, wrapper.n_subsystems, wrapper.rank, wrapper.threat_rank, wrapper.probe_hidden)}"
        )

    body = raw[CVFC_ADAPTER_HEADER_BYTES:]
    expected_bytes = 4 * int(total_floats)
    if len(body) != expected_bytes:
        raise ValueError(f"CFA2 payload size mismatch: expected {expected_bytes} bytes, got {len(body)}")

    tensors = wrapper.iter_adapter_tensors()
    model_floats = sum(int(t.numel()) for _, t in tensors)
    if model_floats != int(total_floats):
        raise ValueError(f"CFA2 float count mismatch: header={total_floats}, wrapper={model_floats}")

    flat = torch.frombuffer(bytearray(body), dtype=torch.float32)
    offset = 0
    with torch.no_grad():
        for _, param in tensors:
            n = int(param.numel())
            chunk = flat[offset : offset + n].view_as(param)
            param.copy_(chunk.to(device=param.device, dtype=param.dtype))
            offset += n


def load_adapter_delta(
    wrapper: SubsystemAdapterWrapper,
    path_or_bytes: Union[str, os.PathLike[str], bytes],
) -> SubsystemAdapterWrapper:
    """Load a `CFA2` adapter delta payload into an existing `SubsystemAdapterWrapper`."""
    raw = path_or_bytes if isinstance(path_or_bytes, (bytes, bytearray)) else Path(path_or_bytes).read_bytes()
    _load_adapter_delta_from_bytes(wrapper, bytes(raw))
    return wrapper


def export_cvfc_v2_binary(
    wrapper: SubsystemAdapterWrapper,
    path: Union[str, os.PathLike[str]],
) -> Dict[str, Any]:
    """Export a single self-contained `.cvfc v2` binary (`v1` base weights + `CFA2` adapter block).

    Format:
      [0..63]                     : CVFCHeader (`magic=0x43465643`, `version=2`, `total_floats=base_floats`)
      [64..64+4*base_floats-1]    : Exact `.cvfc v1` PureCivFormer base float32 weights
      [next 32 bytes]             : CFA2 adapter header (`<8I`)
      [remaining 4*adapter_floats]: Exact `iter_adapter_tensors()` float32 weights
    """
    base = wrapper.base
    base_tensors = base.iter_inference_tensors()
    base_floats = sum(int(t.numel()) for _, t in base_tensors)

    v2_header = struct.pack(
        CVFC_HEADER_FMT,
        CVFC_MAGIC,
        CVFC_V2_VERSION,
        int(base.arch_type),
        int(base.d_model),
        int(base.n_heads),
        int(base.world_layers),
        int(base.action_layers),
        int(base.d_ffn_world),
        int(base.d_ffn_action),
        int(base.l_world),
        int(base.d_world_in),
        int(base.d_mem),
        int(base.n_plans),
        int(base.n_subsystems),
        int(base.n_verbs),
        int(base_floats),
    )

    adapter_bytes, adapter_floats, _ = _pack_adapter_delta_bytes(wrapper)

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")

    with open(tmp_path, "wb") as fp:
        fp.write(v2_header)
        for name, tensor in base_tensors:
            arr = tensor.detach().cpu().contiguous().to(dtype=torch.float32)
            if not torch.isfinite(arr).all():
                raise ValueError(f"Cannot export non-finite base tensor '{name}' to .cvfc v2")
            fp.write(arr.numpy().astype("<f4", copy=False).tobytes())
        fp.write(adapter_bytes)
    os.replace(tmp_path, out_path)

    return {
        "path": str(out_path),
        "version": CVFC_V2_VERSION,
        "arch_type": int(base.arch_type),
        "base_floats": int(base_floats),
        "adapter_floats": int(adapter_floats),
        "total_floats": int(base_floats + adapter_floats),
        "total_bytes": CVFC_HEADER_BYTES + 4 * int(base_floats) + len(adapter_bytes),
    }


def load_cvfc_v2_binary(
    path: Union[str, os.PathLike[str]],
    device: Optional[Union[str, torch.device]] = None,
) -> SubsystemAdapterWrapper:
    """Load a `.cvfc v2` binary (`PureCivFormer` base + `CFA2` adapter block)."""
    raw = Path(path).read_bytes()
    if len(raw) < CVFC_HEADER_BYTES:
        raise ValueError(f"Truncated .cvfc v2 header: got {len(raw)} bytes")
    (
        magic,
        version,
        arch_type,
        d_model,
        n_heads,
        world_layers,
        action_layers,
        d_ffn_world,
        d_ffn_action,
        l_world,
        d_world_in,
        d_mem,
        n_plans,
        n_subsystems,
        n_verbs,
        base_floats,
    ) = struct.unpack(CVFC_HEADER_FMT, raw[:CVFC_HEADER_BYTES])

    if magic != CVFC_MAGIC:
        raise ValueError(f"Invalid .cvfc magic: 0x{magic:08X}")
    if version != CVFC_V2_VERSION:
        raise ValueError(f"Expected .cvfc version {CVFC_V2_VERSION}, got {version}")
    if arch_type != ARCH_PURE_CIVFORMER:
        raise ValueError(f".cvfc v2 adapters require PureCivFormer (arch_type=0), got {arch_type}")

    base = PureCivFormer(
        d_model=d_model,
        n_heads=n_heads,
        world_layers=world_layers,
        action_layers=action_layers,
        d_ffn_world=d_ffn_world,
        d_ffn_action=d_ffn_action,
        l_world=l_world,
        d_world_in=d_world_in,
        d_mem=d_mem,
        n_plans=n_plans,
        n_subsystems=n_subsystems,
        n_verbs=n_verbs,
    )
    base_bytes_end = CVFC_HEADER_BYTES + 4 * int(base_floats)
    if len(raw) < base_bytes_end + CVFC_ADAPTER_HEADER_BYTES:
        raise ValueError("Truncated .cvfc v2 payload before CFA2 adapter header")

    base_tensors = base.iter_inference_tensors()
    if sum(int(t.numel()) for _, t in base_tensors) != int(base_floats):
        raise ValueError("Base PureCivFormer float count mismatch in .cvfc v2")

    flat_base = torch.frombuffer(bytearray(raw[CVFC_HEADER_BYTES:base_bytes_end]), dtype=torch.float32)
    offset = 0
    with torch.no_grad():
        for _, param in base_tensors:
            n = int(param.numel())
            param.copy_(flat_base[offset : offset + n].view_as(param))
            offset += n

    adapter_raw = raw[base_bytes_end:]
    (_, _, _, _, rank, threat_rank, probe_hidden, _) = struct.unpack(
        CVFC_ADAPTER_HEADER_FMT, adapter_raw[:CVFC_ADAPTER_HEADER_BYTES]
    )
    wrapper = SubsystemAdapterWrapper(
        base,
        rank=int(rank),
        threat_rank=int(threat_rank),
        probe_hidden=int(probe_hidden),
    )
    _load_adapter_delta_from_bytes(wrapper, adapter_raw)
    if device is not None:
        wrapper = wrapper.to(device=device)
    return wrapper


def merge_or_spec(wrapper: SubsystemAdapterWrapper) -> Dict[str, Any]:
    """Inspect whether adapters can collapse to `.cvfc v1` and emit exact C++14 `.cvfc v2` spec.

    Because the adapters apply a `SiLU` nonlinearity and state-conditional `threat_gate(p_risk)`,
    a trained adapter cannot be linearly folded into `.cvfc v1` without losing expressivity;
    when all output projections are strictly zero (`is_v1_identity=True`), exporting
    `wrapper.base` as `.cvfc v1` is bit-exact. Otherwise use the compact `.cvfc v2` (`CFA2`)
    C++14 inference path documented in the returned spec.
    """
    with torch.no_grad():
        out_max_abs = float(
            max(
                wrapper.sub_up.abs().max().item(),
                wrapper.sub_logit.abs().max().item(),
                wrapper.threat_up.abs().max().item(),
                wrapper.threat_logit.abs().max().item(),
            )
        )
    is_v1_identity = out_max_abs == 0.0

    base_floats = int(wrapper.base.count_inference_params())
    tensors = wrapper.iter_adapter_tensors()
    adapter_floats = 0
    manifest: List[Dict[str, Any]] = []
    for name, t in tensors:
        n = int(t.numel())
        manifest.append(
            {
                "name": name,
                "shape": [int(s) for s in t.shape],
                "numel": n,
                "offset_floats": adapter_floats,
            }
        )
        adapter_floats += n

    D = int(wrapper.d_model)
    r_sub = int(wrapper.rank)
    r_thr = int(wrapper.threat_rank)
    h_p = int(wrapper.probe_hidden)

    # Per-call active weights (only 1 subsystem slice out of 15 is touched during ScoreActions!)
    active_weights_per_call = (
        D                          # adapter_norm
        + 2 * D * r_sub + r_sub    # sub_down[s], sub_up[s], sub_logit[s]
        + 2 * D * r_thr + r_thr    # threat_down[s], threat_up[s], threat_logit[s]
        + 2                        # threat_gate_alpha[s], threat_gate_beta[s]
    )
    probe_flops = 2 * (3 * D * h_p + h_p)  # Run once per EncodeWorld / ScoreActions
    per_cand_flops = 2 * (2 * D * r_sub + r_sub + 2 * D * r_thr + r_thr)

    cpp14_inference_spec = (
        "C++14 Inference Path (cpp/policy/CivFullControlNet.h, zero heap allocations):\n"
        "  1. Header: Accept version == 1 (base v1) OR version == 2 (v1 payload + 32-byte CFA2 header + adapter floats).\n"
        "  2. EncodeWorld (once per dirty epoch, ~"
        f"{probe_flops:,} FLOPs):\n"
        f"     - Concat H_world[0..2] (3*D={3*D}) -> RMSNorm(threat_probe_norm) -> Gemv(threat_probe_fc1 [{h_p}, {3*D}])\n"
        f"       -> SiLU -> Dot(threat_probe_fc2 [{h_p}]) + bias -> sigmoid -> store cache.threat_prob (1 float).\n"
        "  3. ScoreActionsWithScratch (right before section '// 4. Shared Scalar Logit Head', line 2586):\n"
        "     - Compute scalar g = threat_prob * SigmoidF(threat_gate_alpha[sub] * (threat_prob - 0.5f) + threat_gate_beta[sub]).\n"
        "     - For active candidates a = 0..nActC-1: RMSNorm(sc.c_buf[k], adapter_norm, sc.cn_buf[a], d).\n"
        f"     - Sub branch (slice sub): SgemmRowMajor(cn_buf, sub_down[sub], [nActC, {r_sub}, {D}]) -> SiLU\n"
        f"       -> accumulate SgemmRowMajor(h_sub, sub_up[sub], [nActC, {D}, {r_sub}]) into sc.c_buf[k]\n"
        f"       -> delta_l[a] = Dot(h_sub[a], sub_logit[sub], {r_sub}).\n"
        f"     - Threat branch (skip completely if g < 1e-7f!): same 2 SgemmRowMajor calls with rank {r_thr},\n"
        "       scaled by g into sc.c_buf[k] and delta_l[a] += g * Dot(h_thr[a], threat_logit[sub]).\n"
        "     - Run existing section 4 logit head on updated sc.c_buf[k], then add delta_l[a] * dom_scale.\n"
        f"  4. Overhead: +{adapter_floats:,} floats (+{100.0 * adapter_floats / max(base_floats, 1):.2f}% file size), "
        f"only {active_weights_per_call:,} active weights/call, ~{per_cand_flops:,} FLOPs/candidate."
    )

    return {
        "can_merge_into_v1": is_v1_identity,
        "merge_reason": (
            "Output projections are strictly zero; wrapper.base .cvfc v1 export is bit-exact."
            if is_v1_identity
            else "Nonlinear SiLU + state-conditional threat gating cannot be linearly folded into .cvfc v1; export via export_cvfc_v2_binary / export_adapter_delta."
        ),
        "output_proj_max_abs": out_max_abs,
        "base_v1_floats": base_floats,
        "adapter_floats": adapter_floats,
        "total_v2_floats": base_floats + adapter_floats,
        "overhead_pct": 100.0 * float(adapter_floats) / float(max(base_floats, 1)),
        "adapter_bytes": CVFC_ADAPTER_HEADER_BYTES + 4 * adapter_floats,
        "active_weights_per_call": active_weights_per_call,
        "extra_flops_per_encode_world": probe_flops,
        "extra_flops_per_candidate": per_cand_flops,
        "subsystems": list(SUBSYSTEM_NAMES[: wrapper.n_subsystems]),
        "tensor_manifest": manifest,
        "cpp14_inference_spec": cpp14_inference_spec,
    }


__all__ = [
    "CVFC_ADAPTER_HEADER_BYTES",
    "CVFC_ADAPTER_HEADER_FMT",
    "CVFC_ADAPTER_MAGIC",
    "CVFC_ADAPTER_VERSION",
    "CVFC_V2_VERSION",
    "StateConditionalSolvencyAnchor",
    "SubsystemAdapterWrapper",
    "SubsystemBalancedLoss",
    "compute_per_subsystem_kl_loss",
    "compute_subsystem_sample_weights",
    "export_adapter_delta",
    "export_cvfc_v2_binary",
    "load_adapter_delta",
    "load_cvfc_v2_binary",
    "masked_row_kl",
    "merge_or_spec",
]
