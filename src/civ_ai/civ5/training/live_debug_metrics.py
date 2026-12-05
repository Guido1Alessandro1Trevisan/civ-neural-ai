"""Live Training Telemetry & Branch-Wakeup Monitor for Civ V Co-Evolution Learner.

Ultra-fast (`<30 ms` every 5 Major updates, `@torch.no_grad()`, zero training impact)
diagnostic suite that appends structured JSONL snapshots to `<work_dir>/debug_metrics.jsonl`
and prints a crisp 2-line `[debug-metrics]` summary with automatic red-flag alarms:

  - Branch Wakeup & Causal Authority:
      * Per-group weight & grad L2 norms (`actor_trunk`, `entity_enc`, `ent_trunk_proj`,
        `cand_ent_attn`, `plan_gru`, `value_head`, `aux_head`).
      * Live scalar gates (`gamma_attn`, `gamma_ce`, per-layer `w_dist`, GTrXL sigmoid gates).
      * Live Causal Entity Ablation (`eval_entity_ablation`, `<15 ms` on <=512 steps):
        compares `logits(E_real)` vs `logits(E_zero)` overall & per hook (`H0..H7`).
  - Per-Hook Health Matrix (all 7/8 Major hooks):
      * `n_steps`, `beta`, `beta_pinned`, `entropy`, `kl_ema`, `adv_std`,
        `override_vs_base_pct`, `base_swamped_pct`, `std_base`, `std_beta_delta`.
  - Phase-Stratified Value EV:
      * `ev_win` & `ev_shape` split by `Early (T<=80)`, `Mid (81..180)`, `Late (T>180)`.
  - Automatic Red-Flag Alarms:
      * `DEAD_ENTITY_BRANCH`, `ZERO_OVERRIDE_HOOK:<h>`, `SWAMPED_HOOK:<h>`,
        `PINNED_BETA:<h>`, `SILENT_SPECIALIST:<role>`, `VALUE_COLLAPSE`.
"""
from __future__ import annotations

import contextlib
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from civ_ai.civ5.models.major_v3 import BETA_MAX, BETA_MIN, CivNeuralPolicyNetV3
from civ_ai.civ5.models.major_v4 import CivNeuralPolicyNetV4
from civ_ai.civ5.training.rl_ops import (
    explained_variance,
    masked_kl_div,
    masked_log_probs_and_entropy,
)

PARAM_GROUP_ORDER: Tuple[str, ...] = (
    "actor_trunk",
    "entity_enc",
    "ent_trunk_proj",
    "cand_ent_attn",
    "plan_gru",
    "value_head",
    "aux_head",
)


def _unwrap_model(model: nn.Module) -> nn.Module:
    m = model
    while hasattr(m, "_orig_mod") or hasattr(m, "module"):
        m = m._orig_mod if hasattr(m, "_orig_mod") else m.module
    return m


def _partition_model_params(model: nn.Module) -> Dict[str, List[nn.Parameter]]:
    """Partition Major model parameters into clean diagnostic groups."""
    m = _unwrap_model(model)
    groups: Dict[str, List[nn.Parameter]] = {k: [] for k in PARAM_GROUP_ORDER}

    # Actor trunk + hooks + cand_attn + film + civ_emb + beta (supports v2, v3, v4)
    trunk_attrs = (
        "state_in",
        "state_blocks",
        "final_rms",
        "film_proj",
        "state_proj1",
        "state_proj2",
        "film_proj1",
        "film_proj2",
        "cand_attn",
        "civ_emb",
        "hooks",
    )
    for attr in trunk_attrs:
        sub = getattr(m, attr, None)
        if isinstance(sub, nn.Module):
            groups["actor_trunk"].extend(sub.parameters())
    beta = getattr(m, "beta", None)
    if isinstance(beta, nn.Parameter):
        groups["actor_trunk"].append(beta)

    for grp_name, attr in (
        ("entity_enc", "entity_encoder"),
        ("ent_trunk_proj", "ent_trunk_proj"),
        ("cand_ent_attn", "cand_ent_attn"),
        ("plan_gru", "plan_gru"),
        ("value_head", "value_head"),
        ("aux_head", "aux_head"),
    ):
        sub = getattr(m, attr, None)
        if isinstance(sub, nn.Module):
            groups[grp_name].extend(sub.parameters())

    # Optional v4 extra diagnostics (kept as bonus keys if present)
    ent_gru_params: List[nn.Parameter] = []
    for attr in ("ent_gru_gate", "ent_gru_cand"):
        sub = getattr(m, attr, None)
        if isinstance(sub, nn.Module):
            ent_gru_params.extend(sub.parameters())
    if ent_gru_params:
        groups["ent_gru_proj"] = ent_gru_params

    vh = getattr(m, "value_head", None)
    evp = getattr(vh, "entity_val_proj", None) if vh is not None else None
    if isinstance(evp, nn.Module):
        groups["entity_val_proj"] = list(evp.parameters())

    return groups


def _vectorized_group_norms(
    param_groups: Mapping[str, Sequence[nn.Parameter]],
    *,
    use_grad: bool,
) -> Dict[str, float]:
    """Compute per-group L2 norms with ONE single device->CPU synchronization."""
    names = list(param_groups.keys())
    sq_tensors: List[torch.Tensor] = []
    out_zero_idx: set = set()
    ref_dev: Optional[torch.device] = None

    for ps in param_groups.values():
        if ps:
            ref_dev = ps[0].device
            break
    if ref_dev is None:
        return {k: 0.0 for k in names}

    for i, k in enumerate(names):
        tensors: List[torch.Tensor] = []
        for p in param_groups[k]:
            t = p.grad if use_grad else p.detach()
            if t is not None and t.numel() > 0:
                tensors.append(t.detach())
        if not tensors:
            out_zero_idx.add(i)
            sq_tensors.append(torch.zeros((), dtype=torch.float32, device=ref_dev))
            continue
        if hasattr(torch, "_foreach_norm"):
            norms = torch._foreach_norm([t.float() for t in tensors], 2)
            sq_tensors.append(torch.stack([n * n for n in norms]).sum())
        else:
            acc = torch.zeros((), dtype=torch.float32, device=ref_dev)
            for t in tensors:
                acc = acc + t.float().pow(2).sum()
            sq_tensors.append(acc)

    vals = torch.stack(sq_tensors).sqrt().cpu().tolist()
    result: Dict[str, float] = {}
    for i, k in enumerate(names):
        v = 0.0 if i in out_zero_idx else float(vals[i])
        result[k] = round(v, 6) if math.isfinite(v) else float("nan")
    return result


@torch.no_grad()
def collect_param_weight_norms(model: nn.Module) -> Dict[str, float]:
    """Return per-group L2 weight norms (`actor_trunk`, `entity_enc`, `ent_trunk_proj`, ...)."""
    return _vectorized_group_norms(_partition_model_params(model), use_grad=False)


@torch.no_grad()
def collect_param_grad_norms(model: nn.Module) -> Dict[str, float]:
    """Return per-group L2 gradient norms from currently populated `.grad` tensors."""
    return _vectorized_group_norms(_partition_model_params(model), use_grad=True)


@torch.no_grad()
def collect_live_gates(model: nn.Module) -> Dict[str, Any]:
    """Collect live scalar & per-layer gates (`gamma_attn`, `gamma_ce`, `w_dist`, GTrXL sigmoid)."""
    m = _unwrap_model(model)
    gates: Dict[str, Any] = {
        "gamma_attn": None,
        "gamma_ce": None,
        "w_dist": [],
        "gate_attn_mean_sig": None,
        "gate_ffn_mean_sig": None,
        "gate_attn_per_layer": [],
        "gate_ffn_per_layer": [],
    }
    ca = getattr(m, "cand_attn", None)
    if ca is not None and hasattr(ca, "gamma_attn"):
        gates["gamma_attn"] = round(float(ca.gamma_attn.detach().float().view(-1)[0].item()), 6)

    cea = getattr(m, "cand_ent_attn", None)
    if cea is not None and hasattr(cea, "gamma_ce"):
        gates["gamma_ce"] = round(float(cea.gamma_ce.detach().float().view(-1)[0].item()), 6)

    enc = getattr(m, "entity_encoder", None)
    if enc is not None and hasattr(enc, "layers"):
        w_dist_layers: List[List[float]] = []
        ga_means: List[float] = []
        gf_means: List[float] = []
        for layer in enc.layers:
            wd = getattr(layer, "w_dist", None)
            if wd is not None:
                w_dist_layers.append([round(float(x), 6) for x in wd.detach().float().cpu().tolist()])
            ga = getattr(layer, "gate_attn", None)
            if ga is not None:
                ga_means.append(round(float(torch.sigmoid(ga.detach().float()).mean().item()), 6))
            gf = getattr(layer, "gate_ffn", None)
            if gf is not None:
                gf_means.append(round(float(torch.sigmoid(gf.detach().float()).mean().item()), 6))
        gates["w_dist"] = w_dist_layers
        gates["gate_attn_per_layer"] = ga_means
        gates["gate_ffn_per_layer"] = gf_means
        if ga_means:
            gates["gate_attn_mean_sig"] = round(sum(ga_means) / len(ga_means), 6)
        if gf_means:
            gates["gate_ffn_mean_sig"] = round(sum(gf_means) / len(gf_means), 6)

    return gates


def _slice_unique_entities_local(
    snap_idx_sl: torch.Tensor,
    ec_src: torch.Tensor,
    eo_src: torch.Tensor,
    eu_src: torch.Tensor,
    ecnt_src: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    valid_m = snap_idx_sl >= 0
    if ec_src.shape[0] == 0 or not bool(valid_m.any().item()):
        return (
            ec_src[:0],
            eo_src[:0],
            eu_src[:0],
            ecnt_src[:0],
            torch.full_like(snap_idx_sl.long(), -1),
        )
    uniq_g, inv_all = torch.unique(snap_idx_sl.long().clamp(min=0), return_inverse=True)
    local_snap = torch.where(valid_m, inv_all, torch.full_like(inv_all, -1))
    return ec_src[uniq_g], eo_src[uniq_g], eu_src[uniq_g], ecnt_src[uniq_g], local_snap


def _select_stratified_indices(
    hook_id: torch.Tensor,
    active_idx: torch.Tensor,
    num_hooks: int,
    max_steps: int,
) -> torch.Tensor:
    """Select up to `max_steps` active indices stratified evenly across present hooks."""
    n_act = int(active_idx.shape[0])
    if n_act <= max_steps:
        return active_idx
    h_act = hook_id[active_idx]
    per_hook_pos: List[torch.Tensor] = []
    for h in range(num_hooks):
        pos = torch.nonzero(h_act == h, as_tuple=False).squeeze(-1)
        if pos.numel() > 0:
            per_hook_pos.append(pos)
    if not per_hook_pos:
        lin = torch.linspace(0, n_act - 1, steps=max_steps, device=active_idx.device).long()
        return active_idx[lin]

    # Allocate even quota first, then redistribute unused quota to hooks with more rows.
    remaining = max_steps
    chosen_parts: List[torch.Tensor] = []
    leftovers: List[torch.Tensor] = []
    quota = max(1, max_steps // len(per_hook_pos))
    for pos in per_hook_pos:
        cnt = int(pos.numel())
        take = min(cnt, quota)
        if take == cnt:
            chosen_parts.append(pos)
        else:
            sel = torch.linspace(0, cnt - 1, steps=take, device=pos.device).long()
            chosen_parts.append(pos[sel])
            # Keep strided remainder pool for top-up
            mask_used = torch.zeros(cnt, dtype=torch.bool, device=pos.device)
            mask_used[sel] = True
            leftovers.append(pos[~mask_used])
        remaining -= take

    if remaining > 0 and leftovers:
        pool = torch.cat(leftovers, dim=0)
        if pool.numel() <= remaining:
            chosen_parts.append(pool)
        else:
            sel = torch.linspace(0, int(pool.numel()) - 1, steps=remaining, device=pool.device).long()
            chosen_parts.append(pool[sel])

    chosen = torch.cat(chosen_parts, dim=0)
    if chosen.numel() > max_steps:
        chosen = chosen[:max_steps]
    return active_idx[chosen]


def _summarize_ablation_slice(
    logits_real: torch.Tensor,
    logits_zero: torch.Tensor,
    cand_mask: torch.Tensor,
) -> Dict[str, Any]:
    n_steps = int(logits_real.shape[0])
    if n_steps == 0:
        return {
            "n": 0,
            "mean_dlogit": 0.0,
            "p95_dlogit": 0.0,
            "action_flip_pct": 0.0,
        }
    lr = logits_real.float()
    lz = logits_zero.float()
    valid_diff = (lr - lz).abs()[cand_mask]
    if valid_diff.numel() > 0:
        mean_dl = float(valid_diff.mean().item())
        p95_dl = float(torch.quantile(valid_diff, 0.95).item())
    else:
        mean_dl = 0.0
        p95_dl = 0.0
    act_real = lr.masked_fill(~cand_mask, -1e9).argmax(dim=-1)
    act_zero = lz.masked_fill(~cand_mask, -1e9).argmax(dim=-1)
    has_valid = cand_mask.any(dim=-1)
    if bool(has_valid.any().item()):
        flip_pct = 100.0 * float((act_real[has_valid] != act_zero[has_valid]).float().mean().item())
    else:
        flip_pct = 0.0
    return {
        "n": n_steps,
        "mean_dlogit": round(mean_dl, 6),
        "p95_dlogit": round(p95_dl, 6),
        "action_flip_pct": round(flip_pct, 3),
    }


@torch.no_grad()
def eval_entity_ablation(
    model: nn.Module,
    hook_id: torch.Tensor,
    civ_id: torch.Tensor,
    z: torch.Tensor,
    m: torch.Tensor,
    s: torch.Tensor,
    base_scores: torch.Tensor,
    cands: torch.Tensor,
    cand_mask: torch.Tensor,
    ent_city: torch.Tensor,
    ent_opp: torch.Tensor,
    ent_unit: torch.Tensor,
    ent_counts: torch.Tensor,
    ent_snap_idx: Optional[torch.Tensor] = None,
    scenario_ctx: Optional[torch.Tensor] = None,
    max_steps: int = 512,
    logits_real: Optional[torch.Tensor] = None,
    use_amp: bool = False,
    amp_dtype: torch.dtype = torch.bfloat16,
) -> Dict[str, Any]:
    """Live Causal Entity Ablation (`<15 ms` on a <=512-step slice, `@torch.no_grad()`).

    Compares `logits(E_real)` vs `logits(E_zero)` overall AND per hook (`H0..H{num_hooks-1}`)
    returning `mean_dlogit`, `p95_dlogit`, and `action_flip_pct`.
    """
    t0 = time.perf_counter()
    raw_m = _unwrap_model(model)
    num_hooks = int(getattr(raw_m, "num_hooks", 7))
    if not isinstance(raw_m, CivNeuralPolicyNetV4):
        return {
            "available": False,
            "n_steps": 0,
            "n_with_entities": 0,
            "mean_dlogit": 0.0,
            "p95_dlogit": 0.0,
            "action_flip_pct": 0.0,
            "by_hook": {},
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    n_tot = int(hook_id.shape[0])
    if n_tot == 0:
        return {
            "available": True,
            "n_steps": 0,
            "n_with_entities": 0,
            "mean_dlogit": 0.0,
            "p95_dlogit": 0.0,
            "action_flip_pct": 0.0,
            "by_hook": {f"H{h}": _summarize_ablation_slice(hook_id[:0], hook_id[:0], cand_mask[:0]) for h in range(num_hooks)},
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    if logits_real is None and n_tot > max_steps:
        all_idx = torch.arange(n_tot, device=hook_id.device, dtype=torch.long)
        sel = _select_stratified_indices(hook_id, all_idx, num_hooks=num_hooks, max_steps=max_steps)
        hook_sl = hook_id[sel]
        civ_sl = civ_id[sel]
        z_sl = z[sel]
        m_sl = m[sel]
        s_sl = s[sel]
        base_sl = base_scores[sel]
        cands_sl = cands[sel]
        mask_sl = cand_mask[sel]
        scen_sl = scenario_ctx[sel] if scenario_ctx is not None else None
        if ent_snap_idx is not None:
            snap_sl: Optional[torch.Tensor] = ent_snap_idx[sel]
            ec_sl, eo_sl, eu_sl, ecnt_sl, snap_local = _slice_unique_entities_local(
                snap_sl, ent_city, ent_opp, ent_unit, ent_counts
            )
        else:
            ec_sl, eo_sl, eu_sl, ecnt_sl = ent_city[sel], ent_opp[sel], ent_unit[sel], ent_counts[sel]
            snap_local = None
    else:
        hook_sl, civ_sl, z_sl, m_sl, s_sl = hook_id, civ_id, z, m, s
        base_sl, cands_sl, mask_sl = base_scores, cands, cand_mask
        scen_sl = scenario_ctx
        if ent_snap_idx is not None:
            ec_sl, eo_sl, eu_sl, ecnt_sl, snap_local = _slice_unique_entities_local(
                ent_snap_idx, ent_city, ent_opp, ent_unit, ent_counts
            )
        else:
            ec_sl, eo_sl, eu_sl, ecnt_sl = ent_city, ent_opp, ent_unit, ent_counts
            snap_local = None

    was_training = raw_m.training
    raw_m.eval()
    dev = hook_sl.device
    amp_ctx = (
        torch.amp.autocast(device_type=dev.type, dtype=amp_dtype)
        if use_amp
        else contextlib.nullcontext()
    )
    try:
        with amp_ctx:
            if logits_real is None:
                enc_real = raw_m.encode_entities(ec_sl, eo_sl, eu_sl, ecnt_sl)
                lg_real = raw_m(
                    hook_sl,
                    civ_sl,
                    z_sl,
                    m_sl,
                    s_sl,
                    base_sl,
                    cands_sl,
                    mask_sl,
                    sparse_hooks=True,
                    scenario_ctx=scen_sl,
                    compute_value=False,
                    encoded_entities=enc_real,
                    ent_snap_idx=snap_local,
                )[0]
                if snap_local is not None:
                    valid_s = snap_local >= 0
                    has_ent_step = valid_s & (
                        enc_real.has_any[snap_local.clamp(min=0)]
                        if enc_real.has_any.numel() > 0
                        else torch.zeros_like(valid_s)
                    )
                else:
                    has_ent_step = enc_real.has_any
                n_with_ent = int(has_ent_step.sum().item())
            else:
                lg_real = logits_real
                if snap_local is not None:
                    valid_s = snap_local >= 0
                    snap_has = ecnt_sl.sum(dim=-1) > 0 if ecnt_sl.numel() > 0 else torch.zeros((0,), dtype=torch.bool, device=dev)
                    has_ent_step = valid_s & (
                        snap_has[snap_local.clamp(min=0)] if snap_has.numel() > 0 else torch.zeros_like(valid_s)
                    )
                else:
                    has_ent_step = ecnt_sl.sum(dim=-1) > 0 if ecnt_sl.numel() > 0 else torch.zeros(hook_sl.shape[0], dtype=torch.bool, device=dev)
                n_with_ent = int(has_ent_step.sum().item())

            # E_zero forward: encoded_entities=None is mathematically 0.0 ULP identical to L=0 / zero e_ctx & k_ce/v_ce
            lg_zero = raw_m(
                hook_sl,
                civ_sl,
                z_sl,
                m_sl,
                s_sl,
                base_sl,
                cands_sl,
                mask_sl,
                sparse_hooks=True,
                scenario_ctx=scen_sl,
                compute_value=False,
                encoded_entities=None,
                ent_snap_idx=None,
            )[0]
    finally:
        if was_training:
            raw_m.train()

    overall = _summarize_ablation_slice(lg_real, lg_zero, mask_sl)
    by_hook: Dict[str, Dict[str, Any]] = {}
    for h in range(num_hooks):
        hm = hook_sl == h
        if bool(hm.any().item()):
            by_hook[f"H{h}"] = _summarize_ablation_slice(lg_real[hm], lg_zero[hm], mask_sl[hm])
        else:
            by_hook[f"H{h}"] = {
                "n": 0,
                "mean_dlogit": 0.0,
                "p95_dlogit": 0.0,
                "action_flip_pct": 0.0,
            }

    return {
        "available": True,
        "n_steps": int(hook_sl.shape[0]),
        "n_with_entities": n_with_ent,
        "mean_dlogit": overall["mean_dlogit"],
        "p95_dlogit": overall["p95_dlogit"],
        "action_flip_pct": overall["action_flip_pct"],
        "by_hook": by_hook,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


@torch.no_grad()
def compute_per_hook_health(
    model: nn.Module,
    hook_id_all: torch.Tensor,
    adv_raw_all: Optional[torch.Tensor],
    sample_hook_id: torch.Tensor,
    sample_logits: torch.Tensor,
    sample_base_scores: torch.Tensor,
    sample_cand_mask: torch.Tensor,
    sample_anc_ema_lp: Optional[torch.Tensor] = None,
    *,
    beta_min: float = 0.5,
    beta_max: float = 3.0,
) -> Dict[str, Dict[str, Any]]:
    """Compute Per-Hook Health Matrix across all 7/8 Major hooks."""
    raw_m = _unwrap_model(model)
    num_hooks = int(getattr(raw_m, "num_hooks", 7))
    beta_vec = raw_m.beta.detach().float().clamp(BETA_MIN, BETA_MAX).cpu().tolist()

    counts_all = torch.bincount(hook_id_all.long(), minlength=num_hooks).cpu().tolist()

    # Exact base_centered & beta_delta decomposition (matches major_v2/v3/v4 forward)
    bs_f = sample_base_scores.float()
    lg_f = sample_logits.float()
    mask_b = sample_cand_mask.bool()
    masked_base = bs_f.masked_fill(~mask_b, -1e9)
    max_base = masked_base.max(dim=-1, keepdim=True).values
    base_centered = (bs_f - max_base).clamp(-3.5, 0.0)
    beta_delta = lg_f - base_centered

    raw_log_p, raw_probs, ent_raw = masked_log_probs_and_entropy(lg_f, mask_b)
    num_cands = mask_b.sum(dim=-1).float().clamp(min=2.0)
    ent_norm = ent_raw / torch.log(num_cands)

    kl_ema_elem: Optional[torch.Tensor] = None
    if sample_anc_ema_lp is not None:
        kl_ema_elem = masked_kl_div(raw_log_p, raw_probs, sample_anc_ema_lp.float(), mask_b)

    arg_base = base_centered.masked_fill(~mask_b, -1e9).argmax(dim=-1)
    arg_logits = lg_f.masked_fill(~mask_b, -1e9).argmax(dim=-1)
    arg_delta = beta_delta.masked_fill(~mask_b, -1e9).argmax(dim=-1)
    row_idx = torch.arange(lg_f.shape[0], device=lg_f.device)
    # Require delta to genuinely prefer arg_delta over arg_base (>1e-6) so zero-delta tie-breaking isn't counted
    delta_prefers_other = (arg_delta != arg_base) & (
        beta_delta[row_idx, arg_delta] > beta_delta[row_idx, arg_base] + 1e-6
    )
    override_row = arg_logits != arg_base
    swamped_row = delta_prefers_other & (arg_logits == arg_base)

    span = max(float(beta_max) - float(beta_min), 1e-6)
    pin_tol = 0.02 * span

    out: Dict[str, Dict[str, Any]] = {}
    for h in range(num_hooks):
        b_val = float(beta_vec[h]) if h < len(beta_vec) else 1.0
        b_pinned = bool((b_val <= float(beta_min) + pin_tol) or (b_val >= float(beta_max) - pin_tol))
        n_steps_h = int(counts_all[h])

        if adv_raw_all is not None and n_steps_h >= 2:
            hm_all = hook_id_all == h
            adv_std_h = float(adv_raw_all[hm_all].float().std(unbiased=False).item())
        else:
            adv_std_h = 0.0

        hm_s = sample_hook_id == h
        n_s = int(hm_s.sum().item())
        if n_s > 0:
            ent_h = float(ent_norm[hm_s].mean().item())
            kl_h: Optional[float] = (
                round(float(kl_ema_elem[hm_s].mean().item()), 5)
                if kl_ema_elem is not None
                else None
            )
            ov_pct = 100.0 * float(override_row[hm_s].float().mean().item())
            sw_pct = 100.0 * float(swamped_row[hm_s].float().mean().item())
            m_h = mask_b[hm_s]
            base_vals = base_centered[hm_s][m_h]
            bd_vals = beta_delta[hm_s][m_h]
            std_base_h = float(base_vals.std(unbiased=False).item()) if base_vals.numel() >= 2 else 0.0
            std_bd_h = float(bd_vals.std(unbiased=False).item()) if bd_vals.numel() >= 2 else 0.0
        else:
            ent_h = 0.0
            kl_h = None
            ov_pct = 0.0
            sw_pct = 0.0
            std_base_h = 0.0
            std_bd_h = 0.0

        out[f"H{h}"] = {
            "n_steps": n_steps_h,
            "n_sample": n_s,
            "beta": round(b_val, 4),
            "beta_pinned": b_pinned,
            "entropy": round(ent_h, 4),
            "kl_ema": kl_h,
            "adv_std": round(adv_std_h, 5),
            "override_vs_base_pct": round(ov_pct, 2),
            "base_swamped_pct": round(sw_pct, 2),
            "std_base": round(std_base_h, 4),
            "std_beta_delta": round(std_bd_h, 4),
        }
    return out


@torch.no_grad()
def compute_phase_stratified_ev(
    v_win_pred: torch.Tensor,
    v_shp_pred: torch.Tensor,
    v_win_targ: torch.Tensor,
    v_shp_targ: torch.Tensor,
    turns: torch.Tensor,
) -> Dict[str, Dict[str, Any]]:
    """Compute `ev_win` and `ev_shape` split by Early (T<=80), Mid (81..180), Late (T>180)."""
    t_f = turns.long()
    phases = (
        ("early", t_f <= 80),
        ("mid", (t_f > 80) & (t_f <= 180)),
        ("late", t_f > 180),
    )
    out: Dict[str, Dict[str, Any]] = {}
    for name, pm in phases:
        cnt = int(pm.sum().item())
        if cnt < 2:
            out[name] = {"n": cnt, "ev_win": None, "ev_shape": None}
        else:
            ev_w = explained_variance(v_win_pred[pm].float(), v_win_targ[pm].float())
            ev_s = explained_variance(v_shp_pred[pm].float(), v_shp_targ[pm].float())
            out[name] = {
                "n": cnt,
                "ev_win": round(float(ev_w), 4) if math.isfinite(ev_w) else None,
                "ev_shape": round(float(ev_s), 4) if math.isfinite(ev_s) else None,
            }
    return out


def evaluate_alarms(
    *,
    upd: int,
    arch: str,
    ev_w: float,
    hooks: Mapping[str, Mapping[str, Any]],
    ablation: Optional[Mapping[str, Any]] = None,
    games_received: int = 0,
    enabled_specialists: Optional[Mapping[str, bool]] = None,
    specialist_versions: Optional[Mapping[str, int]] = None,
) -> List[str]:
    """Evaluate all automatic red-flag training alarms."""
    alarms: List[str] = []

    if (
        upd >= 15
        and arch == "v4"
        and ablation is not None
        and ablation.get("available", False)
        and int(ablation.get("n_steps", 0)) > 0
        and float(ablation.get("action_flip_pct", 0.0)) < 2.0
    ):
        alarms.append("DEAD_ENTITY_BRANCH")

    for h_key, hm in hooks.items():
        n_st = int(hm.get("n_steps", 0))
        if n_st >= 100 and float(hm.get("override_vs_base_pct", 0.0)) < 1.0:
            alarms.append(f"ZERO_OVERRIDE_HOOK:{h_key}")
        if n_st >= 100 and float(hm.get("base_swamped_pct", 0.0)) > 50.0:
            alarms.append(f"SWAMPED_HOOK:{h_key}")
        if bool(hm.get("beta_pinned", False)):
            alarms.append(f"PINNED_BETA:{h_key}")

    if games_received >= 300 and enabled_specialists:
        vers = specialist_versions or {}
        for role, is_en in enabled_specialists.items():
            if is_en and int(vers.get(role, 0)) == 0:
                alarms.append(f"SILENT_SPECIALIST:{role}")

    if math.isfinite(ev_w) and float(ev_w) < 0.50:
        alarms.append("VALUE_COLLAPSE")

    return alarms


@torch.no_grad()
def collect_and_log_debug_metrics(
    *,
    model: nn.Module,
    arch: str,
    upd: int,
    games_received: int,
    data: Mapping[str, Any],
    active_idx: torch.Tensor,
    m_post: torch.Tensor,
    adv_raw: Optional[torch.Tensor],
    anc_ema_lp_all: Optional[torch.Tensor],
    ev_w: float,
    ev_s: float,
    eval_vw: torch.Tensor,
    eval_vs: torch.Tensor,
    eval_v_win_t: torch.Tensor,
    eval_v_shp_t: torch.Tensor,
    eval_turns: torch.Tensor,
    beta_min: float = 0.5,
    beta_max: float = 3.0,
    grad_norms: Optional[Mapping[str, float]] = None,
    enabled_specialists: Optional[Mapping[str, bool]] = None,
    specialist_versions: Optional[Mapping[str, int]] = None,
    jsonl_path: Optional[Path] = None,
    sample_steps: int = 512,
    use_amp: bool = False,
    amp_dtype: torch.dtype = torch.bfloat16,
) -> Dict[str, Any]:
    """Run all live training diagnostics (`<30 ms`), append JSONL row, and return structured dict."""
    t0 = time.perf_counter()
    raw_m = _unwrap_model(model)
    num_hooks = int(getattr(raw_m, "num_hooks", 7))
    was_training = raw_m.training
    raw_m.eval()

    try:
        weight_norms = collect_param_weight_norms(raw_m)
        g_norms = dict(grad_norms) if grad_norms is not None else collect_param_grad_norms(raw_m)
        gates = collect_live_gates(raw_m)

        hook_id_all = data["hook_id"][active_idx]
        adv_raw_act = adv_raw[active_idx] if adv_raw is not None else None
        sample_idx = _select_stratified_indices(
            data["hook_id"], active_idx, num_hooks=num_hooks, max_steps=max(1, int(sample_steps))
        )

        s_sl = data["s"][sample_idx]
        z_sl = data["z"][sample_idx]
        civ_sl = data["civ_id"][sample_idx]
        hook_sl = data["hook_id"][sample_idx]
        m_sl = m_post[sample_idx]
        base_sl = data["base_scores"][sample_idx]
        cands_sl = data["cands"][sample_idx]
        mask_sl = data["cand_mask"][sample_idx]
        scen_sl = data.get("scenario_ctx")[sample_idx] if data.get("scenario_ctx") is not None else None
        anc_ema_sl = anc_ema_lp_all[sample_idx] if anc_ema_lp_all is not None else None

        has_ent = bool(
            isinstance(raw_m, CivNeuralPolicyNetV4)
            and data.get("has_entities", False)
            and data.get("ent_city") is not None
            and data.get("ent_snap_idx") is not None
        )

        dev = hook_sl.device
        amp_ctx = (
            torch.amp.autocast(device_type=dev.type, dtype=amp_dtype)
            if use_amp
            else contextlib.nullcontext()
        )
        ec_sl = eo_sl = eu_sl = ecnt_sl = snap_local = None
        with amp_ctx:
            fwd_kw: Dict[str, Any] = {"sparse_hooks": True}
            if isinstance(raw_m, CivNeuralPolicyNetV3):
                fwd_kw["compute_value"] = False
                if scen_sl is not None:
                    fwd_kw["scenario_ctx"] = scen_sl
            if has_ent:
                ec_sl, eo_sl, eu_sl, ecnt_sl, snap_local = _slice_unique_entities_local(
                    data["ent_snap_idx"][sample_idx],
                    data["ent_city"],
                    data["ent_opp"],
                    data["ent_unit"],
                    data["ent_counts"],
                )
                enc_real = raw_m.encode_entities(ec_sl, eo_sl, eu_sl, ecnt_sl)
                fwd_kw["encoded_entities"] = enc_real
                fwd_kw["ent_snap_idx"] = snap_local

            logits_real = raw_m(
                hook_sl,
                civ_sl,
                z_sl,
                m_sl,
                s_sl,
                base_sl,
                cands_sl,
                mask_sl,
                **fwd_kw,
            )[0]

        ablation: Optional[Dict[str, Any]] = None
        if has_ent and ec_sl is not None and eo_sl is not None and eu_sl is not None and ecnt_sl is not None:
            ablation = eval_entity_ablation(
                raw_m,
                hook_sl,
                civ_sl,
                z_sl,
                m_sl,
                s_sl,
                base_sl,
                cands_sl,
                mask_sl,
                ec_sl,
                eo_sl,
                eu_sl,
                ecnt_sl,
                ent_snap_idx=snap_local,
                scenario_ctx=scen_sl,
                max_steps=int(sample_steps),
                logits_real=logits_real,
                use_amp=use_amp,
                amp_dtype=amp_dtype,
            )

        hooks_health = compute_per_hook_health(
            raw_m,
            hook_id_all=hook_id_all,
            adv_raw_all=adv_raw_act,
            sample_hook_id=hook_sl,
            sample_logits=logits_real,
            sample_base_scores=base_sl,
            sample_cand_mask=mask_sl,
            sample_anc_ema_lp=anc_ema_sl,
            beta_min=beta_min,
            beta_max=beta_max,
        )

        phase_ev = compute_phase_stratified_ev(
            eval_vw, eval_vs, eval_v_win_t, eval_v_shp_t, eval_turns
        )

        alarms = evaluate_alarms(
            upd=upd,
            arch=arch,
            ev_w=ev_w,
            hooks=hooks_health,
            ablation=ablation,
            games_received=games_received,
            enabled_specialists=enabled_specialists,
            specialist_versions=specialist_versions,
        )
    finally:
        if was_training:
            raw_m.train()

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    record: Dict[str, Any] = {
        "ts": round(time.time(), 3),
        "upd": int(upd),
        "arch": str(arch),
        "games_received": int(games_received),
        "ev_win": round(float(ev_w), 4),
        "ev_shape": round(float(ev_s), 4),
        "phase_ev": phase_ev,
        "weight_norms": weight_norms,
        "grad_norms": g_norms,
        "gates": gates,
        "entity_ablation": ablation,
        "hooks": hooks_health,
        "alarms": alarms,
        "elapsed_ms": elapsed_ms,
    }

    if jsonl_path is not None:
        p = Path(jsonl_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, separators=(",", ":")) + "\n")

    return record


def format_debug_metrics_log(record: Mapping[str, Any]) -> Tuple[str, str]:
    """Format a crisp 2-line human-readable `[debug-metrics]` summary highlighting any alarms."""
    upd = int(record.get("upd", 0))
    arch = str(record.get("arch", "?"))
    ev_w = float(record.get("ev_win", 0.0))
    ev_s = float(record.get("ev_shape", 0.0))
    elapsed_ms = float(record.get("elapsed_ms", 0.0))
    gates = record.get("gates") or {}
    wn = record.get("weight_norms") or {}
    gn = record.get("grad_norms") or {}
    abl = record.get("entity_ablation")
    phase = record.get("phase_ev") or {}

    def _fmt_ev(p_key: str) -> str:
        val = (phase.get(p_key) or {}).get("ev_win")
        return f"{val:.2f}" if isinstance(val, (int, float)) else "n/a"

    g_attn = gates.get("gamma_attn")
    g_attn_s = f"{g_attn:+.3f}" if isinstance(g_attn, (int, float)) else "n/a"

    parts1 = [f"[debug-metrics] upd={upd} arch={arch} g_attn={g_attn_s}"]
    if arch == "v4":
        g_ce = gates.get("gamma_ce")
        g_ce_s = f"{g_ce:+.3f}" if isinstance(g_ce, (int, float)) else "n/a"
        parts1.append(f"g_ce={g_ce_s}")
        if isinstance(abl, Mapping) and abl.get("available"):
            parts1.append(
                f"ent_flip={float(abl.get('action_flip_pct', 0.0)):.1f}%"
                f"(dL={float(abl.get('mean_dlogit', 0.0)):.3f}/p95={float(abl.get('p95_dlogit', 0.0)):.3f})"
            )
        parts1.append(
            f"ent={float(wn.get('entity_enc', 0.0)):.1f}/{float(gn.get('entity_enc', 0.0)):.3f}"
        )
        parts1.append(
            f"etp={float(wn.get('ent_trunk_proj', 0.0)):.2f}/{float(gn.get('ent_trunk_proj', 0.0)):.3f}"
        )
    else:
        parts1.append(
            f"trk={float(wn.get('actor_trunk', 0.0)):.1f}/{float(gn.get('actor_trunk', 0.0)):.3f}"
        )
    parts1.append(
        f"ev_w={ev_w:.3f}(E={_fmt_ev('early')} M={_fmt_ev('mid')} L={_fmt_ev('late')}) "
        f"ev_s={ev_s:.3f} [{elapsed_ms:.1f}ms]"
    )
    line1 = " ".join(parts1)

    hooks = record.get("hooks") or {}
    hook_chunks: List[str] = []
    for hk, hm in hooks.items():
        b_v = float(hm.get("beta", 0.0))
        pin_s = "!" if hm.get("beta_pinned") else ""
        ov_v = float(hm.get("override_vs_base_pct", 0.0))
        sw_v = float(hm.get("base_swamped_pct", 0.0))
        hook_chunks.append(f"{hk}(b={b_v:.2f}{pin_s},ov={ov_v:.0f}%,sw={sw_v:.0f}%)")
    alarms = list(record.get("alarms") or [])
    alarm_s = f"ALARMS[{len(alarms)}]: {', '.join(alarms)}" if alarms else "ALARMS: NONE"
    line2 = f"[debug-metrics] hooks: {' '.join(hook_chunks)} | {alarm_s}"
    return line1, line2
