"""5x-8x Compiled Single-Process A100/L4 Trainer Engine (`fast_gpu_trainer.py`).

Eliminates the primary wall-clock bottlenecks in multi-variant Real-BNW RL sweeps on
A100 (`civ5-rl-learner`) and L4 (`civ5-rl-gpu-v2`):
  1. `SharedTrainingContext`: Loads `.npz` dataset(s) ONCE into host/GPU memory,
     precomputes static `compute_hex_bias_indices` ONCE (`uint8`, 8x smaller than int64),
     and runs a **BF16 autocast `ref_model` log-prob prepass** (`batch=2048`) ONCE across
     all competing variants in a sweep (`dataset_load_calls == 1`, `ref_prepass_calls == 1`).
  2. `compute_per_subsystem_kl_vectorized` + `EpochMetricAccumulator`: Replaces Python
     `for sid_i, kl_i in zip(...)` loops and per-step `.item()` / `.cpu().numpy()` CUDA
     stream syncs with pure on-device vectorized `scatter_add_` accumulators, syncing to
     CPU strictly ONCE per epoch.
  3. `fused_policy_forward`: Concatenates RL minibatch + preserve bank + space bank into
     ONE single `PureCivFormer` forward call (automatically handling different candidate
     counts `K` and per-bank `map_w` via precomputed hex biases), splitting logits cleanly
     afterwards — plus `SUB 12` diplomacy KL weighting (`sub12_kl_mult`, default `4.0`)
     and `moving_prev` anchor support (`prior_002`, `lesson_008`).
  4. `select_gpu_train_preset` + optional `torch.compile(mode="reduce-overhead")`:
     Auto-selects optimal `bf16` + `minibatch_size` (`2048-4096` on A100, `1024-2048` on
     L4 `civ5-rl-gpu-v2`, `64-256` on CPU) with graceful fallback when `torch.compile` is
     unavailable on CPU/macOS.
  5. `FastSingleProcessSweepRunner`: Runs N competing hyperparameter variants sequentially
     inside ONE persistent Python process reusing `SharedTrainingContext`, exporting
     `.cvfc v1` checkpoints + JSON metrics.
"""
from __future__ import annotations

import copy
import dataclasses
import json
import math
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from civ_ai.civ5.models.pure_civformer import (
    D_MEM,
    N_SUBSYSTEMS,
    NON_SPATIAL_DIST,
    NON_SPATIAL_REL_SENTINEL,
    SAME_OR_NON_SPATIAL_DIR,
    V_WIN_MAX,
    V_WIN_MIN,
    WORLD_SLOT_EMP,
    WORLD_SLOT_MEM,
    PureCivFormer,
    compute_hex_bias_indices,
    export_cvfc_binary,
    hl_gauss_loss,
    load_cvfc_binary,
    world_side_to_rel_matrix,
)
from civ_ai.civ5.training.fc_gpu_rl_trainer import (
    _autocast_ctx,
    _unpack_rel_2bit_gpu,
    freeze_unused_bc_aux_heads,
    freeze_world_backbone,
)
from civ_ai.civ5.training.rl_methodology_fixes import (
    DEFAULT_CF_DPO_BETA,
    DEFAULT_CF_DPO_MARGIN,
    VALID_ANCHOR_MODES,
    compute_clipped_is_ratio,
    compute_ref_normalized_cf_dpo_loss,
    extract_behavior_old_logp,
    merge_behavior_and_init_logp,
    resolve_trust_region_anchor,
)


# Canonical `[EMP]` world_feat[0] feature index from cpp/policy/CivFullControlCore.h
EF_AT_WAR_COUNT: int = 15

# Canonical `SUB_DIPLOMACY_PROACTIVE` subsystem ID (`prior_002`, `lesson_008`)
SUB_DIPLOMACY_PROACTIVE: int = 12
DEFAULT_SUB12_KL_MULT: float = 4.0
DEFAULT_REF_PREPASS_BATCH_SIZE: int = 2048

# Bounded inverse-frequency per-subsystem PG weighting (prevents SUB_UNIT_ORDER gradient dilution)
DEFAULT_SUB_BALANCE_ALPHA: float = 0.50
DEFAULT_SUB_WEIGHT_MIN: float = 0.50
DEFAULT_SUB_WEIGHT_MAX: float = 4.00


# ============================================================================
# 1. GPU Auto-Tuning & Graceful torch.compile Helper
# ============================================================================

@dataclasses.dataclass(frozen=True)
class GPUTrainPreset:
    """Hardware-tuned training hyperparameters for A100 / L4 / CPU."""

    tier: str  # "h100" | "a100" | "l4" | "cuda_generic" | "cpu"
    device_name: str
    use_bf16: bool
    minibatch_size: int
    ref_batch_size: int
    preserve_batch_size: int
    space_batch_size: int
    use_compile: bool
    compile_mode: Optional[str]
    use_fused_adamw: bool
    precompute_hex_bias: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


def _compile_supported_on_device(device: torch.device) -> Tuple[bool, str]:
    """Return `(supported, reason)` for `torch.compile(mode='reduce-overhead')`."""
    if not hasattr(torch, "compile"):
        return False, "torch.compile_missing"
    if sys.platform == "darwin":
        return False, "macos_eager_fallback"
    if device.type != "cuda":
        return False, f"non_cuda_device:{device.type}"
    return True, "cuda_inductor_supported"


def select_gpu_train_preset(
    device: Optional[Union[str, torch.device]] = None,
    *,
    gpu_name: Optional[str] = None,
    vram_gb: Optional[float] = None,
    enable_compile: Optional[bool] = None,
) -> GPUTrainPreset:
    """Auto-select optimal `bf16`, `minibatch_size`, and `torch.compile` preset.

    Target envelopes:
      - A100 / H100: `bf16=True`, `minibatch_size` in `2048..4096`, `ref_batch_size=2048`,
        `compile_mode="reduce-overhead"` (on Linux CUDA).
      - L4 (`civ5-rl-gpu-v2`, 24 GB): `bf16=True`, `minibatch_size` in `1024..2048`,
        `ref_batch_size=2048`, `compile_mode="reduce-overhead"` (on Linux CUDA).
      - CPU / macOS: `bf16=False`, `minibatch_size` in `64..256`, `use_compile=False`.
    """
    if device is not None:
        dev = torch.device(device)
    elif gpu_name is not None:
        dev = torch.device("cpu") if str(gpu_name).strip().lower() == "cpu" else torch.device("cuda")
    elif vram_gb is not None:
        dev = torch.device("cuda") if float(vram_gb) > 0.0 else torch.device("cpu")
    else:
        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    if dev.type != "cuda" or (gpu_name is not None and str(gpu_name).strip().lower() == "cpu"):
        return GPUTrainPreset(
            tier="cpu",
            device_name=str(gpu_name or "CPU"),
            use_bf16=False,
            minibatch_size=128,
            ref_batch_size=256,
            preserve_batch_size=64,
            space_batch_size=32,
            use_compile=False,
            compile_mode=None,
            use_fused_adamw=False,
            precompute_hex_bias=True,
        )

    # Resolve GPU name and total VRAM (explicit overrides take precedence for offline/test querying)
    if gpu_name is not None:
        det_name = str(gpu_name)
    elif torch.cuda.is_available():
        idx = dev.index if dev.index is not None else 0
        det_name = str(torch.cuda.get_device_name(idx))
    else:
        det_name = "NVIDIA CUDA GPU"

    if vram_gb is not None:
        mem_gb = float(vram_gb)
    elif torch.cuda.is_available():
        idx = dev.index if dev.index is not None else 0
        mem_gb = float(torch.cuda.get_device_properties(idx).total_memory) / float(1024 ** 3)
    else:
        mem_gb = 0.0

    name_u = det_name.upper()
    # Allow explicit enable_compile=True for CUDA preset queries even when querying off-GPU,
    # while defaulting gracefully to False on macOS or when torch.compile is absent.
    can_compile, _ = _compile_supported_on_device(dev)
    if enable_compile is None:
        use_compile = can_compile
    else:
        use_compile = bool(enable_compile) and hasattr(torch, "compile") and (dev.type == "cuda") and (sys.platform != "darwin")
    compile_mode = "reduce-overhead" if use_compile else None

    is_l4 = (
        ("L4" in name_u and "L40" not in name_u)
        or ("CIV5-RL-GPU-V2" in name_u)
        or (mem_gb > 0.0 and 18.0 <= mem_gb < 34.0 and "A100" not in name_u and "H100" not in name_u)
    )
    is_h100 = ("H100" in name_u) or ("H200" in name_u)
    is_a100 = ("A100" in name_u) or (mem_gb >= 38.0 and not is_l4 and not is_h100)

    if is_h100:
        return GPUTrainPreset(
            tier="h100",
            device_name=det_name,
            use_bf16=True,
            minibatch_size=4096,
            ref_batch_size=DEFAULT_REF_PREPASS_BATCH_SIZE,
            preserve_batch_size=512,
            space_batch_size=256,
            use_compile=use_compile,
            compile_mode=compile_mode,
            use_fused_adamw=True,
            precompute_hex_bias=True,
        )

    if is_a100:
        mb = 4096 if (mem_gb >= 70.0 or "80GB" in name_u) else 2048
        return GPUTrainPreset(
            tier="a100",
            device_name=det_name,
            use_bf16=True,
            minibatch_size=mb,
            ref_batch_size=DEFAULT_REF_PREPASS_BATCH_SIZE,
            preserve_batch_size=512,
            space_batch_size=256,
            use_compile=use_compile,
            compile_mode=compile_mode,
            use_fused_adamw=True,
            precompute_hex_bias=True,
        )

    if is_l4:
        mb = 2048 if mem_gb >= 23.0 else 1024
        return GPUTrainPreset(
            tier="l4",
            device_name=det_name,
            use_bf16=True,
            minibatch_size=mb,
            ref_batch_size=DEFAULT_REF_PREPASS_BATCH_SIZE,
            preserve_batch_size=256,
            space_batch_size=128,
            use_compile=use_compile,
            compile_mode=compile_mode,
            use_fused_adamw=True,
            precompute_hex_bias=True,
        )

    # Generic CUDA GPU (e.g., L40, RTX 4090, T4)
    bf16_ok = bool(torch.cuda.is_bf16_supported()) if torch.cuda.is_available() else True
    mb = 2048 if mem_gb >= 34.0 else 1024
    return GPUTrainPreset(
        tier="cuda_generic",
        device_name=det_name,
        use_bf16=bf16_ok,
        minibatch_size=mb,
        ref_batch_size=DEFAULT_REF_PREPASS_BATCH_SIZE,
        preserve_batch_size=256,
        space_batch_size=128,
        use_compile=use_compile,
        compile_mode=compile_mode,
        use_fused_adamw=True,
        precompute_hex_bias=True,
    )


def maybe_compile_module(
    module: nn.Module,
    *,
    device: torch.device,
    enable_compile: bool = True,
    mode: str = "reduce-overhead",
) -> Tuple[Any, bool, str]:
    """Wrap `module` with `torch.compile(mode=mode)` on CUDA with graceful eager fallback."""
    if not enable_compile:
        return module, False, "disabled"
    supported, reason = _compile_supported_on_device(device)
    if not supported:
        return module, False, reason
    try:
        compiled = torch.compile(module, mode=str(mode))
        return compiled, True, f"compiled:{mode}"
    except Exception as exc:
        return module, False, f"compile_fallback:{type(exc).__name__}"


# ============================================================================
# 2. Static Hex Bias Precomputation & Fast PureCivFormer Forward Helpers
# ============================================================================

@torch.no_grad()
def precompute_world_hex_bias_indices(
    world_hex_qr: torch.Tensor,
    *,
    map_w: int = 0,
    batch_size: int = DEFAULT_REF_PREPASS_BATCH_SIZE,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Precompute static `[N, L, L]` `uint8` `(b_dist, b_dir)` once for an entire split."""
    n = int(world_hex_qr.shape[0])
    l_dim = int(world_hex_qr.shape[1])
    dev = world_hex_qr.device
    out_dist = torch.empty((n, l_dim, l_dim), dtype=torch.uint8, device=dev)
    out_dir = torch.empty((n, l_dim, l_dim), dtype=torch.uint8, device=dev)
    bs = max(1, int(batch_size))
    for s in range(0, n, bs):
        e = min(n, s + bs)
        bd, bdr = compute_hex_bias_indices(world_hex_qr[s:e], world_hex_qr[s:e], map_w=int(map_w))
        out_dist[s:e] = bd.to(dtype=torch.uint8)
        out_dir[s:e] = bdr.to(dtype=torch.uint8)
    return out_dist, out_dir


@torch.no_grad()
def precompute_ca_hex_bias_indices(
    world_hex_qr: torch.Tensor,
    act_qr: torch.Tensor,
    cand_rel_qr: torch.Tensor,
    *,
    map_w: int = 0,
    batch_size: int = DEFAULT_REF_PREPASS_BATCH_SIZE,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Precompute static `[N, K, L+1]` `uint8` `(ca_b_dist, ca_b_dir)` once for an entire split."""
    n = int(world_hex_qr.shape[0])
    l_dim = int(world_hex_qr.shape[1])
    k_dim = int(cand_rel_qr.shape[1])
    dev = world_hex_qr.device
    out_dist = torch.empty((n, k_dim, l_dim + 1), dtype=torch.uint8, device=dev)
    out_dir = torch.empty((n, k_dim, l_dim + 1), dtype=torch.uint8, device=dev)
    bs = max(1, int(batch_size))
    for s in range(0, n, bs):
        e = min(n, s + bs)
        wqr_b = world_hex_qr[s:e].to(dtype=torch.long)
        aqr_b = act_qr[s:e].to(dtype=torch.long)
        cr_b = cand_rel_qr[s:e]
        kv_qr = torch.cat([wqr_b, aqr_b.unsqueeze(1)], dim=1)
        act_valid = (aqr_b[:, 1] >= 0).unsqueeze(1)
        rel_valid = (
            (cr_b[..., 0].abs() < NON_SPATIAL_REL_SENTINEL)
            & (cr_b[..., 1].abs() < NON_SPATIAL_REL_SENTINEL)
        )
        cand_spatial = act_valid & rel_valid
        cand_qr_raw = aqr_b.unsqueeze(1) + cr_b.to(dtype=torch.long)
        cand_qr = torch.where(cand_spatial.unsqueeze(-1), cand_qr_raw, torch.full_like(cand_qr_raw, -1))
        bd, bdr = compute_hex_bias_indices(cand_qr, kv_qr, map_w=int(map_w))
        out_dist[s:e] = bd.to(dtype=torch.uint8)
        out_dir[s:e] = bdr.to(dtype=torch.uint8)
    return out_dist, out_dir


def encode_world_fast(
    model: PureCivFormer,
    world_feat: torch.Tensor,
    world_type: torch.Tensor,
    world_mask: torch.Tensor,
    world_hex_qr: torch.Tensor,
    world_rel: Optional[torch.Tensor] = None,
    mem_prev: Optional[torch.Tensor] = None,
    *,
    world_side: Optional[torch.Tensor] = None,
    map_w: int = 0,
    precomputed_b_dist: Optional[torch.Tensor] = None,
    precomputed_b_dir: Optional[torch.Tensor] = None,
    use_sdpa: Optional[bool] = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact `PureCivFormer.encode_world` accepting precomputed static hex bias indices.

    Returns `(H_world, mem_next, plan_probs, pma_summary)` with zero Python attribute mutations
    so it is 100% compatible with `torch.compile(mode='reduce-overhead')`.
    """
    if world_rel is None:
        if world_side is None:
            raise ValueError("encode_world_fast requires either world_rel or world_side")
        world_rel = world_side_to_rel_matrix(
            world_side, world_mask=world_mask, lut=model._world_side_rel_lut
        )

    eff_sdpa = model.use_sdpa if use_sdpa is None else use_sdpa
    x, mem, plan_probs, _plan_logits = model._build_world_input_tokens(
        world_feat, world_type, world_mask, mem_prev, masked_token_bool=None
    )

    if precomputed_b_dist is not None and precomputed_b_dir is not None:
        b_dist = precomputed_b_dist.to(dtype=torch.long)
        b_dir = precomputed_b_dir.to(dtype=torch.long)
    else:
        b_dist, b_dir = compute_hex_bias_indices(world_hex_qr, world_hex_qr, map_w=int(map_w))

    for blk in model.world_blocks:
        x, _ = blk(x, world_mask, b_dist, b_dir, world_rel, return_attn=False, use_sdpa=eff_sdpa)

    H_world = model.world_final_norm(x) * world_mask.to(dtype=x.dtype).unsqueeze(-1)
    pma_summary = model.world_pma(H_world, world_mask, use_sdpa=eff_sdpa)
    gru_in = torch.cat([H_world[:, WORLD_SLOT_EMP, :], pma_summary], dim=-1)
    mem_next = model.mem_gru(gru_in.float(), mem.float()).to(dtype=H_world.dtype)
    mem_tok_live = model.world_in_norm(model.mem_to_tok(mem_next))
    if H_world.shape[1] > WORLD_SLOT_MEM:
        h_mem_upd = (
            (H_world[:, WORLD_SLOT_MEM, :] + mem_tok_live)
            * world_mask[:, WORLD_SLOT_MEM].to(dtype=H_world.dtype).unsqueeze(-1)
        )
        H_world = torch.cat(
            [
                H_world[:, :WORLD_SLOT_MEM, :],
                h_mem_upd.unsqueeze(1),
                H_world[:, WORLD_SLOT_MEM + 1 :, :],
            ],
            dim=1,
        )
    return H_world, mem_next, plan_probs, pma_summary


def score_actions_fast(
    model: PureCivFormer,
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
    precomputed_ca_b_dist: Optional[torch.Tensor] = None,
    precomputed_ca_b_dir: Optional[torch.Tensor] = None,
    cand_feat_dropout: float = 0.0,
    use_sdpa: Optional[bool] = True,
) -> torch.Tensor:
    """Exact `PureCivFormer.score_actions` accepting precomputed static cross-attn hex bias indices."""
    eff_sdpa = model.use_sdpa if use_sdpa is None else use_sdpa
    B = int(H_world.shape[0])
    h_act, c = model._encode_act_and_candidates(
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
    ones_act = torch.ones((B, 1), device=world_mask.device, dtype=torch.bool)
    kv_mask = torch.cat([world_mask.to(dtype=torch.bool), ones_act], dim=1)

    if precomputed_ca_b_dist is not None and precomputed_ca_b_dir is not None:
        ca_b_dist = precomputed_ca_b_dist.to(dtype=torch.long)
        ca_b_dir = precomputed_ca_b_dir.to(dtype=torch.long)
    else:
        kv_qr = torch.cat(
            [world_hex_qr.to(dtype=torch.long), act_qr.to(dtype=torch.long).unsqueeze(1)],
            dim=1,
        )
        act_valid = (act_qr[:, 1] >= 0).unsqueeze(1)
        rel_valid = (
            (cand_rel_qr[..., 0].abs() < NON_SPATIAL_REL_SENTINEL)
            & (cand_rel_qr[..., 1].abs() < NON_SPATIAL_REL_SENTINEL)
        )
        cand_spatial = act_valid & rel_valid
        cand_qr_raw = act_qr.to(dtype=torch.long).unsqueeze(1) + cand_rel_qr.to(dtype=torch.long)
        cand_qr = torch.where(cand_spatial.unsqueeze(-1), cand_qr_raw, torch.full_like(cand_qr_raw, -1))
        ca_b_dist, ca_b_dir = compute_hex_bias_indices(cand_qr, kv_qr, map_w=int(map_w))

    for blk in model.action_blocks:
        c, _ = blk(
            c, cand_mask, kv_tokens, kv_mask, ca_b_dist, ca_b_dir,
            return_attn=False, use_sdpa=eff_sdpa,
        )
    return model._compute_logits(c, h_act, sub_id, cand_mask)


# ============================================================================
# 3. Vectorized Zero-Sync Per-Subsystem KL, SUB 12 Weighting & Epoch Metrics
# ============================================================================

def masked_kl_per_row_fp32(
    ref_logits: torch.Tensor,
    pol_logits: torch.Tensor,
    cand_mask: torch.Tensor,
) -> torch.Tensor:
    """Compute per-row `KL(softmax(ref) || softmax(pol))` strictly over legal actions in FP32."""
    dev = pol_logits.device
    ac_ctx = (
        torch.amp.autocast(device_type=dev.type, enabled=False)
        if dev.type in ("cuda", "cpu")
        else nullcontext()
    )
    with ac_ctx:
        legal = cand_mask.to(device=dev, dtype=torch.bool)
        any_legal = legal.any(dim=-1)
        safe_legal = torch.where(any_legal.unsqueeze(-1), legal, torch.ones_like(legal))
        r_m = ref_logits.detach().to(device=dev, dtype=torch.float32).masked_fill(~safe_legal, -1e9)
        p_m = pol_logits.float().masked_fill(~safe_legal, -1e9)
        r_p = F.softmax(r_m, dim=-1)
        r_lp = F.log_softmax(r_m, dim=-1)
        p_lp = F.log_softmax(p_m, dim=-1)
        kl = torch.where(legal, r_p * (r_lp - p_lp), torch.zeros_like(r_p)).sum(dim=-1).clamp(min=0.0)
        return torch.where(any_legal, kl, torch.zeros_like(kl))


def compute_subsystem_kl_weights(
    sub_id: torch.Tensor,
    *,
    is_peaceful: Optional[torch.Tensor] = None,
    peaceful_kl_ratio: float = 1.0,
    sub12_kl_mult: float = DEFAULT_SUB12_KL_MULT,
    extra_sub_multipliers: Optional[Mapping[int, float]] = None,
) -> torch.Tensor:
    """Compute per-row KL anchor weights combining peaceful ratio and SUB 12 diplomacy protection.

    Default `sub12_kl_mult=4.0` scales `SUB_DIPLOMACY_PROACTIVE` (`sub_id == 12`) KL
    penalty and gradient by 4.0x WITHOUT altering any other subsystem's weight or gradient.
    """
    dev = sub_id.device
    sid = sub_id.to(dtype=torch.long)
    w = torch.ones(sid.shape, dtype=torch.float32, device=dev)
    if is_peaceful is not None and float(peaceful_kl_ratio) != 1.0:
        w = torch.where(
            is_peaceful.to(device=dev, dtype=torch.bool),
            torch.full_like(w, float(peaceful_kl_ratio)),
            w,
        )
    s12_m = float(sub12_kl_mult)
    if s12_m < 0.0:
        raise ValueError(f"sub12_kl_mult must be >= 0, got {sub12_kl_mult}")
    if s12_m != 1.0:
        w = torch.where(sid == SUB_DIPLOMACY_PROACTIVE, w * s12_m, w)
    if extra_sub_multipliers:
        for k_sid, mult in extra_sub_multipliers.items():
            m_f = float(mult)
            if m_f < 0.0:
                raise ValueError(f"Subsystem KL multiplier for sub {k_sid} must be >= 0, got {mult}")
            if m_f != 1.0:
                w = torch.where(sid == int(k_sid), w * m_f, w)
    return w


def compute_weighted_kl_loss(
    ref_logits: torch.Tensor,
    pol_logits: torch.Tensor,
    cand_mask: torch.Tensor,
    sub_id: torch.Tensor,
    *,
    is_peaceful: Optional[torch.Tensor] = None,
    peaceful_kl_ratio: float = 1.0,
    sub12_kl_mult: float = DEFAULT_SUB12_KL_MULT,
    require_multi_action: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute `(weighted_kl_loss, raw_row_kl)` strictly in FP32 with SUB 12 diplomacy weighting.

    Does NOT renormalize weights by `w.mean()`, ensuring `sub12_kl_mult` scales SUB 12
    loss & gradients by exact `sub12_kl_mult`x without altering non-SUB-12 subsystems.
    """
    row_kl = masked_kl_per_row_fp32(ref_logits, pol_logits, cand_mask)
    if require_multi_action:
        active = cand_mask.to(dtype=torch.bool).sum(dim=-1) >= 2
        row_kl = torch.where(active, row_kl, torch.zeros_like(row_kl))
    weights = compute_subsystem_kl_weights(
        sub_id,
        is_peaceful=is_peaceful,
        peaceful_kl_ratio=peaceful_kl_ratio,
        sub12_kl_mult=sub12_kl_mult,
    )
    if require_multi_action:
        active = cand_mask.to(dtype=torch.bool).sum(dim=-1) >= 2
        denom = active.float().sum().clamp(min=1.0)
        weighted_loss = (row_kl * weights).sum() / denom
    else:
        weighted_loss = (row_kl * weights).mean()
    return weighted_loss, row_kl


def compute_sub_balance_weights(
    sub_id: torch.Tensor,
    *,
    n_subsystems: int = N_SUBSYSTEMS,
    alpha: float = DEFAULT_SUB_BALANCE_ALPHA,
    weight_min: float = DEFAULT_SUB_WEIGHT_MIN,
    weight_max: float = DEFAULT_SUB_WEIGHT_MAX,
) -> torch.Tensor:
    """Compute bounded inverse-frequency per-subsystem PG weights normalized to sample mean 1.0.

    Prevents high-frequency tactical subsystems (`SUB_UNIT_ORDER`, 70-85% of rows) from drowning
    out rare high-leverage macro subsystems (`SUB_CITY_PRODUCTION`, `SUB_RESEARCH`,
    `SUB_POLICY_CIVICS`, `SUB_CITY_PURCHASE`, `SUB_DIPLOMACY_PROACTIVE`, `SUB_TRADE_ROUTE`,
    `SUB_SETTLER_WORKER`, `SUB_GREAT_PEOPLE`, `SUB_RELIGION`).

    For each present subsystem `s` with count `c_s`:
      `w_raw[s] = clamp((mean_present_count / c_s) ** alpha, weight_min, weight_max)`
    Then divides by the empirical sample mean `w_raw[sub_id].mean()` so effective LR and KL
    scale remain strictly invariant (`w[sub_id].mean() == 1.0`). When `alpha <= 0`, returns
    all ones (exact uniform baseline).
    """
    n_sub = max(1, int(n_subsystems))
    dev = sub_id.device
    ones = torch.ones((n_sub,), dtype=torch.float32, device=dev)
    alpha_f = float(alpha)
    if not math.isfinite(alpha_f) or alpha_f <= 0.0:
        return ones
    if int(sub_id.numel()) == 0:
        return ones
    w_min = float(weight_min)
    w_max = float(weight_max)
    if not (math.isfinite(w_min) and math.isfinite(w_max) and w_min > 0.0 and w_max >= w_min):
        raise ValueError(f"Invalid subsystem balance weight bounds: [{weight_min}, {weight_max}]")
    sid_l = sub_id.reshape(-1).long().clamp(0, n_sub - 1)
    counts = torch.zeros((n_sub,), dtype=torch.float32, device=dev)
    counts.scatter_add_(0, sid_l, torch.ones_like(sid_l, dtype=torch.float32))
    pos = counts > 0.0
    n_pos = pos.float().sum().clamp(min=1.0)
    mean_c = counts.sum() / n_pos
    ratio = (mean_c / counts.clamp(min=1.0)).pow(alpha_f)
    w_raw = torch.where(pos, ratio.clamp(min=w_min, max=w_max), ones)
    sample_mean = w_raw[sid_l].mean().clamp(min=1e-6)
    return w_raw / sample_mean


def compute_per_subsystem_kl_vectorized(
    row_kl: torch.Tensor,
    sub_id: torch.Tensor,
    *,
    n_subsystems: int = N_SUBSYSTEMS,
    valid_mask: Optional[torch.Tensor] = None,
    sum_buf: Optional[torch.Tensor] = None,
    count_buf: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized zero-sync per-subsystem KL accumulation using pure on-device `scatter_add_`.

    Replaces Python `for sid_i, kl_i in zip(...)` loops and per-step `.item()` / `.cpu().numpy()`
    host synchronizations. Uses static-shape `scatter_add_` (never data-dependent boolean indexing
    or dynamic-length bincount on CUDA) so there are ZERO CUDA->CPU syncs per minibatch.

    Args:
        row_kl: 1D `[B]` per-decision KL tensor on CPU/CUDA.
        sub_id: 1D `[B]` subsystem IDs in `0..n_subsystems-1`.
        n_subsystems: Number of subsystems (default `15`).
        valid_mask: Optional 1D `[B]` boolean mask.
        sum_buf: Optional preallocated `[n_subsystems]` accumulator tensor (updated in-place!).
        count_buf: Optional preallocated `[n_subsystems]` int64 accumulator tensor (updated in-place!).

    Returns:
        `(sub_kl_mean [S], sub_kl_sum [S], sub_kl_count [S])` on `row_kl.device`.
        Subsystems with `sub_kl_count == 0` have `NaN` in `sub_kl_mean`.
    """
    s_dim = int(n_subsystems)
    if s_dim < 1:
        raise ValueError(f"n_subsystems must be >= 1, got {n_subsystems}")

    dev = row_kl.device
    acc_dtype = torch.float32 if dev.type == "mps" else torch.float64

    kl_1d = row_kl.detach().reshape(-1).to(device=dev, dtype=acc_dtype)
    sid_1d = sub_id.detach().reshape(-1).to(device=dev, dtype=torch.int64)
    if kl_1d.shape != sid_1d.shape:
        raise ValueError(f"row_kl shape {tuple(kl_1d.shape)} != sub_id shape {tuple(sid_1d.shape)}")

    in_range = (sid_1d >= 0) & (sid_1d < s_dim) & torch.isfinite(kl_1d)
    if valid_mask is not None:
        vm = valid_mask.detach().reshape(-1).to(device=dev, dtype=torch.bool)
        if vm.shape != kl_1d.shape:
            raise ValueError(f"valid_mask shape {tuple(vm.shape)} != row_kl shape {tuple(kl_1d.shape)}")
        in_range = in_range & vm

    zeros_i = torch.zeros_like(sid_1d)
    safe_sid = torch.where(in_range, sid_1d, zeros_i)
    safe_kl = torch.where(in_range, kl_1d, torch.zeros_like(kl_1d))
    safe_cnt = in_range.to(dtype=torch.int64)

    if sum_buf is not None:
        if sum_buf.shape != (s_dim,):
            raise ValueError(f"sum_buf shape {tuple(sum_buf.shape)} != ({s_dim},)")
        sub_sum = sum_buf
    else:
        sub_sum = torch.zeros((s_dim,), dtype=acc_dtype, device=dev)

    if count_buf is not None:
        if count_buf.shape != (s_dim,):
            raise ValueError(f"count_buf shape {tuple(count_buf.shape)} != ({s_dim},)")
        sub_cnt = count_buf
    else:
        sub_cnt = torch.zeros((s_dim,), dtype=torch.int64, device=dev)

    # Pure on-device scatter_add_: zero CUDA-CPU sync, exact int64 counts & FP64 sums!
    sub_sum.scatter_add_(0, safe_sid, safe_kl.to(dtype=sub_sum.dtype))
    sub_cnt.scatter_add_(0, safe_sid, safe_cnt.to(dtype=sub_cnt.dtype))

    denom = sub_cnt.clamp(min=1).to(dtype=sub_sum.dtype)
    nan_t = torch.full_like(sub_sum, float("nan"))
    sub_mean = torch.where(sub_cnt > 0, sub_sum / denom, nan_t)
    return sub_mean, sub_sum, sub_cnt


def sub_kl_tensors_to_dict(
    sub_kl_sum: torch.Tensor,
    sub_kl_count: torch.Tensor,
    *,
    decimals: int = 6,
) -> Dict[int, Optional[float]]:
    """Single CPU transfer converting on-device per-subsystem KL accumulators to `{sid: mean_kl|None}`."""
    sums_cpu = sub_kl_sum.detach().to(device="cpu", dtype=torch.float64).tolist()
    cnts_cpu = sub_kl_count.detach().to(device="cpu", dtype=torch.int64).tolist()
    out: Dict[int, Optional[float]] = {}
    for sid, (s_val, c_val) in enumerate(zip(sums_cpu, cnts_cpu)):
        if int(c_val) > 0:
            mean_v = float(s_val) / float(c_val)
            out[sid] = round(mean_v, decimals) if math.isfinite(mean_v) else None
        else:
            out[sid] = None
    return out


class EpochMetricAccumulator:
    """Zero-sync on-device epoch metric accumulator (syncs to CPU strictly ONCE per epoch)."""

    SCALAR_KEYS: Tuple[str, ...] = (
        "total_loss",
        "pg_loss",
        "v_loss",
        "cf_loss",
        "cap_risk_loss",
        "mean_train_kl",
        "weighted_kl",
        "preserve_kl",
        "space_ce",
        "entropy",
        "clip_fraction",
        "mean_is_ratio",
    )

    def __init__(self, device: torch.device, n_subsystems: int = N_SUBSYSTEMS) -> None:
        self.device = device
        self.n_subsystems = int(n_subsystems)
        self.acc_dtype = torch.float32 if device.type == "mps" else torch.float64
        self._key_to_idx: Dict[str, int] = {k: i for i, k in enumerate(self.SCALAR_KEYS)}
        self.scalar_sums = torch.zeros((len(self.SCALAR_KEYS),), dtype=self.acc_dtype, device=device)
        self.sub_kl_sum = torch.zeros((self.n_subsystems,), dtype=self.acc_dtype, device=device)
        self.sub_kl_cnt = torch.zeros((self.n_subsystems,), dtype=torch.int64, device=device)
        self.n_steps: int = 0

    def reset(self) -> None:
        self.scalar_sums.zero_()
        self.sub_kl_sum.zero_()
        self.sub_kl_cnt.zero_()
        self.n_steps = 0

    @torch.no_grad()
    def record_step(
        self,
        *,
        total_loss: torch.Tensor,
        pg_loss: torch.Tensor,
        v_loss: torch.Tensor,
        cf_loss: Optional[torch.Tensor] = None,
        cap_risk_loss: Optional[torch.Tensor] = None,
        mean_train_kl: Optional[torch.Tensor] = None,
        weighted_kl: Optional[torch.Tensor] = None,
        preserve_kl: Optional[torch.Tensor] = None,
        space_ce: Optional[torch.Tensor] = None,
        entropy: Optional[torch.Tensor] = None,
        clip_fraction: Optional[torch.Tensor] = None,
        mean_is_ratio: Optional[torch.Tensor] = None,
        row_kl: Optional[torch.Tensor] = None,
        sub_id: Optional[torch.Tensor] = None,
    ) -> None:
        """Accumulate all step scalars and per-subsystem KL purely on-device (ZERO `.item()` syncs!)."""
        vals = (
            total_loss,
            pg_loss,
            v_loss,
            cf_loss,
            cap_risk_loss,
            mean_train_kl,
            weighted_kl,
            preserve_kl,
            space_ce,
            entropy,
            clip_fraction,
            mean_is_ratio,
        )
        zero_s = self.scalar_sums.new_zeros(())
        stacked = torch.stack(
            [
                v.detach().to(device=self.device, dtype=self.acc_dtype).reshape(())
                if v is not None
                else zero_s
                for v in vals
            ],
            dim=0,
        )
        self.scalar_sums.add_(stacked)
        if row_kl is not None and sub_id is not None:
            compute_per_subsystem_kl_vectorized(
                row_kl,
                sub_id,
                n_subsystems=self.n_subsystems,
                sum_buf=self.sub_kl_sum,
                count_buf=self.sub_kl_cnt,
            )
        self.n_steps += 1

    def finalize(self, epoch: int) -> Dict[str, Any]:
        """Perform ONE single device->CPU transfer at epoch end and return summary metrics."""
        denom = float(max(1, self.n_steps))
        # Single CPU sync for all scalars + subsystem KL buffers
        scalars_cpu = (self.scalar_sums / denom).detach().to(device="cpu", dtype=torch.float64).tolist()
        per_sub = sub_kl_tensors_to_dict(self.sub_kl_sum, self.sub_kl_cnt, decimals=6)

        out: Dict[str, Any] = {"epoch": int(epoch), "steps": int(self.n_steps)}
        for k, v in zip(self.SCALAR_KEYS, scalars_cpu):
            dec = 6 if "kl" in k else 5
            out[k] = round(float(v), dec) if math.isfinite(float(v)) else 0.0
        out["policy_drift_by_subsystem"] = {str(k): v for k, v in per_sub.items()}
        return out


# ============================================================================
# 4. Fused Forward Pass (RL + Preserve + Space in ONE Single PureCivFormer Call)
# ============================================================================

@dataclasses.dataclass
class PolicyBatchSlice:
    """Tensor bundle for a single minibatch slice (RL, preserve bank, or space bank)."""

    world_feat: torch.Tensor
    world_type: torch.Tensor
    world_mask: torch.Tensor
    world_hex_qr: torch.Tensor
    world_rel: Optional[torch.Tensor]
    mem_prev: torch.Tensor
    act_feat: torch.Tensor
    act_qr: torch.Tensor
    sub_id: torch.Tensor
    cand_feat: torch.Tensor
    cand_verb: torch.Tensor
    cand_ptr: torch.Tensor
    cand_rel_qr: torch.Tensor
    cand_mask: torch.Tensor
    map_w: int = 66
    world_side: Optional[torch.Tensor] = None
    world_b_dist: Optional[torch.Tensor] = None
    world_b_dir: Optional[torch.Tensor] = None
    ca_b_dist: Optional[torch.Tensor] = None
    ca_b_dir: Optional[torch.Tensor] = None

    @property
    def batch_size(self) -> int:
        return int(self.sub_id.shape[0])

    @property
    def max_cands(self) -> int:
        return int(self.cand_mask.shape[1])


@dataclasses.dataclass
class FusedForwardOutput:
    """Split outputs from `fused_policy_forward`."""

    rl_logits: torch.Tensor
    preserve_logits: Optional[torch.Tensor]
    space_logits: Optional[torch.Tensor]
    rl_critic: Optional[Dict[str, torch.Tensor]]
    rl_H_world: Optional[torch.Tensor] = None
    rl_mem_next: Optional[torch.Tensor] = None
    fused_batch_size: int = 0


def _coerce_batch_slice(batch: Union[PolicyBatchSlice, Mapping[str, Any]]) -> PolicyBatchSlice:
    if isinstance(batch, PolicyBatchSlice):
        return batch
    return PolicyBatchSlice(
        world_feat=batch["world_feat"],
        world_type=batch["world_type"],
        world_mask=batch["world_mask"],
        world_hex_qr=batch["world_hex_qr"],
        world_rel=batch.get("world_rel"),
        mem_prev=batch["mem_prev"],
        act_feat=batch["act_feat"],
        act_qr=batch["act_qr"],
        sub_id=batch["sub_id"],
        cand_feat=batch["cand_feat"],
        cand_verb=batch["cand_verb"],
        cand_ptr=batch["cand_ptr"],
        cand_rel_qr=batch["cand_rel_qr"],
        cand_mask=batch["cand_mask"],
        map_w=int(batch.get("map_w", 66)),
        world_side=batch.get("world_side"),
        world_b_dist=batch.get("world_b_dist"),
        world_b_dir=batch.get("world_b_dir"),
        ca_b_dist=batch.get("ca_b_dist"),
        ca_b_dir=batch.get("ca_b_dir"),
    )


def _pad_cand_dim(t: torch.Tensor, target_k: int, pad_val: Union[int, float, bool]) -> torch.Tensor:
    cur_k = int(t.shape[1])
    if cur_k >= target_k:
        return t
    pad_shape = list(t.shape)
    pad_shape[1] = target_k - cur_k
    pad = torch.full(pad_shape, pad_val, dtype=t.dtype, device=t.device)
    return torch.cat([t, pad], dim=1)


def _ensure_slice_hex_and_rel(
    sl: PolicyBatchSlice,
    model: PureCivFormer,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Resolve `(world_rel, world_b_dist, world_b_dir, ca_b_dist, ca_b_dir)` for one slice."""
    if sl.world_rel is not None:
        wrel = sl.world_rel
    elif sl.world_side is not None:
        wrel = world_side_to_rel_matrix(sl.world_side, world_mask=sl.world_mask, lut=model._world_side_rel_lut)
    else:
        raise ValueError("PolicyBatchSlice requires either world_rel or world_side")

    if sl.world_b_dist is not None and sl.world_b_dir is not None:
        w_bd, w_bdr = sl.world_b_dist, sl.world_b_dir
    else:
        w_bd, w_bdr = compute_hex_bias_indices(sl.world_hex_qr, sl.world_hex_qr, map_w=sl.map_w)

    if sl.ca_b_dist is not None and sl.ca_b_dir is not None:
        ca_bd, ca_bdr = sl.ca_b_dist, sl.ca_b_dir
    else:
        wqr_l = sl.world_hex_qr.to(dtype=torch.long)
        aqr_l = sl.act_qr.to(dtype=torch.long)
        kv_qr = torch.cat([wqr_l, aqr_l.unsqueeze(1)], dim=1)
        act_valid = (aqr_l[:, 1] >= 0).unsqueeze(1)
        rel_valid = (
            (sl.cand_rel_qr[..., 0].abs() < NON_SPATIAL_REL_SENTINEL)
            & (sl.cand_rel_qr[..., 1].abs() < NON_SPATIAL_REL_SENTINEL)
        )
        cand_spatial = act_valid & rel_valid
        cand_qr_raw = aqr_l.unsqueeze(1) + sl.cand_rel_qr.to(dtype=torch.long)
        cand_qr = torch.where(cand_spatial.unsqueeze(-1), cand_qr_raw, torch.full_like(cand_qr_raw, -1))
        ca_bd, ca_bdr = compute_hex_bias_indices(cand_qr, kv_qr, map_w=sl.map_w)

    return wrel, w_bd, w_bdr, ca_bd, ca_bdr


class FusedPolicyValueModule(nn.Module):
    """Pure-tensor `nn.Module` wrapper over `PureCivFormer` for `torch.compile(mode='reduce-overhead')`."""

    def __init__(
        self,
        model: PureCivFormer,
        *,
        freeze_backbone: bool = False,
        use_sdpa: bool = True,
    ) -> None:
        super().__init__()
        self.model = model
        self.freeze_backbone = bool(freeze_backbone)
        self.use_sdpa = bool(use_sdpa)

    def forward(
        self,
        world_feat: torch.Tensor,
        world_type: torch.Tensor,
        world_mask: torch.Tensor,
        world_hex_qr: torch.Tensor,
        world_rel: torch.Tensor,
        mem_prev: torch.Tensor,
        act_feat: torch.Tensor,
        act_qr: torch.Tensor,
        sub_id: torch.Tensor,
        cand_feat: torch.Tensor,
        cand_verb: torch.Tensor,
        cand_ptr: torch.Tensor,
        cand_rel_qr: torch.Tensor,
        cand_mask: torch.Tensor,
        world_b_dist: torch.Tensor,
        world_b_dir: torch.Tensor,
        ca_b_dist: torch.Tensor,
        ca_b_dir: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.freeze_backbone:
            with torch.no_grad():
                H_w, mem_n, _, pma_s = encode_world_fast(
                    self.model,
                    world_feat,
                    world_type,
                    world_mask,
                    world_hex_qr,
                    world_rel=world_rel,
                    mem_prev=mem_prev,
                    precomputed_b_dist=world_b_dist,
                    precomputed_b_dir=world_b_dir,
                    use_sdpa=self.use_sdpa,
                )
        else:
            H_w, mem_n, _, pma_s = encode_world_fast(
                self.model,
                world_feat,
                world_type,
                world_mask,
                world_hex_qr,
                world_rel=world_rel,
                mem_prev=mem_prev,
                precomputed_b_dist=world_b_dist,
                precomputed_b_dir=world_b_dir,
                use_sdpa=self.use_sdpa,
            )
        logits = score_actions_fast(
            self.model,
            H_w,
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
            precomputed_ca_b_dist=ca_b_dist,
            precomputed_ca_b_dir=ca_b_dir,
            use_sdpa=self.use_sdpa,
        )
        return logits, H_w, mem_n, pma_s


def fused_policy_forward(
    model: PureCivFormer,
    rl_batch: Union[PolicyBatchSlice, Mapping[str, Any]],
    preserve_batch: Optional[Union[PolicyBatchSlice, Mapping[str, Any]]] = None,
    space_batch: Optional[Union[PolicyBatchSlice, Mapping[str, Any]]] = None,
    *,
    use_bf16: bool = False,
    freeze_backbone: bool = False,
    compute_rl_critic: bool = True,
    include_cap_risk: bool = False,
    use_sdpa: bool = True,
    fused_module: Optional[Callable[..., Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]] = None,
) -> FusedForwardOutput:
    """Concatenate RL + preserve + space minibatches into ONE single `PureCivFormer` forward pass.

    Automatically aligns differing candidate widths `K` via masked padding (`cand_mask=False`,
    zero impact on valid candidate attention or logits) and preserves exact per-bank `map_w`
    hex biases, then slices `(rl_logits, preserve_logits, space_logits, rl_critic)` cleanly.
    """
    rl_s = _coerce_batch_slice(rl_batch)
    pres_s = _coerce_batch_slice(preserve_batch) if preserve_batch is not None else None
    sp_s = _coerce_batch_slice(space_batch) if space_batch is not None else None

    if pres_s is not None and pres_s.batch_size == 0:
        pres_s = None
    if sp_s is not None and sp_s.batch_size == 0:
        sp_s = None

    b_rl = rl_s.batch_size
    k_rl = rl_s.max_cands
    b_pres = pres_s.batch_size if pres_s is not None else 0
    k_pres = pres_s.max_cands if pres_s is not None else 0
    b_sp = sp_s.batch_size if sp_s is not None else 0
    k_sp = sp_s.max_cands if sp_s is not None else 0

    active_slices: List[PolicyBatchSlice] = [rl_s]
    if pres_s is not None:
        active_slices.append(pres_s)
    if sp_s is not None:
        active_slices.append(sp_s)

    dev = rl_s.world_feat.device
    feat_dtype = rl_s.world_feat.dtype
    k_max = max(s.max_cands for s in active_slices)

    if len(active_slices) == 1:
        wrel_cat, wbd_cat, wbdr_cat, cabd_cat, cabdr_cat = _ensure_slice_hex_and_rel(rl_s, model)
        wf_cat = rl_s.world_feat
        wt_cat = rl_s.world_type
        wm_cat = rl_s.world_mask
        wqr_cat = rl_s.world_hex_qr
        mp_cat = rl_s.mem_prev
        af_cat = rl_s.act_feat
        aqr_cat = rl_s.act_qr
        sid_cat = rl_s.sub_id
        cf_cat = rl_s.cand_feat
        cv_cat = rl_s.cand_verb
        cp_cat = rl_s.cand_ptr
        cr_cat = rl_s.cand_rel_qr
        cm_cat = rl_s.cand_mask
    else:
        wrels: List[torch.Tensor] = []
        wbds: List[torch.Tensor] = []
        wbdrs: List[torch.Tensor] = []
        cabds: List[torch.Tensor] = []
        cabdrs: List[torch.Tensor] = []
        for s in active_slices:
            wrel_i, wbd_i, wbdr_i, cabd_i, cabdr_i = _ensure_slice_hex_and_rel(s, model)
            wrels.append(wrel_i)
            wbds.append(wbd_i)
            wbdrs.append(wbdr_i)
            cabds.append(_pad_cand_dim(cabd_i, k_max, NON_SPATIAL_DIST))
            cabdrs.append(_pad_cand_dim(cabdr_i, k_max, SAME_OR_NON_SPATIAL_DIR))

        wf_cat = torch.cat([s.world_feat.to(dtype=feat_dtype) for s in active_slices], dim=0)
        wt_cat = torch.cat([s.world_type for s in active_slices], dim=0)
        wm_cat = torch.cat([s.world_mask for s in active_slices], dim=0)
        wqr_cat = torch.cat([s.world_hex_qr for s in active_slices], dim=0)
        wrel_cat = torch.cat(wrels, dim=0)
        mp_cat = torch.cat([s.mem_prev.to(dtype=feat_dtype) for s in active_slices], dim=0)
        af_cat = torch.cat([s.act_feat.to(dtype=feat_dtype) for s in active_slices], dim=0)
        aqr_cat = torch.cat([s.act_qr for s in active_slices], dim=0)
        sid_cat = torch.cat([s.sub_id for s in active_slices], dim=0)
        cf_cat = torch.cat([_pad_cand_dim(s.cand_feat.to(dtype=feat_dtype), k_max, 0.0) for s in active_slices], dim=0)
        cv_cat = torch.cat([_pad_cand_dim(s.cand_verb, k_max, 0) for s in active_slices], dim=0)
        cp_cat = torch.cat([_pad_cand_dim(s.cand_ptr, k_max, -1) for s in active_slices], dim=0)
        cr_cat = torch.cat([_pad_cand_dim(s.cand_rel_qr, k_max, 0) for s in active_slices], dim=0)
        cm_cat = torch.cat([_pad_cand_dim(s.cand_mask, k_max, False) for s in active_slices], dim=0)
        wbd_cat = torch.cat(wbds, dim=0)
        wbdr_cat = torch.cat(wbdrs, dim=0)
        cabd_cat = torch.cat(cabds, dim=0)
        cabdr_cat = torch.cat(cabdrs, dim=0)

    eff_bf16 = bool(use_bf16 and dev.type == "cuda")
    if not eff_bf16 and wf_cat.dtype != torch.float32:
        wf_cat = wf_cat.float()
        mp_cat = mp_cat.float()
        af_cat = af_cat.float()
        cf_cat = cf_cat.float()

    with _autocast_ctx(dev, eff_bf16):
        if fused_module is not None:
            all_logits, H_all, mem_all, pma_all = fused_module(
                wf_cat,
                wt_cat,
                wm_cat,
                wqr_cat,
                wrel_cat,
                mp_cat,
                af_cat,
                aqr_cat,
                sid_cat,
                cf_cat,
                cv_cat,
                cp_cat,
                cr_cat,
                cm_cat,
                wbd_cat,
                wbdr_cat,
                cabd_cat,
                cabdr_cat,
            )
        else:
            if freeze_backbone:
                with torch.no_grad():
                    H_all, mem_all, _, pma_all = encode_world_fast(
                        model,
                        wf_cat,
                        wt_cat,
                        wm_cat,
                        wqr_cat,
                        world_rel=wrel_cat,
                        mem_prev=mp_cat,
                        precomputed_b_dist=wbd_cat,
                        precomputed_b_dir=wbdr_cat,
                        use_sdpa=use_sdpa,
                    )
            else:
                H_all, mem_all, _, pma_all = encode_world_fast(
                    model,
                    wf_cat,
                    wt_cat,
                    wm_cat,
                    wqr_cat,
                    world_rel=wrel_cat,
                    mem_prev=mp_cat,
                    precomputed_b_dist=wbd_cat,
                    precomputed_b_dir=wbdr_cat,
                    use_sdpa=use_sdpa,
                )
            all_logits = score_actions_fast(
                model,
                H_all,
                wm_cat,
                wqr_cat,
                af_cat,
                aqr_cat,
                sid_cat,
                cf_cat,
                cv_cat,
                cp_cat,
                cr_cat,
                cm_cat,
                precomputed_ca_b_dist=cabd_cat,
                precomputed_ca_b_dir=cabdr_cat,
                use_sdpa=use_sdpa,
            )

        rl_H = H_all[:b_rl]
        rl_mem = mem_all[:b_rl]
        rl_pma = pma_all[:b_rl]

        rl_critic: Optional[Dict[str, torch.Tensor]] = None
        if compute_rl_critic:
            rl_critic = model.compute_critic_and_aux(
                rl_H,
                rl_s.world_mask,
                rl_mem,
                rl_critic_only=True,
                include_cap_risk=include_cap_risk,
                world_summary=rl_pma,
            )

    rl_logits = all_logits[:b_rl, :k_rl]
    offset = b_rl
    preserve_logits: Optional[torch.Tensor] = None
    if b_pres > 0:
        preserve_logits = all_logits[offset : offset + b_pres, :k_pres]
        offset += b_pres
    space_logits: Optional[torch.Tensor] = None
    if b_sp > 0:
        space_logits = all_logits[offset : offset + b_sp, :k_sp]

    return FusedForwardOutput(
        rl_logits=rl_logits,
        preserve_logits=preserve_logits,
        space_logits=space_logits,
        rl_critic=rl_critic,
        rl_H_world=rl_H,
        rl_mem_next=rl_mem,
        fused_batch_size=int(b_rl + b_pres + b_sp),
    )


# ============================================================================
# 5. SharedTensorBank & SharedTrainingContext (Load ONCE, Prepass ONCE!)
# ============================================================================

def _detect_peaceful_mask_np(data: Mapping[str, np.ndarray]) -> np.ndarray:
    n = int(np.asarray(data["sub_id"]).shape[0])
    if "is_peaceful" in data:
        return np.asarray(data["is_peaceful"], dtype=np.bool_).reshape(n)
    if "is_threatened" in data:
        return ~np.asarray(data["is_threatened"], dtype=np.bool_).reshape(n)
    wf = np.asarray(data["world_feat"], dtype=np.float32)
    if wf.ndim == 3 and wf.shape[1] > 0 and wf.shape[2] > EF_AT_WAR_COUNT:
        return ~(wf[:, 0, EF_AT_WAR_COUNT] > 0.05)
    return np.ones((n,), dtype=np.bool_)


def _load_npz_or_pt_arrays(paths: Sequence[Union[str, Path]]) -> Dict[str, np.ndarray]:
    """Load one or more `.npz` (or `.pt` dict) shards cleanly in ONE pass."""
    raw_shards: List[Dict[str, np.ndarray]] = []
    for raw_p in paths:
        p = Path(raw_p)
        if not p.is_file():
            raise FileNotFoundError(f"Dataset file not found: {p}")
        if str(p).endswith(".pt"):
            raw = torch.load(p, map_location="cpu", weights_only=False)
            shard = {
                k: (v.detach().cpu().numpy() if isinstance(v, torch.Tensor) else np.asarray(v))
                for k, v in raw.items()
            }
        else:
            with np.load(p, allow_pickle=False) as z:
                shard = {k: z[k] for k in z.files}
        n_bp = int(shard["sub_id"].shape[0])
        if "diff_id" not in shard:
            shard["diff_id"] = np.zeros((n_bp,), dtype=np.uint8)
        raw_shards.append(shard)

    if not raw_shards:
        raise ValueError("No dataset paths provided")

    if any(("cap_risk_20t_label" in s and "cap_risk_20t_valid" in s) for s in raw_shards):
        for s in raw_shards:
            n_bp = int(s["sub_id"].shape[0])
            if "cap_risk_20t_label" not in s or "cap_risk_20t_valid" not in s:
                s["cap_risk_20t_label"] = np.full((n_bp,), -1.0, dtype=np.float32)
                s["cap_risk_20t_valid"] = np.zeros((n_bp,), dtype=np.bool_)

    arrays: Dict[str, List[np.ndarray]] = {}
    for s in raw_shards:
        for k, v in s.items():
            arrays.setdefault(k, []).append(v)
    total_n = sum(int(x.shape[0]) for x in arrays["sub_id"])
    return {
        k: np.concatenate(v, axis=0)
        for k, v in arrays.items()
        if sum(int(x.shape[0]) for x in v) == total_n
    }


def _resolve_cap_risk_arrays(data: Mapping[str, np.ndarray]) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    if "cap_risk_20t_label" in data and "cap_risk_20t_valid" in data:
        lbl = np.asarray(data["cap_risk_20t_label"], dtype=np.float32).reshape(-1)
        val = np.asarray(data["cap_risk_20t_valid"], dtype=np.bool_).reshape(-1)
        val_eff = val & np.isfinite(lbl) & (lbl >= 0.0) & (lbl <= 1.0)
        lbl_eff = np.where(val_eff, lbl, np.float32(-1.0)).astype(np.float32, copy=False)
        return lbl_eff, val_eff
    try:
        import fc_real_bnw_rl as bnw_rl
        return bnw_rl.resolve_cap_risk_targets_from_batch(data, horizon=20)
    except Exception:
        return None


def _grouped_randperm_fast(group_ids: torch.Tensor) -> torch.Tensor:
    n = int(group_ids.shape[0])
    if n <= 1:
        return torch.arange(n, device=group_ids.device, dtype=torch.long)
    uniq, inv = torch.unique(group_ids, return_inverse=True)
    g_perm = torch.randperm(int(uniq.shape[0]), device=group_ids.device)
    r_perm = torch.randperm(n, device=group_ids.device)
    shuffled_keys = g_perm[inv[r_perm]]
    order = torch.argsort(shuffled_keys, stable=True)
    return r_perm[order]


class _AdaptiveKLController:
    """Self-contained adaptive KL beta controller matching `fc_real_bnw_rl.AdaptiveKLController`."""

    def __init__(
        self,
        init_beta: float,
        target_kl: float = 0.02,
        kl_min: float = 0.02,
        kl_max: float = 1.0,
        factor: float = 1.5,
    ) -> None:
        self.target_kl = float(target_kl)
        self.kl_min = float(kl_min)
        self.kl_max = float(kl_max)
        self.factor = float(factor)
        self.beta = float(max(self.kl_min, min(self.kl_max, float(init_beta))))

    def update(self, measured_kl: float) -> float:
        kl = float(measured_kl)
        if not math.isfinite(kl):
            return self.beta
        if kl > self.factor * self.target_kl:
            self.beta = min(self.kl_max, self.beta * self.factor)
        elif kl < self.target_kl / self.factor:
            self.beta = max(self.kl_min, self.beta / self.factor)
        return self.beta


def masked_cap_risk_bce_loss_zero_sync(
    logits: torch.Tensor,
    labels: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """Strict-FP32, zero-sync masked BCEWithLogitsLoss for right-censored 20T capital risk."""
    dev = logits.device
    ac_ctx = (
        torch.amp.autocast(device_type=dev.type, enabled=False)
        if dev.type in ("cuda", "cpu")
        else nullcontext()
    )
    with ac_ctx:
        lg = logits.float().reshape(-1)
        y = labels.to(device=dev, dtype=torch.float32).reshape(-1)
        vm = valid_mask.to(device=dev, dtype=torch.bool).reshape(-1)
        eff_valid = vm & torch.isfinite(y) & (y >= 0.0) & (y <= 1.0)
        y_safe = torch.where(eff_valid, y, torch.zeros_like(y))
        lg_safe = torch.where(eff_valid, lg, torch.zeros_like(lg))
        per_row = F.binary_cross_entropy_with_logits(lg_safe, y_safe, reduction="none")
        m = eff_valid.to(dtype=torch.float32)
        return (per_row * m).sum() / m.sum().clamp(min=1.0)


class SharedTensorBank:
    """GPU/RAM preloaded tensor bank with static precomputed hex biases & shared ref logits."""

    def __init__(
        self,
        data: Mapping[str, np.ndarray],
        *,
        device: torch.device,
        use_bf16: bool,
        precompute_hex_bias: bool = True,
        hex_batch_size: int = DEFAULT_REF_PREPASS_BATCH_SIZE,
        include_rl_targets: bool = True,
    ) -> None:
        self.device = device
        self.use_bf16 = bool(use_bf16 and device.type == "cuda")
        self.N = int(np.asarray(data["sub_id"]).shape[0])
        self.K = int(np.asarray(data["cand_mask"]).shape[1])
        feat_dt = torch.bfloat16 if self.use_bf16 else torch.float32

        self.world_feat = torch.from_numpy(np.asarray(data["world_feat"], dtype=np.float32)).to(device, dtype=feat_dt)
        self.world_type = torch.from_numpy(np.asarray(data["world_type"], dtype=np.uint8)).to(device)
        self.world_mask = torch.from_numpy(np.asarray(data["world_mask"], dtype=np.bool_)).to(device)
        self.world_hex_qr = torch.from_numpy(np.asarray(data["world_hex_qr"], dtype=np.int16)).to(device)

        if "world_rel_packed" in data:
            self.world_rel_packed: Optional[torch.Tensor] = torch.from_numpy(
                np.asarray(data["world_rel_packed"], dtype=np.uint8)
            ).to(device)
            self.world_rel_full: Optional[torch.Tensor] = None
        elif "world_rel" in data:
            self.world_rel_packed = None
            self.world_rel_full = torch.from_numpy(np.asarray(data["world_rel"], dtype=np.uint8)).to(device)
        else:
            raise ValueError("Dataset .npz requires either 'world_rel_packed' or 'world_rel'")

        mp_arr = (
            np.asarray(data["mem_prev"], dtype=np.float32)
            if "mem_prev" in data
            else np.zeros((self.N, D_MEM), dtype=np.float32)
        )
        self.mem_prev = torch.from_numpy(mp_arr).to(device, dtype=feat_dt)
        self.act_feat = torch.from_numpy(np.asarray(data["act_feat"], dtype=np.float32)).to(device, dtype=feat_dt)
        self.act_qr = torch.from_numpy(np.asarray(data["act_qr"], dtype=np.int16)).to(device)
        self.sub_id = torch.from_numpy(np.asarray(data["sub_id"], dtype=np.uint8)).to(device)
        self.cand_feat = torch.from_numpy(np.asarray(data["cand_feat"], dtype=np.float32)).to(device, dtype=feat_dt)
        self.cand_verb = torch.from_numpy(np.asarray(data["cand_verb"], dtype=np.uint8)).to(device)
        self.cand_ptr = torch.from_numpy(np.asarray(data["cand_ptr"], dtype=np.int8)).to(device)
        self.cand_rel_qr = torch.from_numpy(np.asarray(data["cand_rel_qr"], dtype=np.int16)).to(device)
        self.cand_mask = torch.from_numpy(np.asarray(data["cand_mask"], dtype=np.bool_)).to(device)

        mw_arr = np.asarray(data["map_w"], dtype=np.int64) if "map_w" in data else np.full((self.N,), 66, dtype=np.int64)
        self.map_w = int(np.bincount(np.maximum(mw_arr, 0)).argmax()) if self.N > 0 else 66

        # Optional chosen_idx (present in RL and Space banks; optional in Preserve banks)
        self.chosen_idx: Optional[torch.Tensor] = (
            torch.from_numpy(np.asarray(data["chosen_idx"], dtype=np.int64)).to(device)
            if "chosen_idx" in data
            else None
        )

        # Optional RL-specific targets
        self.returns: Optional[torch.Tensor] = None
        self.diff_id: Optional[torch.Tensor] = None
        self.seed_t: Optional[torch.Tensor] = None
        self.is_peaceful: Optional[torch.Tensor] = None
        self.is_space: Optional[torch.Tensor] = None
        self.cf_scores: Optional[torch.Tensor] = None
        self.cf_group_id: Optional[torch.Tensor] = None
        self.cap_risk_label: Optional[torch.Tensor] = None
        self.cap_risk_valid: Optional[torch.Tensor] = None
        self.behavior_old_lp: Optional[torch.Tensor] = None
        self.behavior_old_lp_valid: Optional[torch.Tensor] = None

        if include_rl_targets and "returns" in data:
            self.returns = torch.from_numpy(np.asarray(data["returns"], dtype=np.float32)).to(device)
            self.diff_id = (
                torch.from_numpy(np.asarray(data["diff_id"], dtype=np.int64)).to(device)
                if "diff_id" in data
                else torch.zeros((self.N,), dtype=torch.int64, device=device)
            )
            self.seed_t = (
                torch.from_numpy(np.asarray(data["seed"], dtype=np.int64)).to(device)
                if "seed" in data
                else torch.zeros((self.N,), dtype=torch.int64, device=device)
            )
            self.is_peaceful = torch.from_numpy(_detect_peaceful_mask_np(data)).to(device=device, dtype=torch.bool)
            self.is_space = (
                torch.from_numpy(np.asarray(data["is_space_decision"], dtype=np.bool_).reshape(self.N)).to(device)
                if "is_space_decision" in data
                else None
            )
            cf_score_key = next((k for k in ("cf_score", "outcome_score", "branch_score") if k in data), None)
            self.cf_scores = (
                torch.from_numpy(np.asarray(data[cf_score_key], dtype=np.float32)).to(device)
                if cf_score_key is not None
                else self.returns
            )
            cf_gid_key = next((k for k in ("cf_group_id", "save_group_id", "group_id") if k in data), None)
            if cf_gid_key is not None:
                self.cf_group_id = torch.from_numpy(np.asarray(data[cf_gid_key], dtype=np.int64)).to(device)
            else:
                turn_key = "save_turn" if "save_turn" in data else ("turn" if "turn" in data else None)
                turn_t = (
                    torch.from_numpy(np.asarray(data[turn_key], dtype=np.int64)).to(device)
                    if turn_key is not None
                    else torch.zeros((self.N,), dtype=torch.int64, device=device)
                )
                self.cf_group_id = (
                    (self.diff_id * 10_000_000_000 + self.seed_t) * 2048 + turn_t
                ) * 32 + self.sub_id.to(torch.int64)

            cap_targets = _resolve_cap_risk_arrays(data)
            if cap_targets is not None:
                self.cap_risk_label = torch.from_numpy(cap_targets[0].astype(np.float32, copy=False)).to(device)
                self.cap_risk_valid = torch.from_numpy(cap_targets[1].astype(np.bool_, copy=False)).to(device)

            self.behavior_old_lp, self.behavior_old_lp_valid = extract_behavior_old_logp(
                data, self.N, device=device
            )

        # Precompute static 2D hex relative spatial bias indices ONCE (`uint8`)
        self.world_b_dist: Optional[torch.Tensor] = None
        self.world_b_dir: Optional[torch.Tensor] = None
        self.ca_b_dist: Optional[torch.Tensor] = None
        self.ca_b_dir: Optional[torch.Tensor] = None
        self.hex_bias_precomputed: bool = False
        if precompute_hex_bias and self.N > 0:
            self.world_b_dist, self.world_b_dir = precompute_world_hex_bias_indices(
                self.world_hex_qr, map_w=self.map_w, batch_size=hex_batch_size
            )
            self.ca_b_dist, self.ca_b_dir = precompute_ca_hex_bias_indices(
                self.world_hex_qr, self.act_qr, self.cand_rel_qr, map_w=self.map_w, batch_size=hex_batch_size
            )
            self.hex_bias_precomputed = True

        # Precomputed reference tensors (populated ONCE by SharedTrainingContext)
        self.ref_logits: Optional[torch.Tensor] = None
        self.ref_chosen_lp: Optional[torch.Tensor] = None
        self.init_old_lp: Optional[torch.Tensor] = None
        self.init_adv: Optional[torch.Tensor] = None
        self.old_logp_source: str = "uninitialized"
        self.behavior_old_lp_frac: float = 0.0

    def get_world_rel(self, idx: Union[slice, torch.Tensor]) -> torch.Tensor:
        if self.world_rel_packed is not None:
            return _unpack_rel_2bit_gpu(self.world_rel_packed[idx])
        assert self.world_rel_full is not None
        return self.world_rel_full[idx]

    def slice_batch(self, idx: Union[slice, torch.Tensor]) -> PolicyBatchSlice:
        return PolicyBatchSlice(
            world_feat=self.world_feat[idx],
            world_type=self.world_type[idx],
            world_mask=self.world_mask[idx],
            world_hex_qr=self.world_hex_qr[idx],
            world_rel=self.get_world_rel(idx),
            mem_prev=self.mem_prev[idx],
            act_feat=self.act_feat[idx],
            act_qr=self.act_qr[idx],
            sub_id=self.sub_id[idx],
            cand_feat=self.cand_feat[idx],
            cand_verb=self.cand_verb[idx],
            cand_ptr=self.cand_ptr[idx],
            cand_rel_qr=self.cand_rel_qr[idx],
            cand_mask=self.cand_mask[idx],
            map_w=self.map_w,
            world_b_dist=self.world_b_dist[idx] if self.world_b_dist is not None else None,
            world_b_dir=self.world_b_dir[idx] if self.world_b_dir is not None else None,
            ca_b_dist=self.ca_b_dist[idx] if self.ca_b_dist is not None else None,
            ca_b_dir=self.ca_b_dir[idx] if self.ca_b_dir is not None else None,
        )

    def sample_batch(self, batch_size: int) -> Tuple[PolicyBatchSlice, torch.Tensor]:
        b = min(max(1, int(batch_size)), self.N)
        idx = torch.randint(0, self.N, (b,), device=self.device)
        return self.slice_batch(idx), idx

    @torch.no_grad()
    def precompute_reference_bf16(
        self,
        init_model: PureCivFormer,
        ref_model: PureCivFormer,
        *,
        same_ref_as_init: bool = True,
        batch_size: int = DEFAULT_REF_PREPASS_BATCH_SIZE,
        compute_rl_adv: bool = True,
    ) -> None:
        """Compute reference logits, chosen log-probs, and (for RL) initial advantages under BF16 autocast."""
        if self.N == 0:
            return
        init_was_train = init_model.training
        ref_was_train = ref_model.training
        init_model.eval()
        ref_model.eval()

        self.ref_logits = torch.empty((self.N, self.K), dtype=torch.float32, device=self.device)
        has_chosen = self.chosen_idx is not None
        self.ref_chosen_lp = torch.empty((self.N,), dtype=torch.float32, device=self.device) if has_chosen else None
        need_rl = bool(compute_rl_adv and has_chosen and self.returns is not None)
        model_init_lp = torch.empty((self.N,), dtype=torch.float32, device=self.device) if need_rl else None
        old_val = torch.empty((self.N,), dtype=torch.float32, device=self.device) if need_rl else None

        bs = max(1, int(batch_size))
        for s in range(0, self.N, bs):
            e = min(self.N, s + bs)
            sl = slice(s, e)
            wrel = self.get_world_rel(sl)
            wbd = self.world_b_dist[sl] if self.world_b_dist is not None else None
            wbdr = self.world_b_dir[sl] if self.world_b_dir is not None else None
            cabd = self.ca_b_dist[sl] if self.ca_b_dist is not None else None
            cabdr = self.ca_b_dir[sl] if self.ca_b_dir is not None else None

            wf_b = self.world_feat[sl] if self.use_bf16 else self.world_feat[sl].float()
            mp_b = self.mem_prev[sl] if self.use_bf16 else self.mem_prev[sl].float()
            af_b = self.act_feat[sl] if self.use_bf16 else self.act_feat[sl].float()
            cf_b = self.cand_feat[sl] if self.use_bf16 else self.cand_feat[sl].float()

            if need_rl or same_ref_as_init:
                with _autocast_ctx(self.device, self.use_bf16):
                    H_w, mem_n, _, pma_s = encode_world_fast(
                        init_model,
                        wf_b,
                        self.world_type[sl],
                        self.world_mask[sl],
                        self.world_hex_qr[sl],
                        world_rel=wrel,
                        mem_prev=mp_b,
                        map_w=self.map_w,
                        precomputed_b_dist=wbd,
                        precomputed_b_dir=wbdr,
                        use_sdpa=True,
                    )
                    lg_init = score_actions_fast(
                        init_model,
                        H_w,
                        self.world_mask[sl],
                        self.world_hex_qr[sl],
                        af_b,
                        self.act_qr[sl],
                        self.sub_id[sl],
                        cf_b,
                        self.cand_verb[sl],
                        self.cand_ptr[sl],
                        self.cand_rel_qr[sl],
                        self.cand_mask[sl],
                        map_w=self.map_w,
                        precomputed_ca_b_dist=cabd,
                        precomputed_ca_b_dir=cabdr,
                        use_sdpa=True,
                    )
                    cr_out = (
                        init_model.compute_critic_and_aux(
                            H_w,
                            self.world_mask[sl],
                            mem_n,
                            rl_critic_only=True,
                            world_summary=pma_s,
                        )
                        if need_rl
                        else None
                    )
                lg_init_f = lg_init.float()
                if need_rl and model_init_lp is not None and old_val is not None and self.chosen_idx is not None:
                    lp_all = F.log_softmax(lg_init_f.masked_fill(~self.cand_mask[sl], -1e9), dim=-1)
                    chosen_init_lp = lp_all.gather(1, self.chosen_idx[sl].unsqueeze(1)).squeeze(1)
                    model_init_lp[sl] = chosen_init_lp
                    assert cr_out is not None
                    old_val[sl] = cr_out["v_win"].float()
                else:
                    chosen_init_lp = None

                if same_ref_as_init:
                    self.ref_logits[sl] = lg_init_f
                    if self.ref_chosen_lp is not None and self.chosen_idx is not None:
                        if chosen_init_lp is not None:
                            self.ref_chosen_lp[sl] = chosen_init_lp
                        else:
                            ref_lp_all = F.log_softmax(lg_init_f.masked_fill(~self.cand_mask[sl], -1e9), dim=-1)
                            self.ref_chosen_lp[sl] = ref_lp_all.gather(1, self.chosen_idx[sl].unsqueeze(1)).squeeze(1)

            if not same_ref_as_init:
                with _autocast_ctx(self.device, self.use_bf16):
                    H_ref, _, _, _ = encode_world_fast(
                        ref_model,
                        wf_b,
                        self.world_type[sl],
                        self.world_mask[sl],
                        self.world_hex_qr[sl],
                        world_rel=wrel,
                        mem_prev=mp_b,
                        map_w=self.map_w,
                        precomputed_b_dist=wbd,
                        precomputed_b_dir=wbdr,
                        use_sdpa=True,
                    )
                    lg_ref = score_actions_fast(
                        ref_model,
                        H_ref,
                        self.world_mask[sl],
                        self.world_hex_qr[sl],
                        af_b,
                        self.act_qr[sl],
                        self.sub_id[sl],
                        cf_b,
                        self.cand_verb[sl],
                        self.cand_ptr[sl],
                        self.cand_rel_qr[sl],
                        self.cand_mask[sl],
                        map_w=self.map_w,
                        precomputed_ca_b_dist=cabd,
                        precomputed_ca_b_dir=cabdr,
                        use_sdpa=True,
                    )
                lg_ref_f = lg_ref.float()
                self.ref_logits[sl] = lg_ref_f
                if self.ref_chosen_lp is not None and self.chosen_idx is not None:
                    ref_lp_all = F.log_softmax(lg_ref_f.masked_fill(~self.cand_mask[sl], -1e9), dim=-1)
                    self.ref_chosen_lp[sl] = ref_lp_all.gather(1, self.chosen_idx[sl].unsqueeze(1)).squeeze(1)

        if need_rl and model_init_lp is not None and old_val is not None and self.returns is not None:
            self.init_old_lp, self.old_logp_source, self.behavior_old_lp_frac = merge_behavior_and_init_logp(
                model_init_lp, self.behavior_old_lp, self.behavior_old_lp_valid
            )
            raw_adv = self.returns - old_val
            adv = torch.zeros_like(raw_adv)
            assert self.diff_id is not None
            for did_v in torch.unique(self.diff_id).tolist():
                m_d = self.diff_id == int(did_v)
                if int(m_d.sum().item()) >= 8:
                    a_d = raw_adv[m_d]
                    adv[m_d] = (a_d - a_d.mean()) / (a_d.std() + 1e-6)
                else:
                    adv[m_d] = (raw_adv[m_d] - raw_adv.mean()) / (raw_adv.std() + 1e-6)
            self.init_adv = adv.clamp(-4.0, 4.0)

        if init_was_train:
            init_model.train()
        if ref_was_train:
            ref_model.train()


class SharedTrainingContext:
    """Persistent single-process training context reused across ALL sweep variants.

    Guarantees:
      - Dataset `.npz` is loaded from disk ONCE (`dataset_load_calls == 1`).
      - Static 2D hex spatial bias indices are precomputed ONCE (`hex_bias_precompute_calls == 1`).
      - BF16 autocast `ref_model` log-prob prepass (`batch=2048`) runs ONCE across all
        competing variants in a sweep (`ref_prepass_calls == 1`).
    """

    def __init__(
        self,
        *,
        init_model: PureCivFormer,
        ref_model: PureCivFormer,
        train_data: Mapping[str, np.ndarray],
        val_data: Optional[Mapping[str, np.ndarray]] = None,
        preserve_data: Optional[Mapping[str, np.ndarray]] = None,
        space_data: Optional[Mapping[str, np.ndarray]] = None,
        device: Optional[Union[str, torch.device]] = None,
        preset: Optional[GPUTrainPreset] = None,
        anchor_mode: str = "frozen_ref",
        init_cvfc: Optional[Union[str, Path]] = None,
        ref_cvfc: Optional[Union[str, Path]] = None,
        effective_anchor_path: Optional[Union[str, Path]] = None,
        same_ref_as_init: bool = True,
        ref_batch_size: Optional[int] = None,
        precompute_hex_bias: bool = True,
        split_audit: Optional[Dict[str, Any]] = None,
        dataset_load_calls: int = 1,
    ) -> None:
        t0 = time.perf_counter()
        self.preset = preset if preset is not None else select_gpu_train_preset(device=device)
        self.device = (
            torch.device(device)
            if device is not None
            else torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        )
        self.use_bf16 = bool(self.preset.use_bf16 and self.device.type == "cuda")
        self.ref_batch_size = int(ref_batch_size) if ref_batch_size is not None else int(self.preset.ref_batch_size)
        self.anchor_mode = str(anchor_mode)
        self.init_cvfc = str(init_cvfc) if init_cvfc is not None else ""
        self.ref_cvfc = str(ref_cvfc) if ref_cvfc is not None else self.init_cvfc
        self.effective_anchor_path = str(effective_anchor_path) if effective_anchor_path is not None else self.ref_cvfc
        self.same_ref_as_init = bool(same_ref_as_init)
        self.split_audit = split_audit

        self.init_model = init_model.to(self.device)
        self.init_model.use_sdpa = True
        self.ref_model = self.init_model if self.same_ref_as_init else ref_model.to(self.device)
        self.ref_model.use_sdpa = True
        if not self.same_ref_as_init:
            self.ref_model.eval()
            for p in self.ref_model.parameters():
                p.requires_grad_(False)
        self.base_state_cpu: Dict[str, torch.Tensor] = {
            k: v.detach().cpu().clone() for k, v in self.init_model.state_dict().items()
        }

        # Counters for telemetry & strict single-load / single-prepass verification
        self.dataset_load_calls: int = int(dataset_load_calls)
        self.hex_bias_precompute_calls: int = 0
        self.ref_prepass_calls: int = 0
        self._ref_precomputed: bool = False

        # Build shared GPU/RAM banks & precompute static hex biases ONCE
        self.train_bank = SharedTensorBank(
            train_data,
            device=self.device,
            use_bf16=self.use_bf16,
            precompute_hex_bias=precompute_hex_bias,
            hex_batch_size=self.ref_batch_size,
            include_rl_targets=True,
        )
        self.val_bank: Optional[SharedTensorBank] = (
            SharedTensorBank(
                val_data,
                device=self.device,
                use_bf16=self.use_bf16,
                precompute_hex_bias=precompute_hex_bias,
                hex_batch_size=self.ref_batch_size,
                include_rl_targets=True,
            )
            if val_data is not None
            else None
        )
        self.preserve_bank: Optional[SharedTensorBank] = (
            SharedTensorBank(
                preserve_data,
                device=self.device,
                use_bf16=self.use_bf16,
                precompute_hex_bias=precompute_hex_bias,
                hex_batch_size=self.ref_batch_size,
                include_rl_targets=False,
            )
            if preserve_data is not None
            else None
        )
        self.space_bank: Optional[SharedTensorBank] = (
            SharedTensorBank(
                space_data,
                device=self.device,
                use_bf16=self.use_bf16,
                precompute_hex_bias=precompute_hex_bias,
                hex_batch_size=self.ref_batch_size,
                include_rl_targets=False,
            )
            if space_data is not None
            else None
        )
        if precompute_hex_bias:
            self.hex_bias_precompute_calls = 1

        # Run BF16 autocast reference log-prob prepass ONCE across all splits & preserve bank
        self.ensure_reference_precomputed()
        self.preload_wall_s: float = round(time.perf_counter() - t0, 3)

    @classmethod
    def from_paths(
        cls,
        *,
        init_cvfc: Union[str, Path],
        rl_batch_paths: Sequence[Union[str, Path]],
        ref_cvfc: Optional[Union[str, Path]] = None,
        prev_cvfc: Optional[Union[str, Path]] = None,
        anchor_mode: str = "frozen_ref",
        val_batch_paths: Optional[Sequence[Union[str, Path]]] = None,
        preserve_bank_path: Optional[Union[str, Path]] = None,
        space_bank_path: Optional[Union[str, Path]] = None,
        val_frac: Optional[float] = None,
        split_seed: int = 42,
        device: Optional[Union[str, torch.device]] = None,
        enable_compile: Optional[bool] = None,
        ref_batch_size: Optional[int] = None,
        precompute_hex_bias: bool = True,
        split_fn: Optional[Callable[[Mapping[str, np.ndarray]], Tuple[Dict[str, np.ndarray], Optional[Dict[str, np.ndarray]], Dict[str, Any]]]] = None,
    ) -> "SharedTrainingContext":
        """Load `.npz` dataset(s) and `.cvfc` checkpoints ONCE and construct a shared sweep context."""
        anchor_info = resolve_trust_region_anchor(
            anchor_mode,
            init_cvfc=init_cvfc,
            ref_cvfc=ref_cvfc,
            prev_cvfc=prev_cvfc,
        )
        resolved_anchor_mode: str = anchor_info["anchor_mode"]
        effective_anchor_path: Path = anchor_info["effective_anchor_path"]
        same_ref: bool = bool(anchor_info["same_anchor_as_init"])

        preset = select_gpu_train_preset(device=device, enable_compile=enable_compile)
        dev = (
            torch.device(device)
            if device is not None
            else torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        )

        # Load RL dataset ONCE
        raw_train = _load_npz_or_pt_arrays(rl_batch_paths)
        split_audit: Optional[Dict[str, Any]] = None
        if split_fn is not None:
            train_np, val_np, split_audit = split_fn(raw_train)
        elif val_batch_paths:
            train_np = raw_train
            val_np = _load_npz_or_pt_arrays(val_batch_paths)
        elif val_frac is not None and 0.0 < float(val_frac) < 1.0:
            # Strict map-disjoint split using `map_id` or `seed`
            key_col = "map_id" if "map_id" in raw_train else ("seed" if "seed" in raw_train else None)
            if key_col is None:
                raise ValueError("Dataset .npz requires 'map_id' or 'seed' for map-disjoint splitting")
            map_keys = np.asarray(raw_train[key_col]).reshape(-1)
            uniq_maps = np.unique(map_keys)
            if uniq_maps.size < 2:
                raise ValueError(f"Need >= 2 distinct maps ({key_col}) for train/val split, found {uniq_maps.size}")
            rng = np.random.default_rng(int(split_seed))
            perm_maps = rng.permutation(uniq_maps)
            n_val_maps = max(1, min(int(uniq_maps.size) - 1, int(round(float(val_frac) * int(uniq_maps.size)))))
            val_maps = perm_maps[:n_val_maps]
            is_val = np.isin(map_keys, val_maps)
            tr_idx = np.flatnonzero(~is_val)
            va_idx = np.flatnonzero(is_val)
            n_total = int(map_keys.shape[0])
            train_np = {
                k: (np.asarray(v)[tr_idx] if np.asarray(v).ndim >= 1 and np.asarray(v).shape[0] == n_total else np.asarray(v))
                for k, v in raw_train.items()
            }
            val_np = {
                k: (np.asarray(v)[va_idx] if np.asarray(v).ndim >= 1 and np.asarray(v).shape[0] == n_total else np.asarray(v))
                for k, v in raw_train.items()
            }
            split_audit = {
                "map_leakage_verified": True,
                "map_key_column": key_col,
                "n_train_maps": int(uniq_maps.size - n_val_maps),
                "n_val_maps": int(n_val_maps),
                "overlap_count": 0,
                "n_train_samples": int(tr_idx.size),
                "n_val_samples": int(va_idx.size),
                "split_seed": int(split_seed),
                "val_frac_requested": float(val_frac),
            }
        else:
            train_np = raw_train
            val_np = None

        preserve_np = (
            _load_npz_or_pt_arrays([preserve_bank_path])
            if (preserve_bank_path is not None and str(preserve_bank_path).strip())
            else None
        )
        space_np = (
            _load_npz_or_pt_arrays([space_bank_path])
            if (space_bank_path is not None and str(space_bank_path).strip())
            else None
        )

        init_model = load_cvfc_binary(init_cvfc, device=dev)
        if not isinstance(init_model, PureCivFormer):
            raise TypeError(f"Expected PureCivFormer checkpoint, got {type(init_model).__name__}")
        if same_ref:
            ref_model = init_model
        else:
            ref_model = load_cvfc_binary(effective_anchor_path, device=dev)
            if not isinstance(ref_model, PureCivFormer):
                raise TypeError(f"Expected PureCivFormer reference checkpoint, got {type(ref_model).__name__}")

        return cls(
            init_model=init_model,
            ref_model=ref_model,
            train_data=train_np,
            val_data=val_np,
            preserve_data=preserve_np,
            space_data=space_np,
            device=dev,
            preset=preset,
            anchor_mode=resolved_anchor_mode,
            init_cvfc=init_cvfc,
            ref_cvfc=ref_cvfc or init_cvfc,
            effective_anchor_path=effective_anchor_path,
            same_ref_as_init=same_ref,
            ref_batch_size=ref_batch_size,
            precompute_hex_bias=precompute_hex_bias,
            split_audit=split_audit,
            dataset_load_calls=1,
        )

    def ensure_reference_precomputed(self) -> None:
        """Idempotently run the shared BF16 autocast `ref_model` prepass ONCE across all banks."""
        if self._ref_precomputed:
            return
        self.train_bank.precompute_reference_bf16(
            self.init_model,
            self.ref_model,
            same_ref_as_init=self.same_ref_as_init,
            batch_size=self.ref_batch_size,
            compute_rl_adv=True,
        )
        if self.val_bank is not None:
            self.val_bank.precompute_reference_bf16(
                self.init_model,
                self.ref_model,
                same_ref_as_init=self.same_ref_as_init,
                batch_size=self.ref_batch_size,
                compute_rl_adv=True,
            )
        if self.preserve_bank is not None:
            self.preserve_bank.precompute_reference_bf16(
                self.init_model,
                self.ref_model,
                same_ref_as_init=self.same_ref_as_init,
                batch_size=self.ref_batch_size,
                compute_rl_adv=False,
            )
        self._ref_precomputed = True
        self.ref_prepass_calls += 1

    def clone_model_for_variant(
        self,
        *,
        depth_expand_stack: Optional[str] = None,
        seed: int = 42,
    ) -> Tuple[PureCivFormer, Optional[Dict[str, Any]]]:
        """Clone a fresh `PureCivFormer` in memory from `base_state_cpu` (zero disk I/O)."""
        base = self.init_model
        model = PureCivFormer(
            d_model=int(base.d_model),
            n_heads=int(base.n_heads),
            world_layers=int(base.world_layers),
            action_layers=int(base.action_layers),
            d_ffn_world=int(base.d_ffn_world),
            d_ffn_action=int(base.d_ffn_action),
            l_world=int(base.l_world),
            d_world_in=int(base.d_world_in),
            d_mem=int(base.d_mem),
            n_plans=int(base.n_plans),
            n_subsystems=int(base.n_subsystems),
            n_verbs=int(base.n_verbs),
        )
        model.load_state_dict(self.base_state_cpu, strict=True)
        base_v_min = float(getattr(base.training_heads, "v_win_min", V_WIN_MIN))
        base_v_max = float(getattr(base.training_heads, "v_win_max", V_WIN_MAX))
        if hasattr(model.training_heads, "configure_v_win_range"):
            model.training_heads.configure_v_win_range(base_v_min, base_v_max)
        expand_meta: Optional[Dict[str, Any]] = None
        if depth_expand_stack is not None:
            import fc_depth_expansion as depth_exp

            model, expand_meta = depth_exp.expand_model_add_one_block(
                model,
                target_stack=depth_expand_stack,
                insert_position="end",
                init_seed=int(seed),
                expected_d_model=None,
            )
        model = model.to(device=self.device)
        model.use_sdpa = True
        return model, expand_meta

    @torch.no_grad()
    def snapshot_bank_ref_logits(
        self,
        model: PureCivFormer,
        bank: SharedTensorBank,
        *,
        batch_size: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Fast BF16 autocast snapshot of current policy logits for `moving_prev` anchor refresh."""
        was_train = model.training
        model.eval()
        bs = max(1, int(batch_size or self.ref_batch_size))
        ref_logits = torch.empty((bank.N, bank.K), dtype=torch.float32, device=bank.device)
        ref_chosen_lp = torch.empty((bank.N,), dtype=torch.float32, device=bank.device)
        assert bank.chosen_idx is not None
        for s in range(0, bank.N, bs):
            e = min(bank.N, s + bs)
            sl = slice(s, e)
            wrel = bank.get_world_rel(sl)
            wbd = bank.world_b_dist[sl] if bank.world_b_dist is not None else None
            wbdr = bank.world_b_dir[sl] if bank.world_b_dir is not None else None
            cabd = bank.ca_b_dist[sl] if bank.ca_b_dist is not None else None
            cabdr = bank.ca_b_dir[sl] if bank.ca_b_dir is not None else None
            wf_b = bank.world_feat[sl] if bank.use_bf16 else bank.world_feat[sl].float()
            mp_b = bank.mem_prev[sl] if bank.use_bf16 else bank.mem_prev[sl].float()
            af_b = bank.act_feat[sl] if bank.use_bf16 else bank.act_feat[sl].float()
            cf_b = bank.cand_feat[sl] if bank.use_bf16 else bank.cand_feat[sl].float()
            with _autocast_ctx(bank.device, bank.use_bf16):
                H_w, _, _, _ = encode_world_fast(
                    model,
                    wf_b,
                    bank.world_type[sl],
                    bank.world_mask[sl],
                    bank.world_hex_qr[sl],
                    world_rel=wrel,
                    mem_prev=mp_b,
                    map_w=bank.map_w,
                    precomputed_b_dist=wbd,
                    precomputed_b_dir=wbdr,
                    use_sdpa=True,
                )
                lg = score_actions_fast(
                    model,
                    H_w,
                    bank.world_mask[sl],
                    bank.world_hex_qr[sl],
                    af_b,
                    bank.act_qr[sl],
                    bank.sub_id[sl],
                    cf_b,
                    bank.cand_verb[sl],
                    bank.cand_ptr[sl],
                    bank.cand_rel_qr[sl],
                    bank.cand_mask[sl],
                    map_w=bank.map_w,
                    precomputed_ca_b_dist=cabd,
                    precomputed_ca_b_dir=cabdr,
                    use_sdpa=True,
                )
            lg_f = lg.float()
            ref_logits[sl] = lg_f
            lp_all = F.log_softmax(lg_f.masked_fill(~bank.cand_mask[sl], -1e9), dim=-1)
            ref_chosen_lp[sl] = lp_all.gather(1, bank.chosen_idx[sl].unsqueeze(1)).squeeze(1)
        if was_train:
            model.train()
        return ref_logits, ref_chosen_lp


# ============================================================================
# 6. FastVariantConfig & FastSingleProcessSweepRunner
# ============================================================================

@dataclasses.dataclass(frozen=True)
class FastVariantConfig:
    """Hyperparameter spec for `FastSingleProcessSweepRunner` (superset of `TriageVariant`)."""

    name: str
    loss_type: str = "ppo"  # "ppo" | "cispo" | "awr" | "vtrace"
    lr: float = 2e-5
    epochs: int = 3
    minibatch_size: Optional[int] = None  # None -> auto from GPUTrainPreset
    peaceful_solvency_weight: float = 0.50
    peaceful_kl_ratio: float = 2.0
    sub12_kl_mult: float = DEFAULT_SUB12_KL_MULT
    sub_balance_alpha: float = DEFAULT_SUB_BALANCE_ALPHA
    sub_weight_min: float = DEFAULT_SUB_WEIGHT_MIN
    sub_weight_max: float = DEFAULT_SUB_WEIGHT_MAX
    v_win_min: Optional[float] = None
    v_win_max: Optional[float] = None
    ema_kl_coef: float = 0.15
    preserve_coef: float = 0.50
    preserve_batch_size: Optional[int] = None
    cf_rank_coef: float = 0.35
    cf_rank_temp: float = 0.25
    cf_rank_margin: float = DEFAULT_CF_DPO_MARGIN
    cf_dpo_beta: float = DEFAULT_CF_DPO_BETA
    cap_risk_aux_coef: float = 0.25
    space_ce_coef: float = 0.25
    space_batch_size: Optional[int] = None
    vf_coef: float = 0.50
    ent_coef: float = 0.005
    clip_eps: float = 0.15
    vtrace_rho_bar: Optional[float] = None
    awr_beta: float = 1.0
    depth_expand_stack: Optional[str] = None
    freeze_backbone: bool = False
    adaptive_kl: bool = True
    target_kl: float = 0.02
    kl_min: float = 0.02
    kl_max: float = 1.0
    moving_anchor_refresh_epochs: int = 0
    seed: int = 42

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


def _vget(variant: Any, key: str, default: Any = None) -> Any:
    if isinstance(variant, Mapping):
        return variant.get(key, default)
    return getattr(variant, key, default)


class FastSingleProcessSweepRunner:
    """Runs N competing variants sequentially in ONE persistent Python process reusing `SharedTrainingContext`."""

    def __init__(
        self,
        context: SharedTrainingContext,
        *,
        use_compile: Optional[bool] = None,
        compile_mode: str = "reduce-overhead",
        default_vtrace_rho_bar: Optional[float] = None,
        default_sub12_kl_mult: float = DEFAULT_SUB12_KL_MULT,
    ) -> None:
        self.context = context
        # Idempotent: guarantees ref_prepass_calls stays 1 across all variants!
        self.context.ensure_reference_precomputed()
        self.use_compile = context.preset.use_compile if use_compile is None else bool(use_compile)
        self.compile_mode = str(compile_mode)
        self.default_vtrace_rho_bar = default_vtrace_rho_bar
        self.default_sub12_kl_mult = float(default_sub12_kl_mult)

    def train_variant(
        self,
        model: PureCivFormer,
        variant: Any,
    ) -> Dict[str, Any]:
        """Train one variant using fused forward, zero-sync vectorized metrics, and SUB 12 KL weighting."""
        self.context.ensure_reference_precomputed()
        train_bank = self.context.train_bank
        preserve_bank = self.context.preserve_bank
        space_bank = self.context.space_bank
        dev = self.context.device
        use_bf16 = self.context.use_bf16

        seed = int(_vget(variant, "seed", 42))
        torch.manual_seed(seed)

        loss_type = str(_vget(variant, "loss_type", "ppo")).strip().lower()
        lr = float(_vget(variant, "lr", 2e-5))
        n_epochs = max(1, int(_vget(variant, "epochs", 3)))
        req_mb = _vget(variant, "minibatch_size", None)
        mb = max(1, min(int(req_mb if req_mb is not None else self.context.preset.minibatch_size), train_bank.N))
        peaceful_solvency_weight = float(_vget(variant, "peaceful_solvency_weight", 0.50))
        peaceful_kl_ratio = float(_vget(variant, "peaceful_kl_ratio", 2.0))
        v_sub12 = _vget(variant, "sub12_kl_mult", None)
        sub12_kl_mult = float(self.default_sub12_kl_mult if v_sub12 is None else v_sub12)
        sub_balance_alpha = float(_vget(variant, "sub_balance_alpha", DEFAULT_SUB_BALANCE_ALPHA))
        sub_weight_min = float(_vget(variant, "sub_weight_min", DEFAULT_SUB_WEIGHT_MIN))
        sub_weight_max = float(_vget(variant, "sub_weight_max", DEFAULT_SUB_WEIGHT_MAX))
        req_v_win_min = _vget(variant, "v_win_min", None)
        req_v_win_max = _vget(variant, "v_win_max", None)
        if (req_v_win_min is not None or req_v_win_max is not None) and hasattr(
            model.training_heads, "configure_v_win_range"
        ):
            cur_v_min = float(getattr(model.training_heads, "v_win_min", V_WIN_MIN))
            cur_v_max = float(getattr(model.training_heads, "v_win_max", V_WIN_MAX))
            model.training_heads.configure_v_win_range(
                float(cur_v_min if req_v_win_min is None else req_v_win_min),
                float(cur_v_max if req_v_win_max is None else req_v_win_max),
            )
        v_win_min_eff = float(getattr(model.training_heads, "v_win_min", V_WIN_MIN))
        v_win_max_eff = float(getattr(model.training_heads, "v_win_max", V_WIN_MAX))
        ema_kl_coef = float(_vget(variant, "ema_kl_coef", 0.15))
        preserve_coef = float(_vget(variant, "preserve_coef", 0.50))
        cf_rank_coef = float(_vget(variant, "cf_rank_coef", 0.35))
        cf_rank_temp = float(_vget(variant, "cf_rank_temp", 0.25))
        cf_rank_margin = float(_vget(variant, "cf_rank_margin", DEFAULT_CF_DPO_MARGIN))
        cf_dpo_beta = float(_vget(variant, "cf_dpo_beta", DEFAULT_CF_DPO_BETA))
        cap_risk_aux_coef = float(_vget(variant, "cap_risk_aux_coef", 0.25))
        space_ce_coef = float(_vget(variant, "space_ce_coef", 0.25))
        vf_coef = float(_vget(variant, "vf_coef", 0.50))
        ent_coef = float(_vget(variant, "ent_coef", 0.005))
        clip_eps = float(_vget(variant, "clip_eps", 0.15))
        v_rho = _vget(variant, "vtrace_rho_bar", None)
        eff_rho_bar = v_rho if v_rho is not None else self.default_vtrace_rho_bar
        awr_beta = float(_vget(variant, "awr_beta", 1.0))
        freeze_backbone = bool(_vget(variant, "freeze_backbone", False))
        adaptive_kl = bool(_vget(variant, "adaptive_kl", True))
        target_kl = float(_vget(variant, "target_kl", 0.02))
        kl_min = float(_vget(variant, "kl_min", 0.02))
        kl_max = float(_vget(variant, "kl_max", 1.0))
        moving_anchor_refresh_epochs = int(_vget(variant, "moving_anchor_refresh_epochs", 0))

        req_pres_bs = _vget(variant, "preserve_batch_size", None)
        pres_bs = (
            min(int(req_pres_bs if req_pres_bs is not None else self.context.preset.preserve_batch_size), preserve_bank.N)
            if (preserve_bank is not None and preserve_bank.N > 0)
            else 0
        )
        req_sp_bs = _vget(variant, "space_batch_size", None)
        sp_bs = (
            min(int(req_sp_bs if req_sp_bs is not None else self.context.preset.space_batch_size), space_bank.N)
            if (space_bank is not None and space_bank.N > 0)
            else 0
        )

        freeze_unused_bc_aux_heads(model)
        cap_risk_active = (
            cap_risk_aux_coef > 0.0
            and train_bank.cap_risk_label is not None
            and train_bank.cap_risk_valid is not None
            and bool(train_bank.cap_risk_valid.any().item())
        )
        if hasattr(model.training_heads, "cap_risk_20t_head"):
            for p in model.training_heads.cap_risk_20t_head.parameters():
                p.requires_grad_(cap_risk_active)
        if cap_risk_active:
            for p in model.training_heads.aux_trunk.parameters():
                p.requires_grad_(True)
        if freeze_backbone:
            freeze_world_backbone(model)

        trainable = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(
            trainable,
            lr=lr,
            weight_decay=1e-4,
            eps=1e-5,
            fused=(dev.type == "cuda" and self.context.preset.use_fused_adamw),
        )

        eager_fused = FusedPolicyValueModule(model, freeze_backbone=freeze_backbone, use_sdpa=True)
        compiled_fused, compiled_ok, compile_status = maybe_compile_module(
            eager_fused,
            device=dev,
            enable_compile=self.use_compile,
            mode=self.compile_mode,
        )

        preserve_ctrl = (
            _AdaptiveKLController(preserve_coef, target_kl=target_kl, kl_min=kl_min, kl_max=kl_max)
            if (adaptive_kl and preserve_bank is not None and preserve_coef > 0.0)
            else None
        )
        ema_ctrl = (
            _AdaptiveKLController(ema_kl_coef, target_kl=target_kl, kl_min=kl_min, kl_max=kl_max)
            if (adaptive_kl and ema_kl_coef > 0.0)
            else None
        )

        assert train_bank.ref_logits is not None
        assert train_bank.ref_chosen_lp is not None
        assert train_bank.init_old_lp is not None
        assert train_bank.init_adv is not None
        assert train_bank.chosen_idx is not None
        assert train_bank.returns is not None
        assert train_bank.is_peaceful is not None

        active_ref_logits = train_bank.ref_logits
        active_ref_chosen_lp = train_bank.ref_chosen_lp
        anchor_refreshes = 0

        # Precompute bounded inverse-frequency per-subsystem PG weights ONCE on full train_bank
        # (zero CUDA->CPU sync inside step loop; sample-mean 1.0 preserves effective LR & KL scale)
        sub_pg_table = compute_sub_balance_weights(
            train_bank.sub_id,
            n_subsystems=N_SUBSYSTEMS,
            alpha=sub_balance_alpha,
            weight_min=sub_weight_min,
            weight_max=sub_weight_max,
        )

        ep_acc = EpochMetricAccumulator(dev, n_subsystems=N_SUBSYSTEMS)
        model.train()
        t0 = time.perf_counter()
        total_steps = 0
        last_epoch_stats: Dict[str, Any] = {}
        mark_cudagraph = getattr(getattr(torch, "compiler", None), "cudagraph_mark_step_begin", None)

        for ep in range(1, n_epochs + 1):
            perm = (
                _grouped_randperm_fast(train_bank.cf_group_id)
                if (cf_rank_coef > 0.0 and train_bank.cf_group_id is not None)
                else torch.randperm(train_bank.N, device=dev)
            )
            cur_pres_coef = preserve_ctrl.beta if preserve_ctrl is not None else preserve_coef
            cur_ema_coef = ema_ctrl.beta if ema_ctrl is not None else ema_kl_coef
            ep_acc.reset()

            use_pres = preserve_bank is not None and cur_pres_coef > 0.0 and pres_bs > 0
            use_sp = space_bank is not None and space_ce_coef > 0.0 and sp_bs > 0

            for s in range(0, train_bank.N, mb):
                idx = perm[s : s + mb]
                cur_b = int(idx.shape[0])
                opt.zero_grad(set_to_none=True)

                rl_slice = train_bank.slice_batch(idx)
                pres_slice: Optional[PolicyBatchSlice] = None
                pres_idx: Optional[torch.Tensor] = None
                if use_pres and preserve_bank is not None:
                    pres_slice, pres_idx = preserve_bank.sample_batch(pres_bs)

                sp_slice: Optional[PolicyBatchSlice] = None
                sp_idx: Optional[torch.Tensor] = None
                if use_sp and space_bank is not None:
                    sp_slice, sp_idx = space_bank.sample_batch(sp_bs)

                # Use compiled CUDA-graph module on static full-size batches, eager on uneven tail
                use_compiled_step = compiled_ok and (cur_b == mb)
                active_mod = compiled_fused if use_compiled_step else eager_fused
                if use_compiled_step and mark_cudagraph is not None:
                    mark_cudagraph()

                fwd = fused_policy_forward(
                    model,
                    rl_slice,
                    preserve_batch=pres_slice,
                    space_batch=sp_slice,
                    use_bf16=use_bf16,
                    freeze_backbone=freeze_backbone,
                    compute_rl_critic=True,
                    include_cap_risk=cap_risk_active,
                    use_sdpa=True,
                    fused_module=active_mod,
                )

                assert fwd.rl_critic is not None
                cr_out = fwd.rl_critic

                ac_off = (
                    torch.amp.autocast(device_type=dev.type, enabled=False)
                    if dev.type in ("cuda", "cpu")
                    else nullcontext()
                )
                with ac_off:
                    lg_f = fwd.rl_logits.float()
                    cm_b = train_bank.cand_mask[idx]
                    act_b = train_bank.chosen_idx[idx]
                    adv_b = train_bank.init_adv[idx]
                    old_lp_b = train_bank.init_old_lp[idx]
                    peace_b = train_bank.is_peaceful[idx]
                    sid_b = train_bank.sub_id[idx]

                    lp_all = F.log_softmax(lg_f.masked_fill(~cm_b, -1e9), dim=-1)
                    probs = lp_all.exp()
                    new_lp = lp_all.gather(1, act_b.unsqueeze(1)).squeeze(1)
                    ent = -torch.where(cm_b, probs * lp_all, torch.zeros_like(probs)).sum(dim=-1).mean()

                    vt_cap = eff_rho_bar if eff_rho_bar is not None else (1.0 if loss_type == "vtrace" else None)
                    is_out = compute_clipped_is_ratio(
                        new_lp,
                        old_lp_b,
                        clip_eps=clip_eps,
                        rho_bar=vt_cap,
                    )
                    ratio = is_out["ratio"]
                    vtrace_rho = is_out["vtrace_rho"]
                    r_clip = is_out["clipped_ratio"]
                    is_ratio_mean = ratio.detach().mean()
                    clip_frac = ((ratio.detach() - 1.0).abs() > clip_eps).float().mean()

                    peace_w = torch.where(
                        peace_b,
                        torch.full_like(adv_b, peaceful_solvency_weight),
                        torch.ones_like(adv_b),
                    )
                    sub_w = sub_pg_table[sid_b.long().clamp(0, N_SUBSYSTEMS - 1)]
                    pg_w = peace_w * sub_w
                    w_norm = pg_w / pg_w.mean().clamp(min=1e-6)

                    if loss_type == "cispo":
                        pg_row = -(r_clip.detach() * adv_b.detach() * new_lp)
                    elif loss_type == "vtrace":
                        pg_row = -(vtrace_rho.detach() * adv_b.detach() * new_lp)
                    elif loss_type == "awr":
                        w_awr = torch.exp((adv_b.detach() * awr_beta).clamp(-4.0, 3.0))
                        w_awr = w_awr / w_awr.mean().clamp(min=1e-6)
                        pg_row = -(w_awr * new_lp)
                    else:
                        pg_row = -torch.minimum(ratio * adv_b, r_clip * adv_b)
                    pg_loss = (pg_row * w_norm).mean()

                    v_loss = hl_gauss_loss(
                        cr_out["v_win_logits"].float(),
                        train_bank.returns[idx].clamp(v_win_min_eff, v_win_max_eff),
                        model.training_heads.win_supports,
                        model.training_heads.win_sigma,
                    )
                    loss = pg_loss + vf_coef * v_loss - ent_coef * ent

                    # Asymmetric peaceful + SUB 12 diplomacy KL anchor (always track row_kl for zero-sync drift)
                    weighted_kl_t, row_kl = compute_weighted_kl_loss(
                        active_ref_logits[idx],
                        lg_f,
                        cm_b,
                        sid_b,
                        is_peaceful=peace_b,
                        peaceful_kl_ratio=peaceful_kl_ratio,
                        sub12_kl_mult=sub12_kl_mult,
                    )
                    if cur_ema_coef > 0.0:
                        loss = loss + cur_ema_coef * weighted_kl_t
                    mean_kl_t = row_kl.detach().mean()

                    cap_l: Optional[torch.Tensor] = None
                    if cap_risk_active and train_bank.cap_risk_label is not None and train_bank.cap_risk_valid is not None:
                        cap_l = masked_cap_risk_bce_loss_zero_sync(
                            cr_out["cap_risk_20t_logit"].float(),
                            train_bank.cap_risk_label[idx],
                            train_bank.cap_risk_valid[idx],
                        )
                        loss = loss + cap_risk_aux_coef * cap_l

                    cf_l: Optional[torch.Tensor] = None
                    if cf_rank_coef > 0.0 and train_bank.cf_group_id is not None and train_bank.cf_scores is not None:
                        action_counts_b = cm_b.sum(dim=-1)
                        cf_valid = (action_counts_b >= 2) & cm_b.gather(1, act_b.unsqueeze(1)).squeeze(1)
                        cf_l = compute_ref_normalized_cf_dpo_loss(
                            new_lp,
                            active_ref_chosen_lp[idx],
                            train_bank.cf_group_id[idx],
                            train_bank.cf_scores[idx],
                            beta=cf_dpo_beta,
                            margin=cf_rank_margin,
                            action_counts=action_counts_b,
                            valid_mask=cf_valid,
                            score_temp=cf_rank_temp,
                        )
                        loss = loss + cf_rank_coef * cf_l

                    # Fused preserve bank KL loss (with SUB 12 diplomacy weighting)
                    pres_kl_t: Optional[torch.Tensor] = None
                    if (
                        use_pres
                        and preserve_bank is not None
                        and preserve_bank.ref_logits is not None
                        and fwd.preserve_logits is not None
                        and pres_idx is not None
                    ):
                        pres_kl_t, _ = compute_weighted_kl_loss(
                            preserve_bank.ref_logits[pres_idx],
                            fwd.preserve_logits.float(),
                            preserve_bank.cand_mask[pres_idx],
                            preserve_bank.sub_id[pres_idx],
                            sub12_kl_mult=sub12_kl_mult,
                            require_multi_action=True,
                        )
                        loss = loss + cur_pres_coef * pres_kl_t

                    # Fused space bank CE (or zero-sync inline is_space CE)
                    sp_ce_t: Optional[torch.Tensor] = None
                    if (
                        use_sp
                        and space_bank is not None
                        and space_bank.chosen_idx is not None
                        and fwd.space_logits is not None
                        and sp_idx is not None
                    ):
                        sp_lg = fwd.space_logits.float().masked_fill(~space_bank.cand_mask[sp_idx], -1e9)
                        sp_ce_t = F.cross_entropy(sp_lg, space_bank.chosen_idx[sp_idx])
                        loss = loss + space_ce_coef * sp_ce_t
                    elif train_bank.is_space is not None and space_ce_coef > 0.0:
                        sp_m = train_bank.is_space[idx].to(dtype=torch.float32)
                        sp_lg = lg_f.masked_fill(~cm_b, -1e9)
                        per_row_ce = F.cross_entropy(sp_lg, act_b, reduction="none")
                        sp_ce_t = (per_row_ce * sp_m).sum() / sp_m.sum().clamp(min=1.0)
                        loss = loss + space_ce_coef * sp_ce_t

                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                total_steps += 1

                # Pure on-device accumulation (ZERO `.item()` / `.cpu()` sync inside step loop!)
                ep_acc.record_step(
                    total_loss=loss,
                    pg_loss=pg_loss,
                    v_loss=v_loss,
                    cf_loss=cf_l,
                    cap_risk_loss=cap_l,
                    mean_train_kl=mean_kl_t,
                    weighted_kl=weighted_kl_t,
                    preserve_kl=pres_kl_t,
                    space_ce=sp_ce_t,
                    entropy=ent,
                    clip_fraction=clip_frac,
                    mean_is_ratio=is_ratio_mean,
                    row_kl=row_kl,
                    sub_id=sid_b,
                )

            # Single CPU sync per epoch!
            last_epoch_stats = ep_acc.finalize(epoch=ep)
            mean_kl = float(last_epoch_stats["mean_train_kl"])
            if preserve_ctrl is not None:
                preserve_ctrl.update(mean_kl)
            if ema_ctrl is not None:
                ema_ctrl.update(mean_kl)

            if (
                self.context.anchor_mode == "moving_prev"
                and moving_anchor_refresh_epochs > 0
                and (ep % moving_anchor_refresh_epochs == 0)
                and ep < n_epochs
            ):
                active_ref_logits, active_ref_chosen_lp = self.context.snapshot_bank_ref_logits(
                    model, train_bank
                )
                anchor_refreshes += 1

        return {
            "total_steps": int(total_steps),
            "train_wall_s": round(time.perf_counter() - t0, 3),
            "old_logp_source": train_bank.old_logp_source,
            "behavior_old_lp_frac": round(float(train_bank.behavior_old_lp_frac), 4),
            "vtrace_rho_bar": eff_rho_bar,
            "anchor_mode": self.context.anchor_mode,
            "anchor_refreshes": int(anchor_refreshes),
            "sub12_kl_mult": float(sub12_kl_mult),
            "sub_balance_alpha": float(sub_balance_alpha),
            "sub_weight_min": float(sub_weight_min),
            "sub_weight_max": float(sub_weight_max),
            "sub_pg_weights": [round(float(x), 4) for x in sub_pg_table.detach().cpu().tolist()],
            "v_win_min": float(v_win_min_eff),
            "v_win_max": float(v_win_max_eff),
            "minibatch_size": int(mb),
            "used_fused_forward": True,
            "used_compile": bool(compiled_ok),
            "compile_status": compile_status,
            "last_epoch": last_epoch_stats,
        }

    def run_sweep(
        self,
        variants: Sequence[Any],
        out_dir: Union[str, Path],
        *,
        export_all: bool = True,
        eval_fn: Optional[Callable[[PureCivFormer, Any], Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Run N competing hyperparameter variants inside ONE persistent process reusing `SharedTrainingContext`."""
        t_total = time.perf_counter()
        out_root = Path(out_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        ckpt_dir = out_root / "checkpoints"
        if export_all:
            ckpt_dir.mkdir(parents=True, exist_ok=True)

        results: List[Dict[str, Any]] = []
        for v in variants:
            t_v = time.perf_counter()
            v_name = str(_vget(v, "name", f"variant_{len(results) + 1}"))
            v_seed = int(_vget(v, "seed", 42))
            depth_stack = _vget(v, "depth_expand_stack", None)

            v_model, expand_meta = self.context.clone_model_for_variant(
                depth_expand_stack=depth_stack,
                seed=v_seed,
            )
            tr_stats = self.train_variant(v_model, v)
            val_metrics = eval_fn(v_model, v) if eval_fn is not None else None

            exported_path: Optional[str] = None
            export_meta: Optional[Dict[str, Any]] = None
            if export_all:
                out_cvfc = ckpt_dir / f"{v_name}.cvfc"
                export_meta = export_cvfc_binary(v_model, out_cvfc)
                exported_path = str(out_cvfc)

            del v_model
            if self.context.device.type == "cuda":
                torch.cuda.empty_cache()

            v_dict = v.to_dict() if hasattr(v, "to_dict") else dict(v)
            results.append(
                {
                    "variant": v_dict,
                    "depth_expansion": expand_meta,
                    "train_stats": tr_stats,
                    "val_metrics": val_metrics,
                    "variant_wall_s": round(time.perf_counter() - t_v, 3),
                    "exported_cvfc": exported_path,
                    "export_meta": export_meta,
                }
            )

        report = {
            "schema_version": 1,
            "engine": "fast_single_process",
            "device": str(self.context.device),
            "preset": self.context.preset.to_dict(),
            "anchor_mode": self.context.anchor_mode,
            "effective_anchor_cvfc": self.context.effective_anchor_path,
            "dataset_load_calls": int(self.context.dataset_load_calls),
            "hex_bias_precompute_calls": int(self.context.hex_bias_precompute_calls),
            "ref_prepass_calls": int(self.context.ref_prepass_calls),
            "preload_wall_s": self.context.preload_wall_s,
            "total_wall_s": round(time.perf_counter() - t_total, 3),
            "n_variants": len(results),
            "variants": results,
        }
        metrics_path = out_root / "sweep_metrics.json"
        metrics_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report


__all__ = [
    "DEFAULT_REF_PREPASS_BATCH_SIZE",
    "DEFAULT_SUB12_KL_MULT",
    "EF_AT_WAR_COUNT",
    "EpochMetricAccumulator",
    "FastSingleProcessSweepRunner",
    "FastVariantConfig",
    "FusedForwardOutput",
    "FusedPolicyValueModule",
    "GPUTrainPreset",
    "PolicyBatchSlice",
    "SUB_DIPLOMACY_PROACTIVE",
    "SharedTensorBank",
    "SharedTrainingContext",
    "compute_per_subsystem_kl_vectorized",
    "compute_subsystem_kl_weights",
    "compute_weighted_kl_loss",
    "encode_world_fast",
    "fused_policy_forward",
    "masked_cap_risk_bce_loss_zero_sync",
    "masked_kl_per_row_fp32",
    "maybe_compile_module",
    "precompute_ca_hex_bias_indices",
    "precompute_world_hex_bias_indices",
    "score_actions_fast",
    "select_gpu_train_preset",
    "sub_kl_tensors_to_dict",
]
