"""PureCivFormer Unified Transformer, Matched DeepSetsPoolNet Baseline & .cvfc Export.

Implements the exact Multi-Model Training Council Blueprint (`docs/council_training_arch_bc.md`):
  1. `PureCivFormer`: ONE single unified pure Transformer with attention (`d_model=128`, ~1.76M
     inference params, zero Community Patch `base_score`, zero specialist networks):
       - World Self-Attention Encoder: 4 layers, 4 heads (`d_head=32`), SwiGLU (`d_ffn=384`),
         Pre-RMSNorm (`eps=1e-5`), NO GTrXL gates, NO zero-init bottlenecks, `1/sqrt(8)`
         residual output-projection scaling.
       - Additive per-head 2D Hex Relative Spatial Bias (`B[h, i, j] = B_geom[h, b_dist(11),
         b_dir(7)] + B_rel[h, b_rel(4)]`) using exact cylindrical-wrap axial/cube hex geometry.
       - Turn-level GRU `[MEM]` (`d_m=64 -> 128`) + Differentiable 10-way `[PLAN]` posture token
         predicted from `[EMP] + [MEM]`.
       - Clean Dirty-Epoch World Caching split:
           `encode_world(...) -> (H_world [B, 64, 128], mem_next [B, 64], plan_probs [B, 10])`
           `score_actions(...) -> logits [B, K]`
       - ONE Unified Action Decoder: 2 layers, 4 heads (`d_head=32`), SwiGLU (`d_ffn=384`),
         Pre-RMSNorm. Each layer runs:
           Candidate-to-Candidate Self-Attention (masked) ->
           Candidate-to-World Cross-Attention (over `H_world[64]` + live `[ACT]`, with hex
           spatial bias + dead-entity mask guard) -> SwiGLU -> shared scalar logit head.
       - Training-Only Critic & Aux Heads (backprop ENABLED into World Encoder from step 1,
         NEVER detached; optional `grad_scale` for RL):
           - Dual `HL-Gauss` Turn-Boundary Critics: `V_win` (51 bins over `[-1.25, +3.80]`) and
             `V_shape` (51 bins over `[-0.6, +0.6]`) + 6-way Final Rank.
           - Victory-Clock / 5-way Win-Type / T+25 & T+50 Real-VTS Aux head.
           - Per-Entity Survival/Threat Aux head (`H_world[i] -> 4` binary targets).
           - BC-only Masked-Entity Reconstruction head (`H_world[i] -> 24`).

  2. `DeepSetsPoolNet`: Compute- and parameter-matched (±1%) Pooled-MLP ablation baseline
     behind the EXACT same `encode_world`, `score_actions`, `compute_critic_and_aux`, and
     `.cvfc` binary export/load interface.

  3. Deterministic `.cvfc` Binary Export / Load (`export_cvfc_binary` / `load_cvfc_binary`):
     - Header: 64 bytes (`16 x uint32_t`, little-endian `<16I`):
         [0]  magic         = 0x43465643 (ASCII "CVFC")
         [1]  version       = 1
         [2]  arch_type     = 0 (PureCivFormer) | 1 (DeepSetsPoolNet)
         [3]  d_model       = 128
         [4]  n_heads       = 4
         [5]  world_layers  = 4
         [6]  action_layers = 2
         [7]  d_ffn_world   = 384 (PureCivFormer) | 528 (DeepSetsPoolNet)
         [8]  d_ffn_action  = 384
         [9]  l_world       = 64
         [10] d_world_in    = 24
         [11] d_mem         = 64
         [12] n_plans       = 10
         [13] n_subsystems  = 15
         [14] n_verbs       = 64
         [15] total_floats  = exact count of little-endian IEEE-754 float32 values following header
     - Payload: contiguous little-endian float32 (`<f4`) weights in exact deterministic order
       returned by `model.iter_inference_tensors()` (only inference weights — training-only
       critic/aux/mask-recon heads are NOT exported).

     Canonical `.cvfc` Tensor Order (`PureCivFormer`, `arch_type=0`):
       1. World input & memory/plan embeddings:
          - world_in_fc1.weight [128, 24], world_in_fc1.bias [128]
          - world_in_fc2.weight [128, 128], world_in_fc2.bias [128]
          - world_type_emb.weight [16, 128]
          - world_in_norm.weight [128]
          - mem_to_tok.weight [128, 64], mem_to_tok.bias [128]
          - plan_fc1.weight [128, 192], plan_fc1.bias [128]
          - plan_fc2.weight [10, 128], plan_fc2.bias [10]
          - plan_basis [10, 128]
       2. World Self-Attention Encoder (for l = 0..world_layers-1):
          - world_blocks[l].norm1.weight [128]
          - world_blocks[l].qkv.weight [384, 128]
          - world_blocks[l].out_proj.weight [128, 128]
          - world_blocks[l].hex_bias_geom [4, 11, 7]
          - world_blocks[l].hex_bias_rel [4, 4]
          - world_blocks[l].norm2.weight [128]
          - world_blocks[l].ffn.w_gate.weight [384, 128]
          - world_blocks[l].ffn.w_up.weight [384, 128]
          - world_blocks[l].ffn.w_down.weight [128, 384]
       3. World Final Norm + PMA_4 + Turn-Level GRU `[MEM]`:
          - world_final_norm.weight [128]
          - world_pma.seeds [4, 128]
          - world_pma.norm_q.weight [128]
          - world_pma.norm_kv.weight [128]
          - world_pma.q_proj.weight [128, 128]
          - world_pma.kv_proj.weight [256, 128]
          - world_pma.out_proj.weight [128, 128]
          - world_pma.summary_proj.weight [128, 512], world_pma.summary_proj.bias [128]
          - mem_gru.weight_ih [192, 256], mem_gru.weight_hh [192, 64]
          - mem_gru.bias_ih [192], mem_gru.bias_hh [192]
       4. Live `[ACT]` & Candidate Tokenization:
          - act_fc1.weight [128, 16], act_fc1.bias [128]
          - act_fc2.weight [128, 128], act_fc2.bias [128]
          - act_norm.weight [128]
          - cand_fc1.weight [128, 16], cand_fc1.bias [128]
          - cand_fc2.weight [128, 128], cand_fc2.bias [128]
          - sub_emb.weight [15, 128]
          - verb_emb.weight [64, 128]
          - rel_act_emb.weight [77, 128]
          - ptr_proj.weight [128, 128]
          - null_ptr_emb [128]
          - cand_in_norm.weight [128]
          - sub_film_gamma.weight [15, 128]
          - sub_film_beta.weight [15, 128]
       5. Unified Action Decoder (for l = 0..action_layers-1):
          - action_blocks[l].norm_sa.weight [128]
          - action_blocks[l].sa_qkv.weight [384, 128]
          - action_blocks[l].sa_out.weight [128, 128]
          - action_blocks[l].norm_ca_q.weight [128]
          - action_blocks[l].norm_ca_kv.weight [128]
          - action_blocks[l].ca_q.weight [128, 128]
          - action_blocks[l].ca_kv.weight [256, 128]
          - action_blocks[l].ca_out.weight [128, 128]
          - action_blocks[l].ca_hex_bias_geom [4, 11, 7]
          - action_blocks[l].norm_ffn.weight [128]
          - action_blocks[l].ffn.w_gate.weight [384, 128]
          - action_blocks[l].ffn.w_up.weight [384, 128]
          - action_blocks[l].ffn.w_down.weight [128, 384]
       6. Shared Scalar Logit Head & Calibrated Domain Temperature Scale:
          - logit_norm.weight [128]
          - logit_hid.weight [128, 128], logit_hid.bias [128]
          - logit_out.weight [1, 128], logit_out.bias [1]
          - act_q.weight [32, 128]
          - cand_k.weight [32, 128]
          - domain_temp_scale [15]

     Canonical `.cvfc` Tensor Order (`DeepSetsPoolNet`, `arch_type=1`):
       1. World input & memory/plan embeddings (same as above + rel_cap_emb.weight [77, 128])
       2. World DeepSets Blocks (for l = 0..world_layers-1):
          - world_blocks[l].norm1.weight [128]
          - world_blocks[l].pool_gate.weight [1, 128], world_blocks[l].pool_gate.bias [1]
          - world_blocks[l].pool_proj.weight [128, 384]
          - world_blocks[l].norm2.weight [128]
          - world_blocks[l].ffn.w_gate.weight [d_ffn_world, 128]
          - world_blocks[l].ffn.w_up.weight [d_ffn_world, 128]
          - world_blocks[l].ffn.w_down.weight [128, d_ffn_world]
       3. World Final Norm + Pooled Summary + Turn-Level GRU `[MEM]`:
          - world_final_norm.weight [128]
          - world_summary_proj.weight [128, 256], world_summary_proj.bias [128]
          - mem_gru.{weight_ih, weight_hh, bias_ih, bias_hh}
       4. Live `[ACT]` & Candidate Tokenization (identical to PureCivFormer)
       5. Action DeepSets Blocks (for l = 0..action_layers-1):
          - action_blocks[l].norm_fuse.weight [128]
          - action_blocks[l].fuse_proj.weight [128, 768]
          - action_blocks[l].norm_ffn.weight [128]
          - action_blocks[l].ffn.w_gate.weight [d_ffn_action, 128]
          - action_blocks[l].ffn.w_up.weight [d_ffn_action, 128]
          - action_blocks[l].ffn.w_down.weight [128, d_ffn_action]
       6. Shared Scalar Logit Head & Calibrated Domain Temperature Scale (identical to PureCivFormer)
"""
from __future__ import annotations

import math
import os
import struct
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================
# Architectural Constants (Council Blueprint + CivFullControlCore.h)
# ============================================================================

CVFC_MAGIC: int = 0x43465643  # Little-endian ASCII "CVFC"
CVFC_VERSION: int = 1
CVFC_HEADER_FMT: str = "<16I"
CVFC_HEADER_BYTES: int = 64

ARCH_PURE_CIVFORMER: int = 0
ARCH_DEEPSETS_POOL: int = 1

L_WORLD: int = 64
L_WORLD_MAX: int = 192
WORLD_BUCKETS: Tuple[int, ...] = (64, 96, 128, 192)
D_WORLD_IN: int = 24
D_WORLD_IN_V18: int = 32
SUPPORTED_D_WORLD_IN: Tuple[int, ...] = (D_WORLD_IN, D_WORLD_IN_V18)
NUM_WORLD_TYPES: int = 16  # 0..10 canonical slots + 5 reserved aligned slots

D_MODEL: int = 128
N_HEADS: int = 4
D_HEAD: int = 32
WORLD_LAYERS: int = 4
ACTION_LAYERS: int = 2
D_FFN_WORLD: int = 384
D_FFN_ACTION: int = 384
D_FFN_DEEPSETS_WORLD: int = 528  # Parameter-matched within <0.2% of PureCivFormer

D_MEM: int = 64
N_PLANS: int = 10
PMA_SEEDS: int = 4

N_SUBSYSTEMS: int = 15  # CivFC::SUB_COUNT (0..14)
N_VERBS: int = 64       # Canonical action verbs (0..63)
D_CAND_IN: int = 16     # CivFC::CAND_FEAT_DIM
D_ACT_IN: int = 16      # Live [ACT] token raw features

N_DIST_BUCKETS: int = 11  # 0..9 hex distance buckets + 10 = NON_SPATIAL
N_DIR_BUCKETS: int = 7    # 0..5 cube sextants + 6 = SAME_OR_NON_SPATIAL
N_REL_BUCKETS: int = 4    # 0=own-own, 1=own-war, 2=own-peace, 3=neutral/site
NON_SPATIAL_DIST: int = 10
SAME_OR_NON_SPATIAL_DIR: int = 6
NON_SPATIAL_REL_SENTINEL: int = 9000  # |dq| or |dr| >= 9000 marks non-spatial relative hex

RMS_EPS: float = 1e-5
HL_BINS: int = 51
V_WIN_MIN: float = -1.25
V_WIN_MAX: float = 3.80
V_SHAPE_MIN: float = -0.60
V_SHAPE_MAX: float = 0.60
N_FINAL_RANKS: int = 6
N_WIN_TYPES: int = 5
N_ENTITY_AUX_TARGETS: int = 4

# Canonical CivFC::Subsystem names matching cpp/policy/CivFullControlCore.h
SUBSYSTEM_NAMES: Tuple[str, ...] = (
    "SUB_RESEARCH",            # 0
    "SUB_CITY_PRODUCTION",     # 1
    "SUB_CITY_CITIZENS",       # 2
    "SUB_CITY_PURCHASE",       # 3
    "SUB_CITY_COMBAT",         # 4
    "SUB_CITY_CONQUEST",       # 5
    "SUB_POLICY_CIVICS",       # 6
    "SUB_RELIGION",            # 7
    "SUB_TRADE_ROUTE",         # 8
    "SUB_SETTLER_WORKER",      # 9
    "SUB_MILITARY_OP",         # 10
    "SUB_UNIT_ORDER",          # 11
    "SUB_DIPLOMACY_PROACTIVE", # 12
    "SUB_ESPIONAGE_CONGRESS",  # 13
    "SUB_GREAT_PEOPLE",        # 14
)

# Canonical world slot ranges (L = 64)
WORLD_SLOT_EMP: int = 0
WORLD_SLOT_MEM: int = 1
WORLD_SLOT_PLAN: int = 2
WORLD_TYPE_RANGES: Tuple[Tuple[int, int, int], ...] = (
    # (type_id, start_slot, end_slot_exclusive)
    (0, 0, 1),    # [EMP]
    (1, 1, 2),    # [MEM]
    (2, 2, 3),    # [PLAN]
    (3, 3, 15),   # Own Cities (12)
    (4, 15, 23),  # Visible Enemy Cities (8)
    (5, 23, 28),  # Opponent Civs (5)
    (6, 28, 32),  # City-States (4)
    (7, 32, 46),  # Own Units (14)
    (8, 46, 57),  # Visible Enemy / Barb Units (11)
    (11, 57, 58), # [CIV_TRAIT] Factual BNW Civilization Abilities (1)
    (9, 58, 62),  # Top Legal Settle Sites (4)
    (10, 62, 64), # Overflow Pools [OVF_OWN], [OVF_ENEMY] (2)
)

_LEGACY_WORLD_TYPE_64: torch.Tensor = torch.zeros(L_WORLD, dtype=torch.long)
for _tid, _s, _e in WORLD_TYPE_RANGES:
    _LEGACY_WORLD_TYPE_64[_s:_e] = _tid
_LEGACY_WORLD_TYPE_CACHE: Dict[torch.device, torch.Tensor] = {}


def select_world_bucket(
    n_tokens: int,
    buckets: Sequence[int] = WORLD_BUCKETS,
) -> int:
    """Select the smallest supported dynamic world token bucket that fits `n_tokens`."""
    sorted_buckets = sorted(int(b) for b in buckets)
    if not sorted_buckets:
        raise ValueError("buckets must be non-empty")
    n = int(n_tokens)
    for b in sorted_buckets:
        if n <= b:
            return b
    return sorted_buckets[-1]


def default_legacy_world_type(
    l_world: int = L_WORLD,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Return canonical `[L]` `world_type` IDs for legacy fixed `L=64` layouts."""
    if int(l_world) != L_WORLD:
        raise ValueError(
            f"world_type must be provided explicitly for variable-length L={l_world} != {L_WORLD}"
        )
    if device is None:
        return _LEGACY_WORLD_TYPE_64
    dev = torch.device(device)
    cached = _LEGACY_WORLD_TYPE_CACHE.get(dev)
    if cached is None:
        cached = _LEGACY_WORLD_TYPE_64.to(device=dev)
        _LEGACY_WORLD_TYPE_CACHE[dev] = cached
    return cached


def _resolve_world_type(
    world_type: Optional[torch.Tensor],
    batch_size: int,
    l_world: int,
    device: torch.device,
) -> torch.Tensor:
    if world_type is not None:
        if world_type.shape[-1] != l_world:
            raise ValueError(
                f"world_type last dim ({world_type.shape[-1]}) != world_feat L ({l_world})"
            )
        return world_type.to(device=device, dtype=torch.long)
    base = default_legacy_world_type(l_world=l_world, device=device)
    return base.unsqueeze(0).expand(batch_size, l_world)


def _get_rec_field(rec: Any, name: str, *aliases: str) -> Any:
    if isinstance(rec, dict):
        if name in rec:
            return rec[name]
        for al in aliases:
            if al in rec:
                return rec[al]
        return None
    if hasattr(rec, name):
        return getattr(rec, name)
    for al in aliases:
        if hasattr(rec, al):
            return getattr(rec, al)
    return None


def collate_dynamic_world_bucket(
    records: Sequence[Any],
    buckets: Sequence[int] = WORLD_BUCKETS,
) -> Dict[str, Any]:
    """Collate variable-length world/decision records into the smallest fitting bucket in `buckets`.

    Each element of `records` may be a `dict` or attribute object containing world tensors/arrays:
      - `world_feat`: `[L_i, 24]`
      - `world_mask`: `[L_i]` (bool/uint8)
      - `world_type`: optional `[L_i]` (inferred from legacy `WORLD_TYPE_RANGES` when `L_i == 64`)
      - `world_hex_qr` (or alias `world_qr`): `[L_i, 2]`
      - optional `world_side`: `[L_i]`, `world_rel`: `[L_i, L_i]`, `target_ent_aux`: `[L_i, 4]`
      - optional decision fields (`mem_prev`, `act_feat`, `act_qr`, `sub_id`, `cand_feat`,
        `cand_verb`, `cand_ptr`, `cand_rel_qr`, `cand_mask`, `chosen_idx`, `map_w`).

    Returns a dict of padded PyTorch tensors aligned to `L_bucket = select_world_bucket(max_needed, buckets)`
    (and `K_max` for candidates when present), plus `"bucket_len": L_bucket`.
    """
    if not records:
        raise ValueError("collate_dynamic_world_bucket requires at least one record")

    B = len(records)
    sorted_buckets = tuple(sorted(int(b) for b in buckets))
    max_bucket = sorted_buckets[-1]

    # Determine effective active span per record (preserving valid slots & cand_ptr indices)
    req_lens: List[int] = []
    parsed_wf: List[torch.Tensor] = []
    parsed_wm: List[torch.Tensor] = []
    parsed_wt: List[torch.Tensor] = []
    parsed_qr: List[torch.Tensor] = []

    has_side = all(_get_rec_field(r, "world_side") is not None for r in records)
    has_rel = all(_get_rec_field(r, "world_rel") is not None for r in records)
    has_ent_aux = all(_get_rec_field(r, "target_ent_aux") is not None for r in records)

    inferred_dw: Optional[int] = None
    for r in records:
        wf_raw = _get_rec_field(r, "world_feat")
        if wf_raw is None:
            raise ValueError("Record missing required 'world_feat'")
        wf = torch.as_tensor(wf_raw, dtype=torch.float32)
        if wf.ndim != 2 or int(wf.shape[1]) not in SUPPORTED_D_WORLD_IN:
            raise ValueError(f"Expected world_feat [L, {SUPPORTED_D_WORLD_IN}], got {tuple(wf.shape)}")
        if inferred_dw is None:
            inferred_dw = int(wf.shape[1])
        elif int(wf.shape[1]) != inferred_dw:
            raise ValueError(f"Inconsistent world_feat dim in batch: {int(wf.shape[1])} != {inferred_dw}")
        Li = int(wf.shape[0])

        wm_raw = _get_rec_field(r, "world_mask")
        wm = torch.ones(Li, dtype=torch.bool) if wm_raw is None else torch.as_tensor(wm_raw, dtype=torch.bool).reshape(Li)

        wt_raw = _get_rec_field(r, "world_type")
        if wt_raw is None:
            wt = default_legacy_world_type(Li)
        else:
            wt = torch.as_tensor(wt_raw, dtype=torch.long).reshape(Li)

        qr_raw = _get_rec_field(r, "world_hex_qr", "world_qr")
        if qr_raw is None:
            qr = torch.full((Li, 2), -1, dtype=torch.long)
        else:
            qr = torch.as_tensor(qr_raw, dtype=torch.long).reshape(Li, 2)

        nz = torch.nonzero(wm, as_tuple=False)
        need = int(nz[-1].item()) + 1 if nz.numel() > 0 else min(Li, 3)

        cptr_raw = _get_rec_field(r, "cand_ptr")
        if cptr_raw is not None:
            cptr_t = torch.as_tensor(cptr_raw, dtype=torch.long)
            if cptr_t.numel() > 0:
                cm_raw = _get_rec_field(r, "cand_mask")
                if cm_raw is not None:
                    cm_t = torch.as_tensor(cm_raw, dtype=torch.bool).reshape_as(cptr_t)
                    valid_ptrs = cptr_t[cm_t & (cptr_t >= 0)]
                else:
                    valid_ptrs = cptr_t[cptr_t >= 0]
                if valid_ptrs.numel() > 0:
                    need = max(need, int(valid_ptrs.max().item()) + 1)

        req_lens.append(min(need, Li))
        parsed_wf.append(wf)
        parsed_wm.append(wm)
        parsed_wt.append(wt)
        parsed_qr.append(qr)

    L_bucket = select_world_bucket(max(req_lens), sorted_buckets)
    if max(req_lens) > max_bucket:
        L_bucket = max_bucket

    d_w_batch = int(inferred_dw if inferred_dw is not None else D_WORLD_IN)
    world_feat = torch.zeros((B, L_bucket, d_w_batch), dtype=torch.float32)
    world_mask = torch.zeros((B, L_bucket), dtype=torch.bool)
    world_type = torch.zeros((B, L_bucket), dtype=torch.long)
    world_hex_qr = torch.full((B, L_bucket, 2), -1, dtype=torch.long)
    world_side = torch.full((B, L_bucket), 3, dtype=torch.long) if has_side else None
    world_rel = torch.full((B, L_bucket, L_bucket), 3, dtype=torch.long) if has_rel else None
    target_ent_aux = (
        torch.full((B, L_bucket, N_ENTITY_AUX_TARGETS), -1, dtype=torch.long) if has_ent_aux else None
    )

    for i, r in enumerate(records):
        copy_n = min(int(parsed_wf[i].shape[0]), L_bucket)
        world_feat[i, :copy_n] = parsed_wf[i][:copy_n]
        world_mask[i, :copy_n] = parsed_wm[i][:copy_n]
        world_type[i, :copy_n] = parsed_wt[i][:copy_n]
        world_hex_qr[i, :copy_n] = parsed_qr[i][:copy_n]
        if world_side is not None:
            ws = torch.as_tensor(_get_rec_field(r, "world_side"), dtype=torch.long).reshape(-1)
            world_side[i, :copy_n] = ws[:copy_n]
        if world_rel is not None:
            wr = torch.as_tensor(_get_rec_field(r, "world_rel"), dtype=torch.long)
            world_rel[i, :copy_n, :copy_n] = wr[:copy_n, :copy_n]
        if target_ent_aux is not None:
            ea = torch.as_tensor(_get_rec_field(r, "target_ent_aux"), dtype=torch.long)
            target_ent_aux[i, :copy_n] = ea[:copy_n]

    batch: Dict[str, Any] = {
        "world_feat": world_feat,
        "world_mask": world_mask,
        "world_type": world_type,
        "world_hex_qr": world_hex_qr,
        "bucket_len": int(L_bucket),
    }
    if world_side is not None:
        batch["world_side"] = world_side
    if world_rel is not None:
        batch["world_rel"] = world_rel
    if target_ent_aux is not None:
        batch["target_ent_aux"] = target_ent_aux

    # Optional scalar / fixed-dim decision fields
    if all(_get_rec_field(r, "mem_prev") is not None for r in records):
        batch["mem_prev"] = torch.stack(
            [torch.as_tensor(_get_rec_field(r, "mem_prev"), dtype=torch.float32) for r in records], dim=0
        )
    if all(_get_rec_field(r, "act_feat") is not None for r in records):
        batch["act_feat"] = torch.stack(
            [torch.as_tensor(_get_rec_field(r, "act_feat"), dtype=torch.float32) for r in records], dim=0
        )
    if all(_get_rec_field(r, "act_qr") is not None for r in records):
        batch["act_qr"] = torch.stack(
            [torch.as_tensor(_get_rec_field(r, "act_qr"), dtype=torch.long) for r in records], dim=0
        )
    if all(_get_rec_field(r, "sub_id") is not None for r in records):
        batch["sub_id"] = torch.tensor([int(_get_rec_field(r, "sub_id")) for r in records], dtype=torch.long)
    if all(_get_rec_field(r, "chosen_idx") is not None for r in records):
        batch["chosen_idx"] = torch.tensor([int(_get_rec_field(r, "chosen_idx")) for r in records], dtype=torch.long)
    if all(_get_rec_field(r, "map_w") is not None for r in records):
        batch["map_w"] = torch.tensor([int(_get_rec_field(r, "map_w")) for r in records], dtype=torch.long)

    # Optional variable-K candidate fields
    if all(_get_rec_field(r, "cand_feat") is not None for r in records):
        c_feats = [torch.as_tensor(_get_rec_field(r, "cand_feat"), dtype=torch.float32) for r in records]
        K_max = max(int(cf.shape[0]) for cf in c_feats)
        cand_feat = torch.zeros((B, K_max, D_CAND_IN), dtype=torch.float32)
        cand_verb = torch.zeros((B, K_max), dtype=torch.long)
        cand_ptr = torch.full((B, K_max), -1, dtype=torch.long)
        cand_rel_qr = torch.full((B, K_max, 2), NON_SPATIAL_REL_SENTINEL, dtype=torch.long)
        cand_mask = torch.zeros((B, K_max), dtype=torch.bool)
        for i, r in enumerate(records):
            Ki = int(c_feats[i].shape[0])
            cand_feat[i, :Ki] = c_feats[i]
            cv = _get_rec_field(r, "cand_verb")
            if cv is not None:
                cand_verb[i, :Ki] = torch.as_tensor(cv, dtype=torch.long).reshape(Ki)
            cp = _get_rec_field(r, "cand_ptr")
            if cp is not None:
                cp_t = torch.as_tensor(cp, dtype=torch.long).reshape(Ki)
                # Guard out-of-bucket pointers cleanly to -1
                cand_ptr[i, :Ki] = torch.where((cp_t >= 0) & (cp_t < L_bucket), cp_t, torch.full_like(cp_t, -1))
            cr = _get_rec_field(r, "cand_rel_qr")
            if cr is not None:
                cand_rel_qr[i, :Ki] = torch.as_tensor(cr, dtype=torch.long).reshape(Ki, 2)
            cm = _get_rec_field(r, "cand_mask")
            if cm is not None:
                cand_mask[i, :Ki] = torch.as_tensor(cm, dtype=torch.bool).reshape(Ki)
            else:
                cand_mask[i, :Ki] = True
        batch["cand_feat"] = cand_feat
        batch["cand_verb"] = cand_verb
        batch["cand_ptr"] = cand_ptr
        batch["cand_rel_qr"] = cand_rel_qr
        batch["cand_mask"] = cand_mask

    return batch


# ============================================================================
# 2D Hex Geometry Helpers (Exact Cylindrical-Wrap Axial/Cube Hex Bias)
# ============================================================================

def offset_xy_to_axial_qr(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Convert Civ 5 odd-r offset `(x, y)` coordinates into axial `(q, r)`.

    Invalid / non-spatial tiles (`x < 0` or `y < 0`) map to `(-1, -1)`.
    """
    x_l = x.to(dtype=torch.long)
    y_l = y.to(dtype=torch.long)
    valid = (x_l >= 0) & (y_l >= 0)
    q = x_l - torch.div(y_l - (y_l & 1), 2, rounding_mode="floor")
    r = y_l
    q = torch.where(valid, q, torch.full_like(q, -1))
    r = torch.where(valid, r, torch.full_like(r, -1))
    return torch.stack([q, r], dim=-1)


def _bucketize_hex_deltas(
    dq: torch.Tensor,
    dr: torch.Tensor,
    valid: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Map axial deltas `(dq, dr)` and `valid` mask to `(b_dist[0..10], b_dir[0..6])`."""
    ds = -dq - dr
    d_hex = torch.maximum(torch.maximum(dq.abs(), dr.abs()), ds.abs())

    # 11 distance buckets: {0, 1, 2, 3, 4, 5, 6-7, 8-11, 12-17, 18+, NON_SPATIAL=10}
    b_dist = torch.full_like(d_hex, NON_SPATIAL_DIST, dtype=torch.long)
    b_dist = torch.where(d_hex >= 18, torch.full_like(b_dist, 9), b_dist)
    b_dist = torch.where((d_hex >= 12) & (d_hex <= 17), torch.full_like(b_dist, 8), b_dist)
    b_dist = torch.where((d_hex >= 8) & (d_hex <= 11), torch.full_like(b_dist, 7), b_dist)
    b_dist = torch.where((d_hex >= 6) & (d_hex <= 7), torch.full_like(b_dist, 6), b_dist)
    b_dist = torch.where(d_hex <= 5, d_hex.clamp(min=0, max=5).to(torch.long), b_dist)
    b_dist = torch.where(valid, b_dist, torch.full_like(b_dist, NON_SPATIAL_DIST))

    # 7 direction sextants (6 mutually exclusive & exhaustive half-open cube wedges + SAME/NON_SPATIAL=6)
    s0 = (dq > 0) & (dr <= 0) & (ds < 0)
    s1 = (dq > 0) & (dr < 0) & (ds >= 0)
    s2 = (dq <= 0) & (dr < 0) & (ds > 0)
    s3 = (dq < 0) & (dr >= 0) & (ds > 0)
    s4 = (dq < 0) & (dr > 0) & (ds <= 0)
    s5 = (dq >= 0) & (dr > 0) & (ds < 0)

    b_dir = torch.full_like(d_hex, SAME_OR_NON_SPATIAL_DIR, dtype=torch.long)
    b_dir = torch.where(s0, torch.zeros_like(b_dir), b_dir)
    b_dir = torch.where(s1, torch.ones_like(b_dir), b_dir)
    b_dir = torch.where(s2, torch.full_like(b_dir, 2), b_dir)
    b_dir = torch.where(s3, torch.full_like(b_dir, 3), b_dir)
    b_dir = torch.where(s4, torch.full_like(b_dir, 4), b_dir)
    b_dir = torch.where(s5, torch.full_like(b_dir, 5), b_dir)
    b_dir = torch.where(valid & (d_hex > 0), b_dir, torch.full_like(b_dir, SAME_OR_NON_SPATIAL_DIR))
    return b_dist, b_dir


def compute_hex_rel_indices(rel_qr: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute `(b_dist, b_dir)` for relative axial hex offsets `rel_qr [..., 2]`.

    Entries with `|dq| >= NON_SPATIAL_REL_SENTINEL` or `|dr| >= NON_SPATIAL_REL_SENTINEL`
    map cleanly to `(NON_SPATIAL_DIST=10, SAME_OR_NON_SPATIAL_DIR=6)`.
    """
    dq = rel_qr[..., 0].to(dtype=torch.long)
    dr = rel_qr[..., 1].to(dtype=torch.long)
    valid = (dq.abs() < NON_SPATIAL_REL_SENTINEL) & (dr.abs() < NON_SPATIAL_REL_SENTINEL)
    return _bucketize_hex_deltas(dq, dr, valid)


# ============================================================================
# Compact world_side -> Pairwise world_rel LUT (Zero 32 KB/env Buffer!)
# ============================================================================

# Exact CivRL relation rules matching CivFullControlNet.h:485-505 & civrl_gpu_state.h:
#   side encoding: 0=own, 1=war_enemy, 2=peace_civ, 3=neutral/masked
#   (0,0)->0 (OWN_OWN), (0,1)/(1,0)->1 (OWN_WAR), (1,1)/(2,2)/(0,2)/(2,0)->2 (PEACE/SAME_SIDE),
#   (1,2)/(2,1)/(3,*)/(*,3)->3 (NEUTRAL)
_WORLD_SIDE_REL_LUT: torch.Tensor = torch.tensor(
    [
        [0, 1, 2, 3],
        [1, 2, 3, 3],
        [2, 3, 2, 3],
        [3, 3, 3, 3],
    ],
    dtype=torch.long,
)
_WORLD_SIDE_LUT_CACHE: Dict[torch.device, torch.Tensor] = {}


def world_side_to_rel_matrix(
    world_side: torch.Tensor,
    world_mask: Optional[torch.Tensor] = None,
    lut: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Expand compact `world_side [..., L]` (int8/long in 0..3) into exact pairwise
    `world_rel [..., L, L]` (int64 in 0..3) using a 4x4 lookup table.

    Produces BIT-EXACT identical indices to the materialized `[B, 64, 64]` `world_rel`
    emitted by `civrl_gpu_state.h` and `bnw_rules.py`, saving 32 KB/env in HBM/rollouts.
    """
    side = world_side.to(dtype=torch.long).clamp(0, N_REL_BUCKETS - 1)
    if world_mask is not None:
        side = torch.where(world_mask.to(dtype=torch.bool), side, torch.full_like(side, 3))
    if lut is None:
        dev = side.device
        lut_dev = _WORLD_SIDE_LUT_CACHE.get(dev)
        if lut_dev is None:
            lut_dev = _WORLD_SIDE_REL_LUT.to(device=dev)
            _WORLD_SIDE_LUT_CACHE[dev] = lut_dev
    else:
        lut_dev = lut if lut.device == side.device else lut.to(device=side.device)
    return lut_dev[side.unsqueeze(-1), side.unsqueeze(-2)]


def compute_hex_bias_indices(
    qr_i: torch.Tensor,
    qr_j: torch.Tensor,
    map_w: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute exact cylindrical-wrap 2D hex relative spatial bias indices.

    Args:
        qr_i: `[..., L_i, 2]` axial `(q, r)` coordinates for query tokens.
              Non-spatial tokens have `r < 0` (e.g. `(-1, -1)`).
        qr_j: `[..., L_j, 2]` axial `(q, r)` coordinates for key tokens.
              Non-spatial tokens have `r < 0`.
        map_w: Cylindrical map width in tiles (`> 0` wraps horizontally along `q`;
               `<= 0` disables horizontal wrapping).

    Returns:
        `(b_dist, b_dir)` each of shape `[..., L_i, L_j]` with `torch.long` values in
        `0..10` and `0..6`.
    """
    qi = qr_i[..., 0].to(dtype=torch.long).unsqueeze(-1)  # [..., L_i, 1]
    ri = qr_i[..., 1].to(dtype=torch.long).unsqueeze(-1)
    qj = qr_j[..., 0].to(dtype=torch.long).unsqueeze(-2)  # [..., 1, L_j]
    rj = qr_j[..., 1].to(dtype=torch.long).unsqueeze(-2)

    valid = (ri >= 0) & (rj >= 0) & (qi.abs() < NON_SPATIAL_REL_SENTINEL) & (qj.abs() < NON_SPATIAL_REL_SENTINEL)
    dq = qj - qi
    dr = rj - ri

    if map_w > 0:
        w = int(map_w)
        # d_hex(dq, dr) = max(|dq|, |dr|, |dq + dr|) is convex and symmetric around dq = -dr / 2.
        # Rounding (dq + 0.5 * dr) / w and testing {k-1, k, k+1} finds the exact global minimum.
        k_base = torch.round((dq.to(torch.float32) + 0.5 * dr.to(torch.float32)) / float(w)).to(torch.long)
        dq0 = dq - k_base * w
        dq_m = dq0 - w
        dq_p = dq0 + w

        d0 = torch.maximum(torch.maximum(dq0.abs(), dr.abs()), (dq0 + dr).abs())
        dm = torch.maximum(torch.maximum(dq_m.abs(), dr.abs()), (dq_m + dr).abs())
        dp = torch.maximum(torch.maximum(dq_p.abs(), dr.abs()), (dq_p + dr).abs())

        best_dq = torch.where(dm < d0, dq_m, dq0)
        best_d = torch.minimum(dm, d0)
        best_dq = torch.where(dp < best_d, dq_p, best_dq)
        dq = best_dq

    return _bucketize_hex_deltas(dq, dr, valid)


# ============================================================================
# Core Primitives (RMSNorm, SwiGLU, GradScale, HL-Gauss)
# ============================================================================

class RMSNorm(nn.Module):
    """Pre-RMSNorm (`eps=1e-5`) without bias — matches C++ AVX2 inference 1:1."""

    def __init__(self, dim: int, eps: float = RMS_EPS) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(F, "rms_norm"):
            return F.rms_norm(x, (self.dim,), self.weight.to(dtype=x.dtype), self.eps)
        x_f = x.float()
        inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f * inv_rms * self.weight).to(dtype=x.dtype)


class SwiGLU(nn.Module):
    """Bias-free SwiGLU FFN (`SiLU(x W_gate) * (x W_up) -> W_down`)."""

    def __init__(self, d_model: int, d_ffn: int, out_init_scale: float = 1.0) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_ffn = int(d_ffn)
        self.w_gate = nn.Linear(self.d_model, self.d_ffn, bias=False)
        self.w_up = nn.Linear(self.d_model, self.d_ffn, bias=False)
        self.w_down = nn.Linear(self.d_ffn, self.d_model, bias=False)
        self._init_weights(out_init_scale)

    def _init_weights(self, out_init_scale: float) -> None:
        nn.init.normal_(self.w_gate.weight, mean=0.0, std=1.0 / math.sqrt(float(self.d_model)))
        nn.init.normal_(self.w_up.weight, mean=0.0, std=1.0 / math.sqrt(float(self.d_model)))
        nn.init.normal_(
            self.w_down.weight,
            mean=0.0,
            std=float(out_init_scale) / math.sqrt(float(self.d_ffn)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class _GradScaleFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, scale: float) -> torch.Tensor:
        ctx.scale = float(scale)
        return x.view_as(x)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> Tuple[torch.Tensor, None]:
        return grad_out * ctx.scale, None


def grad_scale(x: torch.Tensor, scale: float) -> torch.Tensor:
    """Identity forward; scales backward gradient by `scale` (NEVER detaches)."""
    if scale == 1.0:
        return x
    return _GradScaleFn.apply(x, float(scale))


def hl_gauss_targets(
    y: torch.Tensor,
    supports: torch.Tensor,
    sigma: float,
) -> torch.Tensor:
    """Project scalar targets `y` onto `K` uniform bin centers `supports` (Farebrother et al.)."""
    y_f = y.float()
    sup = supports.to(device=y_f.device, dtype=torch.float32)
    k = int(sup.numel())
    bw = (sup[-1] - sup[0]) / float(max(k - 1, 1))
    edges = torch.cat([sup - 0.5 * bw, sup[-1:] + 0.5 * bw], dim=0)
    y_clamped = y_f.clamp(min=sup[0], max=sup[-1])
    denom = math.sqrt(2.0) * max(float(sigma), 1e-6)
    cdf = torch.special.erf((edges.unsqueeze(0) - y_clamped.unsqueeze(-1)) / denom)
    z = (cdf[..., -1] - cdf[..., 0]).clamp(min=1e-8).unsqueeze(-1)
    probs = ((cdf[..., 1:] - cdf[..., :-1]) / z).clamp(min=0.0)
    return probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)


def hl_gauss_loss(
    logits: torch.Tensor,
    y: torch.Tensor,
    supports: torch.Tensor,
    sigma: float,
    mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Distributional HL-Gauss categorical cross-entropy loss (FP32-safe under AMP)."""
    with torch.amp.autocast(device_type=logits.device.type, enabled=False):
        target_probs = hl_gauss_targets(y, supports, sigma)
        log_probs = F.log_softmax(logits.float(), dim=-1)
        per_item = -(target_probs * log_probs).sum(dim=-1)
        if mask is not None:
            m = mask.float()
            return (per_item * m).sum() / m.sum().clamp(min=1.0)
        return per_item.mean()


class _FastSmallTableLookup(torch.autograd.Function):
    """Gather `[H, V]` bias table by `[B, Lq, Lk]` indices -> `[B, H, Lq, Lk]` with
    zero-contention hierarchical backward across all heads!

    Why not flat `index_add_(0, idx_1d, g_flat)`?
    On A100 at B=2048, L=64x64 (8.4M threads), flat `index_add_` hammers V=4 (`hex_bias_rel`)
    and V=77 (`hex_bias_geom`) with 8.4M colliding global `atomicAdd` ops (~605 ms/step = 77%
    of PPO backward!).
      - For tiny V <= 8 (`hex_bias_rel`, V=4): ZERO atomics via pure parallel masked reductions.
      - For small V > 8 (`hex_bias_geom`, V=77): per-(batch, head) L2-resident `scatter_add_`
        into `[B, H, V]` followed by `.sum(dim=0)` (reduces atomic contention by B*H = 8,192x!).
    """

    @staticmethod
    def forward(ctx, table: torch.Tensor, flat_idx: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(flat_idx)
        ctx.V = int(table.shape[1])
        ctx.table_dtype = table.dtype
        # table.t(): [V, H], indexed by [B, Lq, Lk] -> [B, Lq, Lk, H] -> [B, H, Lq, Lk]
        return table.t()[flat_idx].permute(0, 3, 1, 2).contiguous()

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor) -> Tuple[torch.Tensor, None]:
        (flat_idx,) = ctx.saved_tensors
        V = ctx.V
        B, H = int(grad_out.shape[0]), int(grad_out.shape[1])
        g_3 = grad_out.float().reshape(B, H, -1)  # [B, H, Lq*Lk]
        idx_b1 = flat_idx.reshape(B, 1, -1)       # [B, 1, Lq*Lk]
        if V <= 8:
            # ZERO atomics! Coalesced parallel reduction over (B, Lq*Lk) per bucket k in 0..V-1
            cols = [
                torch.where(idx_b1 == k, g_3, g_3.new_zeros(())).sum(dim=(0, 2))
                for k in range(V)
            ]
            g_table_hv = torch.stack(cols, dim=1)  # [H, V]
        else:
            # Hierarchical per-(B, H) L2-resident scatter_add_ -> reduces contention by B*H (~8,192x)
            g_bhv = torch.zeros((B, H, V), device=grad_out.device, dtype=torch.float32)
            idx_bh = idx_b1.long().expand(B, H, -1)
            g_bhv.scatter_add_(2, idx_bh, g_3)
            g_table_hv = g_bhv.sum(dim=0)  # [H, V]
        return g_table_hv.contiguous().to(dtype=ctx.table_dtype), None


def _fast_bias_lookup(table: torch.Tensor, flat_idx: torch.Tensor) -> torch.Tensor:
    if torch.is_grad_enabled() and table.requires_grad:
        return _FastSmallTableLookup.apply(table, flat_idx)
    return table[:, flat_idx].permute(1, 0, 2, 3)


def _init_hex_spatial_bias(n_heads: int, n_dist: int = N_DIST_BUCKETS, n_dir: int = N_DIR_BUCKETS) -> torch.Tensor:
    """Initialize 2D hex spatial bias awake from step 1 (no zero-init, gentle distance prior)."""
    bias = torch.zeros(n_heads, n_dist, n_dir, dtype=torch.float32)
    dists = torch.arange(n_dist, dtype=torch.float32)
    # Distance decay slopes across heads so spatial locality starts alive while staying learnable
    slopes = torch.linspace(-0.22, -0.08, steps=n_heads, dtype=torch.float32)
    for h in range(n_heads):
        # Buckets 0..9 decay gently with hex distance; NON_SPATIAL (10) starts near 0
        bias[h, :NON_SPATIAL_DIST, :] = slopes[h] * dists[:NON_SPATIAL_DIST].unsqueeze(-1)
        # Small deterministic directional symmetry break across sextants
        sextant_pattern = torch.linspace(-0.04, 0.04, steps=n_dir, dtype=torch.float32) * (1.0 if h % 2 == 0 else -1.0)
        bias[h, :NON_SPATIAL_DIST, :] += sextant_pattern.unsqueeze(0)
    return bias


def _masked_softmax(scores: torch.Tensor, key_mask: torch.Tensor) -> torch.Tensor:
    """Numerically safe masked softmax over last dim (`key_mask` broadcastable to `scores`)."""
    # Ensure at least one key is unmasked per query row to prevent NaN on degenerate all-masked rows
    any_valid = key_mask.any(dim=-1, keepdim=True)
    safe_mask = torch.where(any_valid, key_mask, torch.ones_like(key_mask, dtype=torch.bool))
    neg_val = -1e4 if scores.dtype in (torch.float16, torch.bfloat16) else -1e9
    masked = scores.masked_fill(~safe_mask, neg_val)
    probs = F.softmax(masked.float(), dim=-1).to(dtype=scores.dtype)
    probs = torch.where(any_valid, probs, torch.zeros_like(probs))
    return probs


# ============================================================================
# PureCivFormer Blocks (World Self-Attention, PMA_4, Action Decoder)
# ============================================================================

class WorldSelfAttentionBlock(nn.Module):
    """Pre-RMSNorm Self-Attention + 2D Hex Spatial Bias + SwiGLU (NO GTrXL gates)."""

    def __init__(
        self,
        d_model: int = D_MODEL,
        n_heads: int = N_HEADS,
        d_ffn: int = D_FFN_WORLD,
        out_init_scale: float = 1.0 / math.sqrt(8.0),
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_head = self.d_model // self.n_heads
        self.scale = 1.0 / math.sqrt(float(self.d_head))

        self.norm1 = RMSNorm(self.d_model, eps=RMS_EPS)
        self.qkv = nn.Linear(self.d_model, 3 * self.d_model, bias=False)
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=False)

        # Additive per-head 2D Hex Relative Spatial Bias: [H, 11, 7] + [H, 4]
        self.hex_bias_geom = nn.Parameter(_init_hex_spatial_bias(self.n_heads))
        self.hex_bias_rel = nn.Parameter(torch.linspace(0.12, -0.12, steps=N_REL_BUCKETS).repeat(self.n_heads, 1))

        self.norm2 = RMSNorm(self.d_model, eps=RMS_EPS)
        self.ffn = SwiGLU(self.d_model, d_ffn, out_init_scale=out_init_scale)

        self._init_weights(out_init_scale)

    def _init_weights(self, out_init_scale: float) -> None:
        # Sharp Q/K init (sqrt(1.5 / d_model)) keeps initial attention entropy selective (~0.6-0.8)
        nn.init.normal_(self.qkv.weight, mean=0.0, std=math.sqrt(1.5 / float(self.d_model)))
        nn.init.normal_(self.out_proj.weight, mean=0.0, std=float(out_init_scale) / math.sqrt(float(self.d_model)))

    def forward(
        self,
        x: torch.Tensor,
        world_mask: torch.Tensor,
        b_dist: torch.Tensor,
        b_dir: torch.Tensor,
        world_rel: torch.Tensor,
        return_attn: bool = False,
        use_sdpa: Optional[bool] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, L, D = x.shape
        H, Dh = self.n_heads, self.d_head

        h = self.norm1(x)
        qkv = self.qkv(h).view(B, L, 3, H, Dh)
        q = qkv[:, :, 0].transpose(1, 2)  # [B, H, L, Dh]
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)

        # Additive 2D hex relative spatial bias + relation bias (zero-contention bincount backward on CUDA!)
        flat_geom_idx = (b_dist * N_DIR_BUCKETS + b_dir).clamp(0, N_DIST_BUCKETS * N_DIR_BUCKETS - 1)  # [B, L, L]
        geom_flat = self.hex_bias_geom.view(H, N_DIST_BUCKETS * N_DIR_BUCKETS)  # [H, 77]
        geom_bias = _fast_bias_lookup(geom_flat, flat_geom_idx)  # [B, H, L, L]

        rel_idx = world_rel.to(dtype=torch.long).clamp(0, N_REL_BUCKETS - 1)  # [B, L, L]
        rel_bias = _fast_bias_lookup(self.hex_bias_rel, rel_idx)  # [B, H, L, L]

        key_mask = world_mask.to(dtype=torch.bool).view(B, 1, 1, L)
        effective_sdpa = (q.is_cuda if use_sdpa is None else bool(use_sdpa)) and (not return_attn)
        if effective_sdpa:
            any_valid = key_mask.any(dim=-1, keepdim=True)
            safe_mask = torch.where(any_valid, key_mask, torch.ones_like(key_mask))
            neg_val = -1e4 if q.dtype in (torch.float16, torch.bfloat16) else -1e9
            attn_bias = (geom_bias + rel_bias).to(dtype=q.dtype).masked_fill(~safe_mask, neg_val)
            ctx_h = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
            ctx_h = torch.where(any_valid, ctx_h, torch.zeros_like(ctx_h))
            ctx = ctx_h.transpose(1, 2).contiguous().view(B, L, D)
            attn = None
        else:
            scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # [B, H, L, L]
            scores = scores + geom_bias.to(dtype=scores.dtype) + rel_bias.to(dtype=scores.dtype)
            attn = _masked_softmax(scores, key_mask)
            ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, L, D)
        x = x + self.out_proj(ctx)
        x = x + self.ffn(self.norm2(x))
        # Zero padded slots cleanly
        x = x * world_mask.to(dtype=x.dtype).unsqueeze(-1)
        return x, (attn if return_attn else None)


class PoolingByMultiheadAttention(nn.Module):
    """PMA_4 pooling over `H_world [B, L, D]` -> compact `[B, D]` summary."""

    def __init__(self, d_model: int = D_MODEL, n_heads: int = N_HEADS, n_seeds: int = PMA_SEEDS) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_head = self.d_model // self.n_heads
        self.n_seeds = int(n_seeds)
        self.scale = 1.0 / math.sqrt(float(self.d_head))

        self.seeds = nn.Parameter(torch.randn(self.n_seeds, self.d_model) * (1.0 / math.sqrt(float(self.d_model))))
        self.norm_q = RMSNorm(self.d_model, eps=RMS_EPS)
        self.norm_kv = RMSNorm(self.d_model, eps=RMS_EPS)
        self.q_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.kv_proj = nn.Linear(self.d_model, 2 * self.d_model, bias=False)
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.summary_proj = nn.Linear(self.n_seeds * self.d_model, self.d_model)

        nn.init.normal_(self.q_proj.weight, mean=0.0, std=1.0 / math.sqrt(float(self.d_model)))
        nn.init.normal_(self.kv_proj.weight, mean=0.0, std=1.0 / math.sqrt(float(self.d_model)))
        nn.init.normal_(self.out_proj.weight, mean=0.0, std=1.0 / math.sqrt(float(self.d_model)))
        nn.init.normal_(self.summary_proj.weight, mean=0.0, std=1.0 / math.sqrt(float(self.n_seeds * self.d_model)))
        nn.init.zeros_(self.summary_proj.bias)

    def forward(
        self,
        h_world: torch.Tensor,
        world_mask: torch.Tensor,
        use_sdpa: Optional[bool] = None,
    ) -> torch.Tensor:
        B, L, D = h_world.shape
        H, Dh, S = self.n_heads, self.d_head, self.n_seeds

        q_in = self.norm_q(self.seeds).unsqueeze(0).expand(B, S, D)
        kv_in = self.norm_kv(h_world)

        q = self.q_proj(q_in).view(B, S, H, Dh).transpose(1, 2)  # [B, H, S, Dh]
        kv = self.kv_proj(kv_in).view(B, L, 2, H, Dh)
        k = kv[:, :, 0].transpose(1, 2)  # [B, H, L, Dh]
        v = kv[:, :, 1].transpose(1, 2)

        key_mask = world_mask.to(dtype=torch.bool).view(B, 1, 1, L)
        effective_sdpa = q.is_cuda if use_sdpa is None else bool(use_sdpa)
        if effective_sdpa:
            any_valid = key_mask.any(dim=-1, keepdim=True)
            safe_mask = torch.where(any_valid, key_mask, torch.ones_like(key_mask))
            out_h = F.scaled_dot_product_attention(q, k, v, attn_mask=safe_mask)
            out_h = torch.where(any_valid, out_h, torch.zeros_like(out_h))
            out = out_h.transpose(1, 2).contiguous().view(B, S, D)
        else:
            scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
            attn = _masked_softmax(scores, key_mask)
            out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, S, D)
        out = self.out_proj(out) + q_in
        return self.summary_proj(out.reshape(B, S * D))


class ActionDecoderBlock(nn.Module):
    """Unified Action Decoder Layer: Cand Self-Attn -> Cand-to-World Cross-Attn -> SwiGLU."""

    def __init__(
        self,
        d_model: int = D_MODEL,
        n_heads: int = N_HEADS,
        d_ffn: int = D_FFN_ACTION,
        out_init_scale: float = 1.0 / math.sqrt(8.0),
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_head = self.d_model // self.n_heads
        self.scale = 1.0 / math.sqrt(float(self.d_head))

        # (a) Candidate-to-Candidate Self-Attention (masked)
        self.norm_sa = RMSNorm(self.d_model, eps=RMS_EPS)
        self.sa_qkv = nn.Linear(self.d_model, 3 * self.d_model, bias=False)
        self.sa_out = nn.Linear(self.d_model, self.d_model, bias=False)

        # (b) Candidate-to-World Cross-Attention (over H_world[64] + live [ACT])
        self.norm_ca_q = RMSNorm(self.d_model, eps=RMS_EPS)
        self.norm_ca_kv = RMSNorm(self.d_model, eps=RMS_EPS)
        self.ca_q = nn.Linear(self.d_model, self.d_model, bias=False)
        self.ca_kv = nn.Linear(self.d_model, 2 * self.d_model, bias=False)
        self.ca_out = nn.Linear(self.d_model, self.d_model, bias=False)
        self.ca_hex_bias_geom = nn.Parameter(_init_hex_spatial_bias(self.n_heads))

        # (c) SwiGLU FFN
        self.norm_ffn = RMSNorm(self.d_model, eps=RMS_EPS)
        self.ffn = SwiGLU(self.d_model, d_ffn, out_init_scale=out_init_scale)

        self._init_weights(out_init_scale)

    def _init_weights(self, out_init_scale: float) -> None:
        inv_d = 1.0 / math.sqrt(float(self.d_model))
        qk_std = math.sqrt(1.5 / float(self.d_model))
        nn.init.normal_(self.sa_qkv.weight, mean=0.0, std=qk_std)
        nn.init.normal_(self.sa_out.weight, mean=0.0, std=float(out_init_scale) * inv_d)
        nn.init.normal_(self.ca_q.weight, mean=0.0, std=qk_std)
        nn.init.normal_(self.ca_kv.weight, mean=0.0, std=qk_std)
        nn.init.normal_(self.ca_out.weight, mean=0.0, std=float(out_init_scale) * inv_d)

    def forward(
        self,
        c: torch.Tensor,
        cand_mask: torch.Tensor,
        kv_tokens: torch.Tensor,
        kv_mask: torch.Tensor,
        ca_b_dist: torch.Tensor,
        ca_b_dir: torch.Tensor,
        return_attn: bool = False,
        use_sdpa: Optional[bool] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, K, D = c.shape
        L_kv = kv_tokens.shape[1]
        H, Dh = self.n_heads, self.d_head

        # (a) Masked Candidate-to-Candidate Self-Attention
        c_norm = self.norm_sa(c)
        qkv = self.sa_qkv(c_norm).view(B, K, 3, H, Dh)
        q = qkv[:, :, 0].transpose(1, 2)  # [B, H, K, Dh]
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        sa_key_mask = cand_mask.to(dtype=torch.bool).view(B, 1, 1, K)
        sa_use_sdpa = q.is_cuda if use_sdpa is None else bool(use_sdpa)
        if sa_use_sdpa:
            sa_any = sa_key_mask.any(dim=-1, keepdim=True)
            sa_safe = torch.where(sa_any, sa_key_mask, torch.ones_like(sa_key_mask))
            sa_h = F.scaled_dot_product_attention(q, k, v, attn_mask=sa_safe)
            sa_h = torch.where(sa_any, sa_h, torch.zeros_like(sa_h))
            sa_ctx = sa_h.transpose(1, 2).contiguous().view(B, K, D)
        else:
            sa_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
            sa_attn = _masked_softmax(sa_scores, sa_key_mask)
            sa_ctx = torch.matmul(sa_attn, v).transpose(1, 2).contiguous().view(B, K, D)
        c = c + self.sa_out(sa_ctx)

        # (b) Candidate-to-World (+ live [ACT]) Cross-Attention with 2D hex spatial bias
        q_ca = self.ca_q(self.norm_ca_q(c)).view(B, K, H, Dh).transpose(1, 2)  # [B, H, K, Dh]
        kv_ca = self.ca_kv(self.norm_ca_kv(kv_tokens)).view(B, L_kv, 2, H, Dh)
        k_ca = kv_ca[:, :, 0].transpose(1, 2)  # [B, H, L_kv, Dh]
        v_ca = kv_ca[:, :, 1].transpose(1, 2)

        flat_geom_idx = (ca_b_dist * N_DIR_BUCKETS + ca_b_dir).clamp(0, N_DIST_BUCKETS * N_DIR_BUCKETS - 1)
        geom_flat = self.ca_hex_bias_geom.view(H, N_DIST_BUCKETS * N_DIR_BUCKETS)
        geom_bias = _fast_bias_lookup(geom_flat, flat_geom_idx)  # [B, H, K, L_kv]
        ca_key_mask = kv_mask.to(dtype=torch.bool).view(B, 1, 1, L_kv)
        ca_use_sdpa = (q_ca.is_cuda if use_sdpa is None else bool(use_sdpa)) and (not return_attn)
        if ca_use_sdpa:
            ca_any = ca_key_mask.any(dim=-1, keepdim=True)
            ca_safe = torch.where(ca_any, ca_key_mask, torch.ones_like(ca_key_mask))
            neg_val = -1e4 if q_ca.dtype in (torch.float16, torch.bfloat16) else -1e9
            ca_bias = geom_bias.to(dtype=q_ca.dtype).masked_fill(~ca_safe, neg_val)
            ca_h = F.scaled_dot_product_attention(q_ca, k_ca, v_ca, attn_mask=ca_bias)
            ca_h = torch.where(ca_any, ca_h, torch.zeros_like(ca_h))
            ca_ctx = ca_h.transpose(1, 2).contiguous().view(B, K, D)
            ca_attn = None
        else:
            ca_scores = torch.matmul(q_ca, k_ca.transpose(-2, -1)) * self.scale  # [B, H, K, L_kv]
            ca_scores = ca_scores + geom_bias.to(dtype=ca_scores.dtype)
            ca_attn = _masked_softmax(ca_scores, ca_key_mask)
            ca_ctx = torch.matmul(ca_attn, v_ca).transpose(1, 2).contiguous().view(B, K, D)
        c = c + self.ca_out(ca_ctx)

        # (c) SwiGLU FFN
        c = c + self.ffn(self.norm_ffn(c))
        c = c * cand_mask.to(dtype=c.dtype).unsqueeze(-1)
        return c, (ca_attn if return_attn else None)


# ============================================================================
# Training-Only Critic & Auxiliary Heads (NEVER Exported to .cvfc)
# ============================================================================

class TrainingCriticAndAuxHeads(nn.Module):
    """Training-only dual HL-Gauss critics + victory-clock + per-entity + masked-recon heads.

    Backprop flows directly into the World Encoder from Step 1 (NEVER detached!).
    """

    def __init__(
        self,
        d_model: int = D_MODEL,
        d_mem: int = D_MEM,
        d_world_in: int = D_WORLD_IN,
        hl_bins: int = HL_BINS,
        v_win_min: float = V_WIN_MIN,
        v_win_max: float = V_WIN_MAX,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_mem = int(d_mem)
        self.d_world_in = int(d_world_in)
        self.hl_bins = int(hl_bins)
        self.v_win_min: float = float(v_win_min)
        self.v_win_max: float = float(v_win_max)
        if not (math.isfinite(self.v_win_min) and math.isfinite(self.v_win_max) and self.v_win_max > self.v_win_min):
            raise ValueError(f"Invalid V_win HL-Gauss range: [{v_win_min}, {v_win_max}]")

        # HL-Gauss uniform bin supports & sigmas (0.75 * bin_width per Farebrother et al.)
        win_sup = torch.linspace(self.v_win_min, self.v_win_max, steps=self.hl_bins, dtype=torch.float32)
        shape_sup = torch.linspace(V_SHAPE_MIN, V_SHAPE_MAX, steps=self.hl_bins, dtype=torch.float32)
        self.register_buffer("win_supports", win_sup, persistent=False)
        self.register_buffer("shape_supports", shape_sup, persistent=False)
        self.win_sigma: float = 0.75 * float((self.v_win_max - self.v_win_min) / max(self.hl_bins - 1, 1))
        self.shape_sigma: float = 0.75 * float((V_SHAPE_MAX - V_SHAPE_MIN) / max(self.hl_bins - 1, 1))

        # Empire critic trunk taking [H_EMP (128) || mem_next (64) || world_summary (128)] = 320
        d_in = 2 * self.d_model + self.d_mem
        self.critic_fc1 = nn.Linear(d_in, 256)
        self.critic_norm1 = RMSNorm(256, eps=RMS_EPS)
        self.critic_fc2 = nn.Linear(256, 256)
        self.critic_norm2 = RMSNorm(256, eps=RMS_EPS)
        self.v_win_head = nn.Linear(256, self.hl_bins)
        self.v_shape_head = nn.Linear(256, self.hl_bins)
        self.rank_head = nn.Linear(256, N_FINAL_RANKS)

        # Victory-Clock / 5-way Win-Type / T+25 & T+50 Real-VTS / 20T Capital-Risk Aux heads
        self.aux_trunk = nn.Sequential(
            nn.Linear(d_in, 128),
            RMSNorm(128, eps=RMS_EPS),
            nn.SiLU(),
        )
        self.clock_head = nn.Linear(128, 1)
        self.win_type_head = nn.Linear(128, N_WIN_TYPES)
        self.vts_future_head = nn.Linear(128, 2)  # [T+25 VTS, T+50 VTS]
        self.cap_risk_20t_head = nn.Linear(128, 1)  # P(currently held capital captured in <=20T)

        # Per-Entity Survival/Threat Aux head (directly on H_world[i]!)
        # 4 binary targets: [unit dies 3T, city lost 10T, opp war 10T, site founded 15T]
        self.ent_aux_fc1 = nn.Linear(self.d_model, 64)
        self.ent_aux_fc2 = nn.Linear(64, N_ENTITY_AUX_TARGETS)

        # BC-Only Masked-Entity Reconstruction head (directly on H_world[i]!)
        self.mask_recon_fc1 = nn.Linear(self.d_model, self.d_model)
        self.mask_recon_fc2 = nn.Linear(self.d_model, self.d_world_in)
        self.mask_token_emb = nn.Parameter(torch.randn(self.d_model) * (1.0 / math.sqrt(float(self.d_model))))

    def _load_from_state_dict(
        self,
        state_dict: Dict[str, Any],
        prefix: str,
        local_metadata: Dict[str, Any],
        strict: bool,
        missing_keys: List[str],
        unexpected_keys: List[str],
        error_msgs: List[str],
    ) -> None:
        # Backward compatibility with pre-cap_risk_20t .pt checkpoints (e.g., Arm D):
        # keep freshly initialized cap_risk_20t_head parameters when absent from state_dict.
        for param_name in ("weight", "bias"):
            key = f"{prefix}cap_risk_20t_head.{param_name}"
            if key not in state_dict:
                param = getattr(self.cap_risk_20t_head, param_name)
                if param is not None:
                    state_dict[key] = param.detach().clone()
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def configure_v_win_range(self, v_win_min: float, v_win_max: float) -> None:
        """Update `V_win` HL-Gauss bin supports & sigma cleanly without touching `.cvfc` weights."""
        v_min = float(v_win_min)
        v_max = float(v_win_max)
        if not (math.isfinite(v_min) and math.isfinite(v_max) and v_max > v_min):
            raise ValueError(f"Invalid V_win HL-Gauss range: [{v_win_min}, {v_win_max}]")
        self.v_win_min = v_min
        self.v_win_max = v_max
        dev = self.win_supports.device
        self.win_supports.copy_(
            torch.linspace(v_min, v_max, steps=self.hl_bins, dtype=torch.float32, device=dev)
        )
        self.win_sigma = 0.75 * float((v_max - v_min) / max(self.hl_bins - 1, 1))

    def expected_v_win(self, logits: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits.float(), dim=-1)
        return (probs * self.win_supports.to(device=logits.device)).sum(dim=-1)

    def expected_v_shape(self, logits: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits.float(), dim=-1)
        return (probs * self.shape_supports.to(device=logits.device)).sum(dim=-1)

    def forward(
        self,
        h_world: torch.Tensor,
        world_summary: torch.Tensor,
        mem_next: torch.Tensor,
        grad_scale_factor: float = 1.0,
        rl_critic_only: bool = False,
        include_cap_risk: bool = False,
    ) -> Dict[str, torch.Tensor]:
        # Scale grads optionally for RL (default 1.0 in BC), NEVER detached!
        hw = grad_scale(h_world, grad_scale_factor)
        ws = grad_scale(world_summary, grad_scale_factor)
        mn = grad_scale(mem_next, grad_scale_factor)

        h_emp = hw[:, WORLD_SLOT_EMP, :]
        state = torch.cat([h_emp, mn, ws], dim=-1)

        c = F.silu(self.critic_norm1(self.critic_fc1(state)))
        c = F.silu(self.critic_norm2(self.critic_fc2(c)))
        v_win_logits = self.v_win_head(c)
        v_shape_logits = self.v_shape_head(c)
        if rl_critic_only:
            out_rl: Dict[str, torch.Tensor] = {
                "v_win_logits": v_win_logits,
                "v_win": self.expected_v_win(v_win_logits),
                "v_shape_logits": v_shape_logits,
                "v_shape": self.expected_v_shape(v_shape_logits),
            }
            if include_cap_risk:
                a = self.aux_trunk(state)
                out_rl["cap_risk_20t_logit"] = self.cap_risk_20t_head(a).squeeze(-1)
            return out_rl
        rank_logits = self.rank_head(c)

        a = self.aux_trunk(state)
        clock_pred = self.clock_head(a).squeeze(-1)
        win_type_logits = self.win_type_head(a)
        vts_future_pred = self.vts_future_head(a)
        cap_risk_20t_logit = self.cap_risk_20t_head(a).squeeze(-1)

        ent_aux_logits = self.ent_aux_fc2(F.silu(self.ent_aux_fc1(hw)))
        mask_recon_pred = self.mask_recon_fc2(F.silu(self.mask_recon_fc1(hw)))

        return {
            "v_win_logits": v_win_logits,
            "v_win": self.expected_v_win(v_win_logits),
            "v_shape_logits": v_shape_logits,
            "v_shape": self.expected_v_shape(v_shape_logits),
            "rank_logits": rank_logits,
            "clock_pred": clock_pred,
            "win_type_logits": win_type_logits,
            "vts_future_pred": vts_future_pred,
            "cap_risk_20t_logit": cap_risk_20t_logit,
            "ent_aux_logits": ent_aux_logits,
            "mask_recon_pred": mask_recon_pred,
        }


# ============================================================================
# Shared Base Mixin for Input Tokenization, Logit Head & .cvfc Utilities
# ============================================================================

class _CivFormerBase(nn.Module):
    """Shared input encoders, FiLM candidate tokenizer, logit head, and critic/aux heads."""

    arch_type: int = ARCH_PURE_CIVFORMER

    def __init__(
        self,
        d_model: int = D_MODEL,
        n_heads: int = N_HEADS,
        world_layers: int = WORLD_LAYERS,
        action_layers: int = ACTION_LAYERS,
        d_ffn_world: int = D_FFN_WORLD,
        d_ffn_action: int = D_FFN_ACTION,
        l_world: int = L_WORLD,
        d_world_in: int = D_WORLD_IN,
        d_mem: int = D_MEM,
        n_plans: int = N_PLANS,
        n_subsystems: int = N_SUBSYSTEMS,
        n_verbs: int = N_VERBS,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.world_layers = int(world_layers)
        self.action_layers = int(action_layers)
        self.d_ffn_world = int(d_ffn_world)
        self.d_ffn_action = int(d_ffn_action)
        self.l_world = int(l_world)
        self.d_world_in = int(d_world_in)
        self.d_mem = int(d_mem)
        self.n_plans = int(n_plans)
        self.n_subsystems = int(n_subsystems)
        self.n_verbs = int(n_verbs)

        # World input projection + type embedding + Pre-RMSNorm
        self.world_in_fc1 = nn.Linear(self.d_world_in, self.d_model)
        self.world_in_fc2 = nn.Linear(self.d_model, self.d_model)
        self.world_type_emb = nn.Embedding(NUM_WORLD_TYPES, self.d_model)
        self.world_in_norm = RMSNorm(self.d_model, eps=RMS_EPS)

        # Turn-level [MEM] projection + Differentiable 10-way [PLAN] posture token
        self.mem_to_tok = nn.Linear(self.d_mem, self.d_model)
        self.plan_fc1 = nn.Linear(self.d_model + self.d_mem, self.d_model)
        self.plan_fc2 = nn.Linear(self.d_model, self.n_plans)
        self.plan_basis = nn.Parameter(
            torch.randn(self.n_plans, self.d_model) * (1.0 / math.sqrt(float(self.d_model)))
        )

        # Final World norm + Turn-level GRU [MEM]
        self.world_final_norm = RMSNorm(self.d_model, eps=RMS_EPS)
        self.mem_gru = nn.GRUCell(2 * self.d_model, self.d_mem)

        # Live [ACT] token encoder
        self.act_fc1 = nn.Linear(D_ACT_IN, self.d_model)
        self.act_fc2 = nn.Linear(self.d_model, self.d_model)
        self.act_norm = RMSNorm(self.d_model, eps=RMS_EPS)

        # Unified Candidate tokenization (zero CP base_score!)
        self.cand_fc1 = nn.Linear(D_CAND_IN, self.d_model)
        self.cand_fc2 = nn.Linear(self.d_model, self.d_model)
        self.sub_emb = nn.Embedding(self.n_subsystems, self.d_model)
        self.verb_emb = nn.Embedding(self.n_verbs, self.d_model)
        self.rel_act_emb = nn.Embedding(N_DIST_BUCKETS * N_DIR_BUCKETS, self.d_model)
        self.ptr_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.null_ptr_emb = nn.Parameter(torch.randn(self.d_model) * (1.0 / math.sqrt(float(self.d_model))))
        self.cand_in_norm = RMSNorm(self.d_model, eps=RMS_EPS)
        self.sub_film_gamma = nn.Embedding(self.n_subsystems, self.d_model)
        self.sub_film_beta = nn.Embedding(self.n_subsystems, self.d_model)

        # Shared Scalar Logit Head (Section 2.4)
        self.logit_norm = RMSNorm(self.d_model, eps=RMS_EPS)
        self.logit_hid = nn.Linear(self.d_model, self.d_model)
        self.logit_out = nn.Linear(self.d_model, 1)
        self.act_q = nn.Linear(self.d_model, D_HEAD, bias=False)
        self.cand_k = nn.Linear(self.d_model, D_HEAD, bias=False)
        # Calibrated per-subsystem inverse temperature 1/T_d (folded post-BC)
        self.domain_temp_scale = nn.Parameter(torch.ones(self.n_subsystems, dtype=torch.float32))

        # Training-Only Critic & Aux Heads (NOT exported to .cvfc)
        self.training_heads = TrainingCriticAndAuxHeads(
            d_model=self.d_model,
            d_mem=self.d_mem,
            d_world_in=self.d_world_in,
            hl_bins=HL_BINS,
        )

        # Non-persistent 4x4 LUT buffer for compact world_side -> world_rel expansion
        # (never exported to .cvfc or state_dict)
        self.register_buffer("_world_side_rel_lut", _WORLD_SIDE_REL_LUT.clone(), persistent=False)
        self.use_sdpa: Optional[bool] = None

        self._init_shared_weights()

    def _init_shared_weights(self) -> None:
        inv_d = 1.0 / math.sqrt(float(self.d_model))
        for lin in (
            self.world_in_fc1,
            self.world_in_fc2,
            self.mem_to_tok,
            self.plan_fc1,
            self.plan_fc2,
            self.act_fc1,
            self.act_fc2,
            self.cand_fc1,
            self.cand_fc2,
            self.logit_hid,
            self.logit_out,
        ):
            nn.init.xavier_uniform_(lin.weight)
            if lin.bias is not None:
                nn.init.zeros_(lin.bias)
        nn.init.normal_(self.ptr_proj.weight, mean=0.0, std=inv_d)
        nn.init.normal_(self.act_q.weight, mean=0.0, std=inv_d)
        nn.init.normal_(self.cand_k.weight, mean=0.0, std=inv_d)

        for emb in (self.world_type_emb, self.sub_emb, self.verb_emb, self.rel_act_emb):
            nn.init.normal_(emb.weight, mean=0.0, std=inv_d)

        # FiLM starts at exact identity: (1 + 0) * RMSNorm(base) + 0
        nn.init.zeros_(self.sub_film_gamma.weight)
        nn.init.zeros_(self.sub_film_beta.weight)

    def _build_world_input_tokens(
        self,
        world_feat: torch.Tensor,
        world_type: Optional[torch.Tensor],
        world_mask: torch.Tensor,
        mem_prev: Optional[torch.Tensor],
        masked_token_bool: Optional[torch.Tensor] = None,
        plan_probs_override: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build `[B, L, D]` initial world tokens with `[EMP]`, `[MEM]`, `[PLAN]` slots."""
        B, L, _ = world_feat.shape
        device = world_feat.device
        dtype = world_feat.dtype
        resolved_type = _resolve_world_type(world_type, B, L, device)

        if mem_prev is None:
            mem = torch.zeros(B, self.d_mem, device=device, dtype=dtype)
        else:
            mem = mem_prev.to(device=device, dtype=dtype)

        # Project raw features
        tok = self.world_in_fc2(F.silu(self.world_in_fc1(world_feat)))

        # Optional BC masked-entity replacement (only on non-special slots when requested)
        if masked_token_bool is not None:
            m_tok = masked_token_bool.to(device=device, dtype=torch.bool).unsqueeze(-1)
            mask_emb = self.training_heads.mask_token_emb.to(device=device, dtype=tok.dtype).view(1, 1, -1)
            tok = torch.where(m_tok, mask_emb.expand_as(tok), tok)

        # Compute [MEM] token and differentiable 10-way [PLAN] posture from [EMP]_raw + mem_prev
        h_emp_raw = tok[:, WORLD_SLOT_EMP, :]
        h_mem_tok = self.mem_to_tok(mem)
        plan_logits = self.plan_fc2(F.silu(self.plan_fc1(torch.cat([h_emp_raw, mem], dim=-1))))
        if plan_probs_override is not None:
            ppo = plan_probs_override.to(device=device, dtype=dtype)
            ppo_valid = torch.isfinite(ppo).all(dim=-1, keepdim=True) & (ppo.sum(dim=-1, keepdim=True) > 0.5)
            soft_plan = F.softmax(plan_logits.float(), dim=-1).to(dtype=dtype)
            plan_probs = torch.where(ppo_valid, ppo, soft_plan)
        else:
            plan_probs = F.softmax(plan_logits.float(), dim=-1).to(dtype=dtype)
        h_plan_tok = torch.matmul(plan_probs, self.plan_basis.to(dtype=dtype))

        # Inject [MEM] at slot 1 and [PLAN] at slot 2 without mutating autograd leaf tensors in-place
        if L > WORLD_SLOT_PLAN:
            tok = torch.cat(
                [
                    tok[:, :WORLD_SLOT_MEM, :],
                    h_mem_tok.unsqueeze(1),
                    h_plan_tok.unsqueeze(1),
                    tok[:, WORLD_SLOT_PLAN + 1 :, :],
                ],
                dim=1,
            )
        elif L > WORLD_SLOT_MEM:
            tok = torch.cat([tok[:, :WORLD_SLOT_MEM, :], h_mem_tok.unsqueeze(1)], dim=1)

        type_idx = resolved_type.clamp(0, NUM_WORLD_TYPES - 1)
        tok = self.world_in_norm(tok + self.world_type_emb(type_idx))
        tok = tok * world_mask.to(dtype=dtype).unsqueeze(-1)
        return tok, mem, plan_probs, plan_logits

    def _encode_act_and_candidates(
        self,
        H_world: torch.Tensor,
        world_mask: torch.Tensor,
        act_feat: torch.Tensor,
        sub_id: torch.Tensor,
        cand_feat: torch.Tensor,
        cand_verb: torch.Tensor,
        cand_ptr: torch.Tensor,
        cand_rel_qr: torch.Tensor,
        cand_mask: torch.Tensor,
        cand_feat_dropout: float = 0.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Construct live `[ACT]` token `[B, D]` and FiLM-conditioned candidate tokens `[B, K, D]`."""
        B, K, _ = cand_feat.shape
        L = H_world.shape[1]
        dtype = H_world.dtype

        h_act = self.act_norm(self.act_fc2(F.silu(self.act_fc1(act_feat.to(dtype=dtype)))))

        cf = cand_feat.to(dtype=dtype)
        if cand_feat_dropout > 0.0 and self.training:
            cf = F.dropout(cf, p=cand_feat_dropout, training=True)
        h_cf = self.cand_fc2(F.silu(self.cand_fc1(cf)))

        sub_idx = sub_id.to(dtype=torch.long).clamp(0, self.n_subsystems - 1)  # [B]
        verb_idx = cand_verb.to(dtype=torch.long).clamp(0, self.n_verbs - 1)   # [B, K]

        b_dist_act, b_dir_act = compute_hex_rel_indices(cand_rel_qr)
        rel_idx = (b_dist_act * N_DIR_BUCKETS + b_dir_act).clamp(0, N_DIST_BUCKETS * N_DIR_BUCKETS - 1)

        # Pointer gather with Dead-Entity Guard Mask: invalid / dead slots fall back to null_ptr_emb
        ptr_raw = cand_ptr.to(dtype=torch.long)  # [B, K]
        ptr_in_bounds = (ptr_raw >= 0) & (ptr_raw < L)
        ptr_safe = ptr_raw.clamp(0, L - 1)
        gather_idx = ptr_safe.unsqueeze(-1).expand(B, K, self.d_model)
        gathered_world = torch.gather(H_world, dim=1, index=gather_idx)  # [B, K, D]
        gathered_alive = torch.gather(world_mask.to(dtype=torch.bool), dim=1, index=ptr_safe)  # [B, K]
        ptr_valid = (ptr_in_bounds & gathered_alive).unsqueeze(-1)

        h_ptr_world = self.ptr_proj(gathered_world)
        h_null = self.null_ptr_emb.to(dtype=dtype).view(1, 1, self.d_model).expand(B, K, self.d_model)
        h_ptr = torch.where(ptr_valid, h_ptr_world, h_null)

        base = (
            h_cf
            + self.sub_emb(sub_idx).unsqueeze(1)
            + self.verb_emb(verb_idx)
            + self.rel_act_emb(rel_idx)
            + h_ptr
        )
        gamma = self.sub_film_gamma(sub_idx).unsqueeze(1)
        beta = self.sub_film_beta(sub_idx).unsqueeze(1)
        c = (1.0 + gamma) * self.cand_in_norm(base) + beta
        c = c * cand_mask.to(dtype=dtype).unsqueeze(-1)
        return h_act, c

    def _compute_logits(
        self,
        c: torch.Tensor,
        h_act: torch.Tensor,
        sub_id: torch.Tensor,
        cand_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Shared scalar logit head + bilinear `[ACT]` dot product + calibrated domain scale."""
        mlp_logit = self.logit_out(F.silu(self.logit_hid(self.logit_norm(c)))).squeeze(-1)  # [B, K]
        q_act = self.act_q(h_act)  # [B, D_HEAD]
        k_cand = self.cand_k(c)    # [B, K, D_HEAD]
        bilin = torch.einsum("bd,bkd->bk", q_act, k_cand) / math.sqrt(float(D_HEAD))

        sub_idx = sub_id.to(dtype=torch.long).clamp(0, self.n_subsystems - 1)
        scale = self.domain_temp_scale[sub_idx].clamp(min=0.10, max=4.0).to(dtype=mlp_logit.dtype).unsqueeze(-1)
        logits = (mlp_logit + bilin) * scale

        legal = cand_mask.to(dtype=torch.bool)
        neg_val = -1e4 if logits.dtype in (torch.float16, torch.bfloat16) else -1e9
        return logits.masked_fill(~legal, neg_val)

    def _world_summary(self, H_world: torch.Tensor, world_mask: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def compute_critic_and_aux(
        self,
        H_world: torch.Tensor,
        world_mask: torch.Tensor,
        mem_next: torch.Tensor,
        grad_scale_factor: float = 1.0,
        *,
        rl_critic_only: bool = False,
        include_cap_risk: bool = False,
        world_summary: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Compute training-only HL-Gauss critics (+ optional BC/cap-risk aux heads).

        When grad_scale_factor == 0.0 (Stage A critic-only warmup), compute/use world_summary under
        torch.no_grad() so world_pma.grad stays None (preventing AdamW weight_decay from erasing world_pma!).
        """
        if float(grad_scale_factor) == 0.0:
            if world_summary is not None:
                ws = world_summary.detach()
            else:
                with torch.no_grad():
                    ws = self._world_summary(H_world, world_mask)
            return self.training_heads(
                H_world.detach(), ws.detach(), mem_next.detach(),
                grad_scale_factor=0.0, rl_critic_only=rl_critic_only,
                include_cap_risk=include_cap_risk,
            )
        ws = world_summary if world_summary is not None else self._world_summary(H_world, world_mask)
        return self.training_heads(
            H_world, ws, mem_next,
            grad_scale_factor=grad_scale_factor, rl_critic_only=rl_critic_only,
            include_cap_risk=include_cap_risk,
        )

    def count_inference_params(self) -> int:
        return sum(t.numel() for _, t in self.iter_inference_tensors())

    def count_total_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def iter_inference_tensors(self) -> List[Tuple[str, torch.Tensor]]:
        raise NotImplementedError

    def get_spatial_bias_parameters(self) -> List[torch.Tensor]:
        return []

    def forward(
        self,
        world_feat: torch.Tensor,
        world_type: Optional[torch.Tensor] = None,
        world_mask: Optional[torch.Tensor] = None,
        world_hex_qr: Optional[torch.Tensor] = None,
        world_rel: Optional[torch.Tensor] = None,
        mem_prev: Optional[torch.Tensor] = None,
        act_feat: Optional[torch.Tensor] = None,
        act_qr: Optional[torch.Tensor] = None,
        sub_id: Optional[torch.Tensor] = None,
        cand_feat: Optional[torch.Tensor] = None,
        cand_verb: Optional[torch.Tensor] = None,
        cand_ptr: Optional[torch.Tensor] = None,
        cand_rel_qr: Optional[torch.Tensor] = None,
        cand_mask: Optional[torch.Tensor] = None,
        map_w: int = 0,
        with_training_heads: bool = False,
        grad_scale_factor: float = 1.0,
        *,
        world_side: Optional[torch.Tensor] = None,
        world_qr: Optional[torch.Tensor] = None,
        use_sdpa: Optional[bool] = None,
    ) -> Dict[str, torch.Tensor]:
        if world_mask is None:
            raise ValueError("forward requires world_mask")
        eff_world_qr = world_hex_qr if world_hex_qr is not None else world_qr
        if eff_world_qr is None:
            raise ValueError("forward requires world_hex_qr (or alias world_qr)")
        H_world, mem_next, plan_probs = self.encode_world(
            world_feat,
            world_type,
            world_mask,
            eff_world_qr,
            world_rel,
            mem_prev,
            world_side=world_side,
            map_w=map_w,
            use_sdpa=use_sdpa,
        )
        logits = self.score_actions(
            H_world,
            world_mask,
            eff_world_qr,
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
        )
        out: Dict[str, torch.Tensor] = {
            "logits": logits,
            "H_world": H_world,
            "mem_next": mem_next,
            "plan_probs": plan_probs,
        }
        if with_training_heads:
            out.update(self.compute_critic_and_aux(H_world, world_mask, mem_next, grad_scale_factor=grad_scale_factor))
        return out


# ============================================================================
# 1. PureCivFormer (Unified Pure Transformer with 2D Hex Spatial Bias)
# ============================================================================

class PureCivFormer(_CivFormerBase):
    """Unified Pure Transformer for 100% Full-Control Civ 5 (~1.76M inference params)."""

    arch_type: int = ARCH_PURE_CIVFORMER

    def __init__(
        self,
        d_model: int = D_MODEL,
        n_heads: int = N_HEADS,
        world_layers: int = WORLD_LAYERS,
        action_layers: int = ACTION_LAYERS,
        d_ffn_world: int = D_FFN_WORLD,
        d_ffn_action: int = D_FFN_ACTION,
        l_world: int = L_WORLD,
        d_world_in: int = D_WORLD_IN,
        d_mem: int = D_MEM,
        n_plans: int = N_PLANS,
        n_subsystems: int = N_SUBSYSTEMS,
        n_verbs: int = N_VERBS,
    ) -> None:
        super().__init__(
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
        # 1/sqrt(2 * world_layers) = 1/sqrt(8) residual output-proj init
        world_out_scale = 1.0 / math.sqrt(float(max(2 * self.world_layers, 1)))
        action_out_scale = 1.0 / math.sqrt(float(max(2 * self.world_layers, 1)))

        self.world_blocks = nn.ModuleList(
            [
                WorldSelfAttentionBlock(
                    d_model=self.d_model,
                    n_heads=self.n_heads,
                    d_ffn=self.d_ffn_world,
                    out_init_scale=world_out_scale,
                )
                for _ in range(self.world_layers)
            ]
        )
        self.world_pma = PoolingByMultiheadAttention(
            d_model=self.d_model,
            n_heads=self.n_heads,
            n_seeds=PMA_SEEDS,
        )
        self.action_blocks = nn.ModuleList(
            [
                ActionDecoderBlock(
                    d_model=self.d_model,
                    n_heads=self.n_heads,
                    d_ffn=self.d_ffn_action,
                    out_init_scale=action_out_scale,
                )
                for _ in range(self.action_layers)
            ]
        )
        self._last_world_attns: List[torch.Tensor] = []
        self._last_action_attns: List[torch.Tensor] = []
        self._last_plan_logits: Optional[torch.Tensor] = None

    def _world_summary(self, H_world: torch.Tensor, world_mask: torch.Tensor) -> torch.Tensor:
        return self.world_pma(H_world, world_mask, use_sdpa=self.use_sdpa)

    def get_spatial_bias_parameters(self) -> List[torch.Tensor]:
        params: List[torch.Tensor] = []
        for blk in self.world_blocks:
            params.append(blk.hex_bias_geom)
        for blk in self.action_blocks:
            params.append(blk.ca_hex_bias_geom)
        return params

    def encode_world(
        self,
        world_feat: torch.Tensor,
        world_type: Optional[torch.Tensor] = None,
        world_mask: Optional[torch.Tensor] = None,
        world_hex_qr: Optional[torch.Tensor] = None,
        world_rel: Optional[torch.Tensor] = None,
        mem_prev: Optional[torch.Tensor] = None,
        *,
        world_side: Optional[torch.Tensor] = None,
        world_qr: Optional[torch.Tensor] = None,
        map_w: int = 0,
        masked_token_bool: Optional[torch.Tensor] = None,
        plan_probs_override: Optional[torch.Tensor] = None,
        capture_attn: bool = False,
        use_sdpa: Optional[bool] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run World Self-Attention Encoder once per dirty epoch for ANY bucket `L in {64, 96, 128, 192}`.

        Accepts either full `world_rel [B, L, L]` OR compact `world_side [B, L] int8`
        (expanding via exact 4x4 LUT with bit-exact parity). When `world_type` is `None`
        and `L == 64`, automatically infers legacy 64-slot token types from `WORLD_TYPE_RANGES`.

        Returns:
            `(H_world [B, L, D], mem_next [B, d_mem], plan_probs [B, 10])`
        """
        if world_mask is None:
            raise ValueError("encode_world requires world_mask")
        eff_world_qr = world_hex_qr if world_hex_qr is not None else world_qr
        if eff_world_qr is None:
            raise ValueError("encode_world requires world_hex_qr (or alias world_qr)")
        if world_rel is None:
            if world_side is None:
                raise ValueError("encode_world requires either world_rel or world_side")
            world_rel = world_side_to_rel_matrix(
                world_side, world_mask=world_mask, lut=self._world_side_rel_lut
            )

        eff_sdpa = self.use_sdpa if use_sdpa is None else use_sdpa
        x, mem, plan_probs, plan_logits = self._build_world_input_tokens(
            world_feat,
            world_type,
            world_mask,
            mem_prev,
            masked_token_bool=masked_token_bool,
            plan_probs_override=plan_probs_override,
        )
        self._last_plan_logits = plan_logits

        b_dist, b_dir = compute_hex_bias_indices(eff_world_qr, eff_world_qr, map_w=map_w)
        attns: List[torch.Tensor] = []
        for blk in self.world_blocks:
            x, attn = blk(
                x, world_mask, b_dist, b_dir, world_rel,
                return_attn=capture_attn, use_sdpa=eff_sdpa,
            )
            if capture_attn and attn is not None:
                attns.append(attn)
        self._last_world_attns = attns

        H_world = self.world_final_norm(x) * world_mask.to(dtype=x.dtype).unsqueeze(-1)
        pma_summary = self.world_pma(H_world, world_mask, use_sdpa=eff_sdpa)
        self._last_pma_summary = pma_summary
        gru_in = torch.cat([H_world[:, WORLD_SLOT_EMP, :], pma_summary], dim=-1)
        mem_next = self.mem_gru(gru_in.float(), mem.float()).to(dtype=H_world.dtype)
        # V18 Actor-Gradient Fix: Inject live mem_next residual into [MEM] slot BEFORE action cross-attention
        # so BOTH world_pma AND mem_gru receive full end-to-end actor PPO policy gradient on every decision!
        # (Exact 1:1 match with CivFullControlNet.h::EncodeWorld; zero new weights / zero .cvfc v1 format change!)
        mem_tok_live = self.world_in_norm(self.mem_to_tok(mem_next))
        if H_world.shape[1] > WORLD_SLOT_MEM:
            h_mem_upd = (H_world[:, WORLD_SLOT_MEM, :] + mem_tok_live) * world_mask[:, WORLD_SLOT_MEM].to(dtype=H_world.dtype).unsqueeze(-1)
            H_world = torch.cat(
                [H_world[:, :WORLD_SLOT_MEM, :], h_mem_upd.unsqueeze(1), H_world[:, WORLD_SLOT_MEM + 1 :, :]],
                dim=1,
            )
        return H_world, mem_next, plan_probs

    def encode_world_cached(
        self,
        world_feat: torch.Tensor,
        world_type: Optional[torch.Tensor] = None,
        world_mask: Optional[torch.Tensor] = None,
        world_hex_qr: Optional[torch.Tensor] = None,
        world_rel: Optional[torch.Tensor] = None,
        mem_prev: Optional[torch.Tensor] = None,
        *,
        world_side: Optional[torch.Tensor] = None,
        world_qr: Optional[torch.Tensor] = None,
        prev_H_world: Optional[torch.Tensor] = None,
        prev_mem_next: Optional[torch.Tensor] = None,
        prev_plan_probs: Optional[torch.Tensor] = None,
        dirty_mask: Optional[torch.Tensor] = None,
        map_w: int = 0,
        use_sdpa: Optional[bool] = None,
        zero_sync: bool = False,
        in_place: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Incremental world-embedding reuse across rollout steps (supports variable-length buckets)."""
        if world_mask is None:
            raise ValueError("encode_world_cached requires world_mask")
        eff_world_qr = world_hex_qr if world_hex_qr is not None else world_qr
        if eff_world_qr is None:
            raise ValueError("encode_world_cached requires world_hex_qr (or alias world_qr)")
        if prev_H_world is None or dirty_mask is None or prev_H_world.shape[1] != world_feat.shape[1]:
            return self.encode_world(
                world_feat,
                world_type,
                world_mask,
                eff_world_qr,
                world_rel,
                mem_prev,
                world_side=world_side,
                map_w=map_w,
                use_sdpa=use_sdpa,
            )

        B = world_feat.shape[0]
        device = world_feat.device
        dirty = dirty_mask.to(device=device, dtype=torch.bool)
        base_mem = (
            prev_mem_next
            if prev_mem_next is not None
            else (mem_prev if mem_prev is not None else torch.zeros(B, self.d_mem, device=device, dtype=prev_H_world.dtype))
        )
        base_plan = (
            prev_plan_probs
            if prev_plan_probs is not None
            else torch.full((B, self.n_plans), 1.0 / float(self.n_plans), device=device, dtype=prev_H_world.dtype)
        )

        if zero_sync:
            H_new, mem_new, plan_new = self.encode_world(
                world_feat,
                world_type,
                world_mask,
                eff_world_qr,
                world_rel,
                mem_prev,
                world_side=world_side,
                map_w=map_w,
                use_sdpa=use_sdpa,
            )
            dm3 = dirty.view(B, 1, 1)
            dm2 = dirty.view(B, 1)
            if in_place and not torch.is_grad_enabled():
                torch.where(dm3, H_new.to(dtype=prev_H_world.dtype), prev_H_world, out=prev_H_world)
                if prev_mem_next is not None:
                    torch.where(dm2, mem_new.to(dtype=prev_mem_next.dtype), prev_mem_next, out=prev_mem_next)
                    mem_out = prev_mem_next
                else:
                    mem_out = torch.where(dm2, mem_new.to(dtype=base_mem.dtype), base_mem)
                if prev_plan_probs is not None:
                    torch.where(dm2, plan_new.to(dtype=prev_plan_probs.dtype), prev_plan_probs, out=prev_plan_probs)
                    plan_out = prev_plan_probs
                else:
                    plan_out = torch.where(dm2, plan_new.to(dtype=base_plan.dtype), base_plan)
                return prev_H_world, mem_out, plan_out
            H_out = torch.where(dm3, H_new.to(dtype=prev_H_world.dtype), prev_H_world)
            mem_out = torch.where(dm2, mem_new.to(dtype=base_mem.dtype), base_mem)
            plan_out = torch.where(dm2, plan_new.to(dtype=base_plan.dtype), base_plan)
            return H_out, mem_out, plan_out

        dirty_idx = torch.nonzero(dirty, as_tuple=False).squeeze(-1)
        n_dirty = int(dirty_idx.numel())
        if n_dirty == 0:
            return prev_H_world, base_mem, base_plan

        if n_dirty == B:
            H_new, mem_new, plan_new = self.encode_world(
                world_feat,
                world_type,
                world_mask,
                eff_world_qr,
                world_rel,
                mem_prev,
                world_side=world_side,
                map_w=map_w,
                use_sdpa=use_sdpa,
            )
            if in_place and not torch.is_grad_enabled():
                prev_H_world.copy_(H_new.to(dtype=prev_H_world.dtype))
                if prev_mem_next is not None:
                    prev_mem_next.copy_(mem_new.to(dtype=prev_mem_next.dtype))
                    mem_new = prev_mem_next
                if prev_plan_probs is not None:
                    prev_plan_probs.copy_(plan_new.to(dtype=prev_plan_probs.dtype))
                    plan_new = prev_plan_probs
                return prev_H_world, mem_new, plan_new
            return H_new, mem_new, plan_new

        H_d, mem_d, plan_d = self.encode_world(
            world_feat.index_select(0, dirty_idx),
            world_type.index_select(0, dirty_idx) if world_type is not None else None,
            world_mask.index_select(0, dirty_idx),
            eff_world_qr.index_select(0, dirty_idx),
            world_rel.index_select(0, dirty_idx) if world_rel is not None else None,
            mem_prev.index_select(0, dirty_idx) if mem_prev is not None else None,
            world_side=world_side.index_select(0, dirty_idx) if world_side is not None else None,
            map_w=map_w,
            use_sdpa=use_sdpa,
        )
        if in_place and not torch.is_grad_enabled():
            prev_H_world.index_copy_(0, dirty_idx, H_d.to(dtype=prev_H_world.dtype))
            if prev_mem_next is not None:
                prev_mem_next.index_copy_(0, dirty_idx, mem_d.to(dtype=prev_mem_next.dtype))
                mem_out = prev_mem_next
            else:
                mem_out = base_mem.index_copy(0, dirty_idx, mem_d.to(dtype=base_mem.dtype))
            if prev_plan_probs is not None:
                prev_plan_probs.index_copy_(0, dirty_idx, plan_d.to(dtype=prev_plan_probs.dtype))
                plan_out = prev_plan_probs
            else:
                plan_out = base_plan.index_copy(0, dirty_idx, plan_d.to(dtype=base_plan.dtype))
            return prev_H_world, mem_out, plan_out

        H_out = prev_H_world.index_copy(0, dirty_idx, H_d.to(dtype=prev_H_world.dtype))
        mem_out = base_mem.index_copy(0, dirty_idx, mem_d.to(dtype=base_mem.dtype))
        plan_out = base_plan.index_copy(0, dirty_idx, plan_d.to(dtype=base_plan.dtype))
        return H_out, mem_out, plan_out

    def score_actions(
        self,
        H_world: torch.Tensor,
        world_mask: torch.Tensor,
        world_hex_qr: Optional[torch.Tensor] = None,
        act_feat: Optional[torch.Tensor] = None,
        act_qr: Optional[torch.Tensor] = None,
        sub_id: Optional[torch.Tensor] = None,
        cand_feat: Optional[torch.Tensor] = None,
        cand_verb: Optional[torch.Tensor] = None,
        cand_ptr: Optional[torch.Tensor] = None,
        cand_rel_qr: Optional[torch.Tensor] = None,
        cand_mask: Optional[torch.Tensor] = None,
        *,
        world_qr: Optional[torch.Tensor] = None,
        map_w: int = 0,
        cand_feat_dropout: float = 0.0,
        capture_attn: bool = False,
        use_sdpa: Optional[bool] = None,
    ) -> torch.Tensor:
        """Score variable `K` legal candidates using cached `H_world [B, L, D]` + live `[ACT]`.

        Returns:
            `logits [B, K]` (illegal positions masked to `-1e9` in fp32 / `-1e4` in fp16/bf16).
        """
        eff_world_qr = world_hex_qr if world_hex_qr is not None else world_qr
        if eff_world_qr is None:
            raise ValueError("score_actions requires world_hex_qr (or alias world_qr)")
        eff_sdpa = self.use_sdpa if use_sdpa is None else use_sdpa
        B = H_world.shape[0]
        h_act, c = self._encode_act_and_candidates(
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

        # Append always-live [ACT] as token L (L_kv = L + 1)
        kv_tokens = torch.cat([H_world, h_act.unsqueeze(1)], dim=1)
        ones_act = torch.ones(B, 1, device=world_mask.device, dtype=torch.bool)
        kv_mask = torch.cat([world_mask.to(dtype=torch.bool), ones_act], dim=1)
        kv_qr = torch.cat([eff_world_qr.to(dtype=torch.long), act_qr.to(dtype=torch.long).unsqueeze(1)], dim=1)

        # Derive candidate target hex from live act_qr + cand_rel_qr (non-spatial if either is non-spatial)
        act_valid = (act_qr[:, 1] >= 0).unsqueeze(1)  # [B, 1]
        rel_valid = (
            (cand_rel_qr[..., 0].abs() < NON_SPATIAL_REL_SENTINEL)
            & (cand_rel_qr[..., 1].abs() < NON_SPATIAL_REL_SENTINEL)
        )
        cand_spatial = act_valid & rel_valid
        cand_qr_raw = act_qr.to(dtype=torch.long).unsqueeze(1) + cand_rel_qr.to(dtype=torch.long)
        cand_qr = torch.where(cand_spatial.unsqueeze(-1), cand_qr_raw, torch.full_like(cand_qr_raw, -1))

        ca_b_dist, ca_b_dir = compute_hex_bias_indices(cand_qr, kv_qr, map_w=map_w)

        attns: List[torch.Tensor] = []
        for blk in self.action_blocks:
            c, ca_attn = blk(
                c, cand_mask, kv_tokens, kv_mask, ca_b_dist, ca_b_dir,
                return_attn=capture_attn, use_sdpa=eff_sdpa,
            )
            if capture_attn and ca_attn is not None:
                attns.append(ca_attn)
        self._last_action_attns = attns

        return self._compute_logits(c, h_act, sub_id, cand_mask)

    def iter_inference_tensors(self) -> List[Tuple[str, torch.Tensor]]:
        """Exact deterministic inference tensor list for `.cvfc` v1 (`arch_type=0`)."""
        items: List[Tuple[str, torch.Tensor]] = [
            ("world_in_fc1.weight", self.world_in_fc1.weight),
            ("world_in_fc1.bias", self.world_in_fc1.bias),
            ("world_in_fc2.weight", self.world_in_fc2.weight),
            ("world_in_fc2.bias", self.world_in_fc2.bias),
            ("world_type_emb.weight", self.world_type_emb.weight),
            ("world_in_norm.weight", self.world_in_norm.weight),
            ("mem_to_tok.weight", self.mem_to_tok.weight),
            ("mem_to_tok.bias", self.mem_to_tok.bias),
            ("plan_fc1.weight", self.plan_fc1.weight),
            ("plan_fc1.bias", self.plan_fc1.bias),
            ("plan_fc2.weight", self.plan_fc2.weight),
            ("plan_fc2.bias", self.plan_fc2.bias),
            ("plan_basis", self.plan_basis),
        ]
        for l, blk in enumerate(self.world_blocks):
            p = f"world_blocks.{l}"
            items.extend(
                [
                    (f"{p}.norm1.weight", blk.norm1.weight),
                    (f"{p}.qkv.weight", blk.qkv.weight),
                    (f"{p}.out_proj.weight", blk.out_proj.weight),
                    (f"{p}.hex_bias_geom", blk.hex_bias_geom),
                    (f"{p}.hex_bias_rel", blk.hex_bias_rel),
                    (f"{p}.norm2.weight", blk.norm2.weight),
                    (f"{p}.ffn.w_gate.weight", blk.ffn.w_gate.weight),
                    (f"{p}.ffn.w_up.weight", blk.ffn.w_up.weight),
                    (f"{p}.ffn.w_down.weight", blk.ffn.w_down.weight),
                ]
            )
        items.extend(
            [
                ("world_final_norm.weight", self.world_final_norm.weight),
                ("world_pma.seeds", self.world_pma.seeds),
                ("world_pma.norm_q.weight", self.world_pma.norm_q.weight),
                ("world_pma.norm_kv.weight", self.world_pma.norm_kv.weight),
                ("world_pma.q_proj.weight", self.world_pma.q_proj.weight),
                ("world_pma.kv_proj.weight", self.world_pma.kv_proj.weight),
                ("world_pma.out_proj.weight", self.world_pma.out_proj.weight),
                ("world_pma.summary_proj.weight", self.world_pma.summary_proj.weight),
                ("world_pma.summary_proj.bias", self.world_pma.summary_proj.bias),
                ("mem_gru.weight_ih", self.mem_gru.weight_ih),
                ("mem_gru.weight_hh", self.mem_gru.weight_hh),
                ("mem_gru.bias_ih", self.mem_gru.bias_ih),
                ("mem_gru.bias_hh", self.mem_gru.bias_hh),
                ("act_fc1.weight", self.act_fc1.weight),
                ("act_fc1.bias", self.act_fc1.bias),
                ("act_fc2.weight", self.act_fc2.weight),
                ("act_fc2.bias", self.act_fc2.bias),
                ("act_norm.weight", self.act_norm.weight),
                ("cand_fc1.weight", self.cand_fc1.weight),
                ("cand_fc1.bias", self.cand_fc1.bias),
                ("cand_fc2.weight", self.cand_fc2.weight),
                ("cand_fc2.bias", self.cand_fc2.bias),
                ("sub_emb.weight", self.sub_emb.weight),
                ("verb_emb.weight", self.verb_emb.weight),
                ("rel_act_emb.weight", self.rel_act_emb.weight),
                ("ptr_proj.weight", self.ptr_proj.weight),
                ("null_ptr_emb", self.null_ptr_emb),
                ("cand_in_norm.weight", self.cand_in_norm.weight),
                ("sub_film_gamma.weight", self.sub_film_gamma.weight),
                ("sub_film_beta.weight", self.sub_film_beta.weight),
            ]
        )
        for l, blk in enumerate(self.action_blocks):
            p = f"action_blocks.{l}"
            items.extend(
                [
                    (f"{p}.norm_sa.weight", blk.norm_sa.weight),
                    (f"{p}.sa_qkv.weight", blk.sa_qkv.weight),
                    (f"{p}.sa_out.weight", blk.sa_out.weight),
                    (f"{p}.norm_ca_q.weight", blk.norm_ca_q.weight),
                    (f"{p}.norm_ca_kv.weight", blk.norm_ca_kv.weight),
                    (f"{p}.ca_q.weight", blk.ca_q.weight),
                    (f"{p}.ca_kv.weight", blk.ca_kv.weight),
                    (f"{p}.ca_out.weight", blk.ca_out.weight),
                    (f"{p}.ca_hex_bias_geom", blk.ca_hex_bias_geom),
                    (f"{p}.norm_ffn.weight", blk.norm_ffn.weight),
                    (f"{p}.ffn.w_gate.weight", blk.ffn.w_gate.weight),
                    (f"{p}.ffn.w_up.weight", blk.ffn.w_up.weight),
                    (f"{p}.ffn.w_down.weight", blk.ffn.w_down.weight),
                ]
            )
        items.extend(
            [
                ("logit_norm.weight", self.logit_norm.weight),
                ("logit_hid.weight", self.logit_hid.weight),
                ("logit_hid.bias", self.logit_hid.bias),
                ("logit_out.weight", self.logit_out.weight),
                ("logit_out.bias", self.logit_out.bias),
                ("act_q.weight", self.act_q.weight),
                ("cand_k.weight", self.cand_k.weight),
                ("domain_temp_scale", self.domain_temp_scale),
            ]
        )
        return items


# ============================================================================
# 2. DeepSetsPoolNet (Compute- & Param-Matched Pooled-MLP Ablation Baseline)
# ============================================================================

def _masked_mean_max_pool(x: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return `(mean_pool [B, D], max_pool [B, D])` safely over masked sequences `[B, N, D]`."""
    m = mask.to(dtype=torch.bool)
    m_f = m.to(dtype=x.dtype).unsqueeze(-1)
    denom = m_f.sum(dim=1).clamp(min=1.0)
    mean_p = (x * m_f).sum(dim=1) / denom

    any_valid = m.any(dim=1, keepdim=True)  # [B, 1]
    neg_val = -1e4 if x.dtype in (torch.float16, torch.bfloat16) else -1e9
    masked_for_max = x.masked_fill(~m.unsqueeze(-1), neg_val)
    max_p = masked_for_max.max(dim=1).values
    max_p = torch.where(any_valid, max_p, torch.zeros_like(max_p))
    return mean_p, max_p


class DeepSetsWorldBlock(nn.Module):
    """DeepSets world block: gated+mean+max global pool injection + widened SwiGLU MLP."""

    def __init__(
        self,
        d_model: int = D_MODEL,
        d_ffn: int = D_FFN_DEEPSETS_WORLD,
        out_init_scale: float = 1.0 / math.sqrt(8.0),
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.norm1 = RMSNorm(self.d_model, eps=RMS_EPS)
        self.pool_gate = nn.Linear(self.d_model, 1)
        self.pool_proj = nn.Linear(3 * self.d_model, self.d_model, bias=False)
        self.norm2 = RMSNorm(self.d_model, eps=RMS_EPS)
        self.ffn = SwiGLU(self.d_model, d_ffn, out_init_scale=out_init_scale)

        nn.init.normal_(self.pool_gate.weight, mean=0.0, std=1.0 / math.sqrt(float(self.d_model)))
        nn.init.zeros_(self.pool_gate.bias)
        nn.init.normal_(
            self.pool_proj.weight,
            mean=0.0,
            std=float(out_init_scale) / math.sqrt(float(3 * self.d_model)),
        )

    def forward(self, x: torch.Tensor, world_mask: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        mean_p, max_p = _masked_mean_max_pool(h, world_mask)
        gate_scores = self.pool_gate(h).squeeze(-1)  # [B, L]
        gate_w = _masked_softmax(gate_scores, world_mask.to(dtype=torch.bool))  # [B, L]
        weighted_p = torch.einsum("bl,bld->bd", gate_w, h)

        pooled = self.pool_proj(torch.cat([mean_p, max_p, weighted_p], dim=-1))  # [B, D]
        x = x + pooled.unsqueeze(1)
        x = x + self.ffn(self.norm2(x))
        return x * world_mask.to(dtype=x.dtype).unsqueeze(-1)


class DeepSetsActionBlock(nn.Module):
    """DeepSets action block: fuse `[c_k, world_mean, world_max, cand_mean, cand_max, h_act]` + SwiGLU."""

    def __init__(
        self,
        d_model: int = D_MODEL,
        d_ffn: int = D_FFN_ACTION,
        out_init_scale: float = 1.0 / math.sqrt(8.0),
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.norm_fuse = RMSNorm(self.d_model, eps=RMS_EPS)
        self.fuse_proj = nn.Linear(6 * self.d_model, self.d_model, bias=False)
        self.norm_ffn = RMSNorm(self.d_model, eps=RMS_EPS)
        self.ffn = SwiGLU(self.d_model, d_ffn, out_init_scale=out_init_scale)

        nn.init.normal_(
            self.fuse_proj.weight,
            mean=0.0,
            std=float(out_init_scale) / math.sqrt(float(6 * self.d_model)),
        )

    def forward(
        self,
        c: torch.Tensor,
        cand_mask: torch.Tensor,
        world_mean: torch.Tensor,
        world_max: torch.Tensor,
        h_act: torch.Tensor,
    ) -> torch.Tensor:
        K = c.shape[1]
        c_norm = self.norm_fuse(c)
        cand_mean, cand_max = _masked_mean_max_pool(c_norm, cand_mask)

        ctx = torch.cat([world_mean, world_max, cand_mean, cand_max, h_act], dim=-1)  # [B, 5*D]
        fused = torch.cat([c_norm, ctx.unsqueeze(1).expand(-1, K, -1)], dim=-1)       # [B, K, 6*D]
        c = c + self.fuse_proj(fused)
        c = c + self.ffn(self.norm_ffn(c))
        return c * cand_mask.to(dtype=c.dtype).unsqueeze(-1)


class DeepSetsPoolNet(_CivFormerBase):
    """Parameter-matched Pooled-MLP Ablation Baseline (`±1%` of PureCivFormer, same API)."""

    arch_type: int = ARCH_DEEPSETS_POOL

    def __init__(
        self,
        d_model: int = D_MODEL,
        n_heads: int = N_HEADS,
        world_layers: int = WORLD_LAYERS,
        action_layers: int = ACTION_LAYERS,
        d_ffn_world: int = D_FFN_DEEPSETS_WORLD,
        d_ffn_action: int = D_FFN_ACTION,
        l_world: int = L_WORLD,
        d_world_in: int = D_WORLD_IN,
        d_mem: int = D_MEM,
        n_plans: int = N_PLANS,
        n_subsystems: int = N_SUBSYSTEMS,
        n_verbs: int = N_VERBS,
    ) -> None:
        super().__init__(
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
        out_scale = 1.0 / math.sqrt(float(max(2 * self.world_layers, 1)))
        # Per-token hex distance/direction to capital/first own city (slot 3, fallback slot 0)
        self.rel_cap_emb = nn.Embedding(N_DIST_BUCKETS * N_DIR_BUCKETS, self.d_model)
        nn.init.normal_(self.rel_cap_emb.weight, mean=0.0, std=1.0 / math.sqrt(float(self.d_model)))

        self.world_blocks = nn.ModuleList(
            [
                DeepSetsWorldBlock(
                    d_model=self.d_model,
                    d_ffn=self.d_ffn_world,
                    out_init_scale=out_scale,
                )
                for _ in range(self.world_layers)
            ]
        )
        self.world_summary_proj = nn.Linear(2 * self.d_model, self.d_model)
        nn.init.xavier_uniform_(self.world_summary_proj.weight)
        nn.init.zeros_(self.world_summary_proj.bias)

        self.action_blocks = nn.ModuleList(
            [
                DeepSetsActionBlock(
                    d_model=self.d_model,
                    d_ffn=self.d_ffn_action,
                    out_init_scale=out_scale,
                )
                for _ in range(self.action_layers)
            ]
        )
        self._last_world_attns: List[torch.Tensor] = []
        self._last_action_attns: List[torch.Tensor] = []
        self._last_plan_logits: Optional[torch.Tensor] = None

    def _world_summary(self, H_world: torch.Tensor, world_mask: torch.Tensor) -> torch.Tensor:
        mean_p, max_p = _masked_mean_max_pool(H_world, world_mask)
        return self.world_summary_proj(torch.cat([mean_p, max_p], dim=-1))

    def encode_world(
        self,
        world_feat: torch.Tensor,
        world_type: Optional[torch.Tensor] = None,
        world_mask: Optional[torch.Tensor] = None,
        world_hex_qr: Optional[torch.Tensor] = None,
        world_rel: Optional[torch.Tensor] = None,
        mem_prev: Optional[torch.Tensor] = None,
        *,
        world_side: Optional[torch.Tensor] = None,
        world_qr: Optional[torch.Tensor] = None,
        map_w: int = 0,
        masked_token_bool: Optional[torch.Tensor] = None,
        capture_attn: bool = False,
        use_sdpa: Optional[bool] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        del world_rel, world_side, capture_attn, use_sdpa  # Pooled MLP baseline does not use pairwise attention
        if world_mask is None:
            raise ValueError("encode_world requires world_mask")
        eff_world_qr = world_hex_qr if world_hex_qr is not None else world_qr
        if eff_world_qr is None:
            raise ValueError("encode_world requires world_hex_qr (or alias world_qr)")
        x, mem, plan_probs, plan_logits = self._build_world_input_tokens(
            world_feat, world_type, world_mask, mem_prev, masked_token_bool=masked_token_bool
        )
        self._last_plan_logits = plan_logits

        # Add relative hex embedding to capital slot (slot 3 if present, else slot 0)
        L = eff_world_qr.shape[1]
        cap_idx = 3 if L > 3 else 0
        cap_qr = eff_world_qr[:, cap_idx : cap_idx + 1, :]  # [B, 1, 2]
        b_dist, b_dir = compute_hex_bias_indices(cap_qr, eff_world_qr, map_w=map_w)  # [B, 1, L]
        cap_rel_idx = (b_dist.squeeze(1) * N_DIR_BUCKETS + b_dir.squeeze(1)).clamp(
            0, N_DIST_BUCKETS * N_DIR_BUCKETS - 1
        )
        x = (x + self.rel_cap_emb(cap_rel_idx)) * world_mask.to(dtype=x.dtype).unsqueeze(-1)

        for blk in self.world_blocks:
            x = blk(x, world_mask)

        H_world = self.world_final_norm(x) * world_mask.to(dtype=x.dtype).unsqueeze(-1)
        summary = self._world_summary(H_world, world_mask)
        gru_in = torch.cat([H_world[:, WORLD_SLOT_EMP, :], summary], dim=-1)
        mem_next = self.mem_gru(gru_in.float(), mem.float()).to(dtype=H_world.dtype)
        return H_world, mem_next, plan_probs

    def score_actions(
        self,
        H_world: torch.Tensor,
        world_mask: torch.Tensor,
        world_hex_qr: Optional[torch.Tensor] = None,
        act_feat: Optional[torch.Tensor] = None,
        act_qr: Optional[torch.Tensor] = None,
        sub_id: Optional[torch.Tensor] = None,
        cand_feat: Optional[torch.Tensor] = None,
        cand_verb: Optional[torch.Tensor] = None,
        cand_ptr: Optional[torch.Tensor] = None,
        cand_rel_qr: Optional[torch.Tensor] = None,
        cand_mask: Optional[torch.Tensor] = None,
        *,
        world_qr: Optional[torch.Tensor] = None,
        map_w: int = 0,
        cand_feat_dropout: float = 0.0,
        capture_attn: bool = False,
        use_sdpa: Optional[bool] = None,
    ) -> torch.Tensor:
        del world_hex_qr, world_qr, act_qr, map_w, capture_attn, use_sdpa  # Pooled MLP reads relative hex via cand_rel_qr
        h_act, c = self._encode_act_and_candidates(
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
        world_mean, world_max = _masked_mean_max_pool(H_world, world_mask)
        for blk in self.action_blocks:
            c = blk(c, cand_mask, world_mean, world_max, h_act)
        return self._compute_logits(c, h_act, sub_id, cand_mask)

    def iter_inference_tensors(self) -> List[Tuple[str, torch.Tensor]]:
        """Exact deterministic inference tensor list for `.cvfc` v1 (`arch_type=1`)."""
        items: List[Tuple[str, torch.Tensor]] = [
            ("world_in_fc1.weight", self.world_in_fc1.weight),
            ("world_in_fc1.bias", self.world_in_fc1.bias),
            ("world_in_fc2.weight", self.world_in_fc2.weight),
            ("world_in_fc2.bias", self.world_in_fc2.bias),
            ("world_type_emb.weight", self.world_type_emb.weight),
            ("world_in_norm.weight", self.world_in_norm.weight),
            ("mem_to_tok.weight", self.mem_to_tok.weight),
            ("mem_to_tok.bias", self.mem_to_tok.bias),
            ("plan_fc1.weight", self.plan_fc1.weight),
            ("plan_fc1.bias", self.plan_fc1.bias),
            ("plan_fc2.weight", self.plan_fc2.weight),
            ("plan_fc2.bias", self.plan_fc2.bias),
            ("plan_basis", self.plan_basis),
            ("rel_cap_emb.weight", self.rel_cap_emb.weight),
        ]
        for l, blk in enumerate(self.world_blocks):
            p = f"world_blocks.{l}"
            items.extend(
                [
                    (f"{p}.norm1.weight", blk.norm1.weight),
                    (f"{p}.pool_gate.weight", blk.pool_gate.weight),
                    (f"{p}.pool_gate.bias", blk.pool_gate.bias),
                    (f"{p}.pool_proj.weight", blk.pool_proj.weight),
                    (f"{p}.norm2.weight", blk.norm2.weight),
                    (f"{p}.ffn.w_gate.weight", blk.ffn.w_gate.weight),
                    (f"{p}.ffn.w_up.weight", blk.ffn.w_up.weight),
                    (f"{p}.ffn.w_down.weight", blk.ffn.w_down.weight),
                ]
            )
        items.extend(
            [
                ("world_final_norm.weight", self.world_final_norm.weight),
                ("world_summary_proj.weight", self.world_summary_proj.weight),
                ("world_summary_proj.bias", self.world_summary_proj.bias),
                ("mem_gru.weight_ih", self.mem_gru.weight_ih),
                ("mem_gru.weight_hh", self.mem_gru.weight_hh),
                ("mem_gru.bias_ih", self.mem_gru.bias_ih),
                ("mem_gru.bias_hh", self.mem_gru.bias_hh),
                ("act_fc1.weight", self.act_fc1.weight),
                ("act_fc1.bias", self.act_fc1.bias),
                ("act_fc2.weight", self.act_fc2.weight),
                ("act_fc2.bias", self.act_fc2.bias),
                ("act_norm.weight", self.act_norm.weight),
                ("cand_fc1.weight", self.cand_fc1.weight),
                ("cand_fc1.bias", self.cand_fc1.bias),
                ("cand_fc2.weight", self.cand_fc2.weight),
                ("cand_fc2.bias", self.cand_fc2.bias),
                ("sub_emb.weight", self.sub_emb.weight),
                ("verb_emb.weight", self.verb_emb.weight),
                ("rel_act_emb.weight", self.rel_act_emb.weight),
                ("ptr_proj.weight", self.ptr_proj.weight),
                ("null_ptr_emb", self.null_ptr_emb),
                ("cand_in_norm.weight", self.cand_in_norm.weight),
                ("sub_film_gamma.weight", self.sub_film_gamma.weight),
                ("sub_film_beta.weight", self.sub_film_beta.weight),
            ]
        )
        for l, blk in enumerate(self.action_blocks):
            p = f"action_blocks.{l}"
            items.extend(
                [
                    (f"{p}.norm_fuse.weight", blk.norm_fuse.weight),
                    (f"{p}.fuse_proj.weight", blk.fuse_proj.weight),
                    (f"{p}.norm_ffn.weight", blk.norm_ffn.weight),
                    (f"{p}.ffn.w_gate.weight", blk.ffn.w_gate.weight),
                    (f"{p}.ffn.w_up.weight", blk.ffn.w_up.weight),
                    (f"{p}.ffn.w_down.weight", blk.ffn.w_down.weight),
                ]
            )
        items.extend(
            [
                ("logit_norm.weight", self.logit_norm.weight),
                ("logit_hid.weight", self.logit_hid.weight),
                ("logit_hid.bias", self.logit_hid.bias),
                ("logit_out.weight", self.logit_out.weight),
                ("logit_out.bias", self.logit_out.bias),
                ("act_q.weight", self.act_q.weight),
                ("cand_k.weight", self.cand_k.weight),
                ("domain_temp_scale", self.domain_temp_scale),
            ]
        )
        return items


# ============================================================================
# 3. Deterministic .cvfc Binary Export / Load (FP32 Little-Endian)
# ============================================================================

def export_cvfc_binary(
    model: _CivFormerBase,
    path: Union[str, os.PathLike[str]],
) -> Dict[str, Any]:
    """Export `PureCivFormer` or `DeepSetsPoolNet` inference weights to a `.cvfc` binary file."""
    tensors = model.iter_inference_tensors()
    total_floats = sum(int(t.numel()) for _, t in tensors)

    header = struct.pack(
        CVFC_HEADER_FMT,
        CVFC_MAGIC,
        CVFC_VERSION,
        int(model.arch_type),
        int(model.d_model),
        int(model.n_heads),
        int(model.world_layers),
        int(model.action_layers),
        int(model.d_ffn_world),
        int(model.d_ffn_action),
        int(model.l_world),
        int(model.d_world_in),
        int(model.d_mem),
        int(model.n_plans),
        int(model.n_subsystems),
        int(model.n_verbs),
        int(total_floats),
    )

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")

    with open(tmp_path, "wb") as fp:
        fp.write(header)
        for name, tensor in tensors:
            arr = tensor.detach().cpu().contiguous().to(dtype=torch.float32)
            if not torch.isfinite(arr).all():
                raise ValueError(f"Cannot export non-finite tensor '{name}' to .cvfc")
            raw = arr.numpy().astype("<f4", copy=False).tobytes()
            fp.write(raw)
    os.replace(tmp_path, out_path)

    return {
        "path": str(out_path),
        "arch_type": int(model.arch_type),
        "version": CVFC_VERSION,
        "total_floats": total_floats,
        "total_bytes": CVFC_HEADER_BYTES + 4 * total_floats,
        "num_tensors": len(tensors),
    }


def load_cvfc_binary(
    path: Union[str, os.PathLike[str]],
    device: Optional[Union[str, torch.device]] = None,
) -> _CivFormerBase:
    """Load `PureCivFormer` or `DeepSetsPoolNet` deterministically from a `.cvfc` binary file."""
    with open(path, "rb") as fp:
        raw_header = fp.read(CVFC_HEADER_BYTES)
        if len(raw_header) != CVFC_HEADER_BYTES:
            raise ValueError(f"Truncated .cvfc header: expected {CVFC_HEADER_BYTES} bytes, got {len(raw_header)}")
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
            total_floats,
        ) = struct.unpack(CVFC_HEADER_FMT, raw_header)

        if magic != CVFC_MAGIC:
            raise ValueError(f"Invalid .cvfc magic: 0x{magic:08X} (expected 0x{CVFC_MAGIC:08X})")
        if version != CVFC_VERSION:
            raise ValueError(f"Unsupported .cvfc version: {version} (expected {CVFC_VERSION})")

        kwargs = dict(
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
        if arch_type == ARCH_PURE_CIVFORMER:
            model: _CivFormerBase = PureCivFormer(**kwargs)
        elif arch_type == ARCH_DEEPSETS_POOL:
            model = DeepSetsPoolNet(**kwargs)
        else:
            raise ValueError(f"Unknown .cvfc arch_type: {arch_type}")

        payload = fp.read()

    expected_bytes = 4 * int(total_floats)
    if len(payload) != expected_bytes:
        raise ValueError(f".cvfc payload size mismatch: expected {expected_bytes} bytes, got {len(payload)}")

    tensors = model.iter_inference_tensors()
    model_floats = sum(int(t.numel()) for _, t in tensors)
    if model_floats != int(total_floats):
        raise ValueError(f".cvfc float count mismatch: header={total_floats}, model={model_floats}")

    flat = torch.frombuffer(bytearray(payload), dtype=torch.float32)
    offset = 0
    with torch.no_grad():
        for _, param in tensors:
            n = int(param.numel())
            chunk = flat[offset : offset + n].view_as(param)
            param.copy_(chunk)
            offset += n

    if device is not None:
        model = model.to(device=device)
    return model


def upgrade_cvfc_d_world_in(
    model: _CivFormerBase,
    new_d_world_in: int = D_WORLD_IN_V18,
) -> _CivFormerBase:
    """Zero-regression v17 -> v18 observation width upgrade (`d_world_in: 24 -> 32`).

    Creates an identical `PureCivFormer` / `DeepSetsPoolNet` with `d_world_in = new_d_world_in`,
    copies every existing weight bit-for-bit, copies `world_in_fc1.weight[:, :old_dw]`, and
    zero-initializes `world_in_fc1.weight[:, old_dw:new_dw] = 0.0` (plus training-only
    `training_heads.mask_recon_fc2` extra rows).

    Guarantees exact 0.0 logit shift at step 0 for ANY finite values in the new observation
    columns `[old_dw..new_dw-1]`, while leaving those columns immediately trainable via
    RL / ExIt / ES gradients on step 1.
    """
    old_dw = int(model.d_world_in)
    target_dw = int(new_d_world_in)
    if target_dw < old_dw:
        raise ValueError(f"Cannot shrink d_world_in from {old_dw} to {target_dw}")
    if target_dw not in SUPPORTED_D_WORLD_IN:
        raise ValueError(f"Unsupported new_d_world_in={target_dw}; expected one of {SUPPORTED_D_WORLD_IN}")

    kwargs = dict(
        d_model=int(model.d_model),
        n_heads=int(model.n_heads),
        world_layers=int(model.world_layers),
        action_layers=int(model.action_layers),
        d_ffn_world=int(model.d_ffn_world),
        d_ffn_action=int(model.d_ffn_action),
        l_world=int(model.l_world),
        d_world_in=target_dw,
        d_mem=int(model.d_mem),
        n_plans=int(model.n_plans),
        n_subsystems=int(model.n_subsystems),
        n_verbs=int(model.n_verbs),
    )
    if int(model.arch_type) == ARCH_PURE_CIVFORMER:
        upgraded: _CivFormerBase = PureCivFormer(**kwargs)
    elif int(model.arch_type) == ARCH_DEEPSETS_POOL:
        upgraded = DeepSetsPoolNet(**kwargs)
    else:
        raise ValueError(f"Unknown arch_type: {model.arch_type}")

    src_sd = model.state_dict()
    dst_sd = upgraded.state_dict()
    with torch.no_grad():
        for k, v in dst_sd.items():
            if k not in src_sd:
                continue
            sv = src_sd[k]
            if sv.shape == v.shape:
                v.copy_(sv)
            elif k == "world_in_fc1.weight":
                v.zero_()
                v[:, :old_dw].copy_(sv)
            elif k == "training_heads.mask_recon_fc2.weight":
                v.zero_()
                v[:old_dw, :].copy_(sv)
            elif k == "training_heads.mask_recon_fc2.bias":
                v.zero_()
                v[:old_dw].copy_(sv)
            else:
                raise ValueError(f"Unexpected shape mismatch during d_world_in upgrade for '{k}': {sv.shape} vs {v.shape}")
        upgraded.load_state_dict(dst_sd)

    ref_param = next(model.parameters())
    upgraded = upgraded.to(device=ref_param.device, dtype=ref_param.dtype)
    upgraded.train(model.training)
    return upgraded


# ============================================================================
# 4. Distilled Compact Student Factory (`PureCivFormerLite`) & Masked KL Loss
# ============================================================================

def make_pure_civformer_lite(
    *,
    d_model: int = 64,
    n_heads: int = 4,
    world_layers: int = 2,
    action_layers: int = 1,
    d_ffn_world: int = 192,
    d_ffn_action: int = 192,
    d_mem: int = D_MEM,
    **kwargs: Any,
) -> PureCivFormer:
    """Create a compact distilled student using the exact `PureCivFormer` class
    (~6x fewer inference params and >4x fewer FLOPs than Deep-128, 100% `.cvfc v1` compatible).
    """
    return PureCivFormer(
        d_model=d_model,
        n_heads=n_heads,
        world_layers=world_layers,
        action_layers=action_layers,
        d_ffn_world=d_ffn_world,
        d_ffn_action=d_ffn_action,
        d_mem=d_mem,
        **kwargs,
    )


PureCivFormerLite = make_pure_civformer_lite


def distill_kl_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    cand_mask: torch.Tensor,
    temperature: float = 1.0,
    reduction: str = "mean",
) -> torch.Tensor:
    """Masked policy distillation KL divergence `KL(softmax(teacher/T) || softmax(student/T)) * T^2`.

    Strictly masks illegal actions via `cand_mask`, runs in FP32 under AMP, and handles
    degenerate all-masked rows cleanly without NaN.
    """
    with torch.amp.autocast(device_type=student_logits.device.type, enabled=False):
        legal = cand_mask.to(device=student_logits.device, dtype=torch.bool)
        any_legal = legal.any(dim=-1)
        safe_legal = torch.where(any_legal.unsqueeze(-1), legal, torch.ones_like(legal))

        t = max(float(temperature), 1e-4)
        s_scaled = (student_logits.float() / t).masked_fill(~safe_legal, -1e9)
        t_scaled = (teacher_logits.detach().float() / t).masked_fill(~safe_legal, -1e9)

        t_probs = F.softmax(t_scaled, dim=-1)
        t_log_probs = F.log_softmax(t_scaled, dim=-1)
        s_log_probs = F.log_softmax(s_scaled, dim=-1)

        kl_elem = torch.where(legal, t_probs * (t_log_probs - s_log_probs), torch.zeros_like(t_probs))
        kl_per_row = kl_elem.sum(dim=-1) * (t * t)
        kl_per_row = torch.where(any_legal, kl_per_row, torch.zeros_like(kl_per_row))

        if reduction == "none":
            return kl_per_row
        if reduction == "sum":
            return kl_per_row.sum()
        if reduction == "mean":
            return kl_per_row.sum() / any_legal.float().sum().clamp(min=1.0)
        raise ValueError(f"Unsupported reduction: {reduction!r}")
