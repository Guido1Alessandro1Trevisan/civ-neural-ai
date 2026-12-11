#!/usr/bin/env python3
"""Offline GPU 100x Idea Filter (`scripts/fc_gpu_batch_triage.py`).

Trains & scores 8-16 competing real-BNW training/weighting/KL/architecture variants inside
ONE warm A100/L4 process on a pre-loaded real-BNW `.npz` dataset (zero repeated disk I/O,
zero cold VM boot overhead, zero fake GPU simulator, 100% `v22` `cp_leak=0` compatible).

Workflow:
  1. Load training `.npz` (and optional `--preserve-bank` / `--space-bank`) ONCE onto GPU/RAM.
  2. Perform strict map-level train/val split grouped by `map_id` (or `seed`), raising
     `ValueError` on ANY map leakage between train and held-out validation splits.
  3. Precompute frozen reference logits (`ref_model`) ONCE for all splits & banks.
  4. For each competing variant in the sweep grid (sweeping peaceful solvency downweight,
     peaceful-vs-threatened KL anchor ratio, `cf_rank_coef`, `cap_risk_aux_coef`,
     `space_ce_coef`, `lr`, `epochs`, and optional `+1` depth expansion via
     `fc_depth_expansion.py`), clone weights in-memory, train on the train split, and score
     in seconds on the map-disjoint held-out validation bank across 5 offline gates:
       (a) `cf_rank_acc`          — pairwise winning-vs-losing branch ranking accuracy
       (b) `cap_risk_20t_auroc`   — held-out right-censored 20T capital-capture AUROC
       (c) `peaceful_preserve_kl` — hard gate killing peaceful-bankruptcy breakers on GPU
       (d) `space_top1_acc`       — top-1 accuracy on Space decisions (Apollo / SS parts)
       (e) `sub_drift_ratio`      — max/median per-subsystem KL drift (flags subsystem drowning)
  5. Compute exact Pareto dominance across the 5 metrics, write `triage_leaderboard.json`,
     and export ONLY the top-K (default 3) gate-passing Pareto-dominant `.cvfc v1` survivors
     for fast warm-CPU screening.
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
SRC_ROOT = REPO_ROOT / "src"
for _p in (str(SCRIPTS_DIR), str(SRC_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fc_depth_expansion as depth_exp  # noqa: E402
import fc_real_bnw_rl as bnw_rl  # noqa: E402
from civ_ai.civ5.models.pure_civformer import (  # noqa: E402
    D_ACT_IN,
    D_CAND_IN,
    D_MEM,
    D_WORLD_IN,
    L_WORLD,
    N_SUBSYSTEMS,
    PureCivFormer,
    export_cvfc_binary,
    hl_gauss_loss,
    load_cvfc_binary,
)
from civ_ai.civ5.training.fast_gpu_trainer import (  # noqa: E402
    DEFAULT_REF_PREPASS_BATCH_SIZE,
    DEFAULT_SUB12_KL_MULT,
    FastSingleProcessSweepRunner,
    SharedTensorBank,
    SharedTrainingContext,
    compute_per_subsystem_kl_vectorized,
    encode_world_fast,
    score_actions_fast,
    sub_kl_tensors_to_dict,
)
from civ_ai.civ5.training.fc_gpu_rl_trainer import (  # noqa: E402
    RealBNWPreservationBank,
    _autocast_ctx,
    _unpack_rel_2bit_gpu,
    freeze_unused_bc_aux_heads,
    freeze_world_backbone,
)
from civ_ai.civ5.training.rl_methodology_fixes import (  # noqa: E402
    DEFAULT_CF_DPO_BETA,
    DEFAULT_CF_DPO_MARGIN,
    VALID_ANCHOR_MODES,
    compute_clipped_is_ratio,
    compute_ref_normalized_cf_dpo_loss,
    extract_behavior_old_logp,
    merge_behavior_and_init_logp,
    resolve_trust_region_anchor,
)
from fc_space_imitation_train import SpaceDemoTensorBank  # noqa: E402


# Canonical `[EMP]` world_feat[0] feature indices from cpp/policy/CivFullControlCore.h
EF_GOLD_LOG: int = 4
EF_GPT_NORM: int = 5
EF_AT_WAR_COUNT: int = 15


# ============================================================================
# 1. Variant Spec & Sweep Presets (8-16 Competing Real-BNW Ideas)
# ============================================================================

@dataclasses.dataclass(frozen=True)
class TriageVariant:
    """Single training/weighting/KL/architecture configuration evaluated in warm triage."""

    name: str
    loss_type: str = "ppo"  # "ppo" | "cispo" | "awr" | "vtrace"
    lr: float = 2e-5
    epochs: int = 3
    minibatch_size: int = 1024
    peaceful_solvency_weight: float = 0.50
    peaceful_kl_ratio: float = 2.0
    sub12_kl_mult: float = DEFAULT_SUB12_KL_MULT
    ema_kl_coef: float = 0.15
    preserve_coef: float = 0.50
    cf_rank_coef: float = 0.35
    cf_rank_temp: float = 0.25
    cf_rank_margin: float = DEFAULT_CF_DPO_MARGIN
    cf_dpo_beta: float = DEFAULT_CF_DPO_BETA
    cap_risk_aux_coef: float = 0.25
    space_ce_coef: float = 0.25
    vf_coef: float = 0.50
    ent_coef: float = 0.005
    clip_eps: float = 0.15
    vtrace_rho_bar: Optional[float] = None
    awr_beta: float = 1.0
    depth_expand_stack: Optional[str] = None  # None | "world" | "action"
    freeze_backbone: bool = False
    adaptive_kl: bool = True
    target_kl: float = 0.02
    kl_min: float = 0.02
    kl_max: float = 1.0
    moving_anchor_refresh_epochs: int = 0
    seed: int = 42

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "TriageVariant":
        allowed = {f.name for f in dataclasses.fields(cls)}
        unknown = sorted(set(raw.keys()) - allowed)
        if unknown:
            raise ValueError(f"Unknown TriageVariant fields: {unknown}")
        if "name" not in raw or not str(raw["name"]).strip():
            raise ValueError("TriageVariant requires a non-empty 'name'")
        d = dict(raw)
        if d.get("depth_expand_stack") in ("", "none", "null"):
            d["depth_expand_stack"] = None
        if d.get("vtrace_rho_bar") in ("", "none", "null"):
            d["vtrace_rho_bar"] = None
        return cls(**d)


@dataclasses.dataclass(frozen=True)
class TriageGates:
    """Hard quality gates evaluated on the map-disjoint held-out validation bank."""

    max_peaceful_kl: float = 0.05
    max_sub_drift_ratio: float = 10.0
    min_space_top1_acc: float = 0.0
    min_cf_rank_acc: float = 0.0
    min_cap_risk_auroc: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


def build_preset_sweep(preset: str = "default_12") -> List[TriageVariant]:
    """Return a curated 8, 12, or 16 variant real-BNW GPU triage sweep grid."""
    key = str(preset).strip().lower()
    core_8: List[TriageVariant] = [
        TriageVariant(
            name="v01_anchor_balanced",
            lr=2e-5, epochs=3, peaceful_solvency_weight=0.50, peaceful_kl_ratio=2.0,
            ema_kl_coef=0.15, preserve_coef=0.50, cf_rank_coef=0.35, cap_risk_aux_coef=0.25, space_ce_coef=0.25,
        ),
        TriageVariant(
            name="v02_peaceful_shield_hi_kl",
            lr=2e-5, epochs=3, peaceful_solvency_weight=0.20, peaceful_kl_ratio=4.0,
            ema_kl_coef=0.20, preserve_coef=0.75, cf_rank_coef=0.35, cap_risk_aux_coef=0.25, space_ce_coef=0.25,
        ),
        TriageVariant(
            name="v03_cf_rank_strong",
            lr=2e-5, epochs=4, peaceful_solvency_weight=0.35, peaceful_kl_ratio=3.0,
            ema_kl_coef=0.15, preserve_coef=0.50, cf_rank_coef=0.75, cap_risk_aux_coef=0.25, space_ce_coef=0.25,
        ),
        TriageVariant(
            name="v04_cap_risk_heavy",
            lr=2e-5, epochs=4, peaceful_solvency_weight=0.40, peaceful_kl_ratio=2.5,
            ema_kl_coef=0.15, preserve_coef=0.50, cf_rank_coef=0.45, cap_risk_aux_coef=0.60, space_ce_coef=0.25,
        ),
        TriageVariant(
            name="v05_space_focus",
            lr=2.5e-5, epochs=3, peaceful_solvency_weight=0.50, peaceful_kl_ratio=2.5,
            ema_kl_coef=0.15, preserve_coef=0.50, cf_rank_coef=0.35, cap_risk_aux_coef=0.25, space_ce_coef=0.60,
        ),
        TriageVariant(
            name="v06_cispo_low_lr",
            loss_type="cispo", lr=1.5e-5, epochs=4, peaceful_solvency_weight=0.30, peaceful_kl_ratio=3.0,
            ema_kl_coef=0.15, preserve_coef=0.60, cf_rank_coef=0.50, cap_risk_aux_coef=0.30, space_ce_coef=0.30,
        ),
        TriageVariant(
            name="v07_awr_solvency_safe",
            loss_type="awr", awr_beta=1.0, lr=2e-5, epochs=3, peaceful_solvency_weight=0.25, peaceful_kl_ratio=3.5,
            ema_kl_coef=0.18, preserve_coef=0.65, cf_rank_coef=0.50, cap_risk_aux_coef=0.30, space_ce_coef=0.35,
        ),
        TriageVariant(
            name="v08_depth_world_plus1",
            lr=1.5e-5, epochs=3, peaceful_solvency_weight=0.35, peaceful_kl_ratio=3.0,
            ema_kl_coef=0.18, preserve_coef=0.60, cf_rank_coef=0.45, cap_risk_aux_coef=0.30, space_ce_coef=0.30,
            depth_expand_stack="world",
        ),
    ]
    extra_4: List[TriageVariant] = [
        TriageVariant(
            name="v09_ultra_conservative",
            lr=1e-5, epochs=2, peaceful_solvency_weight=0.15, peaceful_kl_ratio=5.0,
            ema_kl_coef=0.25, preserve_coef=0.90, cf_rank_coef=0.30, cap_risk_aux_coef=0.25, space_ce_coef=0.25,
        ),
        TriageVariant(
            name="v10_aggressive_cf_fast",
            lr=3.5e-5, epochs=4, peaceful_solvency_weight=0.50, peaceful_kl_ratio=1.5,
            ema_kl_coef=0.10, preserve_coef=0.35, cf_rank_coef=0.90, cap_risk_aux_coef=0.40, space_ce_coef=0.40,
        ),
        TriageVariant(
            name="v11_freeze_backbone_heads",
            lr=4e-5, epochs=4, peaceful_solvency_weight=0.35, peaceful_kl_ratio=2.5,
            ema_kl_coef=0.15, preserve_coef=0.50, cf_rank_coef=0.60, cap_risk_aux_coef=0.40, space_ce_coef=0.45,
            freeze_backbone=True,
        ),
        TriageVariant(
            name="v12_depth_world_plus1_cf_hi",
            lr=2e-5, epochs=4, peaceful_solvency_weight=0.25, peaceful_kl_ratio=3.5,
            ema_kl_coef=0.18, preserve_coef=0.60, cf_rank_coef=0.70, cap_risk_aux_coef=0.45, space_ce_coef=0.35,
            depth_expand_stack="world",
        ),
    ]
    extra_4_wide: List[TriageVariant] = [
        TriageVariant(
            name="v13_depth_action_plus1",
            lr=1.5e-5, epochs=3, peaceful_solvency_weight=0.35, peaceful_kl_ratio=3.0,
            ema_kl_coef=0.18, preserve_coef=0.60, cf_rank_coef=0.45, cap_risk_aux_coef=0.30, space_ce_coef=0.30,
            depth_expand_stack="action",
        ),
        TriageVariant(
            name="v14_cispo_space_cap",
            loss_type="cispo", lr=2.5e-5, epochs=3, peaceful_solvency_weight=0.30, peaceful_kl_ratio=3.0,
            ema_kl_coef=0.15, preserve_coef=0.55, cf_rank_coef=0.40, cap_risk_aux_coef=0.55, space_ce_coef=0.55,
        ),
        TriageVariant(
            name="v15_awr_cf_heavy",
            loss_type="awr", awr_beta=1.25, lr=2.5e-5, epochs=4, peaceful_solvency_weight=0.30, peaceful_kl_ratio=3.0,
            ema_kl_coef=0.15, preserve_coef=0.50, cf_rank_coef=0.80, cap_risk_aux_coef=0.35, space_ce_coef=0.30,
        ),
        TriageVariant(
            name="v16_unweighted_baseline",
            lr=2e-5, epochs=3, peaceful_solvency_weight=1.00, peaceful_kl_ratio=1.0,
            ema_kl_coef=0.10, preserve_coef=0.50, cf_rank_coef=0.35, cap_risk_aux_coef=0.25, space_ce_coef=0.25,
        ),
    ]

    if key in ("fast_8", "8"):
        return core_8
    if key in ("default_12", "12", "default"):
        return core_8 + extra_4
    if key in ("wide_16", "16"):
        return core_8 + extra_4 + extra_4_wide
    raise ValueError(f"Unknown sweep preset {preset!r}; expected 'fast_8', 'default_12', or 'wide_16'")


def load_sweep_variants(
    *,
    sweep_json: Optional[Union[str, Path]] = None,
    preset: str = "default_12",
) -> List[TriageVariant]:
    """Load variants from a JSON file or built-in preset, validating unique names."""
    if sweep_json:
        raw = json.loads(Path(sweep_json).read_text(encoding="utf-8"))
        items = raw.get("variants", raw) if isinstance(raw, Mapping) else raw
        if not isinstance(items, list) or not items:
            raise ValueError(f"Sweep JSON {sweep_json} must contain a non-empty list of variants")
        variants = [TriageVariant.from_dict(x) for x in items]
    else:
        variants = build_preset_sweep(preset)

    names = [v.name for v in variants]
    if len(set(names)) != len(names):
        raise ValueError(f"Duplicate variant names in sweep: {names}")
    return variants


# ============================================================================
# 2. Strict Map-Level Train/Val Split & Leakage Guard
# ============================================================================

def extract_map_keys(data: Mapping[str, np.ndarray]) -> Tuple[np.ndarray, str]:
    """Extract canonical map-group identifiers (`map_id` preferred, else `seed`)."""
    if "map_id" in data:
        arr = np.asarray(data["map_id"]).reshape(-1)
        return arr, "map_id"
    if "seed" in data:
        arr = np.asarray(data["seed"], dtype=np.int64).reshape(-1)
        return arr, "seed"
    raise ValueError(
        "Dataset .npz MUST include 'map_id' or 'seed' to guarantee strict map-disjoint train/val splitting."
    )


def verify_map_disjointness(
    train_map_keys: Iterable[Any],
    val_map_keys: Iterable[Any],
    *,
    context: str = "train/val split",
) -> Dict[str, Any]:
    """Assert strictly zero overlap between train and validation map identifiers.

    Raises `ValueError` immediately if ANY map leaks across splits.
    """
    tr_set = {x.item() if hasattr(x, "item") else x for x in train_map_keys}
    va_set = {x.item() if hasattr(x, "item") else x for x in val_map_keys}
    if not tr_set:
        raise ValueError(f"{context}: train split has 0 unique maps")
    if not va_set:
        raise ValueError(f"{context}: val split has 0 unique maps")
    overlap = tr_set & va_set
    if overlap:
        sample = sorted((str(x) for x in overlap))[:10]
        raise ValueError(
            f"Map leakage detected in {context}: {len(overlap)} overlapping map(s), e.g. {sample}"
        )
    return {
        "map_leakage_verified": True,
        "n_train_maps": len(tr_set),
        "n_val_maps": len(va_set),
        "overlap_count": 0,
    }


def split_train_val_by_map(
    data: Mapping[str, np.ndarray],
    *,
    val_frac: float = 0.20,
    split_seed: int = 42,
    explicit_val_maps: Optional[Iterable[Any]] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Deterministically split sample indices into strictly map-disjoint train & val arrays."""
    if not (0.0 < float(val_frac) < 1.0):
        raise ValueError(f"val_frac must be in (0, 1), got {val_frac}")

    map_keys, key_col = extract_map_keys(data)
    n = int(map_keys.shape[0])
    if n < 2:
        raise ValueError(f"Dataset too small to split into train/val: n={n}")

    uniq_maps = np.unique(map_keys)
    n_maps = int(uniq_maps.shape[0])
    if n_maps < 2:
        raise ValueError(
            f"Need >= 2 distinct maps ({key_col}) for a map-disjoint train/val split, found {n_maps}"
        )

    if explicit_val_maps is not None:
        val_map_set = {x.item() if hasattr(x, "item") else x for x in explicit_val_maps}
        is_val = np.array([(m.item() if hasattr(m, "item") else m) in val_map_set for m in map_keys], dtype=np.bool_)
        train_idx = np.flatnonzero(~is_val)
        val_idx = np.flatnonzero(is_val)
    else:
        rng = np.random.default_rng(int(split_seed))
        perm_maps = rng.permutation(uniq_maps)
        n_val_maps = max(1, min(n_maps - 1, int(round(float(val_frac) * n_maps))))
        val_maps = perm_maps[:n_val_maps]
        is_val = np.isin(map_keys, val_maps)
        train_idx = np.flatnonzero(~is_val)
        val_idx = np.flatnonzero(is_val)

    if train_idx.size == 0 or val_idx.size == 0:
        raise ValueError(
            f"Map split produced empty partition (train={train_idx.size}, val={val_idx.size})"
        )

    audit = verify_map_disjointness(
        map_keys[train_idx],
        map_keys[val_idx],
        context=f"map-level split ({key_col})",
    )
    audit.update(
        {
            "map_key_column": key_col,
            "n_train_samples": int(train_idx.size),
            "n_val_samples": int(val_idx.size),
            "split_seed": int(split_seed),
            "val_frac_requested": float(val_frac),
        }
    )
    return train_idx, val_idx, audit


# ============================================================================
# 3. Pre-Loaded Warm Dataset & Peaceful-State Detection
# ============================================================================

def detect_peaceful_mask(data: Mapping[str, np.ndarray]) -> np.ndarray:
    """Identify Seat-0 peaceful FoW states (`bool` array `[N]`).

    Uses explicit `is_peaceful` if present in `.npz`, else `~is_threatened`, else
    strictly FoW `[EMP]` feature `EF_AT_WAR_COUNT` (`world_feat[:, 0, 15] <= 0.05`).
    """
    n = int(np.asarray(data["sub_id"]).shape[0])
    if "is_peaceful" in data:
        return np.asarray(data["is_peaceful"], dtype=np.bool_).reshape(n)
    if "is_threatened" in data:
        return ~np.asarray(data["is_threatened"], dtype=np.bool_).reshape(n)
    wf = np.asarray(data["world_feat"], dtype=np.float32)
    if wf.ndim == 3 and wf.shape[1] > 0 and wf.shape[2] > EF_AT_WAR_COUNT:
        at_war = wf[:, 0, EF_AT_WAR_COUNT] > 0.05
        return ~at_war
    return np.ones((n,), dtype=np.bool_)


def _slice_npz_dict(data: Mapping[str, np.ndarray], idx: np.ndarray) -> Dict[str, np.ndarray]:
    n_total = int(np.asarray(data["sub_id"]).shape[0])
    out: Dict[str, np.ndarray] = {}
    for k, v in data.items():
        arr = np.asarray(v)
        if arr.ndim >= 1 and arr.shape[0] == n_total:
            out[k] = arr[idx]
        else:
            out[k] = arr
    return out


def load_concat_npz_batches(paths: Sequence[Union[str, Path]]) -> Dict[str, np.ndarray]:
    """Load one or more real-BNW `.npz` batches cleanly in one pass."""
    raw_shards: List[Dict[str, np.ndarray]] = []
    for raw_p in paths:
        p = Path(raw_p)
        if not p.is_file():
            raise FileNotFoundError(f"RL batch .npz not found: {p}")
        with np.load(p, allow_pickle=False) as z:
            shard = {k: z[k] for k in z.files}
            n_bp = int(shard["sub_id"].shape[0])
            if "diff_id" not in shard:
                shard["diff_id"] = np.zeros((n_bp,), dtype=np.uint8)
            raw_shards.append(shard)
    if not raw_shards:
        raise ValueError("No .npz batch paths provided")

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


class WarmTensorSplit:
    """GPU/RAM pre-loaded split of real-BNW decisions + precomputed frozen reference tensors."""

    def __init__(
        self,
        data: Mapping[str, np.ndarray],
        *,
        device: torch.device,
        use_bf16: bool,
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
            raise ValueError("Batch .npz requires either 'world_rel_packed' or 'world_rel'")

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
        self.chosen_idx = torch.from_numpy(np.asarray(data["chosen_idx"], dtype=np.int64)).to(device)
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

        mw_arr = np.asarray(data["map_w"], dtype=np.int64) if "map_w" in data else np.full((self.N,), 66, dtype=np.int64)
        self.map_w = int(np.bincount(np.maximum(mw_arr, 0)).argmax()) if self.N > 0 else 66

        # Peaceful vs threatened FoW mask
        self.is_peaceful = torch.from_numpy(detect_peaceful_mask(data)).to(device=device, dtype=torch.bool)
        # Optional Space decision indicator (used when no separate --space-bank is supplied)
        self.is_space: Optional[torch.Tensor] = (
            torch.from_numpy(np.asarray(data["is_space_decision"], dtype=np.bool_).reshape(self.N)).to(device)
            if "is_space_decision" in data
            else None
        )

        # Counterfactual scores & group IDs (exact match to fc_real_bnw_rl.py)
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

        # Right-censored 20T capital capture targets
        cap_targets = bnw_rl.resolve_cap_risk_targets_from_batch(data, horizon=20)
        if cap_targets is not None:
            self.cap_risk_label: Optional[torch.Tensor] = torch.from_numpy(
                cap_targets[0].astype(np.float32, copy=False)
            ).to(device)
            self.cap_risk_valid: Optional[torch.Tensor] = torch.from_numpy(
                cap_targets[1].astype(np.bool_, copy=False)
            ).to(device)
        else:
            self.cap_risk_label = None
            self.cap_risk_valid = None

        # Exact behavior policy old_logp from rollout .npz when present
        self.behavior_old_lp, self.behavior_old_lp_valid = extract_behavior_old_logp(
            data, self.N, device=device
        )

        # Precomputed reference tensors (filled once by `precompute_reference`)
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

    @torch.no_grad()
    def precompute_reference(
        self,
        init_model: PureCivFormer,
        ref_model: PureCivFormer,
        *,
        same_ref_as_init: bool = True,
        batch_size: int = 512,
    ) -> None:
        """Compute frozen init/ref logits, ref_chosen_lp, exact behavior old_logp, and advantages ONCE."""
        init_model.eval()
        ref_model.eval()
        self.ref_logits = torch.empty((self.N, self.K), dtype=torch.float32, device=self.device)
        self.ref_chosen_lp = torch.empty((self.N,), dtype=torch.float32, device=self.device)
        model_init_lp = torch.empty((self.N,), dtype=torch.float32, device=self.device)
        old_val = torch.empty((self.N,), dtype=torch.float32, device=self.device)

        for s in range(0, self.N, batch_size):
            e = min(self.N, s + batch_size)
            sl = slice(s, e)
            wrel = self.get_world_rel(sl)
            H_w, mem_n, _ = init_model.encode_world(
                self.world_feat[sl].float(),
                self.world_type[sl],
                self.world_mask[sl],
                self.world_hex_qr[sl],
                world_rel=wrel,
                mem_prev=self.mem_prev[sl].float(),
                map_w=self.map_w,
                use_sdpa=True,
            )
            lg = init_model.score_actions(
                H_w,
                self.world_mask[sl],
                self.world_hex_qr[sl],
                self.act_feat[sl].float(),
                self.act_qr[sl],
                self.sub_id[sl],
                self.cand_feat[sl].float(),
                self.cand_verb[sl],
                self.cand_ptr[sl],
                self.cand_rel_qr[sl],
                self.cand_mask[sl],
                map_w=self.map_w,
                use_sdpa=True,
            ).float()
            lp_all = F.log_softmax(lg.masked_fill(~self.cand_mask[sl], -1e9), dim=-1)
            chosen_init_lp = lp_all.gather(1, self.chosen_idx[sl].unsqueeze(1)).squeeze(1)
            model_init_lp[sl] = chosen_init_lp
            cr_out = init_model.compute_critic_and_aux(
                H_w,
                self.world_mask[sl],
                mem_n,
                rl_critic_only=True,
                world_summary=getattr(init_model, "_last_pma_summary", None),
            )
            old_val[sl] = cr_out["v_win"].float()

            if same_ref_as_init:
                self.ref_logits[sl] = lg
                self.ref_chosen_lp[sl] = chosen_init_lp
            else:
                H_ref, _, _ = ref_model.encode_world(
                    self.world_feat[sl].float(),
                    self.world_type[sl],
                    self.world_mask[sl],
                    self.world_hex_qr[sl],
                    world_rel=wrel,
                    mem_prev=self.mem_prev[sl].float(),
                    map_w=self.map_w,
                    use_sdpa=True,
                )
                lg_ref = ref_model.score_actions(
                    H_ref,
                    self.world_mask[sl],
                    self.world_hex_qr[sl],
                    self.act_feat[sl].float(),
                    self.act_qr[sl],
                    self.sub_id[sl],
                    self.cand_feat[sl].float(),
                    self.cand_verb[sl],
                    self.cand_ptr[sl],
                    self.cand_rel_qr[sl],
                    self.cand_mask[sl],
                    map_w=self.map_w,
                    use_sdpa=True,
                ).float()
                self.ref_logits[sl] = lg_ref
                ref_lp_all = F.log_softmax(lg_ref.masked_fill(~self.cand_mask[sl], -1e9), dim=-1)
                self.ref_chosen_lp[sl] = ref_lp_all.gather(1, self.chosen_idx[sl].unsqueeze(1)).squeeze(1)

        # Use recorded behavior policy old_logp from .npz whenever present & valid
        self.init_old_lp, self.old_logp_source, self.behavior_old_lp_frac = merge_behavior_and_init_logp(
            model_init_lp, self.behavior_old_lp, self.behavior_old_lp_valid
        )

        # Normalized advantages (per-difficulty, clipped to [-4, 4])
        raw_adv = self.returns - old_val
        adv = torch.zeros_like(raw_adv)
        for did_v in torch.unique(self.diff_id).tolist():
            m_d = self.diff_id == int(did_v)
            if int(m_d.sum().item()) >= 8:
                a_d = raw_adv[m_d]
                adv[m_d] = (a_d - a_d.mean()) / (a_d.std() + 1e-6)
            else:
                adv[m_d] = (raw_adv[m_d] - raw_adv.mean()) / (raw_adv.std() + 1e-6)
        self.init_adv = adv.clamp(-4.0, 4.0)


# ============================================================================
# 4. Five Offline Validation Metrics & Pareto Selection
# ============================================================================

def compute_pairwise_cf_rank_accuracy(
    log_probs: np.ndarray,
    scores: np.ndarray,
    group_ids: np.ndarray,
    *,
    ref_log_probs: Optional[np.ndarray] = None,
    valid_mask: Optional[np.ndarray] = None,
    margin: float = 1e-6,
) -> Tuple[float, int, int]:
    """Compute pairwise winning-vs-losing branch accuracy within counterfactual groups.

    When `ref_log_probs` is supplied, ranks by reference-normalized log-ratio
    `log_probs - ref_log_probs` (eliminating cross-state action-count `K` bias).
    For each group `g` and valid ordered pair `(i, j)` with `scores[i] > scores[j] + margin`,
    awards `1.0` if `metric[i] > metric[j]`, `0.5` on exact tie, `0.0` otherwise.
    Returns `(accuracy, n_pairs, n_active_groups)`.
    """
    lp = np.asarray(log_probs, dtype=np.float64).reshape(-1)
    if ref_log_probs is not None:
        ref_lp = np.asarray(ref_log_probs, dtype=np.float64).reshape(-1)
        if ref_lp.shape != lp.shape:
            raise ValueError(f"ref_log_probs shape {ref_lp.shape} != log_probs shape {lp.shape}")
        lp = lp - ref_lp
    sc = np.asarray(scores, dtype=np.float64).reshape(-1)
    gid = np.asarray(group_ids, dtype=np.int64).reshape(-1)
    if lp.size == 0:
        return float("nan"), 0, 0
    if valid_mask is None:
        vm = np.isfinite(lp) & np.isfinite(sc)
    else:
        vm = np.asarray(valid_mask, dtype=np.bool_).reshape(-1) & np.isfinite(lp) & np.isfinite(sc)

    idx_v = np.flatnonzero(vm)
    if idx_v.size < 2:
        return float("nan"), 0, 0

    by_group: Dict[int, List[int]] = {}
    for i in idx_v.tolist():
        by_group.setdefault(int(gid[i]), []).append(i)

    correct = 0.0
    n_pairs = 0
    n_groups = 0
    m = float(margin)
    for idxs in by_group.values():
        if len(idxs) < 2:
            continue
        # Subsample oversized single groups cleanly
        if len(idxs) > 128:
            step = max(1, len(idxs) // 128)
            idxs = idxs[::step][:128]
        s_g = sc[idxs]
        lp_g = lp[idxs]
        ds = s_g[:, None] - s_g[None, :]
        pair_m = ds > m
        cnt = int(np.count_nonzero(pair_m))
        if cnt == 0:
            continue
        n_groups += 1
        dlp = lp_g[:, None] - lp_g[None, :]
        wins = int(np.count_nonzero(pair_m & (dlp > 1e-9)))
        ties = int(np.count_nonzero(pair_m & (np.abs(dlp) <= 1e-9)))
        correct += float(wins) + 0.5 * float(ties)
        n_pairs += cnt

    if n_pairs == 0:
        return float("nan"), 0, 0
    return float(correct / float(n_pairs)), n_pairs, n_groups


def compute_subsystem_drift_balance(
    drift_by_sub: Mapping[int, Optional[float]],
) -> Dict[str, Any]:
    """Compute `sub_drift_ratio = max_kl / median_kl` across active subsystems."""
    active: List[Tuple[int, float]] = [
        (int(sid), float(v))
        for sid, v in drift_by_sub.items()
        if v is not None and math.isfinite(float(v))
    ]
    if not active:
        return {
            "sub_drift_ratio": 1.0,
            "sub_drift_max_kl": 0.0,
            "sub_drift_median_kl": 0.0,
            "sub_drift_worst_sub": None,
            "n_active_subsystems": 0,
        }
    vals = np.array([v for _, v in active], dtype=np.float64)
    max_i = int(np.argmax(vals))
    max_kl = float(vals[max_i])
    worst_sub = int(active[max_i][0])
    med_kl = float(np.median(vals))
    if len(active) < 2 or max_kl <= 1e-7:
        ratio = 1.0
    else:
        ratio = float(max_kl / max(med_kl, 1e-6))
    return {
        "sub_drift_ratio": round(ratio, 4),
        "sub_drift_max_kl": round(max_kl, 6),
        "sub_drift_median_kl": round(med_kl, 6),
        "sub_drift_worst_sub": worst_sub,
        "n_active_subsystems": len(active),
    }


def _masked_kl_per_row_fp32(
    ref_logits: torch.Tensor,
    pol_logits: torch.Tensor,
    cand_mask: torch.Tensor,
) -> torch.Tensor:
    """Compute per-row `KL(softmax(ref) || softmax(pol))` strictly over legal actions in FP32."""
    legal = cand_mask.to(dtype=torch.bool)
    any_legal = legal.any(dim=-1)
    safe_legal = torch.where(any_legal.unsqueeze(-1), legal, torch.ones_like(legal))
    r_m = ref_logits.float().masked_fill(~safe_legal, -1e9)
    p_m = pol_logits.float().masked_fill(~safe_legal, -1e9)
    r_p = F.softmax(r_m, dim=-1)
    r_lp = F.log_softmax(r_m, dim=-1)
    p_lp = F.log_softmax(p_m, dim=-1)
    kl = torch.where(legal, r_p * (r_lp - p_lp), torch.zeros_like(r_p)).sum(dim=-1).clamp(min=0.0)
    return torch.where(any_legal, kl, torch.zeros_like(kl))


@torch.no_grad()
def evaluate_variant_on_val_bank(
    model: PureCivFormer,
    val_split: WarmTensorSplit,
    *,
    preserve_bank: Optional[RealBNWPreservationBank] = None,
    space_bank: Optional[SpaceDemoTensorBank] = None,
    gates: TriageGates = TriageGates(),
    batch_size: int = 512,
) -> Dict[str, Any]:
    """Evaluate all 5 offline gates on the map-disjoint held-out validation bank."""
    was_train = model.training
    model.eval()

    n = val_split.N
    pol_logits_all = np.empty((n, val_split.K), dtype=np.float32)
    chosen_lp_all = np.empty((n,), dtype=np.float32)
    peaceful_kls: List[np.ndarray] = []
    cap_probs: List[np.ndarray] = []
    cap_labels: List[np.ndarray] = []
    cap_valid: List[np.ndarray] = []
    space_correct_local = 0
    space_total_local = 0

    assert val_split.ref_logits is not None, "val_split.precompute_reference must be called before evaluation"

    for s in range(0, n, batch_size):
        e = min(n, s + batch_size)
        sl = slice(s, e)
        wrel = val_split.get_world_rel(sl)
        H_w, mem_n, _ = model.encode_world(
            val_split.world_feat[sl].float(),
            val_split.world_type[sl],
            val_split.world_mask[sl],
            val_split.world_hex_qr[sl],
            world_rel=wrel,
            mem_prev=val_split.mem_prev[sl].float(),
            map_w=val_split.map_w,
            use_sdpa=True,
        )
        lg = model.score_actions(
            H_w,
            val_split.world_mask[sl],
            val_split.world_hex_qr[sl],
            val_split.act_feat[sl].float(),
            val_split.act_qr[sl],
            val_split.sub_id[sl],
            val_split.cand_feat[sl].float(),
            val_split.cand_verb[sl],
            val_split.cand_ptr[sl],
            val_split.cand_rel_qr[sl],
            val_split.cand_mask[sl],
            map_w=val_split.map_w,
            use_sdpa=True,
        ).float()
        pol_logits_all[s:e] = lg.cpu().numpy()

        lp_all = F.log_softmax(lg.masked_fill(~val_split.cand_mask[sl], -1e9), dim=-1)
        chosen_lp = lp_all.gather(1, val_split.chosen_idx[sl].unsqueeze(1)).squeeze(1)
        chosen_lp_all[s:e] = chosen_lp.cpu().numpy()

        row_kl = _masked_kl_per_row_fp32(val_split.ref_logits[sl], lg, val_split.cand_mask[sl])
        p_mask = val_split.is_peaceful[sl]
        if bool(p_mask.any().item()):
            peaceful_kls.append(row_kl[p_mask].cpu().numpy())

        if val_split.cap_risk_label is not None and val_split.cap_risk_valid is not None:
            cr_out = model.compute_critic_and_aux(
                H_w,
                val_split.world_mask[sl],
                mem_n,
                rl_critic_only=True,
                include_cap_risk=True,
                world_summary=getattr(model, "_last_pma_summary", None),
            )
            cap_probs.append(torch.sigmoid(cr_out["cap_risk_20t_logit"].float()).cpu().numpy())
            cap_labels.append(val_split.cap_risk_label[sl].cpu().numpy())
            cap_valid.append(val_split.cap_risk_valid[sl].cpu().numpy())

        if val_split.is_space is not None:
            sp_m = val_split.is_space[sl]
            if bool(sp_m.any().item()):
                pred = lg.masked_fill(~val_split.cand_mask[sl], -1e9).argmax(dim=-1)
                ok = (pred == val_split.chosen_idx[sl]) & sp_m
                space_correct_local += int(ok.sum().item())
                space_total_local += int(sp_m.sum().item())

    # (a) cf_rank_acc (reference-normalized to eliminate cross-state action-count K bias)
    val_cm_np = val_split.cand_mask.cpu().numpy()
    val_act_np = val_split.chosen_idx.cpu().numpy()
    cf_valid = (val_cm_np.sum(axis=-1) >= 2) & val_cm_np[np.arange(n), val_act_np]
    val_ref_lp_np = val_split.ref_chosen_lp.cpu().numpy() if val_split.ref_chosen_lp is not None else None
    cf_rank_acc, cf_n_pairs, cf_n_groups = compute_pairwise_cf_rank_accuracy(
        chosen_lp_all,
        val_split.cf_scores.cpu().numpy(),
        val_split.cf_group_id.cpu().numpy(),
        ref_log_probs=val_ref_lp_np,
        valid_mask=cf_valid,
    )

    # (b) cap_risk_20t_auroc
    if cap_probs:
        cap_m = bnw_rl.compute_binary_calibration_metrics(
            np.concatenate(cap_probs),
            np.concatenate(cap_labels),
            np.concatenate(cap_valid),
        )
        cap_auroc = float(cap_m["auroc"])
        cap_brier = float(cap_m["brier"])
        cap_n_valid = int(cap_m["n_valid"])
    else:
        cap_auroc = float("nan")
        cap_brier = float("nan")
        cap_n_valid = 0

    # (c) peaceful_preserve_kl (combine val peaceful states + optional preserve_bank full pass)
    if preserve_bank is not None and preserve_bank.N > 0:
        pb_kls: List[np.ndarray] = []
        for s in range(0, preserve_bank.N, batch_size):
            e = min(preserve_bank.N, s + batch_size)
            idx = torch.arange(s, e, device=preserve_bank.device)
            wrel = (
                _unpack_rel_2bit_gpu(preserve_bank.world_rel_packed[idx])
                if preserve_bank.world_rel_packed is not None
                else preserve_bank.world_rel_full[idx]
            )
            H_w, _, _ = model.encode_world(
                preserve_bank.world_feat[idx].float(),
                preserve_bank.world_type[idx],
                preserve_bank.world_mask[idx],
                preserve_bank.world_hex_qr[idx],
                world_rel=wrel,
                mem_prev=preserve_bank.mem_prev[idx].float(),
                map_w=preserve_bank.map_w,
                use_sdpa=True,
            )
            lg_pb = model.score_actions(
                H_w,
                preserve_bank.world_mask[idx],
                preserve_bank.world_hex_qr[idx],
                preserve_bank.act_feat[idx].float(),
                preserve_bank.act_qr[idx],
                preserve_bank.sub_id[idx],
                preserve_bank.cand_feat[idx].float(),
                preserve_bank.cand_verb[idx],
                preserve_bank.cand_ptr[idx],
                preserve_bank.cand_rel_qr[idx],
                preserve_bank.cand_mask[idx],
                map_w=preserve_bank.map_w,
                use_sdpa=True,
            ).float()
            pb_kls.append(_masked_kl_per_row_fp32(preserve_bank.ref_logits[idx], lg_pb, preserve_bank.cand_mask[idx]).cpu().numpy())
        peaceful_kls.extend(pb_kls)

    if peaceful_kls:
        all_p_kl = np.concatenate(peaceful_kls)
        peaceful_preserve_kl = float(np.mean(all_p_kl))
        peaceful_n = int(all_p_kl.size)
    else:
        # Fallback to overall val KL if 0 peaceful rows exist
        ref_np = val_split.ref_logits.cpu().numpy()
        drift_tmp = bnw_rl.compute_policy_drift_by_subsystem(
            pol_logits_all, ref_np, val_cm_np, val_split.sub_id.cpu().numpy(), n_subsystems=N_SUBSYSTEMS
        )
        vals_tmp = [v for v in drift_tmp.values() if v is not None]
        peaceful_preserve_kl = float(np.mean(vals_tmp)) if vals_tmp else 0.0
        peaceful_n = 0

    # (d) space_top1_acc
    if space_bank is not None and space_bank.N > 0:
        sp_eval = space_bank.eval_accuracy(model, batch_size=batch_size)
        space_top1_acc = float(sp_eval["overall_acc_pct"]) / 100.0
        space_n = int(sp_eval["n"])
    elif space_total_local > 0:
        space_top1_acc = float(space_correct_local) / float(space_total_local)
        space_n = int(space_total_local)
    else:
        space_top1_acc = float("nan")
        space_n = 0

    # (e) sub_drift_ratio
    drift_by_sub = bnw_rl.compute_policy_drift_by_subsystem(
        pol_logits_all,
        val_split.ref_logits.cpu().numpy(),
        val_cm_np,
        val_split.sub_id.cpu().numpy(),
        n_subsystems=N_SUBSYSTEMS,
    )
    drift_stats = compute_subsystem_drift_balance(drift_by_sub)
    sub_drift_ratio = float(drift_stats["sub_drift_ratio"])

    if was_train:
        model.train()

    # Check hard gates
    gate_failures: List[str] = []
    if not math.isfinite(peaceful_preserve_kl) or peaceful_preserve_kl > float(gates.max_peaceful_kl):
        gate_failures.append(
            f"peaceful_preserve_kl={peaceful_preserve_kl:.6f} > max_peaceful_kl={gates.max_peaceful_kl:.6f}"
        )
    if not math.isfinite(sub_drift_ratio) or sub_drift_ratio > float(gates.max_sub_drift_ratio):
        gate_failures.append(
            f"sub_drift_ratio={sub_drift_ratio:.3f} > max_sub_drift_ratio={gates.max_sub_drift_ratio:.3f}"
        )
    if gates.min_space_top1_acc > 0.0 and space_n > 0:
        if (not math.isfinite(space_top1_acc)) or space_top1_acc < float(gates.min_space_top1_acc):
            gate_failures.append(
                f"space_top1_acc={space_top1_acc:.4f} < min_space_top1_acc={gates.min_space_top1_acc:.4f}"
            )
    if gates.min_cf_rank_acc > 0.0 and cf_n_pairs > 0:
        if (not math.isfinite(cf_rank_acc)) or cf_rank_acc < float(gates.min_cf_rank_acc):
            gate_failures.append(
                f"cf_rank_acc={cf_rank_acc:.4f} < min_cf_rank_acc={gates.min_cf_rank_acc:.4f}"
            )
    if gates.min_cap_risk_auroc > 0.0 and cap_n_valid > 0 and math.isfinite(cap_auroc):
        if cap_auroc < float(gates.min_cap_risk_auroc):
            gate_failures.append(
                f"cap_risk_20t_auroc={cap_auroc:.4f} < min_cap_risk_auroc={gates.min_cap_risk_auroc:.4f}"
            )

    return {
        "cf_rank_acc": round(cf_rank_acc, 5) if math.isfinite(cf_rank_acc) else None,
        "cf_n_pairs": int(cf_n_pairs),
        "cf_n_groups": int(cf_n_groups),
        "cap_risk_20t_auroc": round(cap_auroc, 5) if math.isfinite(cap_auroc) else None,
        "cap_risk_20t_brier": round(cap_brier, 5) if math.isfinite(cap_brier) else None,
        "cap_risk_n_valid": int(cap_n_valid),
        "peaceful_preserve_kl": round(peaceful_preserve_kl, 6),
        "peaceful_n": int(peaceful_n),
        "space_top1_acc": round(space_top1_acc, 5) if math.isfinite(space_top1_acc) else None,
        "space_n": int(space_n),
        **drift_stats,
        "policy_drift_by_subsystem": {str(k): v for k, v in drift_by_sub.items()},
        "gate_passed": len(gate_failures) == 0,
        "gate_failures": gate_failures,
    }


@torch.no_grad()
def evaluate_variant_on_shared_val_bank(
    model: PureCivFormer,
    val_bank: SharedTensorBank,
    *,
    preserve_bank: Optional[SharedTensorBank] = None,
    space_bank: Optional[SharedTensorBank] = None,
    gates: TriageGates = TriageGates(),
    batch_size: int = DEFAULT_REF_PREPASS_BATCH_SIZE,
) -> Dict[str, Any]:
    """Fast vectorized 5-gate evaluation on `SharedTensorBank` reusing precomputed static hex biases."""
    was_train = model.training
    model.eval()
    dev = val_bank.device
    n = val_bank.N
    bs = max(1, int(batch_size))

    assert val_bank.ref_logits is not None, "val_bank.ref_logits must be precomputed before evaluation"
    assert val_bank.chosen_idx is not None

    chosen_lp_all = torch.empty((n,), dtype=torch.float32, device=dev)
    acc_dt = torch.float32 if dev.type == "mps" else torch.float64
    peaceful_kl_sum = torch.zeros((), dtype=acc_dt, device=dev)
    peaceful_kl_cnt = torch.zeros((), dtype=torch.int64, device=dev)
    sub_kl_sum = torch.zeros((N_SUBSYSTEMS,), dtype=acc_dt, device=dev)
    sub_kl_cnt = torch.zeros((N_SUBSYSTEMS,), dtype=torch.int64, device=dev)
    space_ok_t = torch.zeros((), dtype=torch.int64, device=dev)
    space_tot_t = torch.zeros((), dtype=torch.int64, device=dev)

    cap_probs: List[np.ndarray] = []
    cap_labels: List[np.ndarray] = []
    cap_valid: List[np.ndarray] = []

    for s in range(0, n, bs):
        e = min(n, s + bs)
        sl = slice(s, e)
        wrel = val_bank.get_world_rel(sl)
        wbd = val_bank.world_b_dist[sl] if val_bank.world_b_dist is not None else None
        wbdr = val_bank.world_b_dir[sl] if val_bank.world_b_dir is not None else None
        cabd = val_bank.ca_b_dist[sl] if val_bank.ca_b_dist is not None else None
        cabdr = val_bank.ca_b_dir[sl] if val_bank.ca_b_dir is not None else None
        wf_b = val_bank.world_feat[sl] if val_bank.use_bf16 else val_bank.world_feat[sl].float()
        mp_b = val_bank.mem_prev[sl] if val_bank.use_bf16 else val_bank.mem_prev[sl].float()
        af_b = val_bank.act_feat[sl] if val_bank.use_bf16 else val_bank.act_feat[sl].float()
        cf_b = val_bank.cand_feat[sl] if val_bank.use_bf16 else val_bank.cand_feat[sl].float()

        with _autocast_ctx(dev, val_bank.use_bf16):
            H_w, mem_n, _, pma_s = encode_world_fast(
                model,
                wf_b,
                val_bank.world_type[sl],
                val_bank.world_mask[sl],
                val_bank.world_hex_qr[sl],
                world_rel=wrel,
                mem_prev=mp_b,
                map_w=val_bank.map_w,
                precomputed_b_dist=wbd,
                precomputed_b_dir=wbdr,
                use_sdpa=True,
            )
            lg = score_actions_fast(
                model,
                H_w,
                val_bank.world_mask[sl],
                val_bank.world_hex_qr[sl],
                af_b,
                val_bank.act_qr[sl],
                val_bank.sub_id[sl],
                cf_b,
                val_bank.cand_verb[sl],
                val_bank.cand_ptr[sl],
                val_bank.cand_rel_qr[sl],
                val_bank.cand_mask[sl],
                map_w=val_bank.map_w,
                precomputed_ca_b_dist=cabd,
                precomputed_ca_b_dir=cabdr,
                use_sdpa=True,
            )
            cr_out = (
                model.compute_critic_and_aux(
                    H_w,
                    val_bank.world_mask[sl],
                    mem_n,
                    rl_critic_only=True,
                    include_cap_risk=True,
                    world_summary=pma_s,
                )
                if (val_bank.cap_risk_label is not None and val_bank.cap_risk_valid is not None)
                else None
            )

        lg_f = lg.float()
        cm_b = val_bank.cand_mask[sl]
        act_b = val_bank.chosen_idx[sl]
        lp_all = F.log_softmax(lg_f.masked_fill(~cm_b, -1e9), dim=-1)
        chosen_lp_all[sl] = lp_all.gather(1, act_b.unsqueeze(1)).squeeze(1)

        row_kl = _masked_kl_per_row_fp32(val_bank.ref_logits[sl], lg_f, cm_b)
        any_legal = cm_b.any(dim=-1)
        compute_per_subsystem_kl_vectorized(
            row_kl,
            val_bank.sub_id[sl],
            n_subsystems=N_SUBSYSTEMS,
            valid_mask=any_legal,
            sum_buf=sub_kl_sum,
            count_buf=sub_kl_cnt,
        )

        if val_bank.is_peaceful is not None:
            p_m = val_bank.is_peaceful[sl] & any_legal
            peaceful_kl_sum.add_(torch.where(p_m, row_kl.to(dtype=acc_dt), torch.zeros_like(row_kl, dtype=acc_dt)).sum())
            peaceful_kl_cnt.add_(p_m.to(dtype=torch.int64).sum())

        if cr_out is not None and val_bank.cap_risk_label is not None and val_bank.cap_risk_valid is not None:
            cap_probs.append(torch.sigmoid(cr_out["cap_risk_20t_logit"].float()).cpu().numpy())
            cap_labels.append(val_bank.cap_risk_label[sl].cpu().numpy())
            cap_valid.append(val_bank.cap_risk_valid[sl].cpu().numpy())

        if val_bank.is_space is not None:
            sp_m = val_bank.is_space[sl]
            pred = lg_f.masked_fill(~cm_b, -1e9).argmax(dim=-1)
            space_ok_t.add_(((pred == act_b) & sp_m).to(dtype=torch.int64).sum())
            space_tot_t.add_(sp_m.to(dtype=torch.int64).sum())

    # (a) cf_rank_acc
    val_cm_np = val_bank.cand_mask.cpu().numpy()
    val_act_np = val_bank.chosen_idx.cpu().numpy()
    cf_valid = (val_cm_np.sum(axis=-1) >= 2) & val_cm_np[np.arange(n), val_act_np]
    val_ref_lp_np = val_bank.ref_chosen_lp.cpu().numpy() if val_bank.ref_chosen_lp is not None else None
    assert val_bank.cf_scores is not None and val_bank.cf_group_id is not None
    cf_rank_acc, cf_n_pairs, cf_n_groups = compute_pairwise_cf_rank_accuracy(
        chosen_lp_all.cpu().numpy(),
        val_bank.cf_scores.cpu().numpy(),
        val_bank.cf_group_id.cpu().numpy(),
        ref_log_probs=val_ref_lp_np,
        valid_mask=cf_valid,
    )

    # (b) cap_risk_20t_auroc
    if cap_probs:
        cap_m = bnw_rl.compute_binary_calibration_metrics(
            np.concatenate(cap_probs),
            np.concatenate(cap_labels),
            np.concatenate(cap_valid),
        )
        cap_auroc = float(cap_m["auroc"])
        cap_brier = float(cap_m["brier"])
        cap_n_valid = int(cap_m["n_valid"])
    else:
        cap_auroc = float("nan")
        cap_brier = float("nan")
        cap_n_valid = 0

    # (c) peaceful_preserve_kl (combine val peaceful states + optional preserve_bank full pass)
    if preserve_bank is not None and preserve_bank.N > 0 and preserve_bank.ref_logits is not None:
        for s in range(0, preserve_bank.N, bs):
            e = min(preserve_bank.N, s + bs)
            sl = slice(s, e)
            wrel = preserve_bank.get_world_rel(sl)
            wbd = preserve_bank.world_b_dist[sl] if preserve_bank.world_b_dist is not None else None
            wbdr = preserve_bank.world_b_dir[sl] if preserve_bank.world_b_dir is not None else None
            cabd = preserve_bank.ca_b_dist[sl] if preserve_bank.ca_b_dist is not None else None
            cabdr = preserve_bank.ca_b_dir[sl] if preserve_bank.ca_b_dir is not None else None
            wf_b = preserve_bank.world_feat[sl] if preserve_bank.use_bf16 else preserve_bank.world_feat[sl].float()
            mp_b = preserve_bank.mem_prev[sl] if preserve_bank.use_bf16 else preserve_bank.mem_prev[sl].float()
            af_b = preserve_bank.act_feat[sl] if preserve_bank.use_bf16 else preserve_bank.act_feat[sl].float()
            cf_b = preserve_bank.cand_feat[sl] if preserve_bank.use_bf16 else preserve_bank.cand_feat[sl].float()
            with _autocast_ctx(dev, preserve_bank.use_bf16):
                H_w, _, _, _ = encode_world_fast(
                    model,
                    wf_b,
                    preserve_bank.world_type[sl],
                    preserve_bank.world_mask[sl],
                    preserve_bank.world_hex_qr[sl],
                    world_rel=wrel,
                    mem_prev=mp_b,
                    map_w=preserve_bank.map_w,
                    precomputed_b_dist=wbd,
                    precomputed_b_dir=wbdr,
                    use_sdpa=True,
                )
                lg_pb = score_actions_fast(
                    model,
                    H_w,
                    preserve_bank.world_mask[sl],
                    preserve_bank.world_hex_qr[sl],
                    af_b,
                    preserve_bank.act_qr[sl],
                    preserve_bank.sub_id[sl],
                    cf_b,
                    preserve_bank.cand_verb[sl],
                    preserve_bank.cand_ptr[sl],
                    preserve_bank.cand_rel_qr[sl],
                    preserve_bank.cand_mask[sl],
                    map_w=preserve_bank.map_w,
                    precomputed_ca_b_dist=cabd,
                    precomputed_ca_b_dir=cabdr,
                    use_sdpa=True,
                )
            pb_kl = _masked_kl_per_row_fp32(preserve_bank.ref_logits[sl], lg_pb.float(), preserve_bank.cand_mask[sl])
            peaceful_kl_sum.add_(pb_kl.to(dtype=acc_dt).sum())
            peaceful_kl_cnt.add_(torch.tensor(int(pb_kl.numel()), dtype=torch.int64, device=dev))

    drift_by_sub = sub_kl_tensors_to_dict(sub_kl_sum, sub_kl_cnt, decimals=6)
    drift_stats = compute_subsystem_drift_balance(drift_by_sub)
    sub_drift_ratio = float(drift_stats["sub_drift_ratio"])

    peaceful_n = int(peaceful_kl_cnt.item())
    if peaceful_n > 0:
        peaceful_preserve_kl = float(peaceful_kl_sum.item()) / float(peaceful_n)
    else:
        vals_tmp = [v for v in drift_by_sub.values() if v is not None]
        peaceful_preserve_kl = float(np.mean(vals_tmp)) if vals_tmp else 0.0

    # (d) space_top1_acc
    if space_bank is not None and space_bank.N > 0 and space_bank.chosen_idx is not None:
        sp_ok = torch.zeros((), dtype=torch.int64, device=dev)
        for s in range(0, space_bank.N, bs):
            e = min(space_bank.N, s + bs)
            sl = slice(s, e)
            wrel = space_bank.get_world_rel(sl)
            wbd = space_bank.world_b_dist[sl] if space_bank.world_b_dist is not None else None
            wbdr = space_bank.world_b_dir[sl] if space_bank.world_b_dir is not None else None
            cabd = space_bank.ca_b_dist[sl] if space_bank.ca_b_dist is not None else None
            cabdr = space_bank.ca_b_dir[sl] if space_bank.ca_b_dir is not None else None
            wf_b = space_bank.world_feat[sl] if space_bank.use_bf16 else space_bank.world_feat[sl].float()
            mp_b = space_bank.mem_prev[sl] if space_bank.use_bf16 else space_bank.mem_prev[sl].float()
            af_b = space_bank.act_feat[sl] if space_bank.use_bf16 else space_bank.act_feat[sl].float()
            cf_b = space_bank.cand_feat[sl] if space_bank.use_bf16 else space_bank.cand_feat[sl].float()
            with _autocast_ctx(dev, space_bank.use_bf16):
                H_w, _, _, _ = encode_world_fast(
                    model,
                    wf_b,
                    space_bank.world_type[sl],
                    space_bank.world_mask[sl],
                    space_bank.world_hex_qr[sl],
                    world_rel=wrel,
                    mem_prev=mp_b,
                    map_w=space_bank.map_w,
                    precomputed_b_dist=wbd,
                    precomputed_b_dir=wbdr,
                    use_sdpa=True,
                )
                lg_sp = score_actions_fast(
                    model,
                    H_w,
                    space_bank.world_mask[sl],
                    space_bank.world_hex_qr[sl],
                    af_b,
                    space_bank.act_qr[sl],
                    space_bank.sub_id[sl],
                    cf_b,
                    space_bank.cand_verb[sl],
                    space_bank.cand_ptr[sl],
                    space_bank.cand_rel_qr[sl],
                    space_bank.cand_mask[sl],
                    map_w=space_bank.map_w,
                    precomputed_ca_b_dist=cabd,
                    precomputed_ca_b_dir=cabdr,
                    use_sdpa=True,
                )
            pred_sp = lg_sp.float().masked_fill(~space_bank.cand_mask[sl], -1e9).argmax(dim=-1)
            sp_ok.add_((pred_sp == space_bank.chosen_idx[sl]).to(dtype=torch.int64).sum())
        space_n = int(space_bank.N)
        space_top1_acc = float(sp_ok.item()) / float(max(1, space_n))
    else:
        space_total_local = int(space_tot_t.item())
        if space_total_local > 0:
            space_top1_acc = float(space_ok_t.item()) / float(space_total_local)
            space_n = space_total_local
        else:
            space_top1_acc = float("nan")
            space_n = 0

    if was_train:
        model.train()

    gate_failures: List[str] = []
    if not math.isfinite(peaceful_preserve_kl) or peaceful_preserve_kl > float(gates.max_peaceful_kl):
        gate_failures.append(
            f"peaceful_preserve_kl={peaceful_preserve_kl:.6f} > max_peaceful_kl={gates.max_peaceful_kl:.6f}"
        )
    if not math.isfinite(sub_drift_ratio) or sub_drift_ratio > float(gates.max_sub_drift_ratio):
        gate_failures.append(
            f"sub_drift_ratio={sub_drift_ratio:.3f} > max_sub_drift_ratio={gates.max_sub_drift_ratio:.3f}"
        )
    if gates.min_space_top1_acc > 0.0 and space_n > 0:
        if (not math.isfinite(space_top1_acc)) or space_top1_acc < float(gates.min_space_top1_acc):
            gate_failures.append(
                f"space_top1_acc={space_top1_acc:.4f} < min_space_top1_acc={gates.min_space_top1_acc:.4f}"
            )
    if gates.min_cf_rank_acc > 0.0 and cf_n_pairs > 0:
        if (not math.isfinite(cf_rank_acc)) or cf_rank_acc < float(gates.min_cf_rank_acc):
            gate_failures.append(
                f"cf_rank_acc={cf_rank_acc:.4f} < min_cf_rank_acc={gates.min_cf_rank_acc:.4f}"
            )
    if gates.min_cap_risk_auroc > 0.0 and cap_n_valid > 0 and math.isfinite(cap_auroc):
        if cap_auroc < float(gates.min_cap_risk_auroc):
            gate_failures.append(
                f"cap_risk_20t_auroc={cap_auroc:.4f} < min_cap_risk_auroc={gates.min_cap_risk_auroc:.4f}"
            )

    return {
        "cf_rank_acc": round(cf_rank_acc, 5) if math.isfinite(cf_rank_acc) else None,
        "cf_n_pairs": int(cf_n_pairs),
        "cf_n_groups": int(cf_n_groups),
        "cap_risk_20t_auroc": round(cap_auroc, 5) if math.isfinite(cap_auroc) else None,
        "cap_risk_20t_brier": round(cap_brier, 5) if math.isfinite(cap_brier) else None,
        "cap_risk_n_valid": int(cap_n_valid),
        "peaceful_preserve_kl": round(peaceful_preserve_kl, 6),
        "peaceful_n": int(peaceful_n),
        "space_top1_acc": round(space_top1_acc, 5) if math.isfinite(space_top1_acc) else None,
        "space_n": int(space_n),
        **drift_stats,
        "policy_drift_by_subsystem": {str(k): v for k, v in drift_by_sub.items()},
        "gate_passed": len(gate_failures) == 0,
        "gate_failures": gate_failures,
    }


def _objective_vector(entry: Mapping[str, Any]) -> Tuple[float, float, float, float, float]:
    """Return 5 maximization-oriented objectives for exact Pareto dominance:
    `(cf_rank_acc, cap_risk_20t_auroc, -peaceful_preserve_kl, space_top1_acc, -sub_drift_ratio)`.
    """
    m = entry["val_metrics"]
    cf = float(m["cf_rank_acc"]) if m.get("cf_rank_acc") is not None else 0.5
    auroc = float(m["cap_risk_20t_auroc"]) if m.get("cap_risk_20t_auroc") is not None else 0.5
    neg_pkl = -float(m["peaceful_preserve_kl"]) if m.get("peaceful_preserve_kl") is not None else -1e9
    sp = float(m["space_top1_acc"]) if m.get("space_top1_acc") is not None else 0.5
    neg_dr = -float(m["sub_drift_ratio"]) if m.get("sub_drift_ratio") is not None else -1e9
    return (cf, auroc, neg_pkl, sp, neg_dr)


def _dominates(a: Tuple[float, ...], b: Tuple[float, ...], eps: float = 1e-9) -> bool:
    """True iff vector `a` is >= `b` on all objectives and strictly > on at least one."""
    ge_all = all(x >= y - eps for x, y in zip(a, b))
    gt_any = any(x > y + eps for x, y in zip(a, b))
    return ge_all and gt_any


def rank_pareto_variants(
    results: List[Dict[str, Any]],
    *,
    top_k: int = 3,
) -> List[Dict[str, Any]]:
    """Annotate every variant with Pareto front rank, composite tie-breaker, and top-K survivor flag.

    Hard-gate passers are strictly prioritized ahead of gate-failed variants.
    Within gate passers, variants are layered into Pareto fronts (0 = Pareto-optimal frontier),
    with ties broken by composite utility across the 5 offline validation metrics.
    """
    if not results:
        return []

    def _composite_utility(entry: Mapping[str, Any]) -> float:
        m = entry["val_metrics"]
        cf = float(m["cf_rank_acc"]) if m.get("cf_rank_acc") is not None else 0.5
        auroc = float(m["cap_risk_20t_auroc"]) if m.get("cap_risk_20t_auroc") is not None else 0.5
        pkl = float(m["peaceful_preserve_kl"]) if m.get("peaceful_preserve_kl") is not None else 1.0
        sp = float(m["space_top1_acc"]) if m.get("space_top1_acc") is not None else 0.5
        dr = float(m["sub_drift_ratio"]) if m.get("sub_drift_ratio") is not None else 10.0
        # Bounded interpretable tie-breaker utility
        return (
            1.50 * cf
            + 1.00 * auroc
            + 1.00 * sp
            - 4.00 * pkl
            - 0.05 * math.log1p(max(0.0, dr - 1.0))
        )

    passers = [i for i, r in enumerate(results) if bool(r["val_metrics"]["gate_passed"])]
    failers = [i for i, r in enumerate(results) if not bool(r["val_metrics"]["gate_passed"])]

    vecs = {i: _objective_vector(results[i]) for i in range(len(results))}
    pareto_rank: Dict[int, int] = {}

    # Assign Pareto front layers separately for passers (0, 1, ...) and failers (1000, 1001, ...)
    for base_rank, group in ((0, passers), (1000, failers)):
        remaining = list(group)
        layer = base_rank
        while remaining:
            front: List[int] = []
            for i in remaining:
                if not any(_dominates(vecs[j], vecs[i]) for j in remaining if j != i):
                    front.append(i)
            for i in front:
                pareto_rank[i] = layer
            remaining = [i for i in remaining if i not in front]
            layer += 1

    ordered_indices = sorted(
        range(len(results)),
        key=lambda i: (
            0 if results[i]["val_metrics"]["gate_passed"] else 1,
            pareto_rank[i],
            -_composite_utility(results[i]),
            results[i]["variant"]["name"],
        ),
    )

    k_max = max(0, int(top_k))
    ranked: List[Dict[str, Any]] = []
    exported_count = 0
    for pos, idx in enumerate(ordered_indices, start=1):
        rec = copy.deepcopy(results[idx])
        passed = bool(rec["val_metrics"]["gate_passed"])
        pr = int(pareto_rank[idx])
        is_pareto_front = passed and (pr == 0)
        selected = passed and (exported_count < k_max)
        if selected:
            exported_count += 1
        rec["rank"] = pos
        rec["pareto_front_layer"] = pr if passed else None
        rec["is_pareto_optimal"] = is_pareto_front
        rec["composite_score"] = round(_composite_utility(rec), 6)
        rec["selected_for_export"] = selected
        ranked.append(rec)
    return ranked


# ============================================================================
# 5. Single-Variant Warm GPU Trainer & Full Batch Triage Orchestrator
# ============================================================================

def _clone_model_for_variant(
    base_model: PureCivFormer,
    base_state_cpu: Dict[str, torch.Tensor],
    variant: TriageVariant,
    device: torch.device,
) -> Tuple[PureCivFormer, Optional[Dict[str, Any]]]:
    """Instantiate a fresh model copy in memory from pre-loaded weights (with optional +1 depth)."""
    model = PureCivFormer(
        d_model=int(base_model.d_model),
        n_heads=int(base_model.n_heads),
        world_layers=int(base_model.world_layers),
        action_layers=int(base_model.action_layers),
        d_ffn_world=int(base_model.d_ffn_world),
        d_ffn_action=int(base_model.d_ffn_action),
        l_world=int(base_model.l_world),
        d_world_in=int(base_model.d_world_in),
        d_mem=int(base_model.d_mem),
        n_plans=int(base_model.n_plans),
        n_subsystems=int(base_model.n_subsystems),
        n_verbs=int(base_model.n_verbs),
    )
    model.load_state_dict(base_state_cpu, strict=True)
    expand_meta: Optional[Dict[str, Any]] = None
    if variant.depth_expand_stack is not None:
        model, expand_meta = depth_exp.expand_model_add_one_block(
            model,
            target_stack=variant.depth_expand_stack,
            insert_position="end",
            init_seed=int(variant.seed),
            expected_d_model=None,
        )
    model = model.to(device=device)
    model.use_sdpa = True
    return model, expand_meta


@torch.no_grad()
def _snapshot_split_ref_logits(
    model: PureCivFormer,
    split: WarmTensorSplit,
    *,
    batch_size: int = 512,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Snapshot current policy logits & chosen log-probs for moving pi_{k-1} trust-region refresh."""
    was_train = model.training
    model.eval()
    ref_logits = torch.empty((split.N, split.K), dtype=torch.float32, device=split.device)
    ref_chosen_lp = torch.empty((split.N,), dtype=torch.float32, device=split.device)
    for s in range(0, split.N, batch_size):
        e = min(split.N, s + batch_size)
        sl = slice(s, e)
        wrel = split.get_world_rel(sl)
        H_w, _, _ = model.encode_world(
            split.world_feat[sl].float(),
            split.world_type[sl],
            split.world_mask[sl],
            split.world_hex_qr[sl],
            world_rel=wrel,
            mem_prev=split.mem_prev[sl].float(),
            map_w=split.map_w,
            use_sdpa=True,
        )
        lg = model.score_actions(
            H_w,
            split.world_mask[sl],
            split.world_hex_qr[sl],
            split.act_feat[sl].float(),
            split.act_qr[sl],
            split.sub_id[sl],
            split.cand_feat[sl].float(),
            split.cand_verb[sl],
            split.cand_ptr[sl],
            split.cand_rel_qr[sl],
            split.cand_mask[sl],
            map_w=split.map_w,
            use_sdpa=True,
        ).float()
        ref_logits[sl] = lg
        lp_all = F.log_softmax(lg.masked_fill(~split.cand_mask[sl], -1e9), dim=-1)
        ref_chosen_lp[sl] = lp_all.gather(1, split.chosen_idx[sl].unsqueeze(1)).squeeze(1)
    if was_train:
        model.train()
    return ref_logits, ref_chosen_lp


def train_single_variant(
    model: PureCivFormer,
    train_split: WarmTensorSplit,
    variant: TriageVariant,
    *,
    preserve_bank: Optional[RealBNWPreservationBank] = None,
    space_bank: Optional[SpaceDemoTensorBank] = None,
    anchor_mode: str = "frozen_ref",
    default_vtrace_rho_bar: Optional[float] = None,
) -> Dict[str, Any]:
    """Run real PyTorch gradient updates for one variant on the warm pre-loaded train split."""
    torch.manual_seed(int(variant.seed))
    dev = train_split.device
    use_bf16 = train_split.use_bf16

    freeze_unused_bc_aux_heads(model)
    cap_risk_active = (
        float(variant.cap_risk_aux_coef) > 0.0
        and train_split.cap_risk_label is not None
        and train_split.cap_risk_valid is not None
        and bool(train_split.cap_risk_valid.any().item())
    )
    if hasattr(model.training_heads, "cap_risk_20t_head"):
        for p in model.training_heads.cap_risk_20t_head.parameters():
            p.requires_grad_(cap_risk_active)
    if cap_risk_active:
        for p in model.training_heads.aux_trunk.parameters():
            p.requires_grad_(True)
    if variant.freeze_backbone:
        freeze_world_backbone(model)

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        trainable,
        lr=float(variant.lr),
        weight_decay=1e-4,
        eps=1e-5,
        fused=(dev.type == "cuda"),
    )

    preserve_ctrl = (
        bnw_rl.AdaptiveKLController(
            variant.preserve_coef,
            target_kl=variant.target_kl,
            kl_min=variant.kl_min,
            kl_max=variant.kl_max,
        )
        if (variant.adaptive_kl and preserve_bank is not None and variant.preserve_coef > 0.0)
        else None
    )
    ema_ctrl = (
        bnw_rl.AdaptiveKLController(
            variant.ema_kl_coef,
            target_kl=variant.target_kl,
            kl_min=variant.kl_min,
            kl_max=variant.kl_max,
        )
        if (variant.adaptive_kl and variant.ema_kl_coef > 0.0)
        else None
    )

    assert train_split.ref_logits is not None
    assert train_split.ref_chosen_lp is not None
    assert train_split.init_old_lp is not None
    assert train_split.init_adv is not None

    active_ref_logits = train_split.ref_logits
    active_ref_chosen_lp = train_split.ref_chosen_lp
    eff_rho_bar = variant.vtrace_rho_bar if variant.vtrace_rho_bar is not None else default_vtrace_rho_bar
    anchor_refreshes = 0

    n = train_split.N
    mb = max(1, min(int(variant.minibatch_size), n))
    model.train()
    t0 = time.perf_counter()
    total_steps = 0
    last_epoch_stats: Dict[str, float] = {}
    n_epochs = max(1, int(variant.epochs))

    for ep in range(1, n_epochs + 1):
        perm = (
            bnw_rl._grouped_randperm(train_split.cf_group_id)
            if float(variant.cf_rank_coef) > 0.0
            else torch.randperm(n, device=dev)
        )
        cur_pres_coef = preserve_ctrl.beta if preserve_ctrl is not None else float(variant.preserve_coef)
        cur_ema_coef = ema_ctrl.beta if ema_ctrl is not None else float(variant.ema_kl_coef)

        acc = {
            "loss": 0.0,
            "pg": 0.0,
            "vf": 0.0,
            "cf": 0.0,
            "cap": 0.0,
            "kl": 0.0,
            "sp": 0.0,
            "is_ratio": 0.0,
            "n": 0,
        }
        for s in range(0, n, mb):
            idx = perm[s : s + mb]
            opt.zero_grad(set_to_none=True)
            wrel = train_split.get_world_rel(idx)

            with _autocast_ctx(dev, use_bf16):
                if variant.freeze_backbone:
                    with torch.no_grad():
                        H_w, mem_n, _ = model.encode_world(
                            train_split.world_feat[idx],
                            train_split.world_type[idx],
                            train_split.world_mask[idx],
                            train_split.world_hex_qr[idx],
                            world_rel=wrel,
                            mem_prev=train_split.mem_prev[idx],
                            map_w=train_split.map_w,
                            use_sdpa=True,
                        )
                else:
                    H_w, mem_n, _ = model.encode_world(
                        train_split.world_feat[idx],
                        train_split.world_type[idx],
                        train_split.world_mask[idx],
                        train_split.world_hex_qr[idx],
                        world_rel=wrel,
                        mem_prev=train_split.mem_prev[idx],
                        map_w=train_split.map_w,
                        use_sdpa=True,
                    )
                lg = model.score_actions(
                    H_w,
                    train_split.world_mask[idx],
                    train_split.world_hex_qr[idx],
                    train_split.act_feat[idx],
                    train_split.act_qr[idx],
                    train_split.sub_id[idx],
                    train_split.cand_feat[idx],
                    train_split.cand_verb[idx],
                    train_split.cand_ptr[idx],
                    train_split.cand_rel_qr[idx],
                    train_split.cand_mask[idx],
                    map_w=train_split.map_w,
                    use_sdpa=True,
                )
                cr_out = model.compute_critic_and_aux(
                    H_w,
                    train_split.world_mask[idx],
                    mem_n,
                    rl_critic_only=True,
                    include_cap_risk=cap_risk_active,
                    world_summary=getattr(model, "_last_pma_summary", None),
                )

            cf_v = 0.0
            cap_v = 0.0
            kl_v = 0.0
            is_ratio_v = 1.0
            with torch.amp.autocast(device_type=dev.type, enabled=False):
                lg_f = lg.float()
                cm_b = train_split.cand_mask[idx]
                act_b = train_split.chosen_idx[idx]
                adv_b = train_split.init_adv[idx]
                old_lp_b = train_split.init_old_lp[idx]
                peace_b = train_split.is_peaceful[idx]

                lp_all = F.log_softmax(lg_f.masked_fill(~cm_b, -1e9), dim=-1)
                probs = lp_all.exp()
                new_lp = lp_all.gather(1, act_b.unsqueeze(1)).squeeze(1)
                ent = -torch.where(cm_b, probs * lp_all, torch.zeros_like(probs)).sum(dim=-1).mean()

                # Exact off-policy importance ratio against behavior old_logp (+ optional V-trace rho_bar)
                vt_cap = eff_rho_bar if eff_rho_bar is not None else (1.0 if variant.loss_type == "vtrace" else None)
                is_out = compute_clipped_is_ratio(
                    new_lp,
                    old_lp_b,
                    clip_eps=float(variant.clip_eps),
                    rho_bar=vt_cap,
                )
                ratio = is_out["ratio"]
                vtrace_rho = is_out["vtrace_rho"]
                r_clip = is_out["clipped_ratio"]
                is_ratio_v = float(ratio.detach().mean().item())

                # Peaceful solvency downweight: dampens noisy RL policy updates on peaceful states
                # so defense updates don't break peaceful macro/solvency!
                pg_w = torch.where(
                    peace_b,
                    torch.full_like(adv_b, float(variant.peaceful_solvency_weight)),
                    torch.ones_like(adv_b),
                )
                w_norm = pg_w / pg_w.mean().clamp(min=1e-6)

                if variant.loss_type == "cispo":
                    pg_row = -(r_clip.detach() * adv_b.detach() * new_lp)
                elif variant.loss_type == "vtrace":
                    pg_row = -(vtrace_rho.detach() * adv_b.detach() * new_lp)
                elif variant.loss_type == "awr":
                    w_awr = torch.exp((adv_b.detach() * float(variant.awr_beta)).clamp(-4.0, 3.0))
                    w_awr = w_awr / w_awr.mean().clamp(min=1e-6)
                    pg_row = -(w_awr * new_lp)
                else:
                    pg_row = -torch.minimum(ratio * adv_b, r_clip * adv_b)
                pg_loss = (pg_row * w_norm).mean()

                v_loss = hl_gauss_loss(
                    cr_out["v_win_logits"].float(),
                    train_split.returns[idx].clamp(-1.25, 1.25),
                    model.training_heads.win_supports,
                    model.training_heads.win_sigma,
                )
                loss = pg_loss + float(variant.vf_coef) * v_loss - float(variant.ent_coef) * ent

                # Peaceful-vs-threatened asymmetric KL anchor
                if cur_ema_coef > 0.0:
                    row_kl = _masked_kl_per_row_fp32(active_ref_logits[idx], lg_f, cm_b)
                    kl_w = torch.where(
                        peace_b,
                        torch.full_like(row_kl, float(variant.peaceful_kl_ratio)),
                        torch.ones_like(row_kl),
                    )
                    ema_kl = (row_kl * kl_w).mean()
                    loss = loss + cur_ema_coef * ema_kl
                    kl_v = float(row_kl.mean().item())

                if cap_risk_active and train_split.cap_risk_label is not None and train_split.cap_risk_valid is not None:
                    cap_l = bnw_rl.compute_masked_cap_risk_bce_loss(
                        cr_out["cap_risk_20t_logit"].float(),
                        train_split.cap_risk_label[idx],
                        train_split.cap_risk_valid[idx],
                    )
                    loss = loss + float(variant.cap_risk_aux_coef) * cap_l
                    cap_v = float(cap_l.item())

                if float(variant.cf_rank_coef) > 0.0:
                    action_counts_b = cm_b.sum(dim=-1)
                    cf_valid = (action_counts_b >= 2) & cm_b.gather(1, act_b.unsqueeze(1)).squeeze(1)
                    cf_l = compute_ref_normalized_cf_dpo_loss(
                        new_lp,
                        active_ref_chosen_lp[idx],
                        train_split.cf_group_id[idx],
                        train_split.cf_scores[idx],
                        beta=float(variant.cf_dpo_beta),
                        margin=float(variant.cf_rank_margin),
                        action_counts=action_counts_b,
                        valid_mask=cf_valid,
                        score_temp=float(variant.cf_rank_temp),
                    )
                    loss = loss + float(variant.cf_rank_coef) * cf_l
                    cf_v = float(cf_l.item())

            if preserve_bank is not None and cur_pres_coef > 0.0 and preserve_bank.N > 0:
                p_kl = preserve_bank.sample_kl_loss(
                    model,
                    min(256, preserve_bank.N),
                    use_bf16=use_bf16,
                    freeze_backbone=variant.freeze_backbone,
                )
                loss = loss + cur_pres_coef * p_kl

            sp_v = 0.0
            if space_bank is not None and float(variant.space_ce_coef) > 0.0 and space_bank.N > 0:
                sp_idx = torch.randint(0, space_bank.N, (min(128, space_bank.N),), device=dev)
                sp_lg = space_bank.forward_idx(
                    model, sp_idx, use_bf16=use_bf16, freeze_backbone=variant.freeze_backbone
                )
                sp_lg = sp_lg.masked_fill(~space_bank.cand_mask[sp_idx], -1e9)
                sp_ce = F.cross_entropy(sp_lg, space_bank.chosen_idx[sp_idx])
                loss = loss + float(variant.space_ce_coef) * sp_ce
                sp_v = float(sp_ce.item())
            elif (
                train_split.is_space is not None
                and float(variant.space_ce_coef) > 0.0
                and bool(train_split.is_space[idx].any().item())
            ):
                sp_m = train_split.is_space[idx]
                sp_lg = lg.float()[sp_m].masked_fill(~train_split.cand_mask[idx][sp_m], -1e9)
                sp_ce = F.cross_entropy(sp_lg, train_split.chosen_idx[idx][sp_m])
                loss = loss + float(variant.space_ce_coef) * sp_ce
                sp_v = float(sp_ce.item())

            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            total_steps += 1

            acc["loss"] += float(loss.item())
            acc["pg"] += float(pg_loss.item())
            acc["vf"] += float(v_loss.item())
            acc["cf"] += cf_v
            acc["cap"] += cap_v
            acc["kl"] += kl_v
            acc["sp"] += sp_v
            acc["is_ratio"] += is_ratio_v
            acc["n"] += 1

        d = max(1, acc["n"])
        mean_kl = acc["kl"] / d
        if preserve_ctrl is not None:
            preserve_ctrl.update(mean_kl)
        if ema_ctrl is not None:
            ema_ctrl.update(mean_kl)
        last_epoch_stats = {
            "epoch": ep,
            "total_loss": round(acc["loss"] / d, 5),
            "pg_loss": round(acc["pg"] / d, 5),
            "v_loss": round(acc["vf"] / d, 5),
            "cf_loss": round(acc["cf"] / d, 5),
            "cap_risk_loss": round(acc["cap"] / d, 5),
            "mean_train_kl": round(mean_kl, 6),
            "mean_is_ratio": round(acc["is_ratio"] / d, 5),
            "space_ce": round(acc["sp"] / d, 5),
        }

        if (
            anchor_mode == "moving_prev"
            and int(variant.moving_anchor_refresh_epochs) > 0
            and (ep % int(variant.moving_anchor_refresh_epochs) == 0)
            and ep < n_epochs
        ):
            active_ref_logits, active_ref_chosen_lp = _snapshot_split_ref_logits(model, train_split)
            anchor_refreshes += 1

    return {
        "total_steps": int(total_steps),
        "train_wall_s": round(time.perf_counter() - t0, 3),
        "old_logp_source": train_split.old_logp_source,
        "behavior_old_lp_frac": round(float(train_split.behavior_old_lp_frac), 4),
        "vtrace_rho_bar": eff_rho_bar,
        "anchor_mode": anchor_mode,
        "anchor_refreshes": int(anchor_refreshes),
        "last_epoch": last_epoch_stats,
    }


def run_gpu_batch_triage(
    *,
    init_cvfc: Union[str, Path],
    rl_batch_paths: Sequence[Union[str, Path]],
    out_dir: Union[str, Path],
    variants: Sequence[TriageVariant],
    ref_cvfc: Optional[Union[str, Path]] = None,
    prev_cvfc: Optional[Union[str, Path]] = None,
    anchor_mode: str = "frozen_ref",
    vtrace_rho_bar: Optional[float] = None,
    val_batch_paths: Optional[Sequence[Union[str, Path]]] = None,
    preserve_bank_path: Optional[Union[str, Path]] = None,
    space_bank_path: Optional[Union[str, Path]] = None,
    val_frac: float = 0.20,
    split_seed: int = 42,
    top_k: int = 3,
    gates: TriageGates = TriageGates(),
    device: Optional[Union[str, torch.device]] = None,
    eval_batch_size: int = 512,
    fast_single_process: bool = False,
    use_compile: Optional[bool] = None,
    sub12_kl_mult: Optional[float] = None,
    ref_batch_size: Optional[int] = None,
) -> Dict[str, Any]:
    """Run warm single-process GPU triage across all variants, exporting ONLY top-K survivors."""
    if fast_single_process:
        return _run_gpu_batch_triage_fast(
            init_cvfc=init_cvfc,
            rl_batch_paths=rl_batch_paths,
            out_dir=out_dir,
            variants=variants,
            ref_cvfc=ref_cvfc,
            prev_cvfc=prev_cvfc,
            anchor_mode=anchor_mode,
            vtrace_rho_bar=vtrace_rho_bar,
            val_batch_paths=val_batch_paths,
            preserve_bank_path=preserve_bank_path,
            space_bank_path=space_bank_path,
            val_frac=val_frac,
            split_seed=split_seed,
            top_k=top_k,
            gates=gates,
            device=device,
            eval_batch_size=eval_batch_size,
            use_compile=use_compile,
            sub12_kl_mult=sub12_kl_mult,
            ref_batch_size=ref_batch_size,
        )
    t_total = time.perf_counter()
    anchor_info = resolve_trust_region_anchor(
        anchor_mode,
        init_cvfc=init_cvfc,
        ref_cvfc=ref_cvfc,
        prev_cvfc=prev_cvfc,
    )
    resolved_anchor_mode: str = anchor_info["anchor_mode"]
    effective_anchor_path: Path = anchor_info["effective_anchor_path"]
    same_ref: bool = bool(anchor_info["same_anchor_as_init"])

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    survivors_dir = out_root / "survivors"
    survivors_dir.mkdir(parents=True, exist_ok=True)

    dev = (
        torch.device(device)
        if device is not None
        else torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    )
    use_bf16 = dev.type == "cuda"

    # 1. Load data ONCE and enforce strict map-disjoint train/val split
    t_io = time.perf_counter()
    raw_train = load_concat_npz_batches(rl_batch_paths)
    if val_batch_paths:
        raw_val = load_concat_npz_batches(val_batch_paths)
        tr_maps, tr_col = extract_map_keys(raw_train)
        va_maps, va_col = extract_map_keys(raw_val)
        split_audit = verify_map_disjointness(tr_maps, va_maps, context=f"external val ({tr_col}/{va_col})")
        split_audit.update(
            {
                "map_key_column": tr_col,
                "n_train_samples": int(raw_train["sub_id"].shape[0]),
                "n_val_samples": int(raw_val["sub_id"].shape[0]),
                "external_val_batch": True,
            }
        )
        train_np = raw_train
        val_np = raw_val
    else:
        tr_idx, va_idx, split_audit = split_train_val_by_map(
            raw_train, val_frac=val_frac, split_seed=split_seed
        )
        train_np = _slice_npz_dict(raw_train, tr_idx)
        val_np = _slice_npz_dict(raw_train, va_idx)

    # 2. Load init & trust-region anchor models ONCE
    init_model = load_cvfc_binary(init_cvfc, device=dev)
    if not isinstance(init_model, PureCivFormer):
        raise TypeError(f"Expected PureCivFormer checkpoint, got {type(init_model).__name__}")
    init_model.use_sdpa = True
    base_state_cpu = {k: v.detach().cpu().clone() for k, v in init_model.state_dict().items()}

    if same_ref:
        ref_model = init_model
    else:
        ref_model = load_cvfc_binary(effective_anchor_path, device=dev).eval()
        assert isinstance(ref_model, PureCivFormer)
        ref_model.use_sdpa = True
        for p in ref_model.parameters():
            p.requires_grad_(False)

    # 3. Preload splits & optional preserve/space banks ONCE into GPU/RAM
    train_split = WarmTensorSplit(train_np, device=dev, use_bf16=use_bf16)
    val_split = WarmTensorSplit(val_np, device=dev, use_bf16=use_bf16)
    train_split.precompute_reference(init_model, ref_model, same_ref_as_init=same_ref, batch_size=eval_batch_size)
    val_split.precompute_reference(init_model, ref_model, same_ref_as_init=same_ref, batch_size=eval_batch_size)

    preserve_bank = (
        RealBNWPreservationBank(preserve_bank_path, ref_model=ref_model, device=dev, use_bf16=use_bf16)
        if (preserve_bank_path and str(preserve_bank_path).strip())
        else None
    )
    space_bank = (
        SpaceDemoTensorBank(Path(space_bank_path), dev, use_bf16=use_bf16)
        if (space_bank_path and str(space_bank_path).strip())
        else None
    )

    # Evaluate frozen base model on val bank for transparent before/after delta
    baseline_val = evaluate_variant_on_val_bank(
        init_model,
        val_split,
        preserve_bank=preserve_bank,
        space_bank=space_bank,
        gates=gates,
        batch_size=eval_batch_size,
    )
    preload_wall_s = round(time.perf_counter() - t_io, 3)

    # 4. Train & evaluate every variant in the warm process; keep trained state dicts in CPU RAM
    #    and export ONLY the top-K Pareto-dominant gate-passing survivors!
    raw_results: List[Dict[str, Any]] = []
    trained_models_cpu: Dict[str, Tuple[PureCivFormer, Dict[str, torch.Tensor]]] = {}

    for v in variants:
        t_v = time.perf_counter()
        v_model, expand_meta = _clone_model_for_variant(init_model, base_state_cpu, v, dev)
        tr_stats = train_single_variant(
            v_model,
            train_split,
            v,
            preserve_bank=preserve_bank,
            space_bank=space_bank,
            anchor_mode=resolved_anchor_mode,
            default_vtrace_rho_bar=vtrace_rho_bar,
        )
        val_metrics = evaluate_variant_on_val_bank(
            v_model,
            val_split,
            preserve_bank=preserve_bank,
            space_bank=space_bank,
            gates=gates,
            batch_size=eval_batch_size,
        )
        # Keep trained model state in CPU RAM only if it passed hard gates (saves RAM & guarantees zero bad exports)
        if val_metrics["gate_passed"]:
            trained_models_cpu[v.name] = (
                v_model.to("cpu"),
                {k: t.detach().cpu().clone() for k, t in v_model.state_dict().items()},
            )
        else:
            del v_model
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        raw_results.append(
            {
                "variant": v.to_dict(),
                "depth_expansion": expand_meta,
                "train_stats": tr_stats,
                "val_metrics": val_metrics,
                "variant_wall_s": round(time.perf_counter() - t_v, 3),
                "exported_cvfc": None,
            }
        )

    # 5. Pareto-rank and export ONLY the top-K survivors
    ranked = rank_pareto_variants(raw_results, top_k=top_k)
    exported_survivors: List[Dict[str, Any]] = []
    for entry in ranked:
        if entry["selected_for_export"]:
            v_name = entry["variant"]["name"]
            v_model, v_state = trained_models_cpu[v_name]
            v_model.load_state_dict(v_state, strict=True)
            out_cvfc = survivors_dir / f"rank{entry['rank']:02d}_{v_name}.cvfc"
            exp_meta = export_cvfc_binary(v_model, out_cvfc)
            entry["exported_cvfc"] = str(out_cvfc)
            entry["export_meta"] = exp_meta
            exported_survivors.append(
                {
                    "rank": entry["rank"],
                    "name": v_name,
                    "path": str(out_cvfc),
                    "is_pareto_optimal": entry["is_pareto_optimal"],
                    "composite_score": entry["composite_score"],
                    "val_metrics": {
                        "cf_rank_acc": entry["val_metrics"]["cf_rank_acc"],
                        "cap_risk_20t_auroc": entry["val_metrics"]["cap_risk_20t_auroc"],
                        "peaceful_preserve_kl": entry["val_metrics"]["peaceful_preserve_kl"],
                        "space_top1_acc": entry["val_metrics"]["space_top1_acc"],
                        "sub_drift_ratio": entry["val_metrics"]["sub_drift_ratio"],
                    },
                }
            )

    leaderboard = {
        "schema_version": 1,
        "device": str(dev),
        "init_cvfc": str(init_cvfc),
        "ref_cvfc": str(ref_cvfc or init_cvfc),
        "anchor_mode": resolved_anchor_mode,
        "effective_anchor_cvfc": str(effective_anchor_path),
        "old_logp_source": train_split.old_logp_source,
        "behavior_old_lp_frac": round(float(train_split.behavior_old_lp_frac), 4),
        "vtrace_rho_bar": vtrace_rho_bar,
        "rl_batches": [str(p) for p in rl_batch_paths],
        "split_audit": split_audit,
        "gates": gates.to_dict(),
        "top_k": int(top_k),
        "n_variants_evaluated": len(ranked),
        "n_gate_passed": sum(1 for r in ranked if r["val_metrics"]["gate_passed"]),
        "n_exported": len(exported_survivors),
        "preload_wall_s": preload_wall_s,
        "total_wall_s": round(time.perf_counter() - t_total, 3),
        "baseline_val_metrics": baseline_val,
        "exported_survivors": exported_survivors,
        "leaderboard": ranked,
    }
    lb_path = out_root / "triage_leaderboard.json"
    lb_path.write_text(json.dumps(leaderboard, indent=2), encoding="utf-8")
    return leaderboard


def _run_gpu_batch_triage_fast(
    *,
    init_cvfc: Union[str, Path],
    rl_batch_paths: Sequence[Union[str, Path]],
    out_dir: Union[str, Path],
    variants: Sequence[TriageVariant],
    ref_cvfc: Optional[Union[str, Path]] = None,
    prev_cvfc: Optional[Union[str, Path]] = None,
    anchor_mode: str = "frozen_ref",
    vtrace_rho_bar: Optional[float] = None,
    val_batch_paths: Optional[Sequence[Union[str, Path]]] = None,
    preserve_bank_path: Optional[Union[str, Path]] = None,
    space_bank_path: Optional[Union[str, Path]] = None,
    val_frac: float = 0.20,
    split_seed: int = 42,
    top_k: int = 3,
    gates: TriageGates = TriageGates(),
    device: Optional[Union[str, torch.device]] = None,
    eval_batch_size: int = DEFAULT_REF_PREPASS_BATCH_SIZE,
    use_compile: Optional[bool] = None,
    sub12_kl_mult: Optional[float] = None,
    ref_batch_size: Optional[int] = None,
) -> Dict[str, Any]:
    """Compiled single-process triage path backed by `fast_gpu_trainer.SharedTrainingContext`."""
    t_total = time.perf_counter()
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    survivors_dir = out_root / "survivors"
    survivors_dir.mkdir(parents=True, exist_ok=True)

    def _map_disjoint_split(
        raw_train: Mapping[str, np.ndarray],
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, Any]]:
        if val_batch_paths:
            raw_val = load_concat_npz_batches(val_batch_paths)
            tr_maps, tr_col = extract_map_keys(raw_train)
            va_maps, va_col = extract_map_keys(raw_val)
            audit = verify_map_disjointness(tr_maps, va_maps, context=f"external val ({tr_col}/{va_col})")
            audit.update(
                {
                    "map_key_column": tr_col,
                    "n_train_samples": int(raw_train["sub_id"].shape[0]),
                    "n_val_samples": int(raw_val["sub_id"].shape[0]),
                    "external_val_batch": True,
                }
            )
            return dict(raw_train), raw_val, audit
        tr_idx, va_idx, audit = split_train_val_by_map(
            raw_train, val_frac=val_frac, split_seed=split_seed
        )
        return _slice_npz_dict(raw_train, tr_idx), _slice_npz_dict(raw_train, va_idx), audit

    ctx = SharedTrainingContext.from_paths(
        init_cvfc=init_cvfc,
        rl_batch_paths=rl_batch_paths,
        ref_cvfc=ref_cvfc,
        prev_cvfc=prev_cvfc,
        anchor_mode=anchor_mode,
        preserve_bank_path=preserve_bank_path,
        space_bank_path=space_bank_path,
        device=device,
        enable_compile=use_compile,
        ref_batch_size=ref_batch_size,
        precompute_hex_bias=True,
        split_fn=_map_disjoint_split,
    )
    assert ctx.val_bank is not None
    assert ctx.split_audit is not None

    eff_sub12 = DEFAULT_SUB12_KL_MULT if sub12_kl_mult is None else float(sub12_kl_mult)
    runner = FastSingleProcessSweepRunner(
        ctx,
        use_compile=use_compile,
        default_vtrace_rho_bar=vtrace_rho_bar,
        default_sub12_kl_mult=eff_sub12,
    )
    eff_eval_bs = max(int(eval_batch_size), 1)

    baseline_val = evaluate_variant_on_shared_val_bank(
        ctx.init_model,
        ctx.val_bank,
        preserve_bank=ctx.preserve_bank,
        space_bank=ctx.space_bank,
        gates=gates,
        batch_size=eff_eval_bs,
    )

    raw_results: List[Dict[str, Any]] = []
    trained_models_cpu: Dict[str, Tuple[PureCivFormer, Dict[str, torch.Tensor]]] = {}

    for v in variants:
        t_v = time.perf_counter()
        v_eff = dataclasses.replace(v, sub12_kl_mult=eff_sub12) if sub12_kl_mult is not None else v
        v_model, expand_meta = ctx.clone_model_for_variant(
            depth_expand_stack=v_eff.depth_expand_stack,
            seed=int(v_eff.seed),
        )
        tr_stats = runner.train_variant(v_model, v_eff)
        val_metrics = evaluate_variant_on_shared_val_bank(
            v_model,
            ctx.val_bank,
            preserve_bank=ctx.preserve_bank,
            space_bank=ctx.space_bank,
            gates=gates,
            batch_size=eff_eval_bs,
        )
        if val_metrics["gate_passed"]:
            trained_models_cpu[v_eff.name] = (
                v_model.to("cpu"),
                {k: t.detach().cpu().clone() for k, t in v_model.state_dict().items()},
            )
        else:
            del v_model
        if ctx.device.type == "cuda":
            torch.cuda.empty_cache()

        raw_results.append(
            {
                "variant": v_eff.to_dict(),
                "depth_expansion": expand_meta,
                "train_stats": tr_stats,
                "val_metrics": val_metrics,
                "variant_wall_s": round(time.perf_counter() - t_v, 3),
                "exported_cvfc": None,
            }
        )

    ranked = rank_pareto_variants(raw_results, top_k=top_k)
    exported_survivors: List[Dict[str, Any]] = []
    for entry in ranked:
        if entry["selected_for_export"]:
            v_name = entry["variant"]["name"]
            v_model, v_state = trained_models_cpu[v_name]
            v_model.load_state_dict(v_state, strict=True)
            out_cvfc = survivors_dir / f"rank{entry['rank']:02d}_{v_name}.cvfc"
            exp_meta = export_cvfc_binary(v_model, out_cvfc)
            entry["exported_cvfc"] = str(out_cvfc)
            entry["export_meta"] = exp_meta
            exported_survivors.append(
                {
                    "rank": entry["rank"],
                    "name": v_name,
                    "path": str(out_cvfc),
                    "is_pareto_optimal": entry["is_pareto_optimal"],
                    "composite_score": entry["composite_score"],
                    "val_metrics": {
                        "cf_rank_acc": entry["val_metrics"]["cf_rank_acc"],
                        "cap_risk_20t_auroc": entry["val_metrics"]["cap_risk_20t_auroc"],
                        "peaceful_preserve_kl": entry["val_metrics"]["peaceful_preserve_kl"],
                        "space_top1_acc": entry["val_metrics"]["space_top1_acc"],
                        "sub_drift_ratio": entry["val_metrics"]["sub_drift_ratio"],
                    },
                }
            )

    leaderboard = {
        "schema_version": 1,
        "device": str(ctx.device),
        "init_cvfc": str(init_cvfc),
        "ref_cvfc": str(ref_cvfc or init_cvfc),
        "anchor_mode": ctx.anchor_mode,
        "effective_anchor_cvfc": str(ctx.effective_anchor_path),
        "old_logp_source": ctx.train_bank.old_logp_source,
        "behavior_old_lp_frac": round(float(ctx.train_bank.behavior_old_lp_frac), 4),
        "vtrace_rho_bar": vtrace_rho_bar,
        "fast_single_process": True,
        "fast_engine": {
            "preset": ctx.preset.to_dict(),
            "dataset_load_calls": int(ctx.dataset_load_calls),
            "hex_bias_precompute_calls": int(ctx.hex_bias_precompute_calls),
            "ref_prepass_calls": int(ctx.ref_prepass_calls),
            "sub12_kl_mult": float(eff_sub12),
            "use_compile": bool(runner.use_compile),
            "ref_batch_size": int(ctx.ref_batch_size),
        },
        "rl_batches": [str(p) for p in rl_batch_paths],
        "split_audit": ctx.split_audit,
        "gates": gates.to_dict(),
        "top_k": int(top_k),
        "n_variants_evaluated": len(ranked),
        "n_gate_passed": sum(1 for r in ranked if r["val_metrics"]["gate_passed"]),
        "n_exported": len(exported_survivors),
        "preload_wall_s": ctx.preload_wall_s,
        "total_wall_s": round(time.perf_counter() - t_total, 3),
        "baseline_val_metrics": baseline_val,
        "exported_survivors": exported_survivors,
        "leaderboard": ranked,
    }
    lb_path = out_root / "triage_leaderboard.json"
    lb_path.write_text(json.dumps(leaderboard, indent=2), encoding="utf-8")
    return leaderboard


# ============================================================================
# 6. CLI Entrypoint
# ============================================================================

def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Warm Single-Process Offline GPU Batch Triage (100x Idea Filter)"
    )
    ap.add_argument("--init-cvfc", required=True, help="Starting .cvfc v1 checkpoint (e.g. Arm D)")
    ap.add_argument("--ref-cvfc", default="", help="Reference .cvfc for KL anchor (defaults to --init-cvfc)")
    ap.add_argument(
        "--prev-cvfc",
        default="",
        help="Optional explicit pi_{k-1} checkpoint when --anchor-mode moving_prev (defaults to --init-cvfc)",
    )
    ap.add_argument(
        "--anchor-mode",
        default="frozen_ref",
        choices=VALID_ANCHOR_MODES,
        help="Trust-region anchor mode: 'frozen_ref' (pin to --ref-cvfc) or 'moving_prev' (move with pi_{k-1})",
    )
    ap.add_argument(
        "--vtrace-rho-bar",
        type=float,
        default=None,
        help="Optional V-trace importance-ratio truncation cap rho_bar (e.g. 1.0 or 1.5)",
    )
    ap.add_argument("--rl-batch", required=True, help="Comma-separated real-BNW .npz training batch path(s)")
    ap.add_argument("--val-batch", default="", help="Optional separate map-disjoint .npz validation batch path(s)")
    ap.add_argument("--preserve-bank", default="", help="Optional real-BNW preservation bank (.npz/.pt)")
    ap.add_argument("--space-bank", default="", help="Optional Space-closing demo bank (.npz)")
    ap.add_argument("--out-dir", required=True, help="Output directory for triage_leaderboard.json & top-K .cvfc")
    ap.add_argument("--preset", default="default_12", choices=("fast_8", "default_12", "wide_16"))
    ap.add_argument("--sweep-json", default="", help="Optional custom JSON sweep grid overriding --preset")
    ap.add_argument("--val-frac", type=float, default=0.20, help="Held-out map fraction when --val-batch is omitted")
    ap.add_argument("--split-seed", type=int, default=42)
    ap.add_argument("--top-k", type=int, default=3, help="Maximum number of Pareto survivors to export as .cvfc")
    ap.add_argument("--max-peaceful-kl", type=float, default=0.05, help="Hard gate on peaceful_preserve_kl")
    ap.add_argument("--max-sub-drift-ratio", type=float, default=10.0, help="Hard gate on max/median subsystem KL")
    ap.add_argument("--min-space-acc", type=float, default=0.0, help="Optional hard floor on space_top1_acc")
    ap.add_argument("--min-cf-rank-acc", type=float, default=0.0, help="Optional hard floor on cf_rank_acc")
    ap.add_argument("--min-cap-risk-auroc", type=float, default=0.0, help="Optional hard floor on cap_risk_20t_auroc")
    ap.add_argument("--device", default="", help="Optional torch device override (e.g. cuda:0, cpu)")
    ap.add_argument("--eval-batch-size", type=int, default=512)
    ap.add_argument(
        "--fast-single-process",
        action="store_true",
        help="Use fast_gpu_trainer (SharedTrainingContext + precomputed hex bias + fused RL/preserve/space forward + zero-sync KL)",
    )
    ap.add_argument(
        "--torch-compile",
        action="store_true",
        help="Explicitly enable torch.compile(mode='reduce-overhead') in --fast-single-process mode (graceful fallback on CPU/macOS)",
    )
    ap.add_argument(
        "--no-torch-compile",
        action="store_true",
        help="Disable torch.compile in --fast-single-process mode",
    )
    ap.add_argument(
        "--sub12-kl-mult",
        type=float,
        default=None,
        help="Override SUB 12 (SUB_DIPLOMACY_PROACTIVE) KL weight multiplier in --fast-single-process mode (default 4.0)",
    )
    ap.add_argument(
        "--ref-batch-size",
        type=int,
        default=None,
        help="Override shared BF16 ref_model prepass batch size in --fast-single-process mode (default 2048 on GPU)",
    )
    args = ap.parse_args(argv)

    use_compile_opt: Optional[bool] = None
    if args.no_torch_compile:
        use_compile_opt = False
    elif args.torch_compile:
        use_compile_opt = True

    rl_paths = [Path(p.strip()) for p in args.rl_batch.split(",") if p.strip()]
    val_paths = [Path(p.strip()) for p in args.val_batch.split(",") if p.strip()] if args.val_batch else None
    variants = load_sweep_variants(sweep_json=args.sweep_json or None, preset=args.preset)
    gates = TriageGates(
        max_peaceful_kl=float(args.max_peaceful_kl),
        max_sub_drift_ratio=float(args.max_sub_drift_ratio),
        min_space_top1_acc=float(args.min_space_acc),
        min_cf_rank_acc=float(args.min_cf_rank_acc),
        min_cap_risk_auroc=float(args.min_cap_risk_auroc),
    )

    lb = run_gpu_batch_triage(
        init_cvfc=Path(args.init_cvfc),
        ref_cvfc=Path(args.ref_cvfc) if args.ref_cvfc else None,
        prev_cvfc=Path(args.prev_cvfc) if args.prev_cvfc else None,
        anchor_mode=str(args.anchor_mode),
        vtrace_rho_bar=args.vtrace_rho_bar,
        rl_batch_paths=rl_paths,
        val_batch_paths=val_paths,
        preserve_bank_path=Path(args.preserve_bank) if args.preserve_bank else None,
        space_bank_path=Path(args.space_bank) if args.space_bank else None,
        out_dir=Path(args.out_dir),
        variants=variants,
        val_frac=float(args.val_frac),
        split_seed=int(args.split_seed),
        top_k=int(args.top_k),
        gates=gates,
        device=args.device or None,
        eval_batch_size=int(args.eval_batch_size),
        fast_single_process=bool(args.fast_single_process),
        use_compile=use_compile_opt,
        sub12_kl_mult=args.sub12_kl_mult,
        ref_batch_size=args.ref_batch_size,
    )
    print(
        json.dumps(
            {
                "n_variants": lb["n_variants_evaluated"],
                "n_gate_passed": lb["n_gate_passed"],
                "n_exported": lb["n_exported"],
                "preload_wall_s": lb["preload_wall_s"],
                "total_wall_s": lb["total_wall_s"],
                "exported_survivors": lb["exported_survivors"],
                "leaderboard_path": str(Path(args.out_dir) / "triage_leaderboard.json"),
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
