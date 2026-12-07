#!/usr/bin/env python3
"""Full-Control Async RL Learner & Multi-Seat Actor Fleet Dispatcher.

Implements the Training Council 2 RL execution engine (`docs/council_training_rl_league.md`)
for training unified `PureCivFormer` (and compute-matched `DeepSetsPoolNet` ablation)
from Advantage-Filtered BC to 100%-Deity inside the $210 GCP budget:

  - `--mode learner`:
      * `1x A100 80GB` BF16 + TF32 (FP32 optimizer & HL-Gauss targets, NO `torch.compile`!).
      * `--batch-size 8192`, 2 PPO epochs, domain-stratified minibatching.
      * 25-update Critic-Only Warmup with `ev_shape >= 0.30` auto-unfreeze gate.
      * Stage B decaying BC KL (`0.025 -> 0.0` by upd 110, `5x` weaker on
        `CITY_PRODUCTION` & `DIPLOMACY_PROACTIVE`).
      * Stage C R-NaD moving EMA magnet (`kl_ema = 0.010`, hard snapshot refresh every 25u).
      * Live red-flag alarms (`DEAD_WORLD_ATTENTION`, `MICRO_GRAD_DOMINANCE`,
        `VALUE_COLLAPSE`, `LAG_DROP_HIGH`, `SHAPING_CAP_BREACH`) logged to
        `debug_metrics.jsonl` and exposed on `GET /status`.
      * Multi-seat Fair Prince rollouts (3 learning seats per 6-civ game) + PFSP
        opponent pool + frozen `M13` + CP Prince/King/Emperor/Deity + matched `K=4`
        CRN Save-Fork drills (`T30/T80/T150/T250/T320`).
  - `--mode actor`:
      * Lightweight multi-worker actor fleet polling `/match_spec_batch`, caching
        policies by SHA256 in `/dev/shm/fc_actor/cache`, running `civ5-headless`,
        applying actor-side `subsample_trajectory_micro`, and POSTing to
        `/submit_episode` with HTTP 503 backpressure retry.
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import copy
import hashlib
import http.server
import importlib
import io
import json
import math
import os
import queue
import random
import shutil
import signal
import socketserver
import subprocess
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_SRC_ROOT = Path(__file__).resolve().parents[3]
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from civ_ai.civ5.training.fc_rl_ops import (
    DOMAIN_RL_SPECS,
    DOMAIN_TO_ID,
    FULL_CONTROL_DOMAINS,
    GAMMA_SHAPE_TURN,
    GAMMA_WIN_TURN,
    HL_GAUSS_NUM_BINS,
    LAMBDA_TURN,
    MAX_POLICY_LAG,
    MICRO_CAP_DOMAIN_IDS,
    MICRO_LOSS_WEIGHT_CAP,
    NUM_FC_DOMAINS,
    SHAPING_CUMULATIVE_CAP,
    PerDomainAdvantageEMA,
    PerDomainEntropyController,
    compute_balanced_cispo_loss,
    compute_bc_kl_coef,
    compute_elapsed_turn_vtrace_gae,
    compute_ema_kl_coef,
    compute_shaping_alpha,
    hl_gauss_51_supports,
    masked_categorical_stats,
    sample_domain_stratified_indices,
    subsample_trajectory_micro,
)


def _log(role: str, *args: Any) -> None:
    print(time.strftime("[%H:%M:%S]"), f"[fc-rl-{role}]", *args, file=sys.stderr, flush=True)


def _explained_variance(y_pred: torch.Tensor, y_true: torch.Tensor) -> float:
    if y_true.numel() < 2:
        return 0.0
    yt = y_true.detach().float()
    yp = y_pred.detach().float()
    var_y = float(torch.var(yt, unbiased=False).item())
    if var_y < 1e-8 or not math.isfinite(var_y):
        return 0.0
    var_err = float(torch.var(yt - yp, unbiased=False).item())
    ev = 1.0 - var_err / (var_y + 1e-8)
    return float(ev) if math.isfinite(ev) else float("nan")


# ---------------------------------------------------------------------------
# 1. Lazy Model Loader & Unified Duck-Typed Adapter (PureCivFormer / DeepSets / FullControl)
# ---------------------------------------------------------------------------
def load_fc_model(
    arch: str = "pure_civformer",
    **model_kwargs: Any,
) -> nn.Module:
    """Lazy-import `PureCivFormer` or `DeepSetsPoolNet` from `pure_civformer.py`.

    Falls back cleanly to `CivFormerFullControlNet` when `pure_civformer.py` is not
    installed yet, allowing seamless operation across M3 architecture branches.
    """
    key = str(arch).strip().lower()
    pure_mod: Optional[Any] = None
    try:
        pure_mod = importlib.import_module("civ_ai.civ5.models.pure_civformer")
    except ImportError:
        pure_mod = None

    if pure_mod is not None:
        if key in ("pure_civformer", "civformer", "transformer"):
            cls = getattr(pure_mod, "PureCivFormer", None)
            if cls is not None:
                return cls(**model_kwargs)
        elif key in ("deepsets", "deepsets_pool", "deepsetspoolnet", "pooled_mlp"):
            cls = getattr(pure_mod, "DeepSetsPoolNet", None)
            if cls is not None:
                return cls(**model_kwargs)

    # Fallback to unified CivFormerFullControlNet (already in repo)
    fc_mod = importlib.import_module("civ_ai.civ5.models.full_control_civformer")
    fc_cls = getattr(fc_mod, "CivFormerFullControlNet")
    if key in ("deepsets", "deepsets_pool", "deepsetspoolnet", "pooled_mlp"):
        model_kwargs.setdefault("use_cand_self_attn", False)
        model_kwargs.setdefault("use_cand_ent_attn", False)
    return fc_cls(**model_kwargs)


def _unwrap_model(model: nn.Module) -> nn.Module:
    m = model
    while hasattr(m, "_orig_mod") or hasattr(m, "module"):
        m = m._orig_mod if hasattr(m, "_orig_mod") else m.module
    return m


def partition_actor_critic_params(
    model: nn.Module,
    *,
    freeze_world_encoder_in_warmup: bool = True,
) -> Dict[str, List[nn.Parameter]]:
    """Partition any Full-Control model into disjoint `(actor, critic, world)` parameter lists.

    Supports `PureCivFormer`, `DeepSetsPoolNet`, and custom duck-typed models implementing
    `encode_world` + `score_actions`.
    """
    raw = _unwrap_model(model)
    critic_keywords = (
        "training_heads",
        "value_head",
        "critic",
        "v_win",
        "v_shape",
        "aux_head",
        "micro_value",
    )
    world_keywords = (
        "world_in",
        "world_type_emb",
        "world_blocks",
        "world_pma",
        "world_final_norm",
        "mem_to_tok",
        "mem_gru",
        "plan_fc",
        "entity_encoder",
        "world_encoder",
        "strat_gru",
        "plan_gru",
        "strat_in",
        "strat_out",
    )

    actor_params: List[nn.Parameter] = []
    critic_params: List[nn.Parameter] = []
    world_params: List[nn.Parameter] = []
    seen: set[int] = set()

    for name, p in raw.named_parameters():
        pid = id(p)
        if pid in seen:
            continue
        seen.add(pid)
        low = name.lower()
        if any(k in low for k in critic_keywords):
            critic_params.append(p)
        elif any(k in low for k in world_keywords):
            world_params.append(p)
        else:
            actor_params.append(p)

    # If world encoder is kept frozen during warmup, keep it in `world` so critic-only warmup
    # updates ONLY `critic_params`; once unfrozen, `actor_params + world_params` train jointly!
    if not freeze_world_encoder_in_warmup:
        critic_params = critic_params + world_params
        world_params = []

    return {
        "actor": actor_params,
        "critic": critic_params,
        "world": world_params,
    }


def _unpack_world_rel_tensor(w_rel: torch.Tensor) -> torch.Tensor:
    """Transparently unpack 2-bit packed `[U, 1024] uint8` -> `[U, 64, 64] uint8` (no-op if already 3D)."""
    if w_rel.ndim != 2:
        return w_rel
    u_cnt, p_bytes = int(w_rel.shape[0]), int(w_rel.shape[1])
    side = int(round(math.sqrt(float(p_bytes * 4))))
    shifts = torch.tensor((0, 2, 4, 6), device=w_rel.device, dtype=torch.uint8)
    return ((w_rel.to(dtype=torch.uint8).unsqueeze(-1) >> shifts) & 0x03).reshape(u_cnt, side, side)


def _maybe_pin_cpu(t: torch.Tensor, pin: bool) -> torch.Tensor:
    """Return a contiguous CPU tensor, pinned in page-locked RAM when `pin=True` for async CUDA DMA."""
    t_cpu = t.detach().cpu().contiguous() if t.device.type != "cpu" else t.contiguous()
    if pin and not t_cpu.is_pinned():
        try:
            return t_cpu.pin_memory()
        except RuntimeError:
            return t_cpu
    return t_cpu


class FullControlModelAdapter:
    """Unified forward interface over `PureCivFormer`, `DeepSetsPoolNet`, or any custom
    `nn.Module` implementing `encode_world(...)` + `score_actions(...)`.
    """

    def __init__(self, model: nn.Module, *, use_torch_compile: bool = False) -> None:
        self.model = model
        raw = _unwrap_model(model)
        self.has_split_api = hasattr(raw, "encode_world") and hasattr(raw, "score_actions")
        self.is_pure_civformer_api = self.has_split_api and hasattr(raw, "compute_critic_and_aux")
        self._encode_world_fn: Callable[..., Any] = getattr(raw, "encode_world", None)
        self._score_actions_fn: Callable[..., Any] = getattr(raw, "score_actions", None)
        self.compiled = False
        if use_torch_compile and self.is_pure_civformer_api and hasattr(torch, "compile"):
            try:
                self._encode_world_fn = torch.compile(raw.encode_world, dynamic=True)
                self._score_actions_fn = torch.compile(raw.score_actions, dynamic=True)
                self.compiled = True
            except Exception as exc:
                _log("learner", f"torch.compile unavailable on this platform ({exc}); continuing eager.")
                self._encode_world_fn = raw.encode_world
                self._score_actions_fn = raw.score_actions

    @property
    def _critic_module(self) -> Optional[nn.Module]:
        raw = _unwrap_model(self.model)
        return getattr(raw, "training_heads", None) or getattr(raw, "value_head", None)

    @property
    def win_supports(self) -> Tuple[Optional[torch.Tensor], Optional[float]]:
        vh = self._critic_module
        if vh is not None and hasattr(vh, "win_supports") and hasattr(vh, "win_sigma"):
            return vh.win_supports, float(vh.win_sigma)
        return None, None

    @property
    def shape_supports(self) -> Tuple[Optional[torch.Tensor], Optional[float]]:
        vh = self._critic_module
        if vh is not None and hasattr(vh, "shape_supports") and hasattr(vh, "shape_sigma"):
            return vh.shape_supports, float(vh.shape_sigma)
        return None, None

    def forward_batch(
        self,
        batch: Mapping[str, Any],
        *,
        compute_actor: bool = True,
        compute_value: bool = True,
        ablate_world: bool = False,
        detach_world: Optional[bool] = None,
    ) -> Dict[str, torch.Tensor]:
        """Run unified forward returning `logits`, `v_win`, `v_shape`, `v_win_logits`, `v_shape_logits`.

        Natively indexes compact epoch-deduplicated `world_table[U]` via `world_row_idx[B]`
        (running `encode_world` & critic ONCE per unique epoch!) AND transparently accepts
        legacy dense per-step dicts with zero GPU->CPU `.item()` sync stalls.
        """
        raw = _unwrap_model(self.model)

        # Native PureCivFormer / DeepSetsPoolNet API (compact `world_table` OR legacy dense `world_feat`)
        has_world_table = ("world_table" in batch) or (
            "world_feat" in batch and "world_row_idx" in batch
        )
        if self.is_pure_civformer_api and (has_world_table or "world_feat" in batch):
            map_w = int(batch.get("map_w", 0))
            do_detach_world = (not compute_actor) if detach_world is None else bool(detach_world)
            enc_ctx = torch.no_grad() if do_detach_world else contextlib.nullcontext()
            dev = next(raw.parameters()).device

            if has_world_table:
                wt = batch["world_table"] if "world_table" in batch else batch
                w_row_idx = batch["world_row_idx"].to(device=dev, dtype=torch.long)
                if bool(batch.get("_world_table_compacted", False)):
                    inv = w_row_idx
                    w_feat_u = wt["world_feat"].to(device=dev, dtype=torch.float32, non_blocking=True)
                    w_type_u = wt["world_type"].to(device=dev, dtype=torch.long, non_blocking=True)
                    w_mask_u = wt["world_mask"].to(device=dev, dtype=torch.bool, non_blocking=True)
                    w_qr_u = wt["world_hex_qr"].to(device=dev, dtype=torch.long, non_blocking=True)
                    w_rel_u = _unpack_world_rel_tensor(
                        wt["world_rel"].to(device=dev, non_blocking=True)
                    )
                    mp_raw = wt.get("mem_prev")
                    mem_prev_u = (
                        mp_raw.to(device=dev, dtype=torch.float32, non_blocking=True)
                        if mp_raw is not None
                        else None
                    )
                else:
                    uniq_rows, inv = torch.unique(w_row_idx, return_inverse=True)
                    u_idx_wt = uniq_rows.cpu() if wt["world_feat"].device.type == "cpu" else uniq_rows
                    w_feat_u = wt["world_feat"][u_idx_wt].to(device=dev, dtype=torch.float32, non_blocking=True)
                    w_type_u = wt["world_type"][u_idx_wt].to(device=dev, dtype=torch.long, non_blocking=True)
                    w_mask_u = wt["world_mask"][u_idx_wt].to(device=dev, dtype=torch.bool, non_blocking=True)
                    w_qr_u = wt["world_hex_qr"][u_idx_wt].to(device=dev, dtype=torch.long, non_blocking=True)
                    w_rel_u = _unpack_world_rel_tensor(
                        wt["world_rel"][u_idx_wt].to(device=dev, non_blocking=True)
                    )
                    mp_raw = wt.get("mem_prev")
                    if mp_raw is not None:
                        u_idx_mp = uniq_rows.cpu() if mp_raw.device.type == "cpu" else uniq_rows
                        mem_prev_u = mp_raw[u_idx_mp].to(device=dev, dtype=torch.float32, non_blocking=True)
                    else:
                        mem_prev_u = None

                if ablate_world:
                    w_feat_u = torch.zeros_like(w_feat_u)
                    w_mask_u = torch.zeros_like(w_mask_u)
                    w_mask_u[:, 0] = True  # keep slot 0 alive to avoid all-masked NaN

                with enc_ctx:
                    H_u, mem_u, _plan = self._encode_world_fn(
                        w_feat_u,
                        w_type_u,
                        w_mask_u,
                        w_qr_u,
                        w_rel_u,
                        mem_prev=mem_prev_u,
                        map_w=map_w,
                    )
                    pma_raw = getattr(raw, "_last_pma_summary", None)
                    pma_u = pma_raw if (pma_raw is not None and pma_raw.shape[0] == H_u.shape[0]) else None

                out: Dict[str, torch.Tensor] = {"mem_next": mem_u[inv]}
                if compute_actor:
                    H_world = H_u[inv]
                    out["logits"] = self._score_actions_fn(
                        H_world=H_world,
                        world_mask=w_mask_u[inv],
                        world_hex_qr=w_qr_u[inv],
                        act_feat=batch["act_feat"].to(device=dev, dtype=torch.float32, non_blocking=True),
                        act_qr=batch["act_qr"].to(device=dev, non_blocking=True),
                        sub_id=batch.get("sub_id", batch["domain_id"]).to(device=dev, non_blocking=True),
                        cand_feat=batch["cand_feat"].to(device=dev, dtype=torch.float32, non_blocking=True),
                        cand_verb=batch["cand_verb"].to(device=dev, non_blocking=True),
                        cand_ptr=batch["cand_ptr"].to(device=dev, non_blocking=True),
                        cand_rel_qr=batch["cand_rel_qr"].to(device=dev, non_blocking=True),
                        cand_mask=batch["cand_mask"].to(device=dev, non_blocking=True),
                        map_w=map_w,
                    )
                if compute_value:
                    gsf = 0.0 if do_detach_world else float(batch.get("grad_scale_factor", 0.25))
                    critic_u = raw.compute_critic_and_aux(
                        H_u.detach() if do_detach_world else H_u,
                        w_mask_u,
                        mem_u.detach() if do_detach_world else mem_u,
                        grad_scale_factor=gsf,
                        rl_critic_only=True,
                        world_summary=(pma_u.detach() if (pma_u is not None and do_detach_world) else pma_u),
                    )
                    for ck, cv in critic_u.items():
                        out[ck] = cv[inv]
                self._ensure_scalar_values(out, dev)
                return out

            # Legacy dense per-step batch path
            w_feat = batch["world_feat"].to(device=dev, dtype=torch.float32, non_blocking=True)
            w_type = batch["world_type"].to(device=dev, non_blocking=True)
            w_mask = batch["world_mask"].to(device=dev, dtype=torch.bool, non_blocking=True)
            w_qr = batch["world_hex_qr"].to(device=dev, non_blocking=True)
            w_rel = _unpack_world_rel_tensor(batch["world_rel"].to(device=dev, non_blocking=True))
            mem_prev_raw = batch.get("mem_prev")
            mem_prev = (
                mem_prev_raw.to(device=dev, dtype=torch.float32, non_blocking=True)
                if mem_prev_raw is not None
                else None
            )

            if ablate_world:
                w_feat = torch.zeros_like(w_feat)
                w_mask = torch.zeros_like(w_mask)
                w_mask[:, 0] = True  # keep slot 0 alive to avoid all-masked NaN

            # Deduplicate encode_world per unique (traj_id, world_epoch_id, mem_prev_hash) with ZERO .item() sync!
            dedup_inv: Optional[torch.Tensor] = None
            if (
                (not ablate_world)
                and w_feat.shape[0] >= 8
                and ("traj_ids" in batch)
                and ("world_epoch_id" in batch)
                and isinstance(batch["traj_ids"], torch.Tensor)
                and isinstance(batch["world_epoch_id"], torch.Tensor)
                and batch["traj_ids"].shape[0] == w_feat.shape[0]
            ):
                w_keys = (
                    batch["traj_ids"].to(device=dev, dtype=torch.long) * 1_048_576
                    + batch["world_epoch_id"].to(device=dev, dtype=torch.long)
                )
                if mem_prev is not None:
                    mp_i32 = mem_prev.contiguous().view(torch.int32).to(torch.int64)
                    mix = torch.arange(1, mp_i32.shape[-1] + 1, device=dev, dtype=torch.int64) * 2654435761
                    mem_hash = (mp_i32 * mix).sum(dim=-1)
                    w_keys = (w_keys * 6364136223846793005) ^ mem_hash
                uniq_keys, inv = torch.unique(w_keys, return_inverse=True)
                if uniq_keys.numel() < w_feat.shape[0]:
                    u_idx = torch.zeros(uniq_keys.numel(), dtype=torch.long, device=dev)
                    u_idx.scatter_(0, inv, torch.arange(w_feat.shape[0], dtype=torch.long, device=dev))
                    dedup_inv = inv
                    with enc_ctx:
                        H_u, mem_u, _plan = self._encode_world_fn(
                            w_feat[u_idx],
                            w_type[u_idx],
                            w_mask[u_idx],
                            w_qr[u_idx],
                            w_rel[u_idx],
                            mem_prev=(mem_prev[u_idx] if mem_prev is not None else None),
                            map_w=map_w,
                        )
                        pma_u = getattr(raw, "_last_pma_summary", None)
                    H_world = H_u[dedup_inv]
                    mem_next = mem_u[dedup_inv]
                    pma_summary = (
                        pma_u[dedup_inv] if (pma_u is not None and pma_u.shape[0] == uniq_keys.numel()) else None
                    )

            if dedup_inv is None:
                with enc_ctx:
                    H_world, mem_next, _plan = self._encode_world_fn(
                        w_feat, w_type, w_mask, w_qr, w_rel, mem_prev=mem_prev, map_w=map_w
                    )
                    pma_raw = getattr(raw, "_last_pma_summary", None)
                    pma_summary = pma_raw if (pma_raw is not None and pma_raw.shape[0] == w_feat.shape[0]) else None

            out = {"mem_next": mem_next}
            if compute_actor:
                out["logits"] = self._score_actions_fn(
                    H_world=H_world,
                    world_mask=w_mask,
                    world_hex_qr=w_qr,
                    act_feat=batch["act_feat"].to(device=dev, dtype=torch.float32, non_blocking=True),
                    act_qr=batch["act_qr"].to(device=dev, non_blocking=True),
                    sub_id=batch.get("sub_id", batch["domain_id"]).to(device=dev, non_blocking=True),
                    cand_feat=batch["cand_feat"].to(device=dev, dtype=torch.float32, non_blocking=True),
                    cand_verb=batch["cand_verb"].to(device=dev, non_blocking=True),
                    cand_ptr=batch["cand_ptr"].to(device=dev, non_blocking=True),
                    cand_rel_qr=batch["cand_rel_qr"].to(device=dev, non_blocking=True),
                    cand_mask=batch["cand_mask"].to(device=dev, non_blocking=True),
                    map_w=map_w,
                )
            if compute_value:
                gsf = 0.0 if do_detach_world else float(batch.get("grad_scale_factor", 0.25))
                critic_out = raw.compute_critic_and_aux(
                    H_world.detach() if do_detach_world else H_world,
                    w_mask,
                    mem_next.detach() if do_detach_world else mem_next,
                    grad_scale_factor=gsf,
                    rl_critic_only=True,
                    world_summary=(pma_summary.detach() if (pma_summary is not None and do_detach_world) else pma_summary),
                )
                out.update(critic_out)
            self._ensure_scalar_values(out, dev)
            return out

        s = batch["s"]
        cands = batch["cands"]
        domain_id = batch["domain_id"]
        cand_mask = batch.get("cand_mask")
        civ_id = batch.get("civ_id")
        z_strat = batch.get("z_strat")
        ent_city = batch.get("ent_city")
        ent_opp = batch.get("ent_opp")
        ent_unit = batch.get("ent_unit")
        ent_counts = batch.get("ent_counts")
        ent_snap_idx = batch.get("ent_snap_idx")

        if ablate_world and ent_counts is not None:
            ent_counts = torch.zeros_like(ent_counts)

        if self.has_split_api:
            world_kwargs: Dict[str, Any] = {
                "s": s,
                "civ_id": civ_id,
                "z_strat": z_strat,
                "ent_city": ent_city,
                "ent_opp": ent_opp,
                "ent_unit": ent_unit,
                "ent_counts": ent_counts,
                "ent_snap_idx": ent_snap_idx,
                "ablate_world": ablate_world,
            }
            world_ctx = self._call_matching_kwargs(raw.encode_world, world_kwargs, fallback_pos=(s,))
            out = {}

            if compute_actor:
                score_kwargs: Dict[str, Any] = {
                    "world_ctx": world_ctx,
                    "world": world_ctx,
                    "cands": cands,
                    "domain_id": domain_id,
                    "cand_mask": cand_mask,
                    "s": s,
                }
                scored = self._call_matching_kwargs(
                    raw.score_actions,
                    score_kwargs,
                    fallback_pos=(world_ctx, cands, domain_id, cand_mask),
                )
                if isinstance(scored, dict):
                    out.update(scored)
                else:
                    out["logits"] = scored

            if compute_value:
                if hasattr(raw, "predict_values"):
                    val_kwargs: Dict[str, Any] = {
                        "world_ctx": world_ctx,
                        "world": world_ctx,
                        "s": s,
                        "domain_id": domain_id,
                        "civ_id": civ_id,
                        "z_strat": z_strat,
                    }
                    val_out = self._call_matching_kwargs(
                        raw.predict_values, val_kwargs, fallback_pos=(world_ctx,)
                    )
                    if isinstance(val_out, dict):
                        out.update(val_out)
                elif isinstance(world_ctx, dict):
                    for k in ("v_win", "v_shape", "v_win_logits", "v_shape_logits"):
                        if k in world_ctx:
                            out[k] = world_ctx[k]
                if "v_win_logits" not in out and hasattr(raw, "value_head"):
                    vh = raw.value_head
                    val_in = world_ctx["h_world"] if isinstance(world_ctx, dict) and "h_world" in world_ctx else world_ctx
                    if isinstance(val_in, torch.Tensor):
                        v_res = vh(val_in)
                        if isinstance(v_res, dict):
                            out.update(v_res)

            self._ensure_scalar_values(out, s.device)
            return out

        fwd_out = self.model(
            s=s,
            cands=cands,
            domain_id=domain_id,
            cand_mask=cand_mask,
            civ_id=civ_id,
            z_strat=z_strat,
            update_memory=bool(batch.get("update_memory", False)),
            ent_city=ent_city,
            ent_opp=ent_opp,
            ent_unit=ent_unit,
            ent_counts=ent_counts,
            ent_snap_idx=ent_snap_idx,
            return_value=compute_value,
            return_aux=False,
        )
        self._ensure_scalar_values(fwd_out, s.device)
        return fwd_out

    def _ensure_scalar_values(self, out: Dict[str, torch.Tensor], device: torch.device) -> None:
        w_sup, _ = self.win_supports
        s_sup, _ = self.shape_supports
        if w_sup is None:
            w_sup, _ = hl_gauss_51_supports(device=device)
        else:
            w_sup = w_sup.to(device=device, dtype=torch.float32)
        if s_sup is None:
            s_sup, _ = hl_gauss_51_supports(device=device)
        else:
            s_sup = s_sup.to(device=device, dtype=torch.float32)

        if "v_win_logits" in out and "v_win" not in out:
            probs_w = F.softmax(out["v_win_logits"].float(), dim=-1)
            if probs_w.shape[-1] == w_sup.numel():
                out["v_win"] = (probs_w * w_sup).sum(dim=-1)
        if "v_shape_logits" in out and "v_shape" not in out:
            probs_s = F.softmax(out["v_shape_logits"].float(), dim=-1)
            if probs_s.shape[-1] == s_sup.numel():
                out["v_shape"] = (probs_s * s_sup).sum(dim=-1)

    @staticmethod
    def _call_matching_kwargs(
        fn: Callable[..., Any],
        kwargs_pool: Mapping[str, Any],
        fallback_pos: Tuple[Any, ...] = (),
    ) -> Any:
        import inspect

        try:
            sig = inspect.signature(fn)
            params = sig.parameters
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            if has_var_kw:
                return fn(**kwargs_pool)
            filtered = {k: v for k, v in kwargs_pool.items() if k in params}
            return fn(**filtered)
        except (TypeError, ValueError):
            return fn(*fallback_pos)


# ---------------------------------------------------------------------------
# 2. R-NaD Moving EMA Magnet & Frozen BC Anchor Tracker
# ---------------------------------------------------------------------------
class RNadAnchorManager:
    """Maintains frozen BC anchor (released after upd 110) and moving R-NaD EMA magnet.

    - `bc_anchor`: immutable snapshot of initial BC weights; released cleanly at `upd >= 110`.
    - `ema_weights`: exponential moving average (`beta = 0.995`) updated every post-warmup step.
    - `ema_anchor`: hard snapshot refreshed from `ema_weights` every `refresh_every = 25` updates
      starting at `start_upd = 75`.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        ema_beta: float = 0.92,
        ema_start_upd: int = 75,
        ema_refresh_every: int = 25,
        bc_release_upd: int = 110,
    ) -> None:
        self.ema_beta = float(ema_beta)
        self.ema_start_upd = int(ema_start_upd)
        self.ema_refresh_every = max(1, int(ema_refresh_every))
        self.bc_release_upd = int(bc_release_upd)

        self.bc_anchor: Optional[nn.Module] = copy.deepcopy(_unwrap_model(model)).eval()
        for p in self.bc_anchor.parameters():
            p.requires_grad_(False)

        self.ema_model: nn.Module = copy.deepcopy(_unwrap_model(model)).eval()
        for p in self.ema_model.parameters():
            p.requires_grad_(False)

        self.ema_anchor: nn.Module = copy.deepcopy(_unwrap_model(model)).eval()
        for p in self.ema_anchor.parameters():
            p.requires_grad_(False)

        self.ema_refresh_count: int = 0
        self.last_ema_refresh_upd: int = -1

    @torch.no_grad()
    def update(self, live_model: nn.Module, upd: int, *, actor_frozen: bool = False) -> bool:
        """Update EMA parameters and perform hard snapshot refresh every 25 updates.

        Returns True if a hard R-NaD anchor snapshot refresh occurred on this update.
        """
        raw = _unwrap_model(live_model)
        if not actor_frozen:
            beta = self.ema_beta
            ema_ps = [p.data for p in self.ema_model.parameters()]
            live_ps = [p.data.to(device=ep.device, dtype=ep.dtype) for ep, p in zip(ema_ps, raw.parameters())]
            if ema_ps and hasattr(torch, "_foreach_lerp_"):
                torch._foreach_lerp_(ema_ps, live_ps, 1.0 - beta)
            else:
                for ep, lp in zip(ema_ps, live_ps):
                    ep.mul_(beta).add_(lp, alpha=1.0 - beta)
            for b_ema, b_live in zip(self.ema_model.buffers(), raw.buffers()):
                b_ema.data.copy_(b_live.data.to(device=b_ema.device, dtype=b_ema.dtype))

        # Release BC anchor memory once BC KL reaches permanent 0.0 (upd >= 110)
        if int(upd) >= self.bc_release_upd and self.bc_anchor is not None:
            self.bc_anchor = None

        refreshed = False
        if int(upd) >= self.ema_start_upd and (
            self.last_ema_refresh_upd < 0 or (int(upd) - self.last_ema_refresh_upd) >= self.ema_refresh_every
        ):
            self.ema_anchor.load_state_dict(self.ema_model.state_dict())
            self.ema_refresh_count += 1
            self.last_ema_refresh_upd = int(upd)
            refreshed = True
        return refreshed


# ---------------------------------------------------------------------------
# 3. Live Red-Flag Alarms & JSONL Telemetry Writer (Section 6)
# ---------------------------------------------------------------------------
@dataclass
class AlarmTrackerState:
    dead_world_streak: int = 0
    value_collapse_streak: int = 0
    kl_spike_streak: int = 0


def evaluate_fc_alarms(
    *,
    upd: int,
    actor_frozen: bool,
    ev_win: float,
    ev_shape: float,
    micro_grad_share: float,
    micro_weight_share: float,
    lag_drop_rate: float,
    shaping_cap_breached: bool,
    world_ablation_dlogit: Optional[float] = None,
    approx_kl: float = 0.0,
    domain_kl: Optional[Mapping[str, float]] = None,
    has_nan: bool = False,
    tracker: Optional[AlarmTrackerState] = None,
) -> Tuple[List[str], List[str]]:
    """Evaluate Full-Control live red-flag alarms.

    Returns `(active_alarms, hard_abort_alarms)` covering:
      - `DEAD_WORLD_ATTENTION`
      - `MICRO_GRAD_DOMINANCE`
      - `VALUE_COLLAPSE`
      - `LAG_DROP_HIGH`
      - `SHAPING_CAP_BREACH`
      - `NAN_DETECTED`
      - `KL_SPIKE`
    """
    alarms: List[str] = []
    hard_aborts: List[str] = []

    if has_nan or not math.isfinite(ev_win) or not math.isfinite(ev_shape):
        alarms.append("NAN_DETECTED")
        hard_aborts.append("NAN_DETECTED")

    # 1. DEAD_WORLD_ATTENTION: entity/world ablation delta < 1e-3
    if world_ablation_dlogit is not None and int(upd) >= 15 and float(world_ablation_dlogit) < 1e-3:
        alarms.append("DEAD_WORLD_ATTENTION")
        if tracker is not None:
            tracker.dead_world_streak += 1
            if tracker.dead_world_streak >= 25:
                hard_aborts.append("DEAD_WORLD_ATTENTION")
    elif tracker is not None and world_ablation_dlogit is not None:
        tracker.dead_world_streak = 0

    # 2. MICRO_GRAD_DOMINANCE: micro grad or weight share > 35%
    if not actor_frozen and (float(micro_grad_share) > 0.35 + 1e-6 or float(micro_weight_share) > 0.35 + 1e-6):
        alarms.append("MICRO_GRAD_DOMINANCE")

    # 3. VALUE_COLLAPSE: ev_shape <= 0.0 or ev_win <= -0.05
    val_collapsed = (not math.isfinite(ev_shape)) or (not math.isfinite(ev_win)) or (
        int(upd) >= 5 and (float(ev_shape) <= 0.0 or float(ev_win) <= -0.05)
    )
    if val_collapsed:
        alarms.append("VALUE_COLLAPSE")
        if tracker is not None:
            tracker.value_collapse_streak += 1
            if tracker.value_collapse_streak >= 10:
                hard_aborts.append("VALUE_COLLAPSE")
    elif tracker is not None:
        tracker.value_collapse_streak = 0

    # 4. LAG_DROP_HIGH: > 10% of batch dropped for policy_lag > 2
    if float(lag_drop_rate) > 0.10:
        alarms.append("LAG_DROP_HIGH")
        hard_aborts.append("LAG_DROP_HIGH")

    # 5. SHAPING_CAP_BREACH: raw |sum(alpha * r_shape)| exceeded 0.50 cap
    if shaping_cap_breached:
        alarms.append("SHAPING_CAP_BREACH")

    # 6. KL_SPIKE: overall approx_kl > 0.05 or rare strategic domain > 0.025
    kl_bad = (not actor_frozen) and (float(approx_kl) > 0.05)
    if not kl_bad and not actor_frozen and domain_kl:
        for rare_dom in ("DIPLOMACY_PROACTIVE", "DIPLOMACY_INCOMING", "CITY_STATE_DIPLO", "GREAT_PERSON"):
            if float(domain_kl.get(rare_dom, 0.0)) > 0.025:
                kl_bad = True
                break
    if kl_bad:
        alarms.append("KL_SPIKE")
        if tracker is not None:
            tracker.kl_spike_streak += 1
            if tracker.kl_spike_streak >= 3:
                hard_aborts.append("KL_SPIKE")
    elif tracker is not None:
        tracker.kl_spike_streak = 0

    return alarms, hard_aborts


class DebugMetricsWriter:
    """Thread-safe JSONL telemetry writer for `<work_dir>/debug_metrics.jsonl`."""

    def __init__(self, path: Optional[Path]) -> None:
        self.path = Path(path) if path is not None else None
        self._lock = threading.Lock()
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, row: Mapping[str, Any]) -> None:
        if self.path is None:
            return
        payload = json.dumps(dict(row), default=str) + "\n"
        with self._lock:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(payload)
                f.flush()


# ---------------------------------------------------------------------------
# 4. Core Async Full-Control RL Learner (1x A100 BF16+TF32, 25u Critic Warmup)
# ---------------------------------------------------------------------------
@dataclass
class FullControlLearnerConfig:
    arch: str = "pure_civformer"
    phase: str = "P3"  # "P3" or "P4"
    device: str = "auto"
    batch_size: int = 8192
    ppo_epochs: int = 2
    trajs_per_update: int = 128
    max_policy_lag: int = MAX_POLICY_LAG
    # Warmup & Unfreeze Gate (Section 3.1)
    warmup_updates: int = 25
    warmup_ev_shape_gate: float = 0.30
    warmup_ev_win_gate: Optional[float] = 0.15
    actor_lr_warmup_updates: int = 15
    freeze_world_encoder_in_warmup: bool = True
    # Optimizer (SimBa decoupled AdamW, Section 3.1)
    lr_actor: float = 1.5e-4
    lr_critic: float = 5.0e-4
    weight_decay: float = 5e-3
    betas: Tuple[float, float] = (0.9, 0.95)
    grad_clip: float = 0.5
    value_coef: float = 0.5
    # RL discount / V-trace / R-NaD EMA
    gamma_win: float = GAMMA_WIN_TURN
    gamma_shape: float = GAMMA_SHAPE_TURN
    lambda_turn: float = LAMBDA_TURN
    alpha_adv: float = 0.25
    beta_micro: float = 0.20
    ema_beta: float = 0.92
    ema_start_upd: int = 75
    ema_refresh_every: int = 25
    kl_ema_coef: float = 0.010
    # Optional torch.compile (enabled ONLY when CIV5_TORCH_COMPILE=1) & optional DDP
    torch_compile: bool = False
    ddp: bool = False
    ddp_backend: str = "nccl"
    # Logging & Checkpoints
    work_dir: Optional[str] = None
    telemetry_every: int = 5
    seed: int = 42


class FullControlRLLearner:
    """Self-contained Full-Control RL learner implementing the Council 2 blueprint."""

    def __init__(
        self,
        model: nn.Module,
        config: Optional[FullControlLearnerConfig] = None,
    ) -> None:
        self.cfg = config or FullControlLearnerConfig()
        env_compile = os.environ.get("CIV5_TORCH_COMPILE", "0").strip().lower() in ("1", "true", "yes", "on")
        if self.cfg.torch_compile and not env_compile:
            raise ValueError(
                "torch.compile is strictly disabled in FullControlRLLearner unless CIV5_TORCH_COMPILE=1 (HTTP fork safety)."
            )
        self.use_torch_compile: bool = bool(env_compile)

        # Optional DistributedDataParallel (multi-GPU sync via --ddp)
        self.is_ddp: bool = False
        self.ddp_rank: int = 0
        self.ddp_world_size: int = 1
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        if self.cfg.ddp:
            import torch.distributed as dist

            if not dist.is_initialized():
                backend = self.cfg.ddp_backend if torch.cuda.is_available() else "gloo"
                dist.init_process_group(backend=backend)
            self.ddp_rank = int(dist.get_rank())
            self.ddp_world_size = int(dist.get_world_size())
            self.is_ddp = self.ddp_world_size > 1
            if torch.cuda.is_available():
                torch.cuda.set_device(local_rank)
                self.device = torch.device(f"cuda:{local_rank}")
            else:
                self.device = self._resolve_device(self.cfg.device)
        else:
            self.device = self._resolve_device(self.cfg.device)

        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        self.use_amp = self.device.type == "cuda"
        self.amp_dtype = torch.bfloat16

        self.model = model.to(self.device)
        if self.is_ddp:
            import torch.distributed as dist

            for p in self.model.parameters():
                dist.broadcast(p.data, src=0)
            for b in self.model.buffers():
                dist.broadcast(b.data, src=0)
        self.adapter = FullControlModelAdapter(self.model, use_torch_compile=self.use_torch_compile)

        # Partition parameters cleanly into actor / critic / world
        parts = partition_actor_critic_params(
            self.model,
            freeze_world_encoder_in_warmup=self.cfg.freeze_world_encoder_in_warmup,
        )
        self._actor_params = parts["actor"]
        self._world_params = parts["world"]
        self._critic_params = parts["critic"]

        # Separate actor+world and critic AdamW optimizers in FP32 (fused=True on CUDA for 1.3-1.5x step speedup!)
        actor_group = self._actor_params + self._world_params
        _opt_kw: Dict[str, Any] = {"fused": True} if self.device.type == "cuda" else {}
        try:
            self.actor_optimizer: Optional[torch.optim.AdamW] = (
                torch.optim.AdamW(
                    actor_group,
                    lr=self.cfg.lr_actor,
                    betas=self.cfg.betas,
                    weight_decay=self.cfg.weight_decay,
                    **_opt_kw,
                )
                if actor_group
                else None
            )
            self.critic_optimizer: Optional[torch.optim.AdamW] = (
                torch.optim.AdamW(
                    self._critic_params,
                    lr=self.cfg.lr_critic,
                    betas=self.cfg.betas,
                    weight_decay=self.cfg.weight_decay,
                    **_opt_kw,
                )
                if self._critic_params
                else None
            )
        except Exception:
            self.actor_optimizer = (
                torch.optim.AdamW(
                    actor_group,
                    lr=self.cfg.lr_actor,
                    betas=self.cfg.betas,
                    weight_decay=self.cfg.weight_decay,
                )
                if actor_group
                else None
            )
            self.critic_optimizer = (
                torch.optim.AdamW(
                    self._critic_params,
                    lr=self.cfg.lr_critic,
                    betas=self.cfg.betas,
                    weight_decay=self.cfg.weight_decay,
                )
                if self._critic_params
                else None
            )

        self.adv_normalizer = PerDomainAdvantageEMA()
        self.ent_controller = PerDomainEntropyController()
        self.anchors = RNadAnchorManager(
            self.model,
            ema_beta=self.cfg.ema_beta,
            ema_start_upd=self.cfg.ema_start_upd,
            ema_refresh_every=self.cfg.ema_refresh_every,
        )
        self.alarm_tracker = AlarmTrackerState()
        self.rng = np.random.default_rng(int(self.cfg.seed))

        self.upd: int = 0
        self.actor_frozen: bool = self.cfg.warmup_updates > 0
        self.unfreeze_upd: Optional[int] = None if self.actor_frozen else 0
        self._apply_freeze_state()

        self.last_metrics: Dict[str, Any] = {}
        self.active_alarms: List[str] = []
        self.hard_aborts: List[str] = []
        self.trajs_processed: int = 0

        work_dir = Path(self.cfg.work_dir) if (self.cfg.work_dir and self.ddp_rank == 0) else None
        self.work_dir = work_dir
        self.metrics_writer = DebugMetricsWriter(work_dir / "debug_metrics.jsonl" if work_dir else None)
        self.telemetry_update_writer = DebugMetricsWriter(
            work_dir / "telemetry" / "metrics_update.jsonl" if work_dir else None
        )
        self._module_groups: Dict[str, List[nn.Parameter]] = self._build_module_groups()

    def _ddp_sync_grads(self, params: Sequence[nn.Parameter]) -> None:
        """All-reduce gradients across DDP ranks (supports split encode_world/score_actions/critic backward)."""
        if not self.is_ddp:
            return
        import torch.distributed as dist

        inv_ws = 1.0 / float(max(1, self.ddp_world_size))
        for p in params:
            if p.grad is not None:
                dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
                p.grad.mul_(inv_ws)

    def _build_module_groups(self) -> Dict[str, List[nn.Parameter]]:
        raw = _unwrap_model(self.model)
        groups: Dict[str, List[nn.Parameter]] = {
            "world_enc": [],
            "world_pma": [],
            "mem_gru": [],
            "action_dec": [],
            "value_win": [],
            "value_shape": [],
        }
        for name, p in raw.named_parameters():
            if "world_pma" in name:
                groups["world_pma"].append(p)
            elif "mem_gru" in name:
                groups["mem_gru"].append(p)
            elif "v_win_head" in name or "critic_fc" in name or "critic_norm" in name:
                groups["value_win"].append(p)
            elif "v_shape_head" in name:
                groups["value_shape"].append(p)
            elif any(k in name for k in ("action_blocks", "cand_", "act_", "sub_emb", "verb_emb", "logit", "domain_temp")):
                groups["action_dec"].append(p)
            elif any(k in name for k in ("world_", "plan_", "slot_emb", "type_emb")):
                groups["world_enc"].append(p)
        return groups

    @torch.no_grad()
    def _snapshot_module_weights(self) -> Dict[str, List[torch.Tensor]]:
        return {k: [p.detach().float().clone() for p in ps] for k, ps in self._module_groups.items()}

    @torch.no_grad()
    def _collect_module_grad_stats(self) -> Dict[str, Dict[str, Any]]:
        out: Dict[str, Dict[str, Any]] = {}
        for k, ps in self._module_groups.items():
            sq = 0.0
            none_cnt = 0
            for p in ps:
                if p.grad is None:
                    none_cnt += 1
                else:
                    sq += float(p.grad.detach().float().pow(2).sum().item())
            out[k] = {"preclip_l2": round(math.sqrt(max(0.0, sq)), 6), "grad_none": none_cnt, "n_params": len(ps)}
        return out

    @torch.no_grad()
    def _finalize_module_weight_stats(
        self,
        pre_snap: Mapping[str, List[torch.Tensor]],
        grad_stats: Mapping[str, Dict[str, Any]],
    ) -> Dict[str, Dict[str, Any]]:
        out: Dict[str, Dict[str, Any]] = {}
        for k, ps in self._module_groups.items():
            w_sq = 0.0
            dw_sq = 0.0
            for p, p0 in zip(ps, pre_snap.get(k, [])):
                pf = p.detach().float()
                w_sq += float(pf.pow(2).sum().item())
                dw_sq += float((pf - p0).pow(2).sum().item())
            w_norm = math.sqrt(max(0.0, w_sq))
            dw_norm = math.sqrt(max(0.0, dw_sq))
            gs = grad_stats.get(k, {})
            out[k] = {
                "preclip_l2": gs.get("preclip_l2", 0.0),
                "grad_none": gs.get("grad_none", len(ps)),
                "n_params": len(ps),
                "w_norm": round(w_norm, 4),
                "upd_w_ratio": round(dw_norm / max(w_norm, 1e-8), 6),
            }
        return out

    @staticmethod
    def _compute_stratified_critic_telemetry(
        v_pred: torch.Tensor,
        v_tgt: torch.Tensor,
        turns_at_boundary: torch.Tensor,
        is_terminal_boundary: torch.Tensor,
        is_genuine_traj: torch.Tensor,
        final_reward_win: torch.Tensor,
    ) -> Dict[str, Any]:
        vp = v_pred.detach().float().cpu().numpy()
        vt = v_tgt.detach().float().cpu().numpy()
        tr = turns_at_boundary.detach().cpu().numpy()
        term = is_terminal_boundary.detach().cpu().numpy().astype(bool)
        gen = is_genuine_traj.detach().cpu().numpy().astype(bool)
        frw = final_reward_win.detach().float().cpu().numpy()

        def _ev_np(p: np.ndarray, y: np.ndarray) -> Optional[float]:
            if y.size < 4:
                return None
            vy = float(np.var(y))
            if vy < 1e-8:
                return None
            return round(float(1.0 - np.var(y - p) / vy), 4)

        buckets: Dict[str, Optional[float]] = {}
        for g_name, g_mask in (("genuine", gen), ("cutoff", ~gen)):
            for p_name, p_mask in (
                ("early", (tr <= 100) & (~term)),
                ("mid", (tr > 100) & (tr <= 200) & (~term)),
                ("late", (tr > 200) & (~term)),
                ("terminal", term),
            ):
                m = g_mask & p_mask
                buckets[f"{g_name}_{p_name}"] = _ev_np(vp[m], vt[m])

        real_win_m = gen & (frw > 0.5)
        real_loss_m = gen & (frw < -0.5)
        return {
            "ev_win_buckets": buckets,
            "v_win_real_win_mean": round(float(np.mean(vp[real_win_m])), 4) if np.any(real_win_m) else None,
            "v_win_real_loss_mean": round(float(np.mean(vp[real_loss_m])), 4) if np.any(real_loss_m) else None,
            "n_genuine_turns": int(np.sum(gen)),
            "n_cutoff_turns": int(np.sum(~gen)),
        }

    @staticmethod
    def _resolve_device(device_arg: str) -> torch.device:
        if device_arg.startswith("cuda") and torch.cuda.is_available():
            return torch.device(device_arg if ":" in device_arg else "cuda:0")
        if device_arg == "auto" and torch.cuda.is_available():
            return torch.device("cuda:0")
        if device_arg == "mps" or (device_arg == "auto" and torch.backends.mps.is_available()):
            return torch.device("mps")
        return torch.device("cpu")

    def _apply_freeze_state(self) -> None:
        for p in self._actor_params:
            p.requires_grad_(not self.actor_frozen)
        if self.cfg.freeze_world_encoder_in_warmup:
            for p in self._world_params:
                p.requires_grad_(not self.actor_frozen)
        for p in self._critic_params:
            p.requires_grad_(True)

    def _current_actor_lr(self) -> float:
        if self.actor_frozen or self.unfreeze_upd is None:
            return 0.0
        steps_since = max(1, self.upd - self.unfreeze_upd + 1)
        ramp = min(1.0, float(steps_since) / float(max(1, self.cfg.actor_lr_warmup_updates)))
        return float(self.cfg.lr_actor) * ramp

    def _check_unfreeze_gate(self, ev_shape: float, ev_win: float) -> bool:
        """Auto-unfreeze actor after `warmup_updates` when `ev_shape >= 0.30` (and `ev_win` gate)."""
        if not self.actor_frozen:
            return False
        if self.upd < int(self.cfg.warmup_updates):
            return False
        if not math.isfinite(ev_shape) or ev_shape < float(self.cfg.warmup_ev_shape_gate):
            return False
        if self.cfg.warmup_ev_win_gate is not None:
            if not math.isfinite(ev_win) or ev_win < float(self.cfg.warmup_ev_win_gate):
                return False
        self.actor_frozen = False
        self.unfreeze_upd = self.upd
        self._apply_freeze_state()
        return True

    _CPU_STAGED_KEYS = frozenset({
        "world_feat",
        "world_type",
        "world_mask",
        "world_hex_qr",
        "world_rel",
        "mem_prev",
        "act_feat",
        "act_qr",
        "cand_feat",
        "cand_verb",
        "cand_ptr",
        "cand_rel_qr",
        "cand_mask",
        "s",
        "cands",
    })
    _WORLD_TABLE_KEYS = frozenset({
        "world_feat",
        "world_type",
        "world_mask",
        "world_hex_qr",
        "world_rel",
        "mem_prev",
    })

    def _slice_batch(self, data: Mapping[str, Any], idx: torch.Tensor) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        ref_t = data.get("domain_id") if isinstance(data.get("domain_id"), torch.Tensor) else data.get("s")
        n_total = int(ref_t.shape[0]) if ref_t is not None else 0
        idx_gpu = idx.to(self.device, dtype=torch.long) if idx.device != self.device else idx.long()
        idx_cpu: Optional[torch.Tensor] = None
        has_flat_wt = ("world_row_idx" in data) and ("world_table" not in data)
        for k, v in data.items():
            if k == "world_table" or (has_flat_wt and k in self._WORLD_TABLE_KEYS):
                continue
            if isinstance(v, torch.Tensor) and v.ndim >= 1 and v.shape[0] == n_total and k not in (
                "ent_city",
                "ent_opp",
                "ent_unit",
                "ent_counts",
            ):
                if v.device.type == "cpu" and self.device.type != "cpu":
                    if idx_cpu is None:
                        idx_cpu = idx.detach().cpu().long()
                    out[k] = v[idx_cpu].to(self.device, non_blocking=True)
                else:
                    out[k] = v[idx_gpu]
            else:
                out[k] = v

        # Compact epoch-indexed world_table[U] slicing: extract ONLY the unique world frames for this minibatch!
        if "world_row_idx" in out and ("world_table" in data or has_flat_wt):
            wt_src: Mapping[str, Any] = data["world_table"] if "world_table" in data else data
            mb_row_idx = out["world_row_idx"].to(device=self.device, dtype=torch.long)
            uniq_rows, local_inv = torch.unique(mb_row_idx, return_inverse=True)
            uniq_cpu: Optional[torch.Tensor] = None
            sub_wt: Dict[str, torch.Tensor] = {}
            for wk in self._WORLD_TABLE_KEYS:
                wv = wt_src.get(wk)
                if not isinstance(wv, torch.Tensor):
                    continue
                if wv.device.type == "cpu" and self.device.type != "cpu":
                    if uniq_cpu is None:
                        uniq_cpu = uniq_rows.detach().cpu().long()
                    sub_wt[wk] = wv[uniq_cpu].to(self.device, non_blocking=True)
                else:
                    sub_wt[wk] = wv[uniq_rows]
            out["world_table"] = sub_wt
            out["world_row_idx"] = local_inv.to(dtype=torch.int32)
            out["_world_table_compacted"] = True

        # Keep entity tensors aligned if per-step (no ent_snap_idx)
        if data.get("ent_snap_idx") is None:
            for ek in ("ent_city", "ent_opp", "ent_unit", "ent_counts"):
                ev = data.get(ek)
                if isinstance(ev, torch.Tensor) and ev.shape[0] == n_total:
                    if ev.device.type == "cpu" and self.device.type != "cpu":
                        if idx_cpu is None:
                            idx_cpu = idx.detach().cpu().long()
                        out[ek] = ev[idx_cpu].to(self.device, non_blocking=True)
                    else:
                        out[ek] = ev[idx_gpu]
        return out

    @torch.no_grad()
    def eval_world_attention_ablation(
        self,
        batch: Mapping[str, Any],
        max_steps: int = 256,
    ) -> Optional[float]:
        """Fast `<15 ms` world/entity ablation logit L1 delta (`logits(real) vs logits(zero)`)."""
        has_world = (
            batch.get("ent_counts") is not None
            or batch.get("world_feat") is not None
            or batch.get("world_table") is not None
            or self.adapter.has_split_api
        )
        if not has_world:
            return None
        ref_t = batch.get("domain_id") if isinstance(batch.get("domain_id"), torch.Tensor) else batch.get("s")
        n_tot = int(ref_t.shape[0]) if ref_t is not None else 0
        if n_tot == 0:
            return None
        sl_idx = torch.arange(min(n_tot, max_steps), device=self.device, dtype=torch.long)
        sub = self._slice_batch(batch, sl_idx)
        was_training = self.model.training
        self.model.eval()
        try:
            out_real = self.adapter.forward_batch(sub, compute_actor=True, compute_value=False, ablate_world=False)
            out_zero = self.adapter.forward_batch(sub, compute_actor=True, compute_value=False, ablate_world=True)
            lg_r = out_real["logits"].float()
            lg_z = out_zero["logits"].float()
            cm = sub.get("cand_mask")
            if cm is not None:
                valid = cm.to(device=lg_r.device, dtype=torch.bool)
                diff = (lg_r - lg_z).abs()[valid]
            else:
                diff = (lg_r - lg_z).abs()
            return float(diff.mean().item()) if diff.numel() > 0 else 0.0
        except Exception:
            return None
        finally:
            if was_training:
                self.model.train()

    def _compute_micro_grad_share(self) -> float:
        """Estimate micro (`UNIT_ORDER + SETTLER_WORKER`) share of domain-head gradient norm."""
        raw = _unwrap_model(self.model)
        scorers = getattr(raw, "domain_scorers", None) or getattr(raw, "domain_heads", None)
        if not isinstance(scorers, nn.ModuleList) or len(scorers) < NUM_FC_DOMAINS:
            return 0.0
        micro_sq = 0.0
        total_sq = 0.0
        for d in range(NUM_FC_DOMAINS):
            d_sq = 0.0
            for p in scorers[d].parameters():
                if p.grad is not None:
                    d_sq += float(p.grad.detach().float().pow(2).sum().item())
            total_sq += d_sq
            if d in MICRO_CAP_DOMAIN_IDS:
                micro_sq += d_sq
        if total_sq <= 1e-12:
            return 0.0
        return math.sqrt(micro_sq) / max(math.sqrt(total_sq), 1e-12)

    def step_update(
        self,
        rollout: Mapping[str, Any],
        *,
        rung_wr: float = 0.0,
        shaping_cap_breached: bool = False,
        run_ablation: bool = False,
    ) -> Dict[str, Any]:
        """Execute ONE Full-Control RL learner update (Critic-Only Warmup or Full CISPO)."""
        t0 = time.perf_counter()
        self.model.train()

        # Stage heavy tensors cleanly:
        #   - Compact `world_table[U]` (~10x-36x smaller!) lives directly in GPU VRAM when <= 2 GiB
        #     (zero PCIe world traffic across all PPO epochs!), else pinned CPU RAM.
        #   - CPU-staged per-step tensors use `pin_memory=True` on CUDA so `.to(device, non_blocking=True)`
        #     is genuinely async DMA!
        data: Dict[str, Any] = {}
        stage_on_cpu = self.device.type != "cpu"
        pin_cpu = self.device.type == "cuda"
        has_flat_wt = ("world_row_idx" in rollout) and ("world_table" not in rollout)
        for k, v in rollout.items():
            if k == "world_table" and isinstance(v, Mapping):
                wt_t: Dict[str, torch.Tensor] = {}
                wt_bytes = 0
                for wk, wv in v.items():
                    if isinstance(wv, torch.Tensor):
                        t_w = wv.detach()
                    elif isinstance(wv, np.ndarray):
                        t_w = torch.from_numpy(np.ascontiguousarray(wv))
                    else:
                        continue
                    wt_bytes += int(t_w.numel()) * int(t_w.element_size())
                    wt_t[wk] = t_w
                keep_wt_on_device = (not stage_on_cpu) or (
                    self.device.type == "cuda" and wt_bytes <= 2 * 1024 * 1024 * 1024
                )
                if keep_wt_on_device:
                    data[k] = {wk: tw.to(self.device, non_blocking=True) for wk, tw in wt_t.items()}
                else:
                    data[k] = {wk: _maybe_pin_cpu(tw, pin_cpu) for wk, tw in wt_t.items()}
            elif isinstance(v, torch.Tensor):
                if stage_on_cpu and k in self._CPU_STAGED_KEYS and not (has_flat_wt and k in self._WORLD_TABLE_KEYS):
                    data[k] = _maybe_pin_cpu(v, pin_cpu)
                else:
                    data[k] = v.to(self.device)
            elif isinstance(v, np.ndarray):
                if stage_on_cpu and k in self._CPU_STAGED_KEYS and not (has_flat_wt and k in self._WORLD_TABLE_KEYS):
                    data[k] = _maybe_pin_cpu(torch.from_numpy(np.ascontiguousarray(v)), pin_cpu)
                else:
                    data[k] = torch.as_tensor(v, device=self.device)
            else:
                data[k] = v

        n_steps = int(data["domain_id"].shape[0])
        amp_ctx = (
            torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype)
            if self.use_amp
            else contextlib.nullcontext()
        )

        t_pre0 = time.perf_counter()
        # 1. Pre-update value predictions (ONLY at turn boundaries -> 10-15x fewer value rows!)
        #    + chosen log-probs (ONLY needed when actor is unfrozen and lag <= max_policy_lag!)
        _chunk = 4096

        # Identify exact turn-boundary rows (first step of each (traj_id, turn) run)
        turns_d = data["turns"].long()
        tids_d = data.get("traj_ids")
        tb_mask = torch.ones(n_steps, dtype=torch.bool, device=self.device)
        if n_steps > 1:
            same_turn = turns_d[1:] == turns_d[:-1]
            if tids_d is not None:
                same_turn = same_turn & (tids_d[1:].long() == tids_d[:-1].long())
            tb_mask[1:] = ~same_turn
        # Also include trajectory end steps if bootstrap uses last step
        tb_mask = tb_mask | data["dones"].bool()
        tb_idx_pre = torch.nonzero(tb_mask, as_tuple=False).squeeze(-1)

        with torch.no_grad(), amp_ctx:
            v_win_pred_all = torch.zeros(n_steps, dtype=torch.float32, device=self.device)
            v_shp_pred_all = torch.zeros(n_steps, dtype=torch.float32, device=self.device)
            cur_chosen_lp = data["old_log_probs"].float().clone()
            n_tb_pre = int(tb_idx_pre.numel())
            need_actor_pre = not self.actor_frozen
            tb_lr_vals = torch.zeros(n_tb_pre, dtype=torch.float32, device=self.device) if need_actor_pre else None
            for _s in range(0, n_tb_pre, _chunk):
                _e = min(n_tb_pre, _s + _chunk)
                _idx = tb_idx_pre[_s:_e]
                _sub = self._slice_batch(data, _idx)
                pre_out = self.adapter.forward_batch(
                    _sub, compute_actor=need_actor_pre, compute_value=True, detach_world=True
                )
                v_win_pred_all[_idx] = pre_out["v_win"].float()
                v_shp_pred_all[_idx] = pre_out["v_shape"].float()
                if need_actor_pre and tb_lr_vals is not None:
                    pre_logits = pre_out["logits"]
                    if "sample_temp" in _sub:
                        st_pre = _sub["sample_temp"].to(device=self.device, dtype=torch.float32).reshape(-1, 1).clamp(min=0.05)
                        pre_logits = pre_logits / st_pre
                    pre_lp, _, _, _ = masked_categorical_stats(pre_logits, _sub.get("cand_mask"))
                    tb_lp = pre_lp.gather(1, _sub["action_idx"].long().unsqueeze(1)).squeeze(1)
                    tb_lr_vals[_s:_e] = tb_lp - _sub["old_log_probs"].float()
            if need_actor_pre and tb_lr_vals is not None and n_tb_pre > 0:
                # Broadcast each turn's exact turn-boundary log-ratio across that turn's steps so
                # compute_elapsed_turn_vtrace_gae computes exact unbiased turn-level rho/c in 10x less GPU time!
                tb_group_id = torch.cumsum(tb_mask.long(), dim=0) - 1
                cur_chosen_lp = data["old_log_probs"].float() + tb_lr_vals[tb_group_id]
        pre_eval_ms = (time.perf_counter() - t_pre0) * 1000.0

        t_gae0 = time.perf_counter()
        # 2. Elapsed-Turn V-Trace GAE + Turn-Boundary Targets + Strict max_policy_lag Drop
        gae = compute_elapsed_turn_vtrace_gae(
            turns=data["turns"],
            rewards_win=data["rewards_win"],
            rewards_shape=data["rewards_shape"],
            v_win=v_win_pred_all,
            v_shape=v_shp_pred_all,
            dones=data["dones"],
            truncated=data.get("truncated"),
            bootstrap_v_win=data.get("bootstrap_v_win"),
            bootstrap_v_shape=data.get("bootstrap_v_shape"),
            domain_ids=data["domain_id"],
            traj_ids=data.get("traj_ids"),
            log_prob_new=cur_chosen_lp,
            log_prob_old=data["old_log_probs"],
            policy_lag=data.get("policy_lag"),
            delta_local=data.get("delta_local"),
            alpha_adv=self.cfg.alpha_adv,
            beta_micro=self.cfg.beta_micro,
            gamma_win=self.cfg.gamma_win,
            gamma_shape=self.cfg.gamma_shape,
            lambda_turn=self.cfg.lambda_turn,
            max_policy_lag=self.cfg.max_policy_lag,
            crn_group_ids=data.get("crn_group_ids"),
            crn_returns=data.get("crn_returns"),
            crn_eta=data.get("crn_eta", 0.0),
            crn_fork_turns=data.get("crn_fork_turns"),
        )

        self.trajs_processed += int(gae["total_trajs"] - gae["dropped_lag_trajs"])
        gae_ms = (time.perf_counter() - t_gae0) * 1000.0
        valid_idx = torch.nonzero(gae["valid_mask"], as_tuple=False).squeeze(-1)
        turn_idx = gae["turn_step_indices"]

        # Pre-update turn-boundary Explained Variance + Stratified Critic Calibration
        strat_critic_pre: Dict[str, Any] = {}
        if turn_idx.numel() >= 2:
            ev_win = _explained_variance(v_win_pred_all[turn_idx], gae["turn_v_win_target"])
            ev_shape = _explained_variance(v_shp_pred_all[turn_idx], gae["turn_v_shape_target"])
            try:
                tids_all_t = data.get("traj_ids")
                dones_all_t = data["dones"].bool()
                trunc_all_t = data.get("truncated", torch.zeros_like(dones_all_t)).bool()
                rw_all_t = data["rewards_win"].float()
                if tids_all_t is not None:
                    tb_tids = tids_all_t[turn_idx]
                    max_tid = int(tids_all_t.max().item()) + 1
                    traj_gen = torch.zeros(max_tid, dtype=torch.bool, device=self.device)
                    traj_frw = torch.zeros(max_tid, dtype=torch.float32, device=self.device)
                    term_steps = torch.nonzero(dones_all_t, as_tuple=False).squeeze(-1)
                    if term_steps.numel() > 0:
                        t_tids = tids_all_t[term_steps].long()
                        traj_gen[t_tids] = ~trunc_all_t[term_steps]
                        traj_frw[t_tids] = rw_all_t[term_steps]
                    is_term_b = torch.zeros(turn_idx.numel(), dtype=torch.bool, device=self.device)
                    if turn_idx.numel() > 1:
                        is_term_b[:-1] = tb_tids[:-1] != tb_tids[1:]
                    is_term_b[-1] = True
                    strat_critic_pre = self._compute_stratified_critic_telemetry(
                        v_pred=v_win_pred_all[turn_idx],
                        v_tgt=gae["turn_v_win_target"],
                        turns_at_boundary=data["turns"][turn_idx],
                        is_terminal_boundary=is_term_b,
                        is_genuine_traj=traj_gen[tb_tids.long()],
                        final_reward_win=traj_frw[tb_tids.long()],
                    )
            except Exception:
                strat_critic_pre = {}
        else:
            ev_win = 0.0
            ev_shape = 0.0

        # Check Critic-Only Warmup auto-unfreeze gate BEFORE creating BC/EMA anchor adapters (P1-3 Fix!)
        just_unfroze = self._check_unfreeze_gate(ev_shape=ev_shape, ev_win=ev_win)
        need_bc = (not self.actor_frozen) and (self.anchors.bc_anchor is not None) and (self.upd < 110)
        need_ema = (not self.actor_frozen) and (self.upd >= self.cfg.ema_start_upd)
        bc_adapter = FullControlModelAdapter(self.anchors.bc_anchor.to(self.device)) if need_bc else None
        ema_adapter = FullControlModelAdapter(self.anchors.ema_anchor.to(self.device)) if need_ema else None

        # Update actor LR ramp if active
        if not self.actor_frozen and self.actor_optimizer is not None:
            cur_lr = self._current_actor_lr()
            for pg in self.actor_optimizer.param_groups:
                pg["lr"] = cur_lr

        win_sup, win_sig = self.adapter.win_supports
        shp_sup, shp_sig = self.adapter.shape_supports

        total_loss_acc = 0.0
        actor_loss_acc = 0.0
        val_loss_acc = 0.0
        kl_bc_acc = 0.0
        kl_ema_acc = 0.0
        approx_kl_acc = 0.0
        micro_weight_max = 0.0
        micro_grad_max = 0.0
        n_mbs = 0
        has_nan = False
        last_domain_kl: Dict[str, float] = {}
        last_domain_weights: Dict[str, float] = {}
        kl_early_stopped = False

        # Full-update 14-domain telemetry accumulators + per-module pre-step weight snapshot
        pre_weight_snap = self._snapshot_module_weights()
        last_grad_stats: Dict[str, Dict[str, Any]] = {}
        upd_dom_cnt = np.zeros(NUM_FC_DOMAINS, dtype=np.float64)
        upd_dom_kl_sum = np.zeros(NUM_FC_DOMAINS, dtype=np.float64)
        upd_dom_clip_sum = np.zeros(NUM_FC_DOMAINS, dtype=np.float64)
        upd_dom_r_sum = np.zeros(NUM_FC_DOMAINS, dtype=np.float64)
        upd_dom_rsq_sum = np.zeros(NUM_FC_DOMAINS, dtype=np.float64)
        upd_dom_hnorm_sum = np.zeros(NUM_FC_DOMAINS, dtype=np.float64)
        upd_dom_hnorm_cnt = np.zeros(NUM_FC_DOMAINS, dtype=np.float64)
        upd_dom_adv_sum = np.zeros(NUM_FC_DOMAINS, dtype=np.float64)
        upd_dom_adv_sq = np.zeros(NUM_FC_DOMAINS, dtype=np.float64)

        t_fwd0 = time.perf_counter()
        if valid_idx.numel() > 0 and turn_idx.numel() > 0:
            # P0-B Fix (GPT-6.2-Astra Autopsy): Update per-domain advantage normalizer ONCE over the
            # entire valid batch before PPO epochs (never on only a single stratified minibatch!).
            kl_ref_lp_all: Optional[torch.Tensor] = None
            if not self.actor_frozen:
                if self.adv_normalizer is not None:
                    with torch.no_grad():
                        self.adv_normalizer.normalize(
                            gae["advantages"][valid_idx],
                            data["domain_id"][valid_idx],
                            update_stats=True,
                        )
                # Astra P1 Fix (Logged Macro Exploration): Keep exact `old_log_probs = log(mu_b)` for
                # CISPO & V-trace importance ratios, while measuring update drift `approx_kl` on macro
                # explored subsystems (sub_id in {0, 1, 3}) against pre-update `log pi_{theta_pre}(a|s)`
                # so exploration mixture eps never triggers false KL_SPIKE alarms at zero learner drift!
                with torch.no_grad():
                    kl_ref_lp_all = data["old_log_probs"].to(device=self.device, dtype=torch.float32).clone()
                    if "sub_id" in data:
                        sub_v = data["sub_id"].to(device=self.device)[valid_idx]
                        mac_rel = torch.nonzero((sub_v == 0) | (sub_v == 1) | (sub_v == 3), as_tuple=False).squeeze(-1)
                    else:
                        mac_rel = torch.empty((0,), dtype=torch.long, device=self.device)
                    if mac_rel.numel() > 0:
                        mac_idx = valid_idx[mac_rel]
                        for _ms in range(0, int(mac_idx.numel()), 1024):
                            _me = min(int(mac_idx.numel()), _ms + 1024)
                            _mi = mac_idx[_ms:_me]
                            _msub = self._slice_batch(data, _mi)
                            with amp_ctx:
                                _mout = self.adapter.forward_batch(
                                    _msub, compute_actor=True, compute_value=False, detach_world=True
                                )
                            _mlog = _mout["logits"].float()
                            if "sample_temp" in _msub:
                                _mst = _msub["sample_temp"].to(device=self.device, dtype=torch.float32).reshape(-1, 1).clamp(min=0.05)
                                _mlog = _mlog / _mst
                            _mlp, _, _, _ = masked_categorical_stats(_mlog, _msub.get("cand_mask"))
                            kl_ref_lp_all[_mi] = _mlp.gather(1, _msub["action_idx"].long().unsqueeze(1)).squeeze(1)
                            del _msub, _mout, _mlog, _mlp
            mb_size = min(int(self.cfg.batch_size), int(valid_idx.numel()))
            valid_doms_np = data["domain_id"][valid_idx].detach().cpu().numpy()
            n_mb_per_epoch = min(16, max(1, math.ceil(int(valid_idx.numel()) / max(1, mb_size))))
            n_epochs = max(1, int(self.cfg.ppo_epochs))
            kl_early_stopped = False

            # Pre-sample stratified minibatches & cache frozen BC / EMA anchor log-probs ONCE per update
            # (eliminating up to 32x redundant ema_adapter/bc_adapter encode_world + score_actions passes!).
            mb_plan: Optional[List[List[torch.Tensor]]] = None
            mb_cache_pos_plan: Optional[List[List[torch.Tensor]]] = None
            bc_lp_cache: Optional[torch.Tensor] = None
            ema_lp_cache: Optional[torch.Tensor] = None
            if (not self.actor_frozen) and (bc_adapter is not None or ema_adapter is not None):
                mb_plan = []
                flat_mb_idxs: List[torch.Tensor] = []
                for _ep_i in range(n_epochs):
                    ep_list: List[torch.Tensor] = []
                    for _mb_j in range(n_mb_per_epoch):
                        local_sel = sample_domain_stratified_indices(
                            valid_doms_np, batch_size=mb_size, rng=self.rng
                        )
                        m_idx = valid_idx[torch.as_tensor(local_sel, dtype=torch.long, device=self.device)]
                        ep_list.append(m_idx)
                        flat_mb_idxs.append(m_idx)
                    mb_plan.append(ep_list)

                touched_idx = torch.unique(torch.cat(flat_mb_idxs, dim=0), sorted=True)
                n_touched = int(touched_idx.numel())
                mb_cache_pos_plan = [
                    [torch.searchsorted(touched_idx, m_idx) for m_idx in ep_list]
                    for ep_list in mb_plan
                ]

                # Order touched steps by world_row_idx (or traj_ids) so anchor encode_world chunks maximize epoch locality
                if "world_row_idx" in data:
                    sort_key = data["world_row_idx"][touched_idx].long()
                elif "traj_ids" in data and "world_epoch_id" in data:
                    sort_key = data["traj_ids"][touched_idx].long() * 1_048_576 + data["world_epoch_id"][touched_idx].long()
                else:
                    sort_key = None
                eval_order = torch.argsort(sort_key) if sort_key is not None else torch.arange(n_touched, device=self.device)

                k_cand_dim = (
                    int(data["cand_mask"].shape[1])
                    if ("cand_mask" in data and isinstance(data["cand_mask"], torch.Tensor) and data["cand_mask"].ndim >= 2)
                    else (
                        int(data["cand_feat"].shape[1])
                        if ("cand_feat" in data and isinstance(data["cand_feat"], torch.Tensor) and data["cand_feat"].ndim >= 2)
                        else int(data["cands"].shape[1])
                    )
                )
                cache_bytes = n_touched * k_cand_dim * 4
                cache_dev = (
                    self.device
                    if (self.device.type != "cuda" or cache_bytes <= 512 * 1024 * 1024)
                    else torch.device("cpu")
                )
                if bc_adapter is not None:
                    bc_lp_cache = torch.empty((n_touched, k_cand_dim), dtype=torch.float32, device=cache_dev)
                    if cache_dev.type == "cpu" and pin_cpu:
                        bc_lp_cache = _maybe_pin_cpu(bc_lp_cache, True)
                if ema_adapter is not None:
                    ema_lp_cache = torch.empty((n_touched, k_cand_dim), dtype=torch.float32, device=cache_dev)
                    if cache_dev.type == "cpu" and pin_cpu:
                        ema_lp_cache = _maybe_pin_cpu(ema_lp_cache, True)

                _anchor_chunk = 8192
                with torch.no_grad(), amp_ctx:
                    for _as in range(0, n_touched, _anchor_chunk):
                        _ae = min(n_touched, _as + _anchor_chunk)
                        _ord_sl = eval_order[_as:_ae]
                        _step_sl = touched_idx[_ord_sl]
                        _asub = self._slice_batch(data, _step_sl)
                        _dst_sl = _ord_sl.cpu() if cache_dev.type == "cpu" else _ord_sl
                        if bc_adapter is not None and bc_lp_cache is not None:
                            _bc_o = bc_adapter.forward_batch(_asub, compute_actor=True, compute_value=False)
                            _bc_lp, _, _, _ = masked_categorical_stats(_bc_o["logits"], _asub.get("cand_mask"))
                            bc_lp_cache[_dst_sl] = _bc_lp.float().to(device=cache_dev, non_blocking=True)
                        if ema_adapter is not None and ema_lp_cache is not None:
                            _em_o = ema_adapter.forward_batch(_asub, compute_actor=True, compute_value=False)
                            _em_lp, _, _, _ = masked_categorical_stats(_em_o["logits"], _asub.get("cand_mask"))
                            ema_lp_cache[_dst_sl] = _em_lp.float().to(device=cache_dev, non_blocking=True)

            for _epoch in range(n_epochs):
                # Bug #5 Fix: Shuffle turn-boundary indices every epoch so early/mid/late/terminal
                # turns are evenly covered even if actor kl_early_stopped fires!
                n_turns_ep = int(turn_idx.numel())
                turn_perm_np = self.rng.permutation(n_turns_ep)
                turn_perm = torch.as_tensor(turn_perm_np, dtype=torch.long, device=self.device)
                shuf_turn_idx = turn_idx[turn_perm]
                shuf_v_win_tgt = gae["turn_v_win_target"][turn_perm]
                shuf_v_shp_tgt = gae["turn_v_shape_target"][turn_perm]

                for mb_i in range(n_mb_per_epoch):
                    if self.actor_frozen:
                        # Critic-only warmup: iterate over shuffled turn-boundary states in O(1)-VRAM minibatches!
                        t_mb = min(2048, max(1, n_turns_ep))
                        for _ts in range(0, n_turns_ep, t_mb):
                            _te = min(n_turns_ep, _ts + t_mb)
                            t_batch = self._slice_batch(data, shuf_turn_idx[_ts:_te])
                            if self.critic_optimizer is not None:
                                self.critic_optimizer.zero_grad(set_to_none=True)
                            if self.actor_optimizer is not None:
                                self.actor_optimizer.zero_grad(set_to_none=True)

                            with amp_ctx:
                                c_out = self.adapter.forward_batch(
                                    t_batch, compute_actor=False, compute_value=True, detach_world=True
                                )
                                loss, mb_metrics = compute_balanced_cispo_loss(
                                    logits=c_out.get("logits", torch.zeros((_te - _ts, 1), device=self.device)),
                                    action_idx=t_batch["action_idx"],
                                    old_log_probs=t_batch["old_log_probs"],
                                    advantages=torch.zeros(_te - _ts, device=self.device),
                                    domain_ids=t_batch["domain_id"],
                                    upd=self.upd,
                                    v_win_logits=c_out["v_win_logits"],
                                    v_shape_logits=c_out["v_shape_logits"],
                                    v_win_targets=shuf_v_win_tgt[_ts:_te],
                                    v_shape_targets=shuf_v_shp_tgt[_ts:_te],
                                    win_supports=win_sup,
                                    shape_supports=shp_sup,
                                    win_sigma=win_sig,
                                    shape_sigma=shp_sig,
                                    value_coef=self.cfg.value_coef,
                                    critic_only=True,
                                )

                            if not torch.isfinite(loss):
                                has_nan = True
                                continue
                            loss.backward()
                            self._ddp_sync_grads(self._critic_params)
                            last_grad_stats = self._collect_module_grad_stats()
                            if self._critic_params:
                                torch.nn.utils.clip_grad_norm_(self._critic_params, self.cfg.grad_clip)
                            if self.critic_optimizer is not None:
                                self.critic_optimizer.step()
                        # Actor optimizer is NEVER stepped during critic-only warmup!
                        # Run full turn-boundary critic sweep ONCE per epoch (not 16x per epoch!).
                        break
                    else:
                        # Turn-boundary critic slice for this minibatch (shuffled 1 target per turn!)
                        t_chunk_size = max(1, math.ceil(n_turns_ep / n_mb_per_epoch))
                        t_start = (mb_i * t_chunk_size) % n_turns_ep
                        t_end = min(n_turns_ep, t_start + t_chunk_size)
                        mb_turn_idx = shuf_turn_idx[t_start:t_end]
                        mb_turn_batch = self._slice_batch(data, mb_turn_idx)

                        if kl_early_stopped:
                            # Bug #5 Fix: Decouple critic updates from actor kl_early_stopped so
                            # late/terminal turns STILL get full critic training!
                            if self.critic_optimizer is not None:
                                self.critic_optimizer.zero_grad(set_to_none=True)
                            with amp_ctx:
                                c_out = self.adapter.forward_batch(
                                    mb_turn_batch, compute_actor=False, compute_value=True, detach_world=True
                                )
                                loss, mb_metrics = compute_balanced_cispo_loss(
                                    logits=c_out.get("logits", torch.zeros((t_end - t_start, 1), device=self.device)),
                                    action_idx=mb_turn_batch["action_idx"],
                                    old_log_probs=mb_turn_batch["old_log_probs"],
                                    advantages=torch.zeros(t_end - t_start, device=self.device),
                                    domain_ids=mb_turn_batch["domain_id"],
                                    upd=self.upd,
                                    v_win_logits=c_out["v_win_logits"],
                                    v_shape_logits=c_out["v_shape_logits"],
                                    v_win_targets=shuf_v_win_tgt[t_start:t_end],
                                    v_shape_targets=shuf_v_shp_tgt[t_start:t_end],
                                    win_supports=win_sup,
                                    shape_supports=shp_sup,
                                    win_sigma=win_sig,
                                    shape_sigma=shp_sig,
                                    value_coef=self.cfg.value_coef,
                                    critic_only=True,
                                )
                            if not torch.isfinite(loss):
                                has_nan = True
                                continue
                            loss.backward()
                            self._ddp_sync_grads(self._critic_params)
                            last_grad_stats = self._collect_module_grad_stats()
                            if self._critic_params:
                                torch.nn.utils.clip_grad_norm_(self._critic_params, self.cfg.grad_clip)
                            if self.critic_optimizer is not None:
                                self.critic_optimizer.step()
                            val_loss_acc += float(mb_metrics["value_loss"])
                            continue

                        # Full balanced CISPO + turn-boundary HL-Gauss critic step
                        if mb_plan is not None:
                            mb_idx = mb_plan[_epoch][mb_i]
                        else:
                            local_sel = sample_domain_stratified_indices(
                                valid_doms_np, batch_size=mb_size, rng=self.rng
                            )
                            mb_idx = valid_idx[torch.as_tensor(local_sel, dtype=torch.long, device=self.device)]
                        mb = self._slice_batch(data, mb_idx)

                        if self.actor_optimizer is not None:
                            self.actor_optimizer.zero_grad(set_to_none=True)
                        if self.critic_optimizer is not None:
                            self.critic_optimizer.zero_grad(set_to_none=True)

                        mb_bc_lp: Optional[torch.Tensor] = None
                        mb_ema_lp: Optional[torch.Tensor] = None
                        if mb_cache_pos_plan is not None:
                            _cpos = mb_cache_pos_plan[_epoch][mb_i]
                            if bc_lp_cache is not None:
                                _cpos_b = _cpos.cpu() if bc_lp_cache.device.type == "cpu" else _cpos
                                mb_bc_lp = bc_lp_cache[_cpos_b].to(device=self.device, non_blocking=True)
                            if ema_lp_cache is not None:
                                _cpos_e = _cpos.cpu() if ema_lp_cache.device.type == "cpu" else _cpos
                                mb_ema_lp = ema_lp_cache[_cpos_e].to(device=self.device, non_blocking=True)

                        with amp_ctx:
                            # Stage 1: Actor forward + backward FIRST so its ~16 GiB autograd graph is freed
                            # BEFORE the turn-boundary critic forward runs (halves peak VRAM with 100% bit-exact grads!).
                            a_out = self.adapter.forward_batch(
                                mb, compute_actor=True, compute_value=False
                            )
                            a_loss, mb_metrics = compute_balanced_cispo_loss(
                                logits=a_out["logits"],
                                action_idx=mb["action_idx"],
                                old_log_probs=mb["old_log_probs"],
                                advantages=gae["advantages"][mb_idx],
                                domain_ids=mb["domain_id"],
                                cand_mask=mb.get("cand_mask"),
                                upd=self.upd,
                                bc_log_probs=mb_bc_lp,
                                ema_log_probs=mb_ema_lp,
                                v_win_logits=None,
                                v_shape_logits=None,
                                v_win_targets=None,
                                v_shape_targets=None,
                                win_supports=win_sup,
                                shape_supports=shp_sup,
                                win_sigma=win_sig,
                                shape_sigma=shp_sig,
                                value_coef=self.cfg.value_coef,
                                kl_ema_coef=compute_ema_kl_coef(
                                    self.upd, kl_ema=self.cfg.kl_ema_coef, start_upd=self.cfg.ema_start_upd
                                ),
                                adv_normalizer=self.adv_normalizer,
                                ent_controller=self.ent_controller,
                                domain_effective_counts=data.get("effective_domain_counts"),
                                critic_only=False,
                                update_ema_stats=False,
                                sample_temp=mb.get("sample_temp"),
                                kl_ref_log_probs=(kl_ref_lp_all[mb_idx] if kl_ref_lp_all is not None else None),
                            )

                        if not torch.isfinite(a_loss):
                            has_nan = True
                            del a_out, a_loss
                            continue
                        a_loss.backward()
                        del a_out, a_loss

                        # Stage 2: Turn-boundary critic forward + backward (chunked <= 2048 -> O(1) peak VRAM,
                        # detach_world=False so world_pma & mem_gru receive exact 0.25x scaled critic grads!).
                        n_tb_mb = int(t_end - t_start)
                        c_sub_sz = min(2048, max(1, n_tb_mb))
                        c_val_loss_sum = 0.0
                        c_nan = False
                        for _cs in range(0, n_tb_mb, c_sub_sz):
                            _ce = min(n_tb_mb, _cs + c_sub_sz)
                            _frac = float(_ce - _cs) / float(max(1, n_tb_mb))
                            c_sub_batch = self._slice_batch(data, shuf_turn_idx[t_start + _cs : t_start + _ce])
                            with amp_ctx:
                                c_out = self.adapter.forward_batch(
                                    c_sub_batch, compute_actor=False, compute_value=True, detach_world=False
                                )
                                c_loss, c_met = compute_balanced_cispo_loss(
                                    logits=torch.zeros((_ce - _cs, 1), device=self.device),
                                    action_idx=c_sub_batch["action_idx"],
                                    old_log_probs=c_sub_batch["old_log_probs"],
                                    advantages=torch.zeros(_ce - _cs, device=self.device),
                                    domain_ids=c_sub_batch["domain_id"],
                                    upd=self.upd,
                                    v_win_logits=c_out["v_win_logits"],
                                    v_shape_logits=c_out["v_shape_logits"],
                                    v_win_targets=shuf_v_win_tgt[t_start + _cs : t_start + _ce],
                                    v_shape_targets=shuf_v_shp_tgt[t_start + _cs : t_start + _ce],
                                    win_supports=win_sup,
                                    shape_supports=shp_sup,
                                    win_sigma=win_sig,
                                    shape_sigma=shp_sig,
                                    value_coef=self.cfg.value_coef * _frac,
                                    critic_only=True,
                                )
                            if not torch.isfinite(c_loss):
                                c_nan = True
                                del c_out, c_loss
                                break
                            c_loss.backward()
                            c_val_loss_sum += float(c_met["value_loss"]) * _frac
                            del c_out, c_loss
                        if c_nan:
                            has_nan = True
                            continue
                        mb_metrics["value_loss"] = c_val_loss_sum
                        mb_metrics["total_loss"] = float(mb_metrics["total_loss"]) + float(self.cfg.value_coef) * c_val_loss_sum
                        all_active_actor = [p for p in (self._actor_params + self._world_params) if p.grad is not None]
                        self._ddp_sync_grads(all_active_actor)
                        self._ddp_sync_grads(self._critic_params)
                        last_grad_stats = self._collect_module_grad_stats()
                        micro_grad_max = max(micro_grad_max, self._compute_micro_grad_share())

                        if all_active_actor:
                            torch.nn.utils.clip_grad_norm_(all_active_actor, self.cfg.grad_clip)
                        if self._critic_params:
                            torch.nn.utils.clip_grad_norm_(self._critic_params, self.cfg.grad_clip)
                        if self.actor_optimizer is not None:
                            self.actor_optimizer.step()
                        if self.critic_optimizer is not None:
                            self.critic_optimizer.step()

                    total_loss_acc += float(mb_metrics["total_loss"])
                    actor_loss_acc += float(mb_metrics["actor_loss"])
                    val_loss_acc += float(mb_metrics["value_loss"])
                    kl_bc_acc += float(mb_metrics["kl_bc_loss"])
                    kl_ema_acc += float(mb_metrics["kl_ema_loss"])
                    approx_kl_acc += float(mb_metrics["approx_kl"])
                    micro_weight_max = max(micro_weight_max, float(mb_metrics["micro_weight_share"]))
                    last_domain_kl = mb_metrics.get("domain_kl", {})
                    last_domain_weights = mb_metrics.get("domain_weights", {})
                    if "_dom_cnt" in mb_metrics:
                        upd_dom_cnt += mb_metrics["_dom_cnt"]
                        upd_dom_kl_sum += mb_metrics["_dom_kl_sum"]
                        upd_dom_clip_sum += mb_metrics["_dom_clip_sum"]
                        upd_dom_r_sum += mb_metrics["_dom_r_sum"]
                        upd_dom_rsq_sum += mb_metrics["_dom_rsq_sum"]
                        upd_dom_hnorm_sum += mb_metrics["_dom_hnorm_sum"]
                        upd_dom_hnorm_cnt += mb_metrics["_dom_hnorm_cnt"]
                        upd_dom_adv_sum += mb_metrics["_dom_adv_sum"]
                        upd_dom_adv_sq += mb_metrics["_dom_adv_sq"]
                    n_mbs += 1

                    if self.actor_frozen:
                        # One full turn-boundary critic pass per epoch during warmup
                        break
                    if float(mb_metrics.get("approx_kl", 0.0)) > 0.022:
                        kl_early_stopped = True

        fwd_bwd_ms = (time.perf_counter() - t_fwd0) * 1000.0
        # 3. Advance update counter & refresh R-NaD EMA anchor every 25u
        self.upd += 1
        ema_refreshed = self.anchors.update(self.model, self.upd, actor_frozen=self.actor_frozen)
        module_health = self._finalize_module_weight_stats(pre_weight_snap, last_grad_stats)

        t_post0 = time.perf_counter()
        # Post-update turn-boundary EV for accurate unfreeze readiness telemetry (chunked -> O(1) VRAM)
        with torch.no_grad(), amp_ctx:
            if turn_idx.numel() >= 2:
                pw_parts: List[torch.Tensor] = []
                ps_parts: List[torch.Tensor] = []
                n_t_eval = int(turn_idx.numel())
                for _ts in range(0, n_t_eval, 4096):
                    _te = min(n_t_eval, _ts + 4096)
                    ptb = self._slice_batch(data, turn_idx[_ts:_te])
                    pc = self.adapter.forward_batch(ptb, compute_actor=False, compute_value=True)
                    pw_parts.append(pc["v_win"].float())
                    ps_parts.append(pc["v_shape"].float())
                post_ev_win = _explained_variance(torch.cat(pw_parts, dim=0), gae["turn_v_win_target"])
                post_ev_shape = _explained_variance(torch.cat(ps_parts, dim=0), gae["turn_v_shape_target"])
            else:
                post_ev_win = ev_win
                post_ev_shape = ev_shape

        post_eval_ms = (time.perf_counter() - t_post0) * 1000.0

        # Build full-update 14-domain summary (aggregated across ALL minibatches, not just last minibatch!)
        raw_m = _unwrap_model(self.model)
        dts = getattr(raw_m, "domain_temp_scale", None)
        dts_np = dts.detach().float().cpu().numpy() if isinstance(dts, torch.Tensor) else None
        full_domain_stats: Dict[str, Dict[str, Any]] = {}
        full_domain_kl: Dict[str, float] = {}
        for d in range(NUM_FC_DOMAINS):
            name = FULL_CONTROL_DOMAINS[d]
            nd = float(upd_dom_cnt[d])
            ts_val = round(float(dts_np[d]), 4) if (dts_np is not None and d < dts_np.size) else 1.0
            if nd <= 0.0:
                full_domain_stats[name] = {
                    "n": 0,
                    "w": round(float(last_domain_weights.get(name, 0.0)), 4),
                    "h_over_logk": None,
                    "kl": 0.0,
                    "clip_frac": 0.0,
                    "ess_frac": 1.0,
                    "temp_scale": ts_val,
                    "adv_std": 0.0,
                }
                continue
            kl_d = float(upd_dom_kl_sum[d]) / nd
            clip_d = float(upd_dom_clip_sum[d]) / nd
            ess_d = (float(upd_dom_r_sum[d]) ** 2) / max(nd * float(upd_dom_rsq_sum[d]), 1e-12)
            hn_cnt = float(upd_dom_hnorm_cnt[d])
            hn_d = round(float(upd_dom_hnorm_sum[d]) / hn_cnt, 4) if hn_cnt > 0.0 else None
            am = float(upd_dom_adv_sum[d]) / nd
            astd = math.sqrt(max(0.0, float(upd_dom_adv_sq[d]) / nd - am * am))
            full_domain_kl[name] = kl_d
            full_domain_stats[name] = {
                "n": int(nd),
                "w": round(float(last_domain_weights.get(name, 0.0)), 4),
                "h_over_logk": hn_d,
                "kl": round(kl_d, 6),
                "clip_frac": round(clip_d, 4),
                "ess_frac": round(min(1.0, max(0.0, ess_d)), 4),
                "temp_scale": ts_val,
                "adv_std": round(astd, 4),
            }

        ablation_dlogit: Optional[float] = None
        if run_ablation or (self.cfg.telemetry_every > 0 and self.upd % self.cfg.telemetry_every == 0):
            ab_n = min(512, n_steps)
            ab_idx = torch.arange(0, ab_n, device=self.device, dtype=torch.long)
            ablation_dlogit = self.eval_world_attention_ablation(self._slice_batch(data, ab_idx))

        denom = float(max(1, n_mbs))
        avg_approx_kl = approx_kl_acc / denom
        alarms, hard_aborts = evaluate_fc_alarms(
            upd=self.upd,
            actor_frozen=self.actor_frozen,
            ev_win=post_ev_win,
            ev_shape=post_ev_shape,
            micro_grad_share=micro_grad_max,
            micro_weight_share=micro_weight_max,
            lag_drop_rate=float(gae["lag_drop_rate"]),
            shaping_cap_breached=bool(shaping_cap_breached),
            world_ablation_dlogit=ablation_dlogit,
            approx_kl=avg_approx_kl,
            domain_kl=full_domain_kl,
            has_nan=has_nan,
            tracker=self.alarm_tracker,
        )
        self.active_alarms = alarms
        self.hard_aborts = hard_aborts

        stage = "A_critic_warmup" if self.actor_frozen else (
            "B_bc_bridge" if self.upd < self.cfg.ema_start_upd else "C_rnad_unchained"
        )
        shaping_sched = compute_shaping_alpha(self.upd, rung_wr=rung_wr, turn=0)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        metrics: Dict[str, Any] = {
            "upd": self.upd,
            "stage": stage,
            "actor_frozen": self.actor_frozen,
            "actor_lr": self._current_actor_lr(),
            "just_unfroze": just_unfroze,
            "n_steps": n_steps,
            "n_valid_steps": int(valid_idx.numel()),
            "n_turns": int(turn_idx.numel()),
            "total_loss": total_loss_acc / denom,
            "actor_loss": actor_loss_acc / denom,
            "value_loss": val_loss_acc / denom,
            "kl_bc_loss": kl_bc_acc / denom,
            "kl_ema_loss": kl_ema_acc / denom,
            "approx_kl": avg_approx_kl,
            "ev_win": post_ev_win,
            "ev_shape": post_ev_shape,
            "pre_ev_win": ev_win,
            "pre_ev_shape": ev_shape,
            "micro_weight_share": micro_weight_max,
            "micro_grad_share": micro_grad_max,
            "lag_drop_rate": float(gae["lag_drop_rate"]),
            "dropped_lag_trajs": int(gae["dropped_lag_trajs"]),
            "ema_refreshed": ema_refreshed,
            "ema_refresh_count": self.anchors.ema_refresh_count,
            "alpha_econ": shaping_sched["alpha_econ"],
            "alpha_pillar": shaping_sched["alpha_pillar"],
            "kl_bc_coef_std": compute_bc_kl_coef(self.upd, DOMAIN_TO_ID["RESEARCH"]),
            "kl_bc_coef_prod": compute_bc_kl_coef(self.upd, DOMAIN_TO_ID["CITY_PRODUCTION"]),
            "kl_ema_coef": compute_ema_kl_coef(self.upd, kl_ema=self.cfg.kl_ema_coef, start_upd=self.cfg.ema_start_upd),
            "world_ablation_dlogit": ablation_dlogit,
            "domain_weights": last_domain_weights,
            "domain_kl": full_domain_kl if full_domain_kl else last_domain_kl,
            "domains": full_domain_stats,
            "module_health": module_health,
            "critic_strat": strat_critic_pre,
            "kl_early_stopped": bool(kl_early_stopped),
            "timing_ms": {
                "pre_eval": round(pre_eval_ms, 1),
                "gae": round(gae_ms, 1),
                "fwd_bwd": round(fwd_bwd_ms, 1),
                "post_eval": round(post_eval_ms, 1),
                "total": round(elapsed_ms, 1),
            },
            "alarms": alarms,
            "hard_aborts": hard_aborts,
            "elapsed_ms": round(elapsed_ms, 2),
            "timestamp": time.time(),
        }
        self.last_metrics = metrics
        self.metrics_writer.append(metrics)
        self.telemetry_update_writer.append(metrics)
        return metrics

    def status_dict(self) -> Dict[str, Any]:
        """Structured live telemetry snapshot returned by `GET /status`."""
        return {
            "arch": self.cfg.arch,
            "phase": self.cfg.phase,
            "device": str(self.device),
            "bf16_amp": self.use_amp,
            "torch_compile": self.use_torch_compile,
            "ddp": self.is_ddp,
            "ddp_world_size": self.ddp_world_size,
            "update": self.upd,
            "stage": self.last_metrics.get("stage", "A_critic_warmup" if self.actor_frozen else "B_bc_bridge"),
            "actor_frozen": self.actor_frozen,
            "trajs_processed": self.trajs_processed,
            "ev_win": self.last_metrics.get("ev_win", 0.0),
            "ev_shape": self.last_metrics.get("ev_shape", 0.0),
            "value_loss": self.last_metrics.get("value_loss", 0.0),
            "actor_loss": self.last_metrics.get("actor_loss", 0.0),
            "approx_kl": self.last_metrics.get("approx_kl", 0.0),
            "micro_weight_share": self.last_metrics.get("micro_weight_share", 0.0),
            "lag_drop_rate": self.last_metrics.get("lag_drop_rate", 0.0),
            "ema_refresh_count": self.anchors.ema_refresh_count,
            "active_alarms": list(self.active_alarms),
            "hard_aborts": list(self.hard_aborts),
        }


# ---------------------------------------------------------------------------
# 5. Multi-Seat Opponent League & CRN Save-Fork Scheduler (Section 4.2 & 4.3)
# ---------------------------------------------------------------------------
DIFFICULTY_LADDER: Tuple[Tuple[str, str, int], ...] = (
    ("fair_prince", "HANDICAP_PRINCE", 100),
    ("king_50", "HANDICAP_KING", 50),
    ("king_100", "HANDICAP_KING", 100),
    ("emperor_50", "HANDICAP_EMPEROR", 50),
    ("emperor_100", "HANDICAP_EMPEROR", 100),
    ("immortal_50", "HANDICAP_IMMORTAL", 50),
    ("immortal_100", "HANDICAP_IMMORTAL", 100),
    ("deity_50", "HANDICAP_DEITY", 50),
    ("deity_100", "HANDICAP_DEITY", 100),
)

DEFAULT_MAPS: Tuple[str, ...] = ("Pangaea.lua", "Continents.lua", "Archipelago.lua")


@dataclass
class PFSPPolicyEntry:
    policy_id: str
    version: int
    sha256: str = ""
    wins: int = 0
    games: int = 0

    @property
    def win_rate(self) -> float:
        return (float(self.wins) + 0.5) / (float(self.games) + 1.0)


@dataclass
class SaveForkEntry:
    root_id: str
    load_save: str
    fork_turn: int
    map_name: str = "Pangaea.lua"
    opponent_handicap: str = "HANDICAP_DEITY"
    opponent_handicap_pct: int = 100
    sha256: str = ""


class FullControlMatchScheduler:
    """Multi-seat Fair Prince + PFSP + M13 + Scaled-Handicap + CRN `K=4` Save-Fork dispatcher."""

    def __init__(
        self,
        *,
        phase: str = "P3",
        p4_hard_boss_cap: float = 0.18,
        deity_floor: float = 0.10,
        fair_health_floor: float = 0.10,
        m13_policy_id: str = "frozen_m13",
        max_pfsp_snapshots: int = 16,
        save_forks: Optional[Sequence[SaveForkEntry]] = None,
        seed: int = 1234,
    ) -> None:
        self.phase = str(phase).upper()
        self.p4_hard_boss_cap = max(0.0, min(0.30, float(p4_hard_boss_cap)))
        self.deity_floor = float(deity_floor)
        self.fair_health_floor = float(fair_health_floor)
        self.m13_policy_id = str(m13_policy_id)
        self.max_pfsp_snapshots = max(1, int(max_pfsp_snapshots))
        self.save_forks: List[SaveForkEntry] = list(save_forks) if save_forks else []
        self.rng = np.random.default_rng(int(seed))

        self._lock = threading.Lock()
        self.current_policy_id: str = "fc_v0"
        self.current_policy_version: int = 0
        self.current_policy_sha256: str = ""
        self.rung_idx: int = 0
        self.rung_stats: Dict[str, Dict[str, float]] = {
            r[0]: {"true_vic": 0.0, "vts_win": 0.0} for r in DIFFICULTY_LADDER
        }
        self.pfsp_pool: List[PFSPPolicyEntry] = []
        self.fair_vs_m13_drop_pp: float = 0.0
        self._match_counter: int = 0
        self._crn_group_counter: int = 0
        self._pending_crn_specs: collections.deque[Dict[str, Any]] = collections.deque()

    def register_policy_version(self, policy_id: str, version: int, sha256: str = "", add_to_pfsp: bool = True) -> None:
        with self._lock:
            self.current_policy_id = str(policy_id)
            self.current_policy_version = int(version)
            self.current_policy_sha256 = str(sha256)
            if add_to_pfsp:
                self.pfsp_pool.append(PFSPPolicyEntry(policy_id=policy_id, version=version, sha256=sha256))
                if len(self.pfsp_pool) > self.max_pfsp_snapshots:
                    self.pfsp_pool = self.pfsp_pool[-self.max_pfsp_snapshots :]

    def record_pfsp_outcome(self, opp_policy_id: str, learner_won: bool) -> None:
        with self._lock:
            for e in self.pfsp_pool:
                if e.policy_id == opp_policy_id:
                    e.games += 1
                    if learner_won:
                        e.wins += 1
                    break

    def update_rung_eval(self, rung_name: str, true_vic: float, vts_win: float) -> str:
        """Promote difficulty ladder when current rung hits `TrueVic >= 0.35` OR `VTS Win >= 0.50`."""
        with self._lock:
            self.rung_stats[rung_name] = {"true_vic": float(true_vic), "vts_win": float(vts_win)}
            cur_name = DIFFICULTY_LADDER[self.rung_idx][0]
            if rung_name == cur_name and self.rung_idx < len(DIFFICULTY_LADDER) - 1:
                if float(true_vic) >= 0.35 or float(vts_win) >= 0.50:
                    self.rung_idx += 1
            return DIFFICULTY_LADDER[self.rung_idx][0]

    def _sample_pfsp_opponent(self) -> Optional[PFSPPolicyEntry]:
        if not self.pfsp_pool:
            return None
        weights = np.array([(1.0 - e.win_rate) ** 2 + 1e-3 for e in self.pfsp_pool], dtype=np.float64)
        weights /= weights.sum()
        idx = int(self.rng.choice(len(self.pfsp_pool), p=weights))
        return self.pfsp_pool[idx]

    def _random_learning_seats(self, n_seats: int, num_civs: int = 6) -> Tuple[List[int], int]:
        seats = sorted(int(x) for x in self.rng.choice(num_civs, size=n_seats, replace=False))
        mask = 0
        for s in seats:
            mask |= 1 << s
        return seats, mask

    def _enqueue_crn_fork_group(self, fork: SaveForkEntry) -> None:
        """Generate a matched `K=4` CRN Save-Fork group with identical map/seed/save/fork_turn."""
        self._crn_group_counter += 1
        gid = self._crn_group_counter
        shared_seed = int(self.rng.integers(100_000, 999_999))
        is_closing = int(fork.fork_turn) >= 250
        horizon_turns = 450 if is_closing else (int(fork.fork_turn) + 80)
        crn_eta = 0.40 if is_closing else 0.25
        seats, mask = self._random_learning_seats(1, num_civs=6)

        for k in range(4):
            self._match_counter += 1
            self._pending_crn_specs.append(
                {
                    "match_id": f"fc_crn_{gid}_k{k}_{self._match_counter}",
                    "bucket": "crn_closing_fork" if is_closing else "crn_early_fork",
                    "phase": self.phase,
                    "policy_id": self.current_policy_id,
                    "policy_version": self.current_policy_version,
                    "policy_sha256": self.current_policy_sha256,
                    "players": 6,
                    "learning_seats": seats,
                    "learning_mask": mask,
                    "num_learning_seats": 1,
                    "handicap": "HANDICAP_PRINCE",  # Strict 0%-cheat parity for our seat!
                    "opponent_handicap": fork.opponent_handicap,
                    "opponent_handicap_pct": int(fork.opponent_handicap_pct),
                    "map": fork.map_name,
                    "seed": shared_seed,
                    "z_seed": shared_seed + k + 1,  # Diverse personality/sampling per branch
                    "turns": horizon_turns,
                    "truncated_horizon": not is_closing,
                    "load_save": fork.load_save,
                    "root_id": fork.root_id,
                    "save_snap_sha256": fork.sha256,
                    "reseed": True,
                    "fork_turn": int(fork.fork_turn),
                    "crn_group_id": gid,
                    "crn_branch_idx": k,
                    "crn_eta": crn_eta,
                    # Invariant 2: actor NEVER receives an `is_fork` observation bit!
                    "actor_sees_is_fork_bit": False,
                }
            )

    def next_match_spec(self) -> Dict[str, Any]:
        """Generate the next immutable Full-Control match specification."""
        with self._lock:
            if self._pending_crn_specs:
                return self._pending_crn_specs.popleft()

            # In P4 with a populated Save-Fork bank, allocate ~60% of rollout specs to K=4 CRN drills
            if self.phase == "P4" and self.save_forks and float(self.rng.random()) < 0.35:
                fork = self.save_forks[int(self.rng.integers(0, len(self.save_forks)))]
                self._enqueue_crn_fork_group(fork)
                return self._pending_crn_specs.popleft()

            self._match_counter += 1
            seed = int(self.rng.integers(10_000, 9_999_999))
            map_name = DEFAULT_MAPS[int(self.rng.integers(0, len(DEFAULT_MAPS)))]
            u = float(self.rng.random())

            if self.phase == "P3":
                # 45% Multi-Seat Self-Play (3 learning seats), 20% PFSP, 20% Frozen M13, 15% CP King ramp
                if u < 0.45:
                    bucket = "multiseat_selfplay"
                    seats, mask = self._random_learning_seats(3, num_civs=6)
                    opp_policy = self.current_policy_id
                    opp_hcap, opp_pct = "HANDICAP_PRINCE", 100
                    turns = 450 if float(self.rng.random()) < 0.25 else 250
                elif u < 0.65:
                    bucket = "pfsp_multiseat"
                    seats, mask = self._random_learning_seats(3, num_civs=6)
                    pfsp_e = self._sample_pfsp_opponent()
                    opp_policy = pfsp_e.policy_id if pfsp_e is not None else self.current_policy_id
                    opp_hcap, opp_pct = "HANDICAP_PRINCE", 100
                    turns = 450 if float(self.rng.random()) < 0.25 else 250
                elif u < 0.85:
                    bucket = "frozen_m13"
                    seats, mask = self._random_learning_seats(1, num_civs=6)
                    opp_policy = self.m13_policy_id
                    opp_hcap, opp_pct = "HANDICAP_PRINCE", 100
                    turns = 450 if float(self.rng.random()) < 0.25 else 250
                else:
                    bucket = "cp_scaled_ramp"
                    seats, mask = self._random_learning_seats(1, num_civs=6)
                    opp_policy = "cp_ai"
                    r = float(self.rng.random())
                    if r < 0.45:
                        opp_hcap, opp_pct = "HANDICAP_KING", 50
                    elif r < 0.90:
                        opp_hcap, opp_pct = "HANDICAP_KING", 100
                    else:
                        opp_hcap, opp_pct = "HANDICAP_EMPEROR", 100
                    turns = 350
            else:
                # P4: 40% Multi-Seat Self-Play/PFSP, 15% M13, 15% CP Prince/King,
                # hard+boss capped at `p4_hard_boss_cap` (0.18 default; optional 0.30 waiver
                # auto-throttled to 0.15 if Fair vs M13 drops > 5pp, floor >= 0.10!)
                eff_hard_cap = self.p4_hard_boss_cap
                if self.fair_vs_m13_drop_pp > 5.0:
                    eff_hard_cap = max(self.fair_health_floor, min(eff_hard_cap, 0.15))
                if u < 0.40:
                    bucket = "multiseat_selfplay"
                    seats, mask = self._random_learning_seats(3, num_civs=6)
                    pfsp_e = self._sample_pfsp_opponent() if float(self.rng.random()) < 0.5 else None
                    opp_policy = pfsp_e.policy_id if pfsp_e is not None else self.current_policy_id
                    opp_hcap, opp_pct = "HANDICAP_PRINCE", 100
                    turns = 450
                elif u < 0.55:
                    bucket = "frozen_m13"
                    seats, mask = self._random_learning_seats(1, num_civs=6)
                    opp_policy = self.m13_policy_id
                    opp_hcap, opp_pct = "HANDICAP_PRINCE", 100
                    turns = 450
                elif u < 0.55 + eff_hard_cap:
                    seats, mask = self._random_learning_seats(1, num_civs=6)
                    opp_policy = "cp_ai"
                    deity_prob = max(self.deity_floor, 0.55 * eff_hard_cap) / max(eff_hard_cap, 1e-6)
                    hr = float(self.rng.random())
                    if hr < deity_prob:
                        bucket = "boss_deity_100"
                        opp_hcap, opp_pct = "HANDICAP_DEITY", 100
                    elif hr < deity_prob + 0.5 * (1.0 - deity_prob):
                        bucket = "hard_immortal"
                        opp_hcap, opp_pct = "HANDICAP_IMMORTAL", 100
                    else:
                        bucket = "hard_emperor"
                        opp_hcap, opp_pct = "HANDICAP_EMPEROR", 100
                    turns = 450
                else:
                    bucket = "cp_prince_king"
                    seats, mask = self._random_learning_seats(1, num_civs=6)
                    opp_policy = "cp_ai"
                    opp_hcap, opp_pct = ("HANDICAP_KING", 100) if float(self.rng.random()) < 0.5 else ("HANDICAP_PRINCE", 100)
                    turns = 450

            return {
                "match_id": f"fc_{self.phase.lower()}_{self._match_counter}",
                "bucket": bucket,
                "phase": self.phase,
                "policy_id": self.current_policy_id,
                "policy_version": self.current_policy_version,
                "policy_sha256": self.current_policy_sha256,
                "opponent_policy_id": opp_policy,
                "players": 6,
                "learning_seats": seats,
                "learning_mask": mask,
                "num_learning_seats": len(seats),
                "handicap": "HANDICAP_PRINCE",  # Strict parity invariant!
                "opponent_handicap": opp_hcap,
                "opponent_handicap_pct": opp_pct,
                "map": map_name,
                "seed": seed,
                "z_seed": seed,
                "turns": turns,
                "truncated_horizon": turns < 450,
                "crn_group_id": -1,
                "crn_eta": 0.0,
                "actor_sees_is_fork_bit": False,
            }

    def next_match_spec_batch(self, n: int = 16) -> List[Dict[str, Any]]:
        return [self.next_match_spec() for _ in range(max(1, int(n)))]


# ---------------------------------------------------------------------------
# 6. Async HTTP Learner Server (`/status`, `/match_spec`, `/submit_episode`, `/policy`)
# ---------------------------------------------------------------------------
class _ThreadedHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class FullControlLearnerHTTPServer:
    """Thread-safe HTTP coordinator connecting `FullControlRLLearner` to remote CPU actors."""

    def __init__(
        self,
        learner: FullControlRLLearner,
        scheduler: FullControlMatchScheduler,
        *,
        host: str = "0.0.0.0",
        port: int = 8765,
        max_queue_size: int = 512,
        policy_dir: Optional[Path] = None,
        saves_dir: Optional[Path] = None,
    ) -> None:
        self.learner = learner
        self.scheduler = scheduler
        self.host = str(host)
        self.port = int(port)
        self.policy_dir = Path(policy_dir) if policy_dir else None
        self.saves_dir = Path(saves_dir) if saves_dir else None
        self.episode_queue: queue.Queue[bytes] = queue.Queue(maxsize=max(8, int(max_queue_size)))
        self.done_event = threading.Event()
        self.episodes_received: int = 0
        self.http_503_count: int = 0
        self._lock = threading.Lock()
        self._server: Optional[_ThreadedHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    def _build_handler(self) -> type[http.server.BaseHTTPRequestHandler]:
        parent = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def _send_json(self, code: int, payload: Any) -> None:
                body = json.dumps(payload).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                parsed = urllib.parse.urlparse(self.path)
                path = parsed.path
                if path == "/status":
                    st = parent.learner.status_dict()
                    st.update(
                        {
                            "episodes_received": parent.episodes_received,
                            "queue_depth": parent.episode_queue.qsize(),
                            "queue_max": parent.episode_queue.maxsize,
                            "http_503_count": parent.http_503_count,
                            "current_rung": DIFFICULTY_LADDER[parent.scheduler.rung_idx][0],
                            "pfsp_pool_size": len(parent.scheduler.pfsp_pool),
                            "policy_id": parent.scheduler.current_policy_id,
                            "policy_version": parent.scheduler.current_policy_version,
                            "done": parent.done_event.is_set(),
                        }
                    )
                    self._send_json(200, st)
                    return

                if parent.done_event.is_set() and path in ("/match_spec", "/match_spec_batch"):
                    self._send_json(410, {"status": "gone"})
                    return

                if path == "/match_spec":
                    self._send_json(200, parent.scheduler.next_match_spec())
                    return

                if path == "/match_spec_batch":
                    qs = urllib.parse.parse_qs(parsed.query)
                    n = int((qs.get("n") or ["16"])[0])
                    n = max(1, min(64, n))
                    self._send_json(200, {"specs": parent.scheduler.next_match_spec_batch(n)})
                    return

                if path.startswith("/policy/fc/"):
                    pid = path[len("/policy/fc/") :].strip("/")
                    if parent.policy_dir is not None:
                        fpath = parent.policy_dir / f"{pid}.cvnn"
                        if not fpath.exists():
                            fpath = parent.policy_dir / f"{pid}.pt"
                        if fpath.exists() and fpath.is_file():
                            data = fpath.read_bytes()
                            sha = hashlib.sha256(data).hexdigest()
                            self.send_response(200)
                            self.send_header("Content-Type", "application/octet-stream")
                            self.send_header("ETag", f'"{sha}"')
                            self.send_header("Content-Length", str(len(data)))
                            self.end_headers()
                            self.wfile.write(data)
                            return
                    self._send_json(404, {"error": f"policy {pid} not found"})
                    return

                if path.startswith("/save_snap/"):
                    rid = path[len("/save_snap/") :].strip("/")
                    if parent.saves_dir is not None:
                        fpath = parent.saves_dir / f"{rid}.civ5snap"
                        if fpath.exists() and fpath.is_file():
                            data = fpath.read_bytes()
                            self.send_response(200)
                            self.send_header("Content-Type", "application/octet-stream")
                            self.send_header("Content-Length", str(len(data)))
                            self.end_headers()
                            self.wfile.write(data)
                            return
                    self._send_json(404, {"error": f"save_snap {rid} not found"})
                    return

                self._send_json(404, {"error": "unknown endpoint"})

            def do_POST(self) -> None:
                parsed = urllib.parse.urlparse(self.path)
                if parsed.path != "/submit_episode":
                    self._send_json(404, {"error": "unknown endpoint"})
                    return
                if parent.done_event.is_set():
                    self._send_json(410, {"status": "gone"})
                    return
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length) if length > 0 else b""
                try:
                    parent.episode_queue.put_nowait(body)
                    with parent._lock:
                        parent.episodes_received += 1
                    self._send_json(200, {"status": "ok", "queue_depth": parent.episode_queue.qsize()})
                except queue.Full:
                    with parent._lock:
                        parent.http_503_count += 1
                    self._send_json(503, {"status": "queue_full"})

        return Handler

    def start(self) -> Tuple[str, int]:
        self._server = _ThreadedHTTPServer((self.host, self.port), self._build_handler())
        bound_host, bound_port = self._server.server_address[:2]
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return str(bound_host), int(bound_port)

    def stop(self) -> None:
        self.done_event.set()
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None


# ---------------------------------------------------------------------------
# 7. Lightweight Actor Fleet Client (`--mode actor`, mirrors `coev_actor_fleet.py`)
# ---------------------------------------------------------------------------
class FullControlActorClient:
    """Actor fleet runner polling `/match_spec_batch`, caching policies, and uploading subsampled games."""

    def __init__(
        self,
        learner_url: str,
        *,
        binary: str = "",
        db_path: str = "",
        shm_dir: str = "/dev/shm/fc_actor",
        workers: int = 1,
        routine_keep_prob: float = 0.20,
        max_routine_micro: int = 256,
    ) -> None:
        self.learner_url = learner_url.rstrip("/")
        self.binary = binary or os.environ.get("CIV5_HEADLESS_BIN", "")
        self.db_path = db_path or os.environ.get("CIV5_DB_PATH", "")
        self.shm_dir = Path(shm_dir)
        self.cache_dir = self.shm_dir / "cache"
        self.workers = max(1, int(workers))
        self.routine_keep_prob = float(routine_keep_prob)
        self.max_routine_micro = int(max_routine_micro)
        self._stop_event = threading.Event()

    def fetch_spec_batch(self, n: int = 16, timeout: float = 15.0) -> Tuple[int, List[Dict[str, Any]]]:
        url = f"{self.learner_url}/match_spec_batch?n={max(1, int(n))}"
        try:
            with urllib.request.urlopen(url, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                specs = data.get("specs", []) if isinstance(data, dict) else []
                return int(resp.status), list(specs)
        except urllib.error.HTTPError as exc:
            return int(exc.code), []
        except Exception:
            return -1, []

    def submit_payload(
        self,
        payload: bytes,
        *,
        timeout: float = 30.0,
        retry_delays: Sequence[float] = (0.25, 1.0, 3.0),
    ) -> int:
        url = f"{self.learner_url}/submit_episode"
        status = -1
        for attempt in range(len(retry_delays) + 1):
            req = urllib.request.Request(
                url,
                data=payload,
                method="POST",
                headers={
                    "Content-Type": "application/octet-stream",
                    "Content-Length": str(len(payload)),
                },
            )
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    resp.read()
                    return int(resp.status)
            except urllib.error.HTTPError as exc:
                status = int(exc.code)
                if status != 503 or attempt >= len(retry_delays):
                    return status
            except Exception:
                return -1
            time.sleep(float(retry_delays[attempt]))
        return status

    def ensure_policy(self, policy_id: str, sha256: str = "", timeout: float = 20.0) -> Optional[Path]:
        if not policy_id or policy_id in ("cp_ai", "off"):
            return None
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        short = sha256[:12] if sha256 else "latest"
        dest = self.cache_dir / f"{policy_id}_{short}.cvnn"
        if dest.exists():
            if not sha256 or hashlib.sha256(dest.read_bytes()).hexdigest() == sha256:
                return dest
        url = f"{self.learner_url}/policy/fc/{policy_id}"
        try:
            with urllib.request.urlopen(url, timeout=timeout) as resp:
                raw = resp.read()
                if sha256 and hashlib.sha256(raw).hexdigest() != sha256:
                    raise ValueError(f"SHA256 mismatch for policy {policy_id}")
                tmp = dest.with_suffix(f".{os.getpid()}.tmp")
                tmp.write_bytes(raw)
                os.replace(tmp, dest)
                return dest
        except Exception:
            return None

    def build_headless_command(self, spec: Mapping[str, Any], gdir: Path) -> Tuple[List[str], Dict[str, str]]:
        """Build sanitized `civ5-headless` CLI command & multi-seat Full-Control env."""
        cmd = [
            self.binary,
            "--db", self.db_path,
            "--text-db", "",
            "--size", str(spec.get("size", "WORLDSIZE_SMALL")),
            "--speed", str(spec.get("speed", "GAMESPEED_STANDARD")),
            "--handicap", "HANDICAP_PRINCE",
            "--turns", str(int(spec.get("turns", 250))),
            "--seed", str(int(spec.get("seed", 1))),
            "--players", str(int(spec.get("players", 6))),
            "--summary", str(gdir / "summary.csv"),
            "--events", str(gdir / "events.csv"),
            "--wars", str(gdir / "wars.csv"),
            "--logs", "",
        ]
        if spec.get("map"):
            cmd += ["--map", str(spec["map"])]
        if spec.get("load_save"):
            cmd += ["--load-save", str(spec["load_save"])]
            if spec.get("reseed", True):
                cmd += ["--reseed"]

        # Sanitize all inherited CIV5_* env vars
        env = {k: v for k, v in os.environ.items() if not k.startswith("CIV5_")}
        env["CIV5_FC_MODE"] = "1"
        env["CIV5_FC_LEARNING_MASK"] = str(int(spec.get("learning_mask", 1)))
        env["CIV5_FC_LOG"] = str(gdir / "traj_fc.bin")
        env["CIV5_OPP_HANDICAP"] = str(spec.get("opponent_handicap", "HANDICAP_PRINCE"))
        env["CIV5_OPP_HANDICAP_PCT"] = str(int(spec.get("opponent_handicap_pct", 100)))
        return cmd, env

    def pack_subsampled_episode(
        self,
        spec: Mapping[str, Any],
        trajectory_arrays: Mapping[str, np.ndarray],
        *,
        action_tags: Optional[Sequence[Optional[str]]] = None,
        unit_hp_frac: Optional[np.ndarray] = None,
    ) -> bytes:
        """Apply importance-preserving micro subsampling on actor and pack compact NPZ payload."""
        sub = subsample_trajectory_micro(
            trajectory_arrays["domain_id"],
            action_tags=action_tags,
            unit_hp_frac=unit_hp_frac,
            routine_keep_prob=self.routine_keep_prob,
            max_routine_micro=self.max_routine_micro,
        )
        keep = sub["keep_indices"]
        packed: Dict[str, Any] = {
            "effective_domain_counts": sub["effective_domain_counts"],
            "importance_weights": sub["importance_weights"],
            "meta_json": np.array([json.dumps(dict(spec))]),
        }
        n_total = int(trajectory_arrays["domain_id"].shape[0])
        for k, arr in trajectory_arrays.items():
            a = np.asarray(arr)
            if a.ndim >= 1 and a.shape[0] == n_total:
                packed[k] = a[keep]
            else:
                packed[k] = a
        bio = io.BytesIO()
        np.savez_compressed(bio, **packed)
        return bio.getvalue()

    def run_forever(self) -> None:
        _log("actor", f"starting actor fleet -> {self.learner_url} (workers={self.workers})")
        while not self._stop_event.is_set():
            status, specs = self.fetch_spec_batch(n=self.workers)
            if status == 410:
                _log("actor", "learner signaled 410 Gone; shutting down cleanly.")
                break
            if status != 200 or not specs:
                time.sleep(1.0)
                continue
            for spec in specs:
                if self._stop_event.is_set():
                    break
                gdir = self.shm_dir / f"ep_{spec.get('match_id', 'x')}_{os.getpid()}"
                try:
                    gdir.mkdir(parents=True, exist_ok=True)
                    pol_path = self.ensure_policy(
                        str(spec.get("policy_id", "")), str(spec.get("policy_sha256", ""))
                    )
                    cmd, env = self.build_headless_command(spec, gdir)
                    if pol_path is not None:
                        env["CIV5_FC_WEIGHTS"] = str(pol_path)
                    if self.binary and os.path.exists(self.binary):
                        subprocess.run(cmd, env=env, timeout=300, check=False)
                    tar_bio = io.BytesIO()
                    with tarfile.open(fileobj=tar_bio, mode="w") as tf:
                        for f in gdir.iterdir():
                            if f.is_file():
                                tf.add(f, arcname=f.name)
                    code = self.submit_payload(tar_bio.getvalue())
                    if code == 410:
                        self._stop_event.set()
                        break
                finally:
                    shutil.rmtree(gdir, ignore_errors=True)


# ---------------------------------------------------------------------------
# 8. CLI Entrypoint (`--mode learner` / `--mode actor`)
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Full-Control CivFormer Async RL Learner & Actor Fleet")
    p.add_argument("--mode", choices=("learner", "actor"), required=True)
    p.add_argument("--arch", default="pure_civformer", help="pure_civformer or deepsets")
    p.add_argument("--phase", choices=("P3", "P4"), default="P3")
    p.add_argument("--device", default="auto")
    p.add_argument("--batch-size", type=int, default=8192)
    p.add_argument("--ppo-epochs", type=int, default=2)
    p.add_argument("--trajs-per-update", type=int, default=128)
    p.add_argument("--warmup-updates", type=int, default=25)
    p.add_argument("--warmup-ev-shape-gate", type=float, default=0.30)
    p.add_argument("--p4-hard-cap", type=float, default=0.18, help="0.18 AGENTS.md default; 0.30 owner waiver")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--work-dir", default="runs/fc_rl")
    p.add_argument("--learner-url", default="http://127.0.0.1:8765")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--binary", default="")
    p.add_argument("--db-path", default="")
    p.add_argument("--shm-dir", default="/dev/shm/fc_actor")
    p.add_argument("--ddp", action="store_true", help="Enable multi-GPU DistributedDataParallel gradient sync")
    p.add_argument("--torch-compile", action="store_true", help="Enable torch.compile (requires CIV5_TORCH_COMPILE=1)")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.mode == "actor":
        client = FullControlActorClient(
            learner_url=args.learner_url,
            binary=args.binary,
            db_path=args.db_path,
            shm_dir=args.shm_dir,
            workers=args.workers,
        )
        signal.signal(signal.SIGTERM, lambda *_: client._stop_event.set())
        signal.signal(signal.SIGINT, lambda *_: client._stop_event.set())
        client.run_forever()
        return 0

    model = load_fc_model(arch=args.arch)
    cfg = FullControlLearnerConfig(
        arch=args.arch,
        phase=args.phase,
        device=args.device,
        batch_size=args.batch_size,
        ppo_epochs=args.ppo_epochs,
        trajs_per_update=args.trajs_per_update,
        warmup_updates=args.warmup_updates,
        warmup_ev_shape_gate=args.warmup_ev_shape_gate,
        work_dir=args.work_dir,
        torch_compile=bool(args.torch_compile),
        ddp=bool(args.ddp),
    )
    learner = FullControlRLLearner(model=model, config=cfg)
    scheduler = FullControlMatchScheduler(phase=args.phase, p4_hard_boss_cap=args.p4_hard_cap)
    server = FullControlLearnerHTTPServer(learner, scheduler, host=args.host, port=args.port)
    host, port = server.start()
    _log("learner", f"listening on http://{host}:{port} (arch={args.arch}, phase={args.phase}, device={learner.device})")

    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    try:
        while not stop.is_set():
            time.sleep(0.5)
    finally:
        server.stop()
    return 0


__all__ = [
    "load_fc_model",
    "partition_actor_critic_params",
    "FullControlModelAdapter",
    "RNadAnchorManager",
    "AlarmTrackerState",
    "evaluate_fc_alarms",
    "DebugMetricsWriter",
    "FullControlLearnerConfig",
    "FullControlRLLearner",
    "DIFFICULTY_LADDER",
    "PFSPPolicyEntry",
    "SaveForkEntry",
    "FullControlMatchScheduler",
    "FullControlLearnerHTTPServer",
    "FullControlActorClient",
    "build_arg_parser",
    "main",
]

if __name__ == "__main__":
    raise SystemExit(main())
