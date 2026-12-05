#!/usr/bin/env python3
"""Production-grade PyTorch DDP trainer for Civ V Neural Policy v2 (Stage 1 BC & Stage 2 PPO).

Supports:
  - `torchrun --standalone --nproc_per_node=N v2/trainer/train_ddp_v2.py ...`
    (auto-selects `nccl` on CUDA, `gloo` on CPU)
  - Direct single-process execution on Apple Silicon `mps`, `cuda`, or `cpu`
  - Stage 1 Behavioral Cloning (`--mode bc`) with decoupled QDAC value-head warm-up
  - Stage 2 Clipped PPO (`--mode ppo`) with:
      * MoDA quality-gated style rewards (`--moda-gate`, hard no-flip guard)
      * Temperature-matched log-probs (`logits / temp`) and `pre_delta_logp_p99` parity check
      * Frozen `old_v_win`, `old_v_shape`, and per-hook globally normalized advantages
        via `dist.all_reduce` across all 7 hooks
      * Critic-only warmup epochs + clipped value loss (`--vf-clip`)
      * Separate optimizer param groups:
          - actor trunk (1x LR)
          - FiLM / beta / civ_emb / cross-candidate attention (2x LR)
          - decoupled QDAC critic (3x LR)
        and separate actor/critic gradient clipping
      * Intra-epoch `approx_kl` early stopping (`--target-kl`)
      * Cosine-annealed shaping weight `alpha(iter)` and BC-anchor KL penalty
      * Full diagnostics written atomically to `{tag}_metrics.json`
      * Atomic rank-0 checkpointing (`.pt` + `.cvnn` v2), SIGTERM preemption save, and League ELO
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import signal
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, Subset
from torch.utils.data.distributed import DistributedSampler

# Allow running directly as a script or via `torchrun`
_SRC_ROOT = Path(__file__).resolve().parents[3]
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from civ_ai.civ5.training.dataset import CivTrajectoryDatasetV2, anneal_alpha
from civ_ai.civ5.models.major_v2 import (
    HOOK_NAMES,
    NUM_HOOKS,
    CivNeuralPolicyNetV2,
    export_cvnn_v2,
    load_cvnn_v2,
)


# ---------------------------------------------------------------------------
# Distributed Setup & Global Stats
# ---------------------------------------------------------------------------
def setup_distributed(device_arg: str = "auto") -> Tuple[bool, int, int, int, torch.device]:
    """Initialize process group if launched via torchrun; return (is_ddp, rank, local_rank, world_size, device)."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_ddp = world_size > 1

    if is_ddp:
        use_cuda = (device_arg in ("auto", "cuda")) and torch.cuda.is_available()
        backend = "nccl" if use_cuda else "gloo"
        if backend == "gloo" and sys.platform == "darwin":
            os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0")
        dist.init_process_group(backend=backend)
        if use_cuda:
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
        else:
            device = torch.device("cpu")
    else:
        if device_arg == "cuda" or (device_arg == "auto" and torch.cuda.is_available()):
            device = torch.device("cuda:0")
        elif device_arg == "mps" or (device_arg == "auto" and torch.backends.mps.is_available()):
            device = torch.device("mps")
        else:
            device = torch.device("cpu")

    return is_ddp, rank, local_rank, world_size, device


def cleanup_distributed(is_ddp: bool) -> None:
    if is_ddp and dist.is_initialized():
        dist.destroy_process_group()


def reduce_mean(val: float, device: torch.device, is_ddp: bool) -> float:
    if not (is_ddp and dist.is_initialized()):
        return float(val)
    stat_dtype = torch.float32 if device.type == "mps" else torch.float64
    t = torch.tensor([val], device=device, dtype=stat_dtype)
    dist.all_reduce(t, op=dist.ReduceOp.AVG)
    return float(t.item())


def reduce_max_int(val: int, device: torch.device, is_ddp: bool) -> int:
    if not (is_ddp and dist.is_initialized()):
        return int(val)
    t = torch.tensor([int(val)], device=device, dtype=torch.int32)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return int(t.item())


def reduce_sum_int(val: int, device: torch.device, is_ddp: bool) -> int:
    if not (is_ddp and dist.is_initialized()):
        return int(val)
    t = torch.tensor([int(val)], device=device, dtype=torch.int64)
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return int(t.item())


def reduce_max_float(val: float, device: torch.device, is_ddp: bool) -> float:
    if not (is_ddp and dist.is_initialized()):
        return float(val)
    stat_dtype = torch.float32 if device.type == "mps" else torch.float64
    t = torch.tensor([float(val)], device=device, dtype=stat_dtype)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return float(t.item())


def _safe_quantile(t: torch.Tensor, q: float) -> float:
    n = int(t.numel())
    if n == 0:
        return 0.0
    x = t.float()
    if n > 8_000_000:
        step = max(1, n // 4_000_000)
        x = x[::step]
    return float(torch.quantile(x, q).item())


def _explained_variance_sharded(
    y_pred: torch.Tensor,
    y_true: torch.Tensor,
    device: torch.device,
    is_ddp: bool,
) -> float:
    """Compute exact global 1 - Var(y_true - y_pred) / (Var(y_true) + 1e-8) across sharded ranks."""
    stat_dtype = torch.float32 if device.type == "mps" else torch.float64
    yt = y_true.to(device=device, dtype=stat_dtype)
    yp = y_pred.to(device=device, dtype=stat_dtype)
    err = yt - yp
    stats = torch.tensor(
        [
            float(yt.numel()),
            float(yt.sum().item()),
            float((yt * yt).sum().item()),
            float(err.sum().item()),
            float((err * err).sum().item()),
        ],
        device=device,
        dtype=stat_dtype,
    )
    if is_ddp and dist.is_initialized():
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
    cnt = float(stats[0].item())
    if cnt <= 0.0:
        return 0.0
    mean_y = float(stats[1].item()) / cnt
    var_y = max(float(stats[2].item()) / cnt - mean_y * mean_y, 0.0)
    if var_y < 1e-8:
        return 0.0
    mean_e = float(stats[3].item()) / cnt
    var_e = max(float(stats[4].item()) / cnt - mean_e * mean_e, 0.0)
    return float(1.0 - var_e / (var_y + 1e-8))


def _discover_game_dirs(root_dir: str, max_games: Optional[int] = None) -> list[Path]:
    """Deterministically discover all v2 rollout subdirectories under `root_dir`."""
    root = Path(root_dir)
    found = set()
    for pat in ("traj_v2.cvtraj", "traj.cvtraj"):
        for p in root.rglob(pat):
            if (p.parent / "summary.csv").exists():
                found.add(p.parent)
    dirs = sorted(found)
    if max_games is not None:
        dirs = dirs[:max_games]
    return dirs


_GPU_TENSOR_ATTRS = (
    "hook_id",
    "civ_id",
    "chosen_idx",
    "temp",
    "old_log_prob",
    "z",
    "m",
    "s",
    "base_scores",
    "cands",
    "cand_mask",
    "r_win",
    "r_shape",
)


def explained_variance(y_pred: torch.Tensor, y_true: torch.Tensor) -> float:
    """Compute 1 - Var(y_true - y_pred) / (Var(y_true) + 1e-8)."""
    yt = y_true.float()
    yp = y_pred.float()
    var_y = float(torch.var(yt, unbiased=False).item())
    if var_y < 1e-8:
        return 0.0
    var_err = float(torch.var(yt - yp, unbiased=False).item())
    return float(1.0 - var_err / (var_y + 1e-8))


# ---------------------------------------------------------------------------
# League ELO Tracker
# ---------------------------------------------------------------------------
class LeagueEloTracker:
    """Persists ELO ratings across policy snapshots and baseline bots."""

    def __init__(self, path: Path, k_factor: float = 24.0) -> None:
        self.path = Path(path)
        self.k_factor = float(k_factor)
        self.ratings: Dict[str, float] = {"r3-base": 1500.0}
        if self.path.exists():
            try:
                self.ratings.update(json.loads(self.path.read_text(encoding="utf-8")))
            except Exception:
                pass

    def get(self, name: str) -> float:
        return self.ratings.setdefault(name, 1500.0)

    def record_match(self, player_a: str, player_b: str, score_a: float) -> Tuple[float, float]:
        ra = self.get(player_a)
        rb = self.get(player_b)
        ea = 1.0 / (1.0 + 10.0 ** ((rb - ra) / 400.0))
        eb = 1.0 - ea
        self.ratings[player_a] = round(ra + self.k_factor * (score_a - ea), 2)
        self.ratings[player_b] = round(rb + self.k_factor * ((1.0 - score_a) - eb), 2)
        self.save()
        return self.ratings[player_a], self.ratings[player_b]

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(self.ratings, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp, self.path)


# ---------------------------------------------------------------------------
# Atomic Checkpointing & Weight Loading
# ---------------------------------------------------------------------------
def save_checkpoint_atomic_v2(
    out_dir: Path,
    tag: str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[torch.optim.lr_scheduler.LRScheduler],
    epoch: int,
    step: int,
    metrics: Dict[str, Any],
    args_dict: Dict,
) -> Tuple[Path, Path]:
    """Atomically save full PyTorch checkpoint (.pt) and C++ v2 inference weights (.cvnn)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_model = model.module if hasattr(model, "module") else model

    ckpt_path = out_dir / f"{tag}.pt"
    tmp_ckpt = ckpt_path.with_suffix(f".pt.{os.getpid()}.tmp")
    payload = {
        "version": 2,
        "model": raw_model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "epoch": epoch,
        "step": step,
        "metrics": metrics,
        "args": args_dict,
    }
    torch.save(payload, tmp_ckpt)
    os.replace(tmp_ckpt, ckpt_path)

    cvnn_path = out_dir / f"{tag}.cvnn"
    export_cvnn_v2(raw_model, cvnn_path)
    return ckpt_path, cvnn_path


def load_weights_into_v2(model: CivNeuralPolicyNetV2, path: str, device: torch.device) -> None:
    """Load either a v2 `.cvnn` binary file or a `.pt` checkpoint into `model`."""
    p = Path(path)
    if p.suffix == ".cvnn":
        load_cvnn_v2(model, p)
        model.to(device)
    else:
        ckpt = torch.load(p, map_location=device, weights_only=False)
        state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        cur_sd = model.state_dict()
        filtered = {
            k: v for k, v in state.items() if k in cur_sd and cur_sd[k].shape == v.shape
        }
        model.load_state_dict(filtered, strict=False)


# ---------------------------------------------------------------------------
# Masked Categorical Distribution Helpers
# ---------------------------------------------------------------------------
def masked_log_probs_and_entropy(
    logits: torch.Tensor, cand_mask: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute masked log_softmax, probs, and entropy [B] in float32 for AMP stability."""
    masked = logits.float().masked_fill(~cand_mask, -1e9)
    log_p = F.log_softmax(masked, dim=-1)
    p = torch.exp(log_p) * cand_mask.float()
    ent = -(p * log_p.masked_fill(~cand_mask, 0.0)).sum(dim=-1)
    return log_p, p, ent


def masked_kl_div(
    log_p: torch.Tensor,
    p: torch.Tensor,
    anchor_log_p: torch.Tensor,
    cand_mask: torch.Tensor,
) -> torch.Tensor:
    """Compute KL(p || p_anchor) per sample [B] over valid candidates."""
    diff = (log_p - anchor_log_p).masked_fill(~cand_mask, 0.0)
    return (p * diff).sum(dim=-1)


# ---------------------------------------------------------------------------
# Dataset Wrapper & Pre/Post Diagnostic Passes
# ---------------------------------------------------------------------------
class _PPODatasetViewV2(Dataset):
    """Lightweight view attaching frozen precomputed (old_v_win, old_v_shape, adv) to a v2 dataset."""

    def __init__(
        self,
        base: CivTrajectoryDatasetV2,
        old_v_win: Optional[torch.Tensor] = None,
        old_v_shape: Optional[torch.Tensor] = None,
        adv: Optional[torch.Tensor] = None,
    ) -> None:
        self.base = base
        n = len(base)
        self.old_v_win = old_v_win if old_v_win is not None else torch.zeros(n, dtype=torch.float32)
        self.old_v_shape = old_v_shape if old_v_shape is not None else torch.zeros(n, dtype=torch.float32)
        self.adv = adv if adv is not None else torch.zeros(n, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = self.base[idx]
        item["old_v_win"] = self.old_v_win[idx]
        item["old_v_shape"] = self.old_v_shape[idx]
        item["adv"] = self.adv[idx]
        return item


@torch.no_grad()
def evaluate_dataset_pass_v2(
    raw_model: CivNeuralPolicyNetV2,
    dataset: CivTrajectoryDatasetV2,
    mode: str,
    device: torch.device,
    batch_size: int,
    is_ddp: bool,
    rank: int,
    world_size: int,
    is_sharded: bool = False,
) -> Dict[str, Any]:
    """Run a fast sharded no-grad pass to compute value predictions, EV, parity, and per-hook stats."""
    raw_model.eval()
    n = len(dataset)
    eval_bs = max(batch_size * 4, 1024)
    on_dev = dataset.hook_id.device == device

    stat_dtype = torch.float32 if device.type == "mps" else torch.float64
    n_hooks = int(getattr(raw_model, "num_hooks", NUM_HOOKS))
    hook_stats = torch.zeros((n_hooks, 6), dtype=stat_dtype, device=device)

    if is_sharded:
        v_win_all = torch.empty(n, dtype=torch.float32, device=device)
        v_shape_all = torch.empty(n, dtype=torch.float32, device=device)
        new_lp_all = torch.empty(n, dtype=torch.float32, device=device)
        for start in range(0, n, eval_bs):
            end = min(start + eval_bs, n)
            hook_id = dataset.hook_id[start:end] if on_dev else dataset.hook_id[start:end].to(device)
            civ_id = dataset.civ_id[start:end] if on_dev else dataset.civ_id[start:end].to(device)
            z = dataset.z[start:end] if on_dev else dataset.z[start:end].to(device)
            m = dataset.m[start:end] if on_dev else dataset.m[start:end].to(device)
            s = dataset.s[start:end] if on_dev else dataset.s[start:end].to(device)
            base_scores = dataset.base_scores[start:end] if on_dev else dataset.base_scores[start:end].to(device)
            cands = dataset.cands[start:end] if on_dev else dataset.cands[start:end].to(device)
            cand_mask = dataset.cand_mask[start:end] if on_dev else dataset.cand_mask[start:end].to(device)
            chosen_idx = dataset.chosen_idx[start:end] if on_dev else dataset.chosen_idx[start:end].to(device)
            temp = (dataset.temp[start:end] if on_dev else dataset.temp[start:end].to(device)).clamp(min=1e-4)

            logits, v_win, v_shape = raw_model(hook_id, civ_id, z, m, s, base_scores, cands, cand_mask)
            scaled_logits = logits / temp.unsqueeze(-1) if mode == "ppo" else logits
            log_p, probs, ent = masked_log_probs_and_entropy(scaled_logits, cand_mask)
            new_lp = log_p.gather(1, chosen_idx.unsqueeze(1)).squeeze(1)

            v_win_all[start:end] = v_win.float()
            v_shape_all[start:end] = v_shape.float()
            new_lp_all[start:end] = new_lp.float()

            num_cands = cand_mask.sum(dim=-1)
            multi = num_cands > 1
            if multi.any():
                num_cands_f = num_cands.float().clamp(min=2.0)
                norm_ent = ent / torch.log(num_cands_f)
                masked_base = base_scores.masked_fill(~cand_mask, -1e9)
                base_argmax = masked_base.argmax(dim=-1)
                pol_argmax = logits.argmax(dim=-1)
                greedy_ov = (pol_argmax != base_argmax).float()
                p_base_top = probs.gather(1, base_argmax.unsqueeze(1)).squeeze(1)
                sampled_ov = (1.0 - p_base_top).clamp(0.0, 1.0)

                max_base = masked_base.max(dim=-1, keepdim=True).values
                base_centered = (base_scores - max_base).masked_fill(~cand_mask, 0.0)
                abs_res = (logits.masked_fill(~cand_mask, 0.0) - base_centered).abs() * cand_mask.float()
                mean_abs_res = abs_res.sum(dim=-1) / num_cands.float().clamp(min=1.0)

                for h in range(n_hooks):
                    m_h = multi & (hook_id == h)
                    if m_h.any():
                        hook_stats[h, 0] += float(m_h.sum().item())
                        hook_stats[h, 1] += ent[m_h].to(stat_dtype).sum()
                        hook_stats[h, 2] += norm_ent[m_h].to(stat_dtype).sum()
                        hook_stats[h, 3] += greedy_ov[m_h].to(stat_dtype).sum()
                        hook_stats[h, 4] += sampled_ov[m_h].to(stat_dtype).sum()
                        hook_stats[h, 5] += mean_abs_res[m_h].to(stat_dtype).sum()

        if is_ddp and dist.is_initialized():
            dist.all_reduce(hook_stats, op=dist.ReduceOp.SUM)

        ev_win = _explained_variance_sharded(v_win_all, dataset.r_win, device, is_ddp)
        ev_shape = _explained_variance_sharded(v_shape_all, dataset.r_shape, device, is_ddp)
        old_lp_dev = dataset.old_log_prob if on_dev else dataset.old_log_prob.to(device)
        delta_lp = (new_lp_all - old_lp_dev.float()).abs()
        delta_lp_p99 = reduce_max_float(_safe_quantile(delta_lp, 0.99), device, is_ddp)
        v_win_out = v_win_all if on_dev else v_win_all.cpu()
        v_shape_out = v_shape_all if on_dev else v_shape_all.cpu()
        new_lp_out = new_lp_all if on_dev else new_lp_all.cpu()
        hs_cpu = hook_stats.cpu()
    else:
        v_win_all = torch.zeros(n, dtype=torch.float32, device=device)
        v_shape_all = torch.zeros(n, dtype=torch.float32, device=device)
        new_lp_all = torch.zeros(n, dtype=torch.float32, device=device)

        idx_device = device if on_dev else torch.device("cpu")
        indices = torch.arange(rank, n, world_size, dtype=torch.long, device=idx_device)
        for start in range(0, indices.numel(), eval_bs):
            idx = indices[start : start + eval_bs]
            hook_id = dataset.hook_id[idx] if on_dev else dataset.hook_id[idx].to(device)
            civ_id = dataset.civ_id[idx] if on_dev else dataset.civ_id[idx].to(device)
            z = dataset.z[idx] if on_dev else dataset.z[idx].to(device)
            m = dataset.m[idx] if on_dev else dataset.m[idx].to(device)
            s = dataset.s[idx] if on_dev else dataset.s[idx].to(device)
            base_scores = dataset.base_scores[idx] if on_dev else dataset.base_scores[idx].to(device)
            cands = dataset.cands[idx] if on_dev else dataset.cands[idx].to(device)
            cand_mask = dataset.cand_mask[idx] if on_dev else dataset.cand_mask[idx].to(device)
            chosen_idx = dataset.chosen_idx[idx] if on_dev else dataset.chosen_idx[idx].to(device)
            temp = (dataset.temp[idx] if on_dev else dataset.temp[idx].to(device)).clamp(min=1e-4)

            logits, v_win, v_shape = raw_model(hook_id, civ_id, z, m, s, base_scores, cands, cand_mask)
            scaled_logits = logits / temp.unsqueeze(-1) if mode == "ppo" else logits
            log_p, probs, ent = masked_log_probs_and_entropy(scaled_logits, cand_mask)
            new_lp = log_p.gather(1, chosen_idx.unsqueeze(1)).squeeze(1)

            idx_dev = idx if on_dev else idx.to(device)
            v_win_all[idx_dev] = v_win.float()
            v_shape_all[idx_dev] = v_shape.float()
            new_lp_all[idx_dev] = new_lp.float()

            num_cands = cand_mask.sum(dim=-1)
            multi = num_cands > 1
            if multi.any():
                num_cands_f = num_cands.float().clamp(min=2.0)
                norm_ent = ent / torch.log(num_cands_f)
                masked_base = base_scores.masked_fill(~cand_mask, -1e9)
                base_argmax = masked_base.argmax(dim=-1)
                pol_argmax = logits.argmax(dim=-1)
                greedy_ov = (pol_argmax != base_argmax).float()
                p_base_top = probs.gather(1, base_argmax.unsqueeze(1)).squeeze(1)
                sampled_ov = (1.0 - p_base_top).clamp(0.0, 1.0)

                max_base = masked_base.max(dim=-1, keepdim=True).values
                base_centered = (base_scores - max_base).masked_fill(~cand_mask, 0.0)
                abs_res = (logits.masked_fill(~cand_mask, 0.0) - base_centered).abs() * cand_mask.float()
                mean_abs_res = abs_res.sum(dim=-1) / num_cands.float().clamp(min=1.0)

                for h in range(n_hooks):
                    m_h = multi & (hook_id == h)
                    if m_h.any():
                        hook_stats[h, 0] += float(m_h.sum().item())
                        hook_stats[h, 1] += ent[m_h].to(stat_dtype).sum()
                        hook_stats[h, 2] += norm_ent[m_h].to(stat_dtype).sum()
                        hook_stats[h, 3] += greedy_ov[m_h].to(stat_dtype).sum()
                        hook_stats[h, 4] += sampled_ov[m_h].to(stat_dtype).sum()
                        hook_stats[h, 5] += mean_abs_res[m_h].to(stat_dtype).sum()

        if is_ddp and dist.is_initialized():
            dist.all_reduce(v_win_all, op=dist.ReduceOp.SUM)
            dist.all_reduce(v_shape_all, op=dist.ReduceOp.SUM)
            dist.all_reduce(new_lp_all, op=dist.ReduceOp.SUM)
            dist.all_reduce(hook_stats, op=dist.ReduceOp.SUM)

        v_win_out = v_win_all.cpu()
        v_shape_out = v_shape_all.cpu()
        new_lp_out = new_lp_all.cpu()
        hs_cpu = hook_stats.cpu()

        ev_win = explained_variance(v_win_out, dataset.r_win.cpu())
        ev_shape = explained_variance(v_shape_out, dataset.r_shape.cpu())
        delta_lp = (new_lp_out - dataset.old_log_prob.cpu().float()).abs()
        delta_lp_p99 = _safe_quantile(delta_lp, 0.99) if n > 0 else 0.0

    entropy_per_hook: Dict[str, float] = {}
    norm_entropy_per_hook: Dict[str, float] = {}
    override_rate_per_hook: Dict[str, float] = {}
    sampled_override_rate_per_hook: Dict[str, float] = {}
    mean_abs_residual_per_hook: Dict[str, float] = {}
    beta_per_hook: Dict[str, float] = {}

    beta_vals = raw_model.beta.detach().cpu().tolist()
    hook_names_all = tuple(HOOK_NAMES) + ("PEACE_TREATY",)
    for h in range(n_hooks):
        name = hook_names_all[h] if h < len(hook_names_all) else f"H{h}"
        cnt = float(hs_cpu[h, 0].item())
        beta_per_hook[name] = round(float(beta_vals[h]), 5)
        if cnt > 0:
            entropy_per_hook[name] = round(float(hs_cpu[h, 1].item() / cnt), 5)
            norm_entropy_per_hook[name] = round(float(hs_cpu[h, 2].item() / cnt), 5)
            override_rate_per_hook[name] = round(float(hs_cpu[h, 3].item() / cnt), 5)
            sampled_override_rate_per_hook[name] = round(float(hs_cpu[h, 4].item() / cnt), 5)
            mean_abs_residual_per_hook[name] = round(float(hs_cpu[h, 5].item() / cnt), 5)
        else:
            entropy_per_hook[name] = 0.0
            norm_entropy_per_hook[name] = 0.0
            override_rate_per_hook[name] = 0.0
            sampled_override_rate_per_hook[name] = 0.0
            mean_abs_residual_per_hook[name] = 0.0

    return {
        "v_win": v_win_out,
        "v_shape": v_shape_out,
        "new_lp": new_lp_out,
        "ev_v_win": round(ev_win, 5),
        "ev_v_shape": round(ev_shape, 5),
        "delta_logp_p99": round(delta_lp_p99, 6),
        "gamma_attn": round(float(raw_model.cand_attn.gamma_attn.detach().cpu().item()), 6),
        "entropy_per_hook": entropy_per_hook,
        "norm_entropy_per_hook": norm_entropy_per_hook,
        "override_rate_per_hook": override_rate_per_hook,
        "sampled_override_rate_per_hook": sampled_override_rate_per_hook,
        "mean_abs_residual_per_hook": mean_abs_residual_per_hook,
        "beta_per_hook": beta_per_hook,
    }


def anneal_moda_quantile(
    iteration: int,
    total_iterations: int,
    start: float = 0.40,
    end: float = 0.50,
) -> float:
    """Linearly anneal MoDA win-return quantile threshold tau across PPO iterations."""
    if total_iterations <= 1:
        return float(start)
    frac = min(1.0, max(0.0, float(iteration) / float(total_iterations - 1)))
    return float(start + frac * (end - start))


def _standardize_per_hook(
    vals: torch.Tensor,
    hook_id: torch.Tensor,
    indices: Optional[torch.Tensor],
    device: torch.device,
    is_ddp: bool,
    num_hooks: int = NUM_HOOKS,
) -> torch.Tensor:
    """Standardize a 1D tensor separately per hook across all hooks via dist.all_reduce."""
    stat_dtype = torch.float32 if device.type == "mps" else torch.float64
    n_hooks = max(int(num_hooks), int(hook_id.max().item()) + 1 if hook_id.numel() > 0 else int(num_hooks))
    hook_moments = torch.zeros((n_hooks, 3), dtype=stat_dtype, device=device)

    if indices is None:
        shard_hooks = hook_id
        shard_vals = vals
    else:
        shard_hooks = hook_id[indices]
        shard_vals = vals[indices]

    for h in range(n_hooks):
        m_h = shard_hooks == h
        if m_h.any():
            v_h = shard_vals[m_h].to(device=device, dtype=stat_dtype)
            hook_moments[h, 0] = float(v_h.numel())
            hook_moments[h, 1] = v_h.sum()
            hook_moments[h, 2] = (v_h * v_h).sum()

    if is_ddp and dist.is_initialized():
        dist.all_reduce(hook_moments, op=dist.ReduceOp.SUM)

    hm_cpu = hook_moments.cpu()
    out = torch.zeros_like(vals)
    for h in range(n_hooks):
        cnt = float(hm_cpu[h, 0].item())
        if cnt <= 0.0:
            continue
        mean_h = float(hm_cpu[h, 1].item()) / cnt
        var_h = max(float(hm_cpu[h, 2].item()) / cnt - mean_h * mean_h, 0.0)
        std_h = math.sqrt(var_h) + 1e-8
        m_all = hook_id == h
        out[m_all] = (vals[m_all] - mean_h) / std_h
    return out


@torch.no_grad()
def compute_frozen_ppo_targets_v2(
    raw_model: CivNeuralPolicyNetV2,
    dataset: CivTrajectoryDatasetV2,
    alpha: float,
    device: torch.device,
    batch_size: int,
    is_ddp: bool,
    rank: int,
    world_size: int,
    moda_gate: bool = True,
    moda_quantile: float = 0.45,
    is_sharded: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, float]]:
    """Precompute frozen (old_v_win, old_v_shape) and per-hook MoDA-gated normalized advantages."""
    raw_model.eval()
    n = len(dataset)
    eval_bs = max(batch_size * 4, 1024)
    on_dev = dataset.hook_id.device == device
    stat_dtype = torch.float32 if device.type == "mps" else torch.float64

    if is_sharded:
        old_v_win = torch.empty(n, dtype=torch.float32, device=device)
        old_v_shape = torch.empty(n, dtype=torch.float32, device=device)
        for start in range(0, n, eval_bs):
            end = min(start + eval_bs, n)
            hook_id = dataset.hook_id[start:end] if on_dev else dataset.hook_id[start:end].to(device)
            civ_id = dataset.civ_id[start:end] if on_dev else dataset.civ_id[start:end].to(device)
            z = dataset.z[start:end] if on_dev else dataset.z[start:end].to(device)
            m = dataset.m[start:end] if on_dev else dataset.m[start:end].to(device)
            s = dataset.s[start:end] if on_dev else dataset.s[start:end].to(device)
            e_civ = raw_model.lookup_civ_emb(civ_id).detach()
            v_win, v_shape = raw_model.value_head(s, m, z, e_civ, hook_id)
            old_v_win[start:end] = v_win.float()
            old_v_shape[start:end] = v_shape.float()

        r_win_f = (dataset.r_win if on_dev else dataset.r_win.to(device)).float()
        r_shape_f = (dataset.r_shape if on_dev else dataset.r_shape.to(device)).float()
        hook_id_work = dataset.hook_id if on_dev else dataset.hook_id.to(device)
        adv_win_raw = r_win_f - old_v_win
        adv_shp_raw = r_shape_f - old_v_shape

        adv_win_n = _standardize_per_hook(adv_win_raw, hook_id_work, None, device, is_ddp)
        adv_shp_n = _standardize_per_hook(adv_shp_raw, hook_id_work, None, device, is_ddp)

        q = min(max(float(moda_quantile), 0.0), 1.0)
        if moda_gate:
            tau_local = _safe_quantile(r_win_f, q)
            rw_stats = torch.tensor(
                [
                    float(n),
                    float(r_win_f.to(stat_dtype).sum().item()),
                    float((r_win_f.to(stat_dtype) ** 2).sum().item()),
                    float(tau_local * n),
                ],
                device=device,
                dtype=stat_dtype,
            )
            if is_ddp and dist.is_initialized():
                dist.all_reduce(rw_stats, op=dist.ReduceOp.SUM)
            tot_n = float(rw_stats[0].item())
            if tot_n > 0.0:
                mean_rw = float(rw_stats[1].item()) / tot_n
                var_rw = max(float(rw_stats[2].item()) / tot_n - mean_rw * mean_rw, 0.0)
                r_win_std = math.sqrt(var_rw)
                tau = float(rw_stats[3].item()) / tot_n
            else:
                r_win_std = 0.0
                tau = 0.0

            kappa = max(0.25 * r_win_std, 0.05)
            gate = torch.sigmoid((r_win_f - tau) / kappa)

            gated_shp = torch.where(
                adv_shp_n >= 0.0,
                gate * adv_shp_n,
                torch.clamp(gate, min=0.25) * adv_shp_n,
            )

            adv_combined_raw = adv_win_n + float(alpha) * gated_shp
            adv_std = _standardize_per_hook(adv_combined_raw, hook_id_work, None, device, is_ddp)
            neg_win_mask = adv_win_n < -0.25
            flip_prevented = neg_win_mask & (adv_std > -0.05)
            adv_norm = torch.where(
                neg_win_mask,
                torch.clamp(adv_std, max=-0.05),
                adv_std,
            )

            m_stats = torch.tensor(
                [
                    float(n),
                    float(gate.to(stat_dtype).sum().item()),
                    float(flip_prevented.to(stat_dtype).sum().item()),
                ],
                device=device,
                dtype=stat_dtype,
            )
            if is_ddp and dist.is_initialized():
                dist.all_reduce(m_stats, op=dist.ReduceOp.SUM)
            m_tot = max(float(m_stats[0].item()), 1.0)
            moda_stats = {
                "moda_gate_mean": round(float(m_stats[1].item()) / m_tot, 5),
                "moda_flip_prevented_frac": round(float(m_stats[2].item()) / m_tot, 5),
                "moda_quantile": round(q, 4),
                "moda_tau": round(tau, 5),
                "moda_kappa": round(kappa, 5),
            }
        else:
            adv_combined = adv_win_n + float(alpha) * adv_shp_n
            adv_norm = _standardize_per_hook(adv_combined, hook_id_work, None, device, is_ddp)
            moda_stats = {
                "moda_gate_mean": 1.0,
                "moda_flip_prevented_frac": 0.0,
                "moda_quantile": round(q, 4),
            }

        if on_dev:
            return old_v_win, old_v_shape, adv_norm, moda_stats
        return old_v_win.cpu(), old_v_shape.cpu(), adv_norm.cpu(), moda_stats

    old_v_win = torch.zeros(n, dtype=torch.float32, device=device)
    old_v_shape = torch.zeros(n, dtype=torch.float32, device=device)

    idx_device = device if on_dev else torch.device("cpu")
    indices = torch.arange(rank, n, world_size, dtype=torch.long, device=idx_device)
    for start in range(0, indices.numel(), eval_bs):
        idx = indices[start : start + eval_bs]
        hook_id = dataset.hook_id[idx] if on_dev else dataset.hook_id[idx].to(device)
        civ_id = dataset.civ_id[idx] if on_dev else dataset.civ_id[idx].to(device)
        z = dataset.z[idx] if on_dev else dataset.z[idx].to(device)
        m = dataset.m[idx] if on_dev else dataset.m[idx].to(device)
        s = dataset.s[idx] if on_dev else dataset.s[idx].to(device)
        e_civ = raw_model.lookup_civ_emb(civ_id).detach()
        v_win, v_shape = raw_model.value_head(s, m, z, e_civ, hook_id)
        idx_dev = idx if on_dev else idx.to(device)
        old_v_win[idx_dev] = v_win.float()
        old_v_shape[idx_dev] = v_shape.float()

    if is_ddp and dist.is_initialized():
        dist.all_reduce(old_v_win, op=dist.ReduceOp.SUM)
        dist.all_reduce(old_v_shape, op=dist.ReduceOp.SUM)

    old_v_win_w = old_v_win if on_dev else old_v_win.cpu()
    old_v_shape_w = old_v_shape if on_dev else old_v_shape.cpu()

    r_win_f = dataset.r_win.float()
    r_shape_f = dataset.r_shape.float()
    adv_win_raw = r_win_f - old_v_win_w
    adv_shp_raw = r_shape_f - old_v_shape_w

    adv_win_n = _standardize_per_hook(adv_win_raw, dataset.hook_id, indices, device, is_ddp)
    adv_shp_n = _standardize_per_hook(adv_shp_raw, dataset.hook_id, indices, device, is_ddp)

    q = min(max(float(moda_quantile), 0.0), 1.0)
    if moda_gate:
        tau = _safe_quantile(r_win_f, q)
        r_win_std = float(torch.std(r_win_f, unbiased=False).item()) if n > 1 else 0.0
        kappa = max(0.25 * r_win_std, 0.05)
        gate = torch.sigmoid((r_win_f - tau) / kappa)

        gated_shp = torch.where(
            adv_shp_n >= 0.0,
            gate * adv_shp_n,
            torch.clamp(gate, min=0.25) * adv_shp_n,
        )

        # Hard no-flip guard applied AFTER per-hook standardization so re-centering cannot flip losing actions positive
        adv_combined_raw = adv_win_n + float(alpha) * gated_shp
        adv_std = _standardize_per_hook(adv_combined_raw, dataset.hook_id, indices, device, is_ddp)
        neg_win_mask = adv_win_n < -0.25
        flip_prevented = neg_win_mask & (adv_std > -0.05)
        adv_norm = torch.where(
            neg_win_mask,
            torch.clamp(adv_std, max=-0.05),
            adv_std,
        )

        moda_stats = {
            "moda_gate_mean": round(float(gate.mean().item()) if n > 0 else 0.0, 5),
            "moda_flip_prevented_frac": round(
                float(flip_prevented.float().mean().item()) if n > 0 else 0.0, 5
            ),
            "moda_quantile": round(q, 4),
            "moda_tau": round(tau, 5),
            "moda_kappa": round(kappa, 5),
        }
    else:
        adv_combined = adv_win_n + float(alpha) * adv_shp_n
        adv_norm = _standardize_per_hook(adv_combined, dataset.hook_id, indices, device, is_ddp)
        moda_stats = {
            "moda_gate_mean": 1.0,
            "moda_flip_prevented_frac": 0.0,
            "moda_quantile": round(q, 4),
        }

    return old_v_win_w, old_v_shape_w, adv_norm, moda_stats


# ---------------------------------------------------------------------------
# Training Loop
# ---------------------------------------------------------------------------
def parse_args(argv: Optional[list] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Civ V Neural Policy v2 DDP Trainer (BC & PPO)")
    ap.add_argument("--mode", choices=["bc", "ppo"], required=True)
    ap.add_argument("--data-dir", required=True, help="Root directory containing v2 game rollout folders")
    ap.add_argument("--out-dir", required=True, help="Output directory for checkpoints, .cvnn, metrics")
    ap.add_argument("--init-weights", default=None, help="Optional v2 .pt or .cvnn to initialize policy")
    ap.add_argument("--bc-anchor", default=None, help="Optional frozen BC anchor (.pt or .cvnn) for PPO KL")
    ap.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    ap.add_argument("--amp", action="store_true", help="Enable BF16/FP16 autocast where supported")

    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=None, help="Actor LR (default: 1.2e-3 in PPO, 3e-4 in BC)")
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--max-grad-norm", type=float, default=0.5, help="Actor grad clip norm")
    ap.add_argument("--max-critic-grad-norm", type=float, default=1.0, help="Critic grad clip norm")
    ap.add_argument("--gamma", type=float, default=0.995)
    ap.add_argument("--init-beta", type=float, default=1.0)

    # PPO & MoDA reward shaping hyperparameters (exp2/exp4 defaults)
    ap.add_argument("--clip-eps", type=float, default=0.2)
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--vf-clip", type=float, default=0.2, help="PPO value loss clipping range (0 disables)")
    ap.add_argument("--ent-coef", type=float, default=0.003)
    ap.add_argument("--kl-coef", type=float, default=0.003)
    ap.add_argument("--target-kl", type=float, default=0.03, help="Stop PPO early if approx_kl > 1.5*target_kl")
    ap.add_argument(
        "--critic-warmup-epochs",
        type=int,
        default=None,
        help="Critic-only warmup epochs before PPO (default: 2 on iter 0 else 1; 0 in BC)",
    )
    ap.add_argument("--iteration", type=int, default=0, help="Current RL iteration (for alpha annealing)")
    ap.add_argument("--total-iterations", type=int, default=10, help="Total RL iterations")
    ap.add_argument("--alpha-start", type=float, default=0.60)
    ap.add_argument("--alpha-end", type=float, default=0.30)
    ap.add_argument(
        "--moda-gate",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable MoDA quality-gated style rewards with hard no-flip guard (default: True)",
    )
    ap.add_argument("--moda-quantile-start", type=float, default=0.40)
    ap.add_argument("--moda-quantile-end", type=float, default=0.50)

    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--max-games", type=int, default=None)
    ap.add_argument(
        "--shard-by-rank",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Shard rollout game folders across DDP ranks (default: True on CUDA DDP, False otherwise)",
    )
    ap.add_argument("--tag", default="latest", help="Checkpoint filename prefix")
    return ap.parse_args(argv)


def train_v2(args: argparse.Namespace) -> Dict[str, Any]:
    is_ddp, rank, local_rank, world_size, device = setup_distributed(args.device)
    is_main = rank == 0

    actor_lr = float(args.lr) if args.lr is not None else (1.2e-3 if args.mode == "ppo" else 3e-4)
    if args.mode == "ppo":
        critic_warmup_epochs = (
            int(args.critic_warmup_epochs)
            if args.critic_warmup_epochs is not None
            else (2 if args.iteration == 0 else 1)
        )
    else:
        critic_warmup_epochs = 0

    preempt_requested = {"flag": False}

    def _handle_signal(signum, _frame):
        preempt_requested["flag"] = True

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    try:
        torch.manual_seed(args.seed + rank)
        out_dir = Path(args.out_dir)
        if is_main:
            out_dir.mkdir(parents=True, exist_ok=True)

        all_game_dirs = _discover_game_dirs(args.data_dir, max_games=args.max_games)
        shard_flag = (
            bool(args.shard_by_rank)
            if args.shard_by_rank is not None
            else bool(is_ddp and device.type == "cuda")
        )
        is_sharded = bool(shard_flag and is_ddp and len(all_game_dirs) >= world_size)
        if is_sharded:
            local_game_dirs = all_game_dirs[rank::world_size]
            base_dataset = CivTrajectoryDatasetV2(local_game_dirs, gamma=args.gamma)
        else:
            base_dataset = CivTrajectoryDatasetV2(all_game_dirs, gamma=args.gamma)

        use_gpu_slice = device.type == "cuda"
        if use_gpu_slice:
            for attr in _GPU_TENSOR_ATTRS:
                setattr(base_dataset, attr, getattr(base_dataset, attr).to(device, non_blocking=True))

        global_num_games = (
            reduce_sum_int(base_dataset.num_games, device, is_ddp)
            if is_sharded
            else base_dataset.num_games
        )
        global_num_steps = (
            reduce_sum_int(len(base_dataset), device, is_ddp)
            if is_sharded
            else len(base_dataset)
        )

        raw_model = CivNeuralPolicyNetV2(init_beta=args.init_beta).to(device)
        if args.init_weights:
            load_weights_into_v2(raw_model, args.init_weights, device)

        anchor_model: Optional[CivNeuralPolicyNetV2] = None
        if args.mode == "ppo" and args.kl_coef > 0.0:
            anchor_path = args.bc_anchor or args.init_weights
            if anchor_path:
                anchor_model = CivNeuralPolicyNetV2(init_beta=args.init_beta).to(device)
                load_weights_into_v2(anchor_model, anchor_path, device)
                anchor_model.eval()
                for p in anchor_model.parameters():
                    p.requires_grad_(False)

        model: torch.nn.Module = raw_model
        if is_ddp:
            ddp_kwargs: Dict[str, Any] = {
                "broadcast_buffers": False,
                "find_unused_parameters": True,
            }
            if device.type == "cuda":
                ddp_kwargs["device_ids"] = [local_rank]
            model = DDP(raw_model, **ddp_kwargs)

        # Separate optimizer param groups:
        #   actor trunk (1x), FiLM (1x + wd=1e-2), beta/civ_emb/attn (2x), decoupled QDAC critic (3x)
        film_params = raw_model.actor_film_parameters()
        film_ids = {id(p) for p in film_params}
        actor_trunk_params = [p for p in raw_model.actor_trunk_parameters() if id(p) not in film_ids]
        actor_fast_params = raw_model.actor_fast_parameters()
        actor_params = actor_trunk_params + film_params + actor_fast_params
        critic_params = raw_model.critic_parameters()

        optimizer = torch.optim.AdamW(
            [
                {"params": actor_trunk_params, "lr": actor_lr},
                {"params": film_params, "lr": actor_lr, "weight_decay": 1e-2},
                {"params": actor_fast_params, "lr": 2.0 * actor_lr},
                {"params": critic_params, "lr": 3.0 * actor_lr},
            ],
            weight_decay=args.weight_decay,
        )

        use_amp = bool(args.amp) and device.type in ("cuda", "cpu")
        if use_amp and device.type == "cuda":
            amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))
        elif use_amp and device.type == "cpu":
            amp_dtype = torch.bfloat16
            scaler = None
        else:
            amp_dtype = torch.float32
            scaler = None

        alpha = anneal_alpha(
            args.iteration, args.total_iterations, args.alpha_start, args.alpha_end
        )

        pre_eval = evaluate_dataset_pass_v2(
            raw_model,
            base_dataset,
            args.mode,
            device,
            args.batch_size,
            is_ddp,
            rank,
            world_size,
            is_sharded=is_sharded,
        )

        if is_main:
            print(
                f"[train_ddp_v2] mode={args.mode} device={device} world_size={world_size} "
                f"games={global_num_games} steps={global_num_steps} sharded={is_sharded} "
                f"gpu_slice={use_gpu_slice} alpha={alpha:.4f} "
                f"actor_lr={actor_lr:.2e} critic_warmup={critic_warmup_epochs} amp={use_amp}",
                flush=True,
            )
            if args.mode == "ppo":
                print(
                    f"[train_ddp_v2] pre_eval: pre_delta_logp_p99={pre_eval['delta_logp_p99']:.6f} "
                    f"ev_v_win_pre={pre_eval['ev_v_win']:.4f} ev_v_shape_pre={pre_eval['ev_v_shape']:.4f} "
                    f"gamma_attn={pre_eval['gamma_attn']:.5f}",
                    flush=True,
                )

        def _make_loader(ds: Dataset) -> Tuple[DataLoader, Optional[DistributedSampler]]:
            if is_ddp and not is_sharded:
                smp: Optional[DistributedSampler] = DistributedSampler(
                    ds, num_replicas=world_size, rank=rank, shuffle=True, drop_last=False
                )
                target_ds: Dataset = ds
            elif is_ddp and is_sharded:
                smp = None
                n_loc = len(ds)
                max_loc = reduce_max_int(n_loc, device, is_ddp)
                if max_loc > n_loc and n_loc > 0:
                    pad_idx = list(range(n_loc)) + [i % n_loc for i in range(max_loc - n_loc)]
                    target_ds = Subset(ds, pad_idx)
                else:
                    target_ds = ds
            else:
                smp = None
                target_ds = ds
            ldr = DataLoader(
                target_ds,
                batch_size=args.batch_size,
                shuffle=(smp is None),
                sampler=smp,
                num_workers=args.num_workers,
                pin_memory=(device.type == "cuda"),
                drop_last=False,
            )
            return ldr, smp

        # Precompute direct GPU slicing index geometry when device is CUDA
        if use_gpu_slice:
            n_local_gpu = len(base_dataset)
            if is_ddp and not is_sharded:
                _gpu_base_idx: Optional[torch.Tensor] = torch.arange(
                    rank, n_local_gpu, world_size, device=device, dtype=torch.long
                )
                _gpu_m_local = int(_gpu_base_idx.numel())
            else:
                _gpu_base_idx = None
                _gpu_m_local = n_local_gpu
            _gpu_max_m = reduce_max_int(_gpu_m_local, device, is_ddp)
            _gpu_batches_per_epoch = max((_gpu_max_m + args.batch_size - 1) // args.batch_size, 1)

            def _make_gpu_epoch_perm() -> torch.Tensor:
                perm = torch.randperm(_gpu_m_local, device=device)
                if _gpu_max_m > _gpu_m_local:
                    pad = _gpu_max_m - _gpu_m_local
                    perm = torch.cat([perm, perm[torch.arange(pad, device=device) % _gpu_m_local]])
                if _gpu_base_idx is not None:
                    perm = _gpu_base_idx[perm]
                return perm

        # Critic-only warmup epochs (PPO mode, before freezing old_v & adv)
        nan_inf_seen = False
        if args.mode == "ppo" and critic_warmup_epochs > 0:
            warmup_loader: Optional[DataLoader] = None
            warmup_sampler: Optional[DistributedSampler] = None
            if not use_gpu_slice:
                warmup_loader, warmup_sampler = _make_loader(base_dataset)
            for wep in range(critic_warmup_epochs):
                if warmup_sampler is not None:
                    warmup_sampler.set_epoch(wep)
                model.train()
                w_vw = 0.0
                w_vs = 0.0
                w_n = 0

                if use_gpu_slice:
                    w_perm = _make_gpu_epoch_perm()
                    w_iter = (
                        {
                            "hook_id": base_dataset.hook_id[idx],
                            "civ_id": base_dataset.civ_id[idx],
                            "z": base_dataset.z[idx],
                            "m": base_dataset.m[idx],
                            "s": base_dataset.s[idx],
                            "base_scores": base_dataset.base_scores[idx],
                            "cands": base_dataset.cands[idx],
                            "cand_mask": base_dataset.cand_mask[idx],
                            "r_win": base_dataset.r_win[idx],
                            "r_shape": base_dataset.r_shape[idx],
                        }
                        for start in range(0, _gpu_max_m, args.batch_size)
                        for idx in (w_perm[start : start + args.batch_size],)
                    )
                else:
                    assert warmup_loader is not None
                    w_iter = warmup_loader

                for batch in w_iter:
                    if use_gpu_slice:
                        hook_id = batch["hook_id"]
                        civ_id = batch["civ_id"]
                        z = batch["z"]
                        m = batch["m"]
                        s = batch["s"]
                        base_scores = batch["base_scores"]
                        cands = batch["cands"]
                        cand_mask = batch["cand_mask"]
                        r_win = batch["r_win"]
                        r_shape = batch["r_shape"]
                    else:
                        hook_id = batch["hook_id"].to(device, non_blocking=True)
                        civ_id = batch["civ_id"].to(device, non_blocking=True)
                        z = batch["z"].to(device, non_blocking=True)
                        m = batch["m"].to(device, non_blocking=True)
                        s = batch["s"].to(device, non_blocking=True)
                        base_scores = batch["base_scores"].to(device, non_blocking=True)
                        cands = batch["cands"].to(device, non_blocking=True)
                        cand_mask = batch["cand_mask"].to(device, non_blocking=True)
                        r_win = batch["r_win"].to(device, non_blocking=True)
                        r_shape = batch["r_shape"].to(device, non_blocking=True)

                    optimizer.zero_grad(set_to_none=True)
                    amp_ctx = (
                        torch.amp.autocast(device_type=device.type, dtype=amp_dtype)
                        if use_amp
                        else contextlib.nullcontext()
                    )
                    with amp_ctx:
                        logits, v_win, v_shape = model(
                            hook_id, civ_id, z, m, s, base_scores, cands, cand_mask
                        )
                        loss_vw = F.mse_loss(v_win, r_win)
                        loss_vs = F.mse_loss(v_shape, r_shape)
                        # 0.0 * logits.sum() keeps all actor params in DDP graph without updating them
                        loss = args.vf_coef * 0.5 * (loss_vw + loss_vs) + 0.0 * logits.sum()

                    if not torch.isfinite(loss):
                        nan_inf_seen = True
                        continue

                    if scaler is not None and scaler.is_enabled():
                        scaler.scale(loss).backward()
                        scaler.unscale_(optimizer)
                        for p in actor_params:
                            p.grad = None
                        torch.nn.utils.clip_grad_norm_(critic_params, args.max_critic_grad_norm)
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        loss.backward()
                        for p in actor_params:
                            p.grad = None
                        torch.nn.utils.clip_grad_norm_(critic_params, args.max_critic_grad_norm)
                        optimizer.step()

                    w_vw += float(loss_vw.item())
                    w_vs += float(loss_vs.item())
                    w_n += 1

                w_vw_mean = reduce_mean(w_vw / max(w_n, 1), device, is_ddp)
                w_vs_mean = reduce_mean(w_vs / max(w_n, 1), device, is_ddp)
                if is_main:
                    print(
                        f"[critic_warmup {wep + 1}/{critic_warmup_epochs}] "
                        f"v_win={w_vw_mean:.4f} v_shp={w_vs_mean:.4f}",
                        flush=True,
                    )

        # Precompute frozen old_v_win, old_v_shape, and per-hook MoDA-gated normalized advantages
        moda_stats: Dict[str, float] = {
            "moda_gate_mean": 1.0,
            "moda_flip_prevented_frac": 0.0,
        }
        old_v_win_t: Optional[torch.Tensor] = None
        old_v_shape_t: Optional[torch.Tensor] = None
        adv_t: Optional[torch.Tensor] = None
        if args.mode == "ppo":
            moda_q = anneal_moda_quantile(
                args.iteration,
                args.total_iterations,
                args.moda_quantile_start,
                args.moda_quantile_end,
            )
            old_v_win_t, old_v_shape_t, adv_t, moda_stats = compute_frozen_ppo_targets_v2(
                raw_model,
                base_dataset,
                alpha,
                device,
                args.batch_size,
                is_ddp,
                rank,
                world_size,
                moda_gate=bool(args.moda_gate),
                moda_quantile=moda_q,
                is_sharded=is_sharded,
            )
            if is_main:
                print(
                    f"[train_ddp_v2] MoDA gate={bool(args.moda_gate)} q={moda_q:.3f} "
                    f"gate_mean={moda_stats['moda_gate_mean']:.4f} "
                    f"flip_prevented={moda_stats['moda_flip_prevented_frac']:.4f}",
                    flush=True,
                )

        loader: Optional[DataLoader] = None
        sampler: Optional[DistributedSampler] = None
        if use_gpu_slice:
            total_steps = max(_gpu_batches_per_epoch * args.epochs, 1)
        else:
            train_dataset: Dataset = (
                _PPODatasetViewV2(base_dataset, old_v_win_t, old_v_shape_t, adv_t)
                if args.mode == "ppo"
                else _PPODatasetViewV2(base_dataset)
            )
            loader, sampler = _make_loader(train_dataset)
            total_steps = max(len(loader) * args.epochs, 1)

        def _cosine_floor_lambda(step: int) -> float:
            frac = min(1.0, max(0.0, float(step) / float(total_steps)))
            return 0.3 + 0.7 * 0.5 * (1.0 + math.cos(math.pi * frac))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_cosine_floor_lambda)

        global_step = 0
        last_metrics: Dict[str, Any] = {}
        t0 = time.time()
        early_stopped = False
        epochs_completed = 0

        for epoch in range(args.epochs):
            if sampler is not None:
                sampler.set_epoch(epoch)
            model.train()

            ep_loss = 0.0
            ep_pi_loss = 0.0
            ep_vwin_loss = 0.0
            ep_vshape_loss = 0.0
            ep_bc_kl = 0.0
            ep_approx_kl = 0.0
            ep_clip_frac = 0.0
            ep_ent = 0.0
            ep_acc = 0.0
            ep_grad_actor = 0.0
            ep_grad_critic = 0.0
            n_batches = 0

            if use_gpu_slice:
                ep_perm = _make_gpu_epoch_perm()
                batch_iter = (
                    (ep_perm[start : start + args.batch_size], None)
                    for start in range(0, _gpu_max_m, args.batch_size)
                )
            else:
                assert loader is not None
                batch_iter = ((None, b) for b in loader)

            for gpu_idx, batch in batch_iter:
                if use_gpu_slice:
                    assert gpu_idx is not None
                    hook_id = base_dataset.hook_id[gpu_idx]
                    civ_id = base_dataset.civ_id[gpu_idx]
                    z = base_dataset.z[gpu_idx]
                    m = base_dataset.m[gpu_idx]
                    s = base_dataset.s[gpu_idx]
                    base_scores = base_dataset.base_scores[gpu_idx]
                    cands = base_dataset.cands[gpu_idx]
                    cand_mask = base_dataset.cand_mask[gpu_idx]
                    chosen_idx = base_dataset.chosen_idx[gpu_idx]
                    temp = base_dataset.temp[gpu_idx].clamp(min=1e-4)
                    old_log_prob = base_dataset.old_log_prob[gpu_idx]
                    r_win = base_dataset.r_win[gpu_idx]
                    r_shape = base_dataset.r_shape[gpu_idx]
                    if old_v_win_t is not None and old_v_shape_t is not None and adv_t is not None:
                        old_v_win = old_v_win_t[gpu_idx]
                        old_v_shape = old_v_shape_t[gpu_idx]
                        adv = adv_t[gpu_idx]
                    else:
                        old_v_win = r_win
                        old_v_shape = r_shape
                        adv = r_win
                else:
                    assert batch is not None
                    hook_id = batch["hook_id"].to(device, non_blocking=True)
                    civ_id = batch["civ_id"].to(device, non_blocking=True)
                    z = batch["z"].to(device, non_blocking=True)
                    m = batch["m"].to(device, non_blocking=True)
                    s = batch["s"].to(device, non_blocking=True)
                    base_scores = batch["base_scores"].to(device, non_blocking=True)
                    cands = batch["cands"].to(device, non_blocking=True)
                    cand_mask = batch["cand_mask"].to(device, non_blocking=True)
                    chosen_idx = batch["chosen_idx"].to(device, non_blocking=True)
                    temp = batch["temp"].to(device, non_blocking=True).clamp(min=1e-4)
                    old_log_prob = batch["old_log_prob"].to(device, non_blocking=True)
                    r_win = batch["r_win"].to(device, non_blocking=True)
                    r_shape = batch["r_shape"].to(device, non_blocking=True)
                    old_v_win = batch["old_v_win"].to(device, non_blocking=True)
                    old_v_shape = batch["old_v_shape"].to(device, non_blocking=True)
                    adv = batch["adv"].to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)

                amp_ctx = (
                    torch.amp.autocast(device_type=device.type, dtype=amp_dtype)
                    if use_amp
                    else contextlib.nullcontext()
                )

                with amp_ctx:
                    logits, v_win, v_shape = model(
                        hook_id, civ_id, z, m, s, base_scores, cands, cand_mask
                    )
                    scaled_logits = logits / temp.unsqueeze(-1) if args.mode == "ppo" else logits
                    log_p, probs, entropy = masked_log_probs_and_entropy(scaled_logits, cand_mask)
                    new_log_prob = log_p.gather(1, chosen_idx.unsqueeze(1)).squeeze(1)

                    kl_val = torch.tensor(0.0, device=device)
                    approx_kl_batch = torch.tensor(0.0, device=device)
                    clip_frac_batch = torch.tensor(0.0, device=device)

                    if args.mode == "bc":
                        loss_v_win = F.mse_loss(v_win, r_win)
                        loss_v_shape = F.mse_loss(v_shape, r_shape)
                        value_loss = 0.5 * (loss_v_win + loss_v_shape)
                        pi_loss = -new_log_prob.mean()
                        loss = pi_loss + args.vf_coef * value_loss
                    else:
                        if args.vf_clip > 0.0:
                            vw_clip = old_v_win + torch.clamp(v_win - old_v_win, -args.vf_clip, args.vf_clip)
                            loss_v_win = 0.5 * torch.max(
                                (v_win - r_win) ** 2, (vw_clip - r_win) ** 2
                            ).mean()
                            vs_clip = old_v_shape + torch.clamp(
                                v_shape - old_v_shape, -args.vf_clip, args.vf_clip
                            )
                            loss_v_shape = 0.5 * torch.max(
                                (v_shape - r_shape) ** 2, (vs_clip - r_shape) ** 2
                            ).mean()
                        else:
                            loss_v_win = F.mse_loss(v_win, r_win)
                            loss_v_shape = F.mse_loss(v_shape, r_shape)
                        value_loss = 0.5 * (loss_v_win + loss_v_shape)

                        log_ratio = new_log_prob - old_log_prob
                        ratio = torch.exp(torch.clamp(log_ratio, -10.0, 10.0))
                        surr1 = ratio * adv
                        surr2 = torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps) * adv
                        pi_loss = -torch.min(surr1, surr2).mean()

                        with torch.no_grad():
                            approx_kl_batch = ((ratio - 1.0) - log_ratio).mean()
                            clip_frac_batch = ((ratio - 1.0).abs() > args.clip_eps).float().mean()

                        if anchor_model is not None and args.kl_coef > 0.0:
                            with torch.no_grad():
                                anc_logits, _, _ = anchor_model(
                                    hook_id, civ_id, z, m, s, base_scores, cands, cand_mask
                                )
                                anc_scaled = anc_logits / temp.unsqueeze(-1)
                                anc_log_p, _, _ = masked_log_probs_and_entropy(anc_scaled, cand_mask)
                            kl_val = masked_kl_div(log_p, probs, anc_log_p, cand_mask).mean()

                        loss = (
                            pi_loss
                            + args.vf_coef * value_loss
                            - args.ent_coef * entropy.mean()
                            + args.kl_coef * kl_val
                        )

                if not torch.isfinite(loss):
                    nan_inf_seen = True
                    continue

                if scaler is not None and scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    gn_actor = float(
                        torch.nn.utils.clip_grad_norm_(actor_params, args.max_grad_norm).item()
                    )
                    gn_critic = float(
                        torch.nn.utils.clip_grad_norm_(critic_params, args.max_critic_grad_norm).item()
                    )
                    if not (math.isfinite(gn_actor) and math.isfinite(gn_critic)):
                        nan_inf_seen = True
                        optimizer.zero_grad(set_to_none=True)
                        scaler.update()
                        continue
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    gn_actor = float(
                        torch.nn.utils.clip_grad_norm_(actor_params, args.max_grad_norm).item()
                    )
                    gn_critic = float(
                        torch.nn.utils.clip_grad_norm_(critic_params, args.max_critic_grad_norm).item()
                    )
                    if not (math.isfinite(gn_actor) and math.isfinite(gn_critic)):
                        nan_inf_seen = True
                        optimizer.zero_grad(set_to_none=True)
                        continue
                    optimizer.step()

                scheduler.step()
                global_step += 1

                with torch.no_grad():
                    acc = (logits.argmax(dim=-1) == chosen_idx).float().mean().item()

                ep_loss += float(loss.item())
                ep_pi_loss += float(pi_loss.item())
                ep_vwin_loss += float(loss_v_win.item())
                ep_vshape_loss += float(loss_v_shape.item())
                ep_bc_kl += float(kl_val.item())
                ep_approx_kl += float(approx_kl_batch.item())
                ep_clip_frac += float(clip_frac_batch.item())
                ep_ent += float(entropy.mean().item())
                ep_acc += acc
                ep_grad_actor += gn_actor
                ep_grad_critic += gn_critic
                n_batches += 1

                if args.mode == "ppo" and args.target_kl > 0.0:
                    running_kl = reduce_mean(ep_approx_kl / max(n_batches, 1), device, is_ddp)
                    if running_kl > 1.5 * args.target_kl:
                        early_stopped = True
                        if is_main:
                            print(
                                f"[train_ddp_v2] Early stopping at epoch {epoch + 1} batch {n_batches}: "
                                f"approx_kl={running_kl:.4f} > 1.5 * target_kl ({1.5 * args.target_kl:.4f})",
                                flush=True,
                            )
                        break

                should_stop = bool(reduce_max_int(1 if preempt_requested["flag"] else 0, device, is_ddp) > 0)
                if should_stop:
                    if is_main:
                        save_checkpoint_atomic_v2(
                            out_dir,
                            f"{args.tag}_preempt",
                            model,
                            optimizer,
                            scheduler,
                            epoch,
                            global_step,
                            {"loss": ep_loss / max(n_batches, 1)},
                            vars(args),
                        )
                        print(f"[train_ddp_v2] Preemption checkpoint saved at step {global_step}", flush=True)
                    if is_ddp:
                        dist.barrier()
                    return last_metrics

            epochs_completed = epoch + 1
            denom = max(n_batches, 1)
            mean_approx_kl = reduce_mean(ep_approx_kl / denom, device, is_ddp)
            mean_bc_kl = reduce_mean(ep_bc_kl / denom, device, is_ddp)
            last_metrics = {
                "version": 2,
                "epoch": float(epoch + 1),
                "epochs_completed": int(epochs_completed),
                "early_stopped": bool(early_stopped),
                "loss": reduce_mean(ep_loss / denom, device, is_ddp),
                "pi_loss": reduce_mean(ep_pi_loss / denom, device, is_ddp),
                "v_win_loss": reduce_mean(ep_vwin_loss / denom, device, is_ddp),
                "v_shape_loss": reduce_mean(ep_vshape_loss / denom, device, is_ddp),
                "approx_kl": mean_approx_kl,
                "bc_anchor_kl": mean_bc_kl,
                "kl": mean_bc_kl,
                "clip_frac": reduce_mean(ep_clip_frac / denom, device, is_ddp),
                "entropy": reduce_mean(ep_ent / denom, device, is_ddp),
                "top1_acc": reduce_mean(ep_acc / denom, device, is_ddp),
                "grad_norm_actor": reduce_mean(ep_grad_actor / denom, device, is_ddp),
                "grad_norm_critic": reduce_mean(ep_grad_critic / denom, device, is_ddp),
                "alpha": float(alpha),
                "lr": float(scheduler.get_last_lr()[0]),
                "elapsed_s": round(time.time() - t0, 2),
            }
            if is_main:
                print(
                    f"[epoch {epoch + 1}/{args.epochs}] "
                    f"loss={last_metrics['loss']:.4f} pi={last_metrics['pi_loss']:.4f} "
                    f"v_win={last_metrics['v_win_loss']:.4f} v_shp={last_metrics['v_shape_loss']:.4f} "
                    f"akl={last_metrics['approx_kl']:.4f} bckl={last_metrics['bc_anchor_kl']:.4f} "
                    f"clip={last_metrics['clip_frac']:.3f} ent={last_metrics['entropy']:.3f} "
                    f"acc={last_metrics['top1_acc']:.3f} lr={last_metrics['lr']:.2e}",
                    flush=True,
                )

            if early_stopped:
                break

        post_eval = evaluate_dataset_pass_v2(
            raw_model,
            base_dataset,
            args.mode,
            device,
            args.batch_size,
            is_ddp,
            rank,
            world_size,
            is_sharded=is_sharded,
        )
        global_nan_inf = bool(reduce_max_int(1 if nan_inf_seen else 0, device, is_ddp) > 0)

        last_metrics.update(
            {
                "ev_v_win_pre": pre_eval["ev_v_win"],
                "ev_v_win_post": post_eval["ev_v_win"],
                "ev_v_shape_pre": pre_eval["ev_v_shape"],
                "ev_v_shape_post": post_eval["ev_v_shape"],
                "pre_delta_logp_p99": pre_eval["delta_logp_p99"],
                "gamma_attn": post_eval["gamma_attn"],
                "nan_inf": global_nan_inf,
                "entropy_per_hook": post_eval["entropy_per_hook"],
                "norm_entropy_per_hook": post_eval["norm_entropy_per_hook"],
                "override_rate_per_hook": post_eval["override_rate_per_hook"],
                "sampled_override_rate_per_hook": post_eval["sampled_override_rate_per_hook"],
                "mean_abs_residual_per_hook": post_eval["mean_abs_residual_per_hook"],
                "beta_per_hook": post_eval["beta_per_hook"],
                "moda_gate": bool(args.moda_gate) if args.mode == "ppo" else False,
                "moda_gate_mean": moda_stats["moda_gate_mean"],
                "moda_flip_prevented_frac": moda_stats["moda_flip_prevented_frac"],
                "elapsed_s": round(time.time() - t0, 2),
            }
        )

        if is_main:
            ckpt_path, cvnn_path = save_checkpoint_atomic_v2(
                out_dir,
                args.tag,
                model,
                optimizer,
                scheduler,
                epochs_completed,
                global_step,
                last_metrics,
                vars(args),
            )
            metrics_path = out_dir / f"{args.tag}_metrics.json"
            tmp_m = metrics_path.with_suffix(f".json.{os.getpid()}.tmp")
            tmp_m.write_text(json.dumps(last_metrics, indent=2), encoding="utf-8")
            os.replace(tmp_m, metrics_path)

            if args.mode == "ppo":
                elo = LeagueEloTracker(out_dir / "league_elo.json")
                elo.get(args.tag)
                elo.save()

            print(
                f"[train_ddp_v2] Saved {ckpt_path} and {cvnn_path} ({cvnn_path.stat().st_size} bytes) | "
                f"ev_win={last_metrics['ev_v_win_pre']:.3f}->{last_metrics['ev_v_win_post']:.3f} "
                f"ev_shp={last_metrics['ev_v_shape_pre']:.3f}->{last_metrics['ev_v_shape_post']:.3f} "
                f"gamma_attn={last_metrics['gamma_attn']:.5f}",
                flush=True,
            )

        if is_ddp:
            dist.barrier()
        return last_metrics
    finally:
        cleanup_distributed(is_ddp)


def main(argv: Optional[list] = None) -> int:
    args = parse_args(argv)
    train_v2(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
