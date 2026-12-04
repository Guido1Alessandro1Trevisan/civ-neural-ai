"""Fast offline v2 -> v3-SimBa KL Policy Distiller.

Distills a v2 champion (.pt checkpoint or .cvnn v2 binary) into CivNeuralPolicyNetV3
using real `.cvtraj` files, synthetic multi-turn trajectories, or a mix of both so
v3-SimBa starts Update 0 at v2's full playing strength (~60s on GPU).

Usage (CLI):
  python -m civ_ai.civ5.training.distill_v2_to_v3 \
      --teacher path/to/v2_champ.pt \
      --traj-dir path/to/trajs \
      --out-cvnn path/to/policy_v3_init.cvnn \
      --out-pt path/to/policy_v3_init.pt \
      --steps 1200 --batch-size 512 --device auto
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

# Ensure civ_ai package parent is importable when run directly as a script
_SRC_ROOT = Path(__file__).resolve().parents[3]
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from civ_ai.civ5.training.dataset import read_cvtraj_v2
from civ_ai.civ5.models.major_v2 import (
    CivNeuralPolicyNetV2,
    load_cvnn_v2,
)
from civ_ai.civ5.models.major_v3 import (
    BETA_MAX,
    BETA_MIN,
    D_C,
    D_S,
    D_Z,
    HOOK_NAMES,
    MAX_CANDS,
    NUM_CIVS,
    NUM_HOOKS,
    CivNeuralPolicyNetV3,
    build_plan_memory_group,
    export_cvnn_v3,
    sample_ubcl_z_v3,
)


def resolve_device(device_str: str = "auto") -> torch.device:
    if device_str == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device_str)


def load_v2_teacher(
    path: Union[str, Path],
    device: torch.device,
) -> Tuple[CivNeuralPolicyNetV2, bool]:
    """Load a v2 teacher from either `.cvnn` binary or `.pt` checkpoint.

    Returns `(teacher_model_in_eval_mode, has_trained_critic)`.
    """
    p = Path(path)
    if p.suffix.lower() == ".cvnn":
        teacher = CivNeuralPolicyNetV2(use_hl_gauss=False)
        load_cvnn_v2(teacher, p)
        teacher.to(device).eval()
        for param in teacher.parameters():
            param.requires_grad_(False)
        return teacher, False

    ckpt = torch.load(p, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict):
        if "model" in ckpt and isinstance(ckpt["model"], dict):
            sd = ckpt["model"]
        elif "major_model" in ckpt and isinstance(ckpt["major_model"], dict):
            sd = ckpt["major_model"]
        elif "state_dict" in ckpt and isinstance(ckpt["state_dict"], dict):
            sd = ckpt["state_dict"]
        else:
            sd = ckpt
    else:
        raise ValueError(f"Unsupported v2 checkpoint structure in {p}")

    # Strip DDP "module." and torch.compile "_orig_mod." prefixes if present
    cleaned: Dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        nk = k
        while nk.startswith("_orig_mod.") or nk.startswith("module."):
            if nk.startswith("_orig_mod."):
                nk = nk[len("_orig_mod."):]
            elif nk.startswith("module."):
                nk = nk[len("module."):]
        cleaned[nk] = v

    v_win_w = cleaned.get("value_head.v_win.weight")
    use_hl = bool(v_win_w is not None and v_win_w.shape[0] > 1)
    hl_bins = int(v_win_w.shape[0]) if use_hl else 51
    has_critic = v_win_w is not None

    teacher = CivNeuralPolicyNetV2(use_hl_gauss=use_hl, hl_num_bins=hl_bins)
    incompatible = teacher.load_state_dict(cleaned, strict=False)
    missing_policy = [k for k in incompatible.missing_keys if not k.startswith("value_head.")]
    if missing_policy:
        raise ValueError(
            f"Missing {len(missing_policy)} policy key(s) in v2 teacher checkpoint {p}: {missing_policy[:8]}"
        )
    teacher.to(device).eval()
    for param in teacher.parameters():
        param.requires_grad_(False)
    return teacher, has_critic


@dataclass
class DistillDataset:
    """In-memory columnar dataset of decisions with per-episode trajectory slices."""

    turn: np.ndarray            # [N] int32
    civ_id: np.ndarray          # [N] int64
    hook_id: np.ndarray         # [N] int64
    z: np.ndarray               # [N, D_Z] float32
    s: np.ndarray               # [N, D_S] float32
    base_scores: np.ndarray     # [N, MAX_CANDS] float32
    cands: np.ndarray           # [N, MAX_CANDS, D_C] float32
    cand_mask: np.ndarray       # [N, MAX_CANDS] bool
    traj_slices: List[Tuple[int, int]]  # contiguous [start, end) slices per (game, player)

    def __len__(self) -> int:
        return int(self.turn.shape[0])


def generate_synthetic_dataset(
    num_episodes: int = 256,
    turns_per_episode: int = 12,
    steps_per_turn: int = 2,
    seed: int = 42,
) -> DistillDataset:
    """Generate realistic multi-turn synthetic Civ 5 episodes across all 7 hooks & 48 civs."""
    rng = np.random.default_rng(seed)
    steps_per_ep = turns_per_episode * steps_per_turn
    total = num_episodes * steps_per_ep

    turn_arr = np.empty(total, dtype=np.int32)
    civ_arr = np.empty(total, dtype=np.int64)
    hook_arr = np.empty(total, dtype=np.int64)
    z_arr = np.empty((total, D_Z), dtype=np.float32)
    s_arr = np.empty((total, D_S), dtype=np.float32)
    base_arr = np.zeros((total, MAX_CANDS), dtype=np.float32)
    cands_arr = np.zeros((total, MAX_CANDS, D_C), dtype=np.float32)
    mask_arr = np.zeros((total, MAX_CANDS), dtype=bool)
    traj_slices: List[Tuple[int, int]] = []

    offset = 0
    for ep in range(num_episodes):
        ep_civ = int(ep % NUM_CIVS) if ep < NUM_CIVS else int(rng.integers(0, NUM_CIVS))
        ep_z = sample_ubcl_z_v3(rng=rng)
        start_turn = int(rng.integers(0, 180))

        # Smooth drifting empire state across turns so Plan Memory GRU gets temporal structure
        emp_state = rng.normal(0.0, 0.7, size=(D_S,)).astype(np.float32)
        emp_state[35] = float(ep_civ) / float(NUM_CIVS)

        ep_start = offset
        for t_idx in range(turns_per_episode):
            cur_turn = start_turn + t_idx * int(rng.integers(1, 4))
            emp_state[:35] = np.clip(
                emp_state[:35] + rng.normal(0.0, 0.12, size=(35,)).astype(np.float32),
                -2.0,
                2.0,
            )
            emp_state[0] = float(np.clip(cur_turn / 200.0 - 0.5, -2.0, 2.0))
            for st in range(steps_per_turn):
                row = offset
                turn_arr[row] = cur_turn
                civ_arr[row] = ep_civ
                # Ensure balanced coverage across all 7 hooks
                hook_arr[row] = int((ep * steps_per_ep + t_idx * steps_per_turn + st) % NUM_HOOKS)
                z_arr[row] = ep_z
                s_row = emp_state.copy()
                # Local city / hook features s[36..47]
                s_row[36:] = np.clip(rng.normal(0.3, 0.6, size=(D_S - 36,)).astype(np.float32), -2.0, 2.0)
                s_arr[row] = s_row

                k = int(rng.integers(2, MAX_CANDS + 1))
                raw_w = np.exp(rng.normal(2.5, 1.4, size=(k,))).astype(np.float32)
                raw_w = np.maximum(raw_w, 1.0)
                b = np.log(raw_w)
                b -= b.max()
                base_arr[row, :k] = b
                cands_arr[row, :k] = np.clip(
                    rng.normal(0.0, 0.85, size=(k, D_C)).astype(np.float32), -3.0, 3.0
                )
                mask_arr[row, :k] = True
                offset += 1
        traj_slices.append((ep_start, offset))

    return DistillDataset(
        turn=turn_arr,
        civ_id=civ_arr,
        hook_id=hook_arr,
        z=z_arr,
        s=s_arr,
        base_scores=base_arr,
        cands=cands_arr,
        cand_mask=mask_arr,
        traj_slices=traj_slices,
    )


def load_cvtraj_dataset(
    traj_paths: Sequence[Union[str, Path]],
    max_files: int = 512,
    max_steps: int = 500_000,
) -> Optional[DistillDataset]:
    """Load real `.cvtraj` v2 files into a contiguous-trajectory `DistillDataset`."""
    files: List[Path] = []
    for p_in in traj_paths:
        p = Path(p_in)
        if p.is_file():
            files.append(p)
        elif p.is_dir():
            for pat in ("**/traj_v2.cvtraj", "**/traj.cvtraj", "**/*.cvtraj"):
                found = sorted(p.glob(pat))
                for f in found:
                    if f not in files:
                        files.append(f)
    if not files:
        return None
    files = files[:max_files]

    turn_parts: List[np.ndarray] = []
    civ_parts: List[np.ndarray] = []
    hook_parts: List[np.ndarray] = []
    z_parts: List[np.ndarray] = []
    s_parts: List[np.ndarray] = []
    base_parts: List[np.ndarray] = []
    cands_parts: List[np.ndarray] = []
    mask_parts: List[np.ndarray] = []
    traj_slices: List[Tuple[int, int]] = []

    offset = 0
    for fpath in files:
        try:
            batch = read_cvtraj_v2(fpath)
        except Exception:
            continue
        if len(batch) == 0:
            continue
        # Group chronologically per player_id so each slice is a single episode trajectory
        unique_pids = np.unique(batch.player_id)
        for pid in unique_pids:
            idx = np.flatnonzero(batch.player_id == pid)
            if idx.size == 0:
                continue
            # Preserve chronological turn order (stable sort)
            order = idx[np.argsort(batch.turn[idx], kind="stable")]
            n_seg = int(order.size)
            if offset + n_seg > max_steps and offset > 0:
                break
            turn_parts.append(batch.turn[order])
            civ_parts.append(batch.civ_id[order])
            hook_parts.append(batch.hook_id[order])
            z_parts.append(batch.z[order])
            s_parts.append(batch.s[order])
            base_parts.append(batch.base_scores[order])
            cands_parts.append(batch.cands[order])
            mask_parts.append(batch.cand_mask[order])
            traj_slices.append((offset, offset + n_seg))
            offset += n_seg
        if offset >= max_steps:
            break

    if offset == 0:
        return None

    return DistillDataset(
        turn=np.concatenate(turn_parts, axis=0),
        civ_id=np.concatenate(civ_parts, axis=0),
        hook_id=np.concatenate(hook_parts, axis=0),
        z=np.concatenate(z_parts, axis=0),
        s=np.concatenate(s_parts, axis=0),
        base_scores=np.concatenate(base_parts, axis=0),
        cands=np.concatenate(cands_parts, axis=0),
        cand_mask=np.concatenate(mask_parts, axis=0),
        traj_slices=traj_slices,
    )


def merge_datasets(datasets: Sequence[DistillDataset]) -> DistillDataset:
    """Concatenate multiple `DistillDataset`s, shifting trajectory slice offsets."""
    if len(datasets) == 1:
        return datasets[0]
    traj_slices: List[Tuple[int, int]] = []
    offset = 0
    for ds in datasets:
        for st, en in ds.traj_slices:
            traj_slices.append((st + offset, en + offset))
        offset += len(ds)
    return DistillDataset(
        turn=np.concatenate([d.turn for d in datasets], axis=0),
        civ_id=np.concatenate([d.civ_id for d in datasets], axis=0),
        hook_id=np.concatenate([d.hook_id for d in datasets], axis=0),
        z=np.concatenate([d.z for d in datasets], axis=0),
        s=np.concatenate([d.s for d in datasets], axis=0),
        base_scores=np.concatenate([d.base_scores for d in datasets], axis=0),
        cands=np.concatenate([d.cands for d in datasets], axis=0),
        cand_mask=np.concatenate([d.cand_mask for d in datasets], axis=0),
        traj_slices=traj_slices,
    )


def _masked_kl_and_metrics(
    teacher_logits: torch.Tensor,
    student_logits: torch.Tensor,
    cand_mask: torch.Tensor,
    temperature: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute per-sample forward KL(pi_v2 || pi_v3), centered logit MSE, and top-1 agreement."""
    t_f = max(float(temperature), 1e-3)
    t_masked = teacher_logits.float().masked_fill(~cand_mask, -1e9)
    s_masked = student_logits.float().masked_fill(~cand_mask, -1e9)

    log_pt = F.log_softmax(t_masked / t_f, dim=-1)
    log_ps = F.log_softmax(s_masked / t_f, dim=-1)
    pt = log_pt.exp() * cand_mask.float()

    # Exact forward KL(pi_v2(T) || pi_v3(T)) * T^2
    kl_per_sample = (pt * (log_pt - log_ps) * cand_mask.float()).sum(dim=-1).clamp(min=0.0) * (t_f * t_f)

    # Centered logit MSE over valid candidates (preserves exact temperature calibration)
    m_f = cand_mask.float()
    denom = m_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
    t_mean = (teacher_logits.float() * m_f).sum(dim=-1, keepdim=True) / denom
    s_mean = (student_logits.float() * m_f).sum(dim=-1, keepdim=True) / denom
    diff = ((student_logits.float() - s_mean) - (teacher_logits.float() - t_mean)) * m_f
    mse_per_sample = (diff.pow(2).sum(dim=-1) / denom.squeeze(-1))

    top1_agree = (t_masked.argmax(dim=-1) == s_masked.argmax(dim=-1)).float()
    return kl_per_sample, mse_per_sample, top1_agree


@dataclass
class DistillResult:
    initial_kl: float
    final_kl: float
    final_train_kl: float
    final_top1_agree: float
    per_hook_kl: Dict[str, float]
    elapsed_sec: float
    steps: int


def _forward_all_hooks_v2(
    model: CivNeuralPolicyNetV2,
    civ_id: torch.Tensor,
    z: torch.Tensor,
    m: torch.Tensor,
    s: torch.Tensor,
    base_scores: torch.Tensor,
    cands: torch.Tensor,
    cand_mask: torch.Tensor,
) -> torch.Tensor:
    """Evaluate all 7 hook logits `[B, NUM_HOOKS, K]` in a single pass."""
    e_civ = model.lookup_civ_emb(civ_id)
    h_s = model.encode_state(s, m, z, e_civ)
    all_deltas = torch.stack(
        [head(h_s, cands, model.cand_attn, cand_mask=cand_mask) for head in model.hooks],
        dim=1,
    )
    masked_base = base_scores.masked_fill(~cand_mask, -1e9)
    base_c = (base_scores - masked_base.max(dim=-1, keepdim=True).values).unsqueeze(1)
    beta_all = model.beta.view(1, NUM_HOOKS, 1)
    logits = base_c + beta_all * all_deltas
    return logits.masked_fill(~cand_mask.unsqueeze(1), -1e9)


def _forward_all_hooks_v3(
    model: CivNeuralPolicyNetV3,
    civ_id: torch.Tensor,
    z: torch.Tensor,
    m: torch.Tensor,
    s: torch.Tensor,
    base_scores: torch.Tensor,
    cands: torch.Tensor,
    cand_mask: torch.Tensor,
) -> torch.Tensor:
    """Evaluate all 7 hook logits `[B, NUM_HOOKS, K]` in a single pass."""
    e_civ = model.lookup_civ_emb(civ_id)
    h_s = model.encode_state(s, m, z, e_civ)
    all_deltas = torch.stack(
        [head(h_s, cands, model.cand_attn, cand_mask=cand_mask) for head in model.hooks],
        dim=1,
    )
    masked_base = base_scores.masked_fill(~cand_mask, -1e9)
    base_c = (base_scores - masked_base.max(dim=-1, keepdim=True).values).unsqueeze(1)
    beta_all = model.beta.clamp(BETA_MIN, BETA_MAX).view(1, NUM_HOOKS, 1)
    logits = base_c + beta_all * all_deltas
    return logits.masked_fill(~cand_mask.unsqueeze(1), -1e9)


def distill_v2_to_v3(
    teacher: CivNeuralPolicyNetV2,
    student: CivNeuralPolicyNetV3,
    dataset: DistillDataset,
    steps: int = 800,
    batch_episodes: int = 24,
    max_batch_steps: int = 4096,
    lr: float = 2e-3,
    min_lr: float = 1e-4,
    weight_decay: float = 1e-4,
    temperature: float = 1.0,
    logit_mse_weight: float = 0.15,
    distill_critic: bool = False,
    all_hooks: bool = False,
    device: Optional[torch.device] = None,
    seed: int = 123,
    log_every: int = 100,
    verbose: bool = True,
) -> DistillResult:
    """Distill `teacher` (v2) into `student` (v3-SimBa) via per-hook forward KL divergence.

    Precomputes teacher target logits (and optional teacher values) once over the full
    dataset with exact v2 plan-memory unrolling, then optimizes v3's SimBa actor +
    32D Plan Memory GRU on episode-packed minibatches capped by `max_batch_steps`.

    When `all_hooks=True` (recommended on synthetic datasets), supervises all 7 hook heads
    per step (7x denser gradients at zero extra forward FLOPs). Keep `all_hooks=False` on
    real `.cvtraj` files where candidate features are specific to `hook_id`.
    """
    t0 = time.perf_counter()
    dev = device if device is not None else next(student.parameters()).device
    teacher = teacher.to(dev).eval()
    student = student.to(dev)
    step_cap = max(1, int(max_batch_steps))

    # Warm-start v3 per-hook override scale beta from teacher (clamped to [0.5, 3.0])
    with torch.no_grad():
        student.beta.copy_(teacher.beta.detach().to(dev).clamp(BETA_MIN, BETA_MAX))

    n_total = len(dataset)
    if n_total == 0 or not dataset.traj_slices:
        raise ValueError("DistillDataset is empty")

    # Helper: partition episode indices into chunks whose total steps stay <= step_cap (at least 1 ep/chunk)
    def _chunk_ep_indices(ep_ids: Sequence[int]) -> List[List[int]]:
        chunks: List[List[int]] = []
        cur: List[int] = []
        cur_steps = 0
        for eid in ep_ids:
            eid_i = int(eid)
            st, en = dataset.traj_slices[eid_i]
            seg = en - st
            if cur and cur_steps + seg > step_cap:
                chunks.append(cur)
                cur = []
                cur_steps = 0
            cur.append(eid_i)
            cur_steps += seg
        if cur:
            chunks.append(cur)
        return chunks

    # 1. Precompute exact teacher logits (and optional v_win/v_shape) once, bounded by `max_batch_steps`
    if all_hooks:
        teacher_logits_all = torch.empty((n_total, NUM_HOOKS, MAX_CANDS), dtype=torch.float32)
    else:
        teacher_logits_all = torch.empty((n_total, MAX_CANDS), dtype=torch.float32)
    teacher_vwin_all = torch.empty((n_total,), dtype=torch.float32) if distill_critic else None
    teacher_vshape_all = torch.empty((n_total,), dtype=torch.float32) if distill_critic else None

    precompute_chunks = _chunk_ep_indices(range(len(dataset.traj_slices)))
    with torch.no_grad():
        for chunk_eids in precompute_chunks:
            ep_chunk = [dataset.traj_slices[eid] for eid in chunk_eids]
            st_0 = ep_chunk[0][0]
            en_last = ep_chunk[-1][1]
            local_trajs = [np.arange(st - st_0, en - st_0, dtype=np.int64) for st, en in ep_chunk]
            n_chunk = en_last - st_0

            turn_c = dataset.turn[st_0:en_last]
            civ_c = torch.from_numpy(dataset.civ_id[st_0:en_last]).to(dev)
            hook_c = torch.from_numpy(dataset.hook_id[st_0:en_last]).to(dev)
            z_c = torch.from_numpy(dataset.z[st_0:en_last]).to(dev)
            s_c = torch.from_numpy(dataset.s[st_0:en_last]).to(dev)

            grp = build_plan_memory_group(turn_c, local_trajs, num_steps=n_chunk, device=dev)
            m_v2 = teacher.unroll_plan_memory(s_c, z_c, civ_c, plan_group=grp)

            for sub_st in range(0, n_chunk, step_cap):
                sub_en = min(sub_st + step_cap, n_chunk)
                g_st = st_0 + sub_st
                g_en = st_0 + sub_en
                base_sub = torch.from_numpy(dataset.base_scores[g_st:g_en]).to(dev)
                cands_sub = torch.from_numpy(dataset.cands[g_st:g_en]).to(dev)
                mask_sub = torch.from_numpy(dataset.cand_mask[g_st:g_en]).to(dev)
                if all_hooks:
                    logits_t = _forward_all_hooks_v2(
                        teacher,
                        civ_c[sub_st:sub_en],
                        z_c[sub_st:sub_en],
                        m_v2[sub_st:sub_en],
                        s_c[sub_st:sub_en],
                        base_sub,
                        cands_sub,
                        mask_sub,
                    )
                    teacher_logits_all[g_st:g_en] = logits_t.detach().cpu()
                    if distill_critic and teacher_vwin_all is not None and teacher_vshape_all is not None:
                        e_civ_c = teacher.lookup_civ_emb(civ_c[sub_st:sub_en]).detach()
                        vw_t, vs_t = teacher.value_head(
                            s_c[sub_st:sub_en],
                            m_v2[sub_st:sub_en].detach(),
                            z_c[sub_st:sub_en],
                            e_civ_c,
                            hook_c[sub_st:sub_en],
                        )
                        teacher_vwin_all[g_st:g_en] = vw_t.detach().cpu()
                        teacher_vshape_all[g_st:g_en] = vs_t.detach().cpu()
                else:
                    logits_t, vw_t, vs_t = teacher(
                        hook_c[sub_st:sub_en],
                        civ_c[sub_st:sub_en],
                        z_c[sub_st:sub_en],
                        m_v2[sub_st:sub_en],
                        s_c[sub_st:sub_en],
                        base_sub,
                        cands_sub,
                        cand_mask=mask_sub,
                        sparse_hooks=True,
                    )
                    teacher_logits_all[g_st:g_en] = logits_t.detach().cpu()
                    if distill_critic and teacher_vwin_all is not None and teacher_vshape_all is not None:
                        teacher_vwin_all[g_st:g_en] = vw_t.detach().cpu()
                        teacher_vshape_all[g_st:g_en] = vs_t.detach().cpu()

    # Keep dataset tensors resident for fast minibatch slicing
    civ_all = torch.from_numpy(dataset.civ_id)
    hook_all = torch.from_numpy(dataset.hook_id)
    z_all = torch.from_numpy(dataset.z)
    s_all = torch.from_numpy(dataset.s)
    base_all = torch.from_numpy(dataset.base_scores)
    cands_all = torch.from_numpy(dataset.cands)
    mask_all = torch.from_numpy(dataset.cand_mask)

    num_eps = len(dataset.traj_slices)
    rng = np.random.default_rng(seed)

    # Shuffle episode IDs before train/val split so merged or ordered datasets split uniformly
    perm_eps = rng.permutation(num_eps).astype(np.int64)
    n_val_eps = max(1, min(32, num_eps // 10))
    val_ep_ids = perm_eps[:n_val_eps]
    train_ep_ids = perm_eps[n_val_eps:] if num_eps > n_val_eps else perm_eps

    def _gather_episodes(ep_ids: Sequence[int]):
        idx_parts: List[np.ndarray] = []
        local_trajs: List[np.ndarray] = []
        cursor = 0
        for eid in ep_ids:
            st, en = dataset.traj_slices[int(eid)]
            seg_len = en - st
            idx_parts.append(np.arange(st, en, dtype=np.int64))
            local_trajs.append(np.arange(cursor, cursor + seg_len, dtype=np.int64))
            cursor += seg_len
        idx_np = np.concatenate(idx_parts, axis=0)
        idx_t = torch.from_numpy(idx_np)
        grp = build_plan_memory_group(dataset.turn[idx_np], local_trajs, num_steps=cursor, device=dev)
        nb = dev.type == "cuda"
        return (
            civ_all[idx_t].to(dev, non_blocking=nb),
            hook_all[idx_t].to(dev, non_blocking=nb),
            z_all[idx_t].to(dev, non_blocking=nb),
            s_all[idx_t].to(dev, non_blocking=nb),
            base_all[idx_t].to(dev, non_blocking=nb),
            cands_all[idx_t].to(dev, non_blocking=nb),
            mask_all[idx_t].to(dev, non_blocking=nb),
            teacher_logits_all[idx_t].to(dev, non_blocking=nb),
            teacher_vwin_all[idx_t].to(dev, non_blocking=nb) if teacher_vwin_all is not None else None,
            teacher_vshape_all[idx_t].to(dev, non_blocking=nb) if teacher_vshape_all is not None else None,
            grp,
        )

    @torch.no_grad()
    def _evaluate(ep_ids: np.ndarray) -> Tuple[float, float, Dict[str, float]]:
        student.eval()
        kl_sum = 0.0
        agree_sum = 0.0
        total_cnt = 0
        hook_kl_sum = [0.0 for _ in range(NUM_HOOKS)]
        hook_cnt = [0 for _ in range(NUM_HOOKS)]

        for chunk_eids in _chunk_ep_indices(ep_ids.tolist()):
            civ_b, hook_b, z_b, s_b, base_b, cands_b, mask_b, tlog_b, _, _, grp = _gather_episodes(chunk_eids)
            m_v3 = student.unroll_plan_memory(s_b, z_b, civ_b, plan_group=grp)
            n_b = int(s_b.shape[0])
            for sub_st in range(0, n_b, step_cap):
                sub_en = min(sub_st + step_cap, n_b)
                sub_n = sub_en - sub_st
                if all_hooks:
                    slog_sub = _forward_all_hooks_v3(
                        student,
                        civ_b[sub_st:sub_en],
                        z_b[sub_st:sub_en],
                        m_v3[sub_st:sub_en],
                        s_b[sub_st:sub_en],
                        base_b[sub_st:sub_en],
                        cands_b[sub_st:sub_en],
                        mask_b[sub_st:sub_en],
                    )
                    kl_s, _, agree_s = _masked_kl_and_metrics(
                        tlog_b[sub_st:sub_en],
                        slog_sub,
                        mask_b[sub_st:sub_en].unsqueeze(1).expand_as(slog_sub),
                        temperature=1.0,
                    )
                    kl_sum += float(kl_s.sum().item())
                    agree_sum += float(agree_s.sum().item())
                    total_cnt += sub_n * NUM_HOOKS
                    for h in range(NUM_HOOKS):
                        hook_kl_sum[h] += float(kl_s[:, h].sum().item())
                        hook_cnt[h] += sub_n
                else:
                    slog_sub, _, _ = student(
                        hook_b[sub_st:sub_en],
                        civ_b[sub_st:sub_en],
                        z_b[sub_st:sub_en],
                        m_v3[sub_st:sub_en],
                        s_b[sub_st:sub_en],
                        base_b[sub_st:sub_en],
                        cands_b[sub_st:sub_en],
                        cand_mask=mask_b[sub_st:sub_en],
                        sparse_hooks=True,
                    )
                    kl_s, _, agree_s = _masked_kl_and_metrics(
                        tlog_b[sub_st:sub_en], slog_sub, mask_b[sub_st:sub_en], temperature=1.0
                    )
                    kl_sum += float(kl_s.sum().item())
                    agree_sum += float(agree_s.sum().item())
                    total_cnt += sub_n
                    hb_sub = hook_b[sub_st:sub_en]
                    for h in range(NUM_HOOKS):
                        hm = hb_sub == h
                        cnt_h = int(hm.sum().item())
                        if cnt_h > 0:
                            hook_kl_sum[h] += float(kl_s[hm].sum().item())
                            hook_cnt[h] += cnt_h

        per_hook = {
            HOOK_NAMES[h]: hook_kl_sum[h] / float(hook_cnt[h])
            for h in range(NUM_HOOKS)
            if hook_cnt[h] > 0
        }
        denom = float(max(total_cnt, 1))
        return kl_sum / denom, agree_sum / denom, per_hook

    initial_kl, initial_agree, _ = _evaluate(val_ep_ids)
    if verbose:
        print(
            f"[distill] init val_kl={initial_kl:.4f} top1_agree={initial_agree*100:.1f}% "
            f"(N={n_total}, eps={num_eps}, all_hooks={all_hooks}, device={dev})"
        )

    # Decoupled parameter groups: 0 WD on 1D params/norms/biases, 3x LR on ReZero gamma_attn
    fast_ids = {id(student.cand_attn.gamma_attn), id(student.beta)}
    wd_params: List[torch.nn.Parameter] = []
    no_wd_params: List[torch.nn.Parameter] = []
    fast_params: List[torch.nn.Parameter] = []
    for p in student.actor_parameters():
        if id(p) in fast_ids:
            fast_params.append(p)
        elif p.ndim >= 2:
            wd_params.append(p)
        else:
            no_wd_params.append(p)
    if distill_critic:
        for p in student.critic_parameters():
            if p.ndim >= 2:
                wd_params.append(p)
            else:
                no_wd_params.append(p)
    opt_params = wd_params + no_wd_params + fast_params
    param_groups = [
        {"params": wd_params, "lr": lr, "weight_decay": weight_decay, "lr_mult": 1.0},
        {"params": no_wd_params, "lr": lr, "weight_decay": 0.0, "lr_mult": 1.0},
        {"params": fast_params, "lr": 3.0 * lr, "weight_decay": 0.0, "lr_mult": 3.0},
    ]
    optimizer = torch.optim.AdamW(param_groups)

    use_amp = dev.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    ep_batch = max(1, min(int(batch_episodes), len(train_ep_ids)))
    student.train()
    last_train_kl = initial_kl

    def _compute_sub_loss(
        civ_sub: torch.Tensor,
        hook_sub: torch.Tensor,
        z_sub: torch.Tensor,
        m_sub: torch.Tensor,
        s_sub: torch.Tensor,
        base_sub: torch.Tensor,
        cands_sub: torch.Tensor,
        mask_sub: torch.Tensor,
        tlog_sub: torch.Tensor,
        tv_w_sub: Optional[torch.Tensor],
        tv_s_sub: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if all_hooks:
            slog_sub = _forward_all_hooks_v3(
                student, civ_sub, z_sub, m_sub, s_sub, base_sub, cands_sub, mask_sub
            )
            kl_per, mse_per, _ = _masked_kl_and_metrics(
                tlog_sub, slog_sub, mask_sub.unsqueeze(1).expand_as(slog_sub), temperature=temperature
            )
            loss_sub = kl_per.mean() + float(logit_mse_weight) * mse_per.mean()
            if distill_critic and tv_w_sub is not None and tv_s_sub is not None:
                e_civ_sub = student.lookup_civ_emb(civ_sub).detach()
                if student.use_hl_gauss:
                    _, _, vw_logits, vs_logits = student.value_head.forward_with_logits(
                        s_sub, m_sub.detach(), z_sub, e_civ_sub, hook_sub
                    )
                    loss_sub = loss_sub + 0.25 * student.value_head.hl_gauss_loss(
                        vw_logits, vs_logits, tv_w_sub, tv_s_sub
                    )
                else:
                    vw_s, vs_s = student.value_head(s_sub, m_sub.detach(), z_sub, e_civ_sub, hook_sub)
                    loss_sub = loss_sub + 0.25 * (
                        F.mse_loss(vw_s.float(), tv_w_sub) + F.mse_loss(vs_s.float(), tv_s_sub)
                    )
            return loss_sub, kl_per.mean()

        if distill_critic and student.use_hl_gauss:
            slog_sub, _, _, vw_logits, vs_logits = student(
                hook_sub, civ_sub, z_sub, m_sub, s_sub, base_sub, cands_sub,
                cand_mask=mask_sub, return_value_logits=True, sparse_hooks=True,
            )
        else:
            slog_sub, vw_s, vs_s = student(
                hook_sub, civ_sub, z_sub, m_sub, s_sub, base_sub, cands_sub,
                cand_mask=mask_sub, sparse_hooks=True,
            )
        kl_per, mse_per, _ = _masked_kl_and_metrics(
            tlog_sub, slog_sub, mask_sub, temperature=temperature
        )
        loss_sub = kl_per.mean() + float(logit_mse_weight) * mse_per.mean()
        if distill_critic and tv_w_sub is not None and tv_s_sub is not None:
            if student.use_hl_gauss:
                loss_sub = loss_sub + 0.25 * student.value_head.hl_gauss_loss(
                    vw_logits, vs_logits, tv_w_sub, tv_s_sub
                )
            else:
                loss_sub = loss_sub + 0.25 * (
                    F.mse_loss(vw_s.float(), tv_w_sub) + F.mse_loss(vs_s.float(), tv_s_sub)
                )
        return loss_sub, kl_per.mean()

    for step in range(1, int(steps) + 1):
        warmup = max(1, int(0.05 * steps))
        if step <= warmup:
            cur_lr = lr * (float(step) / float(warmup))
        else:
            prog = float(step - warmup) / float(max(1, steps - warmup))
            cur_lr = min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * prog))
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr * float(pg.get("lr_mult", 1.0))

        # Sample up to `ep_batch` episodes while capping total batch steps to <= `step_cap` (at least 1 ep)
        cand_eps = rng.choice(train_ep_ids, size=ep_batch, replace=(ep_batch > len(train_ep_ids)))
        chosen_eps: List[int] = []
        chosen_steps = 0
        for eid in cand_eps:
            eid_i = int(eid)
            seg_len = dataset.traj_slices[eid_i][1] - dataset.traj_slices[eid_i][0]
            if chosen_eps and chosen_steps + seg_len > step_cap:
                break
            chosen_eps.append(eid_i)
            chosen_steps += seg_len

        civ_b, hook_b, z_b, s_b, base_b, cands_b, mask_b, tlog_b, tv_w, tv_s, grp = _gather_episodes(
            chosen_eps
        )
        n_b = int(s_b.shape[0])

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
            m_v3 = student.unroll_plan_memory(s_b, z_b, civ_b, plan_group=grp)

        if n_b <= step_cap:
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                loss, kl_mean = _compute_sub_loss(
                    civ_b, hook_b, z_b, m_v3, s_b, base_b, cands_b, mask_b, tlog_b, tv_w, tv_s
                )
            last_train_kl = float(kl_mean.item())
            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()
        else:
            # Exact gradient-accumulated chunking for single episodes > max_batch_steps
            m_v3_leaf = m_v3.detach().requires_grad_(True)
            kl_acc = 0.0
            for sub_st in range(0, n_b, step_cap):
                sub_en = min(sub_st + step_cap, n_b)
                sub_w = float(sub_en - sub_st) / float(n_b)
                with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                    sub_loss, sub_kl = _compute_sub_loss(
                        civ_b[sub_st:sub_en],
                        hook_b[sub_st:sub_en],
                        z_b[sub_st:sub_en],
                        m_v3_leaf[sub_st:sub_en],
                        s_b[sub_st:sub_en],
                        base_b[sub_st:sub_en],
                        cands_b[sub_st:sub_en],
                        mask_b[sub_st:sub_en],
                        tlog_b[sub_st:sub_en],
                        tv_w[sub_st:sub_en] if tv_w is not None else None,
                        tv_s[sub_st:sub_en] if tv_s is not None else None,
                    )
                    weighted_loss = sub_loss * sub_w
                kl_acc += float(sub_kl.item()) * sub_w
                if scaler.is_enabled():
                    scaler.scale(weighted_loss).backward()
                else:
                    weighted_loss.backward()
            last_train_kl = kl_acc
            if m_v3_leaf.grad is not None:
                m_v3.backward(m_v3_leaf.grad)

        if scaler.is_enabled():
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(opt_params, 2.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(opt_params, 2.0)
            optimizer.step()

        student.clamp_beta_()

        if verbose and log_every > 0 and (step % log_every == 0 or step == steps):
            v_kl, v_ag, _ = _evaluate(val_ep_ids)
            student.train()
            print(
                f"[distill] step {step:4d}/{steps} lr={cur_lr:.2e} "
                f"train_kl={last_train_kl:.4f} "
                f"val_kl={v_kl:.4f} val_top1={v_ag*100:.1f}%"
            )

    final_kl, final_agree, per_hook_kl = _evaluate(val_ep_ids)
    elapsed = time.perf_counter() - t0
    if verbose:
        print(
            f"[distill] done in {elapsed:.1f}s | val_kl: {initial_kl:.4f} -> {final_kl:.4f} "
            f"| train_kl={last_train_kl:.4f} | top1_agree={final_agree*100:.1f}%"
        )
    return DistillResult(
        initial_kl=initial_kl,
        final_kl=final_kl,
        final_train_kl=last_train_kl,
        final_top1_agree=final_agree,
        per_hook_kl=per_hook_kl,
        elapsed_sec=elapsed,
        steps=int(steps),
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Fast offline v2 -> v3-SimBa KL Policy Distiller")
    parser.add_argument("--teacher", type=str, required=True, help="Path to v2 .pt checkpoint or .cvnn")
    parser.add_argument(
        "--traj-dir",
        type=str,
        nargs="*",
        default=[],
        help="Optional .cvtraj file(s) or directories to distill on",
    )
    parser.add_argument(
        "--synthetic-episodes",
        type=int,
        default=None,
        help="Number of synthetic multi-turn episodes to generate (defaults to 0 when --traj-dir is given, else 256)",
    )
    parser.add_argument("--turns-per-episode", type=int, default=12)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--batch-episodes", type=int, default=24)
    parser.add_argument("--max-batch-steps", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--logit-mse-weight", type=float, default=0.15)
    parser.add_argument(
        "--all-hooks",
        action="store_true",
        help="Supervise all 7 hook heads per step (use on synthetic-only datasets)",
    )
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-cvnn", type=str, default="", help="Output path for CVN3 .cvnn binary")
    parser.add_argument("--out-pt", type=str, default="", help="Output path for PyTorch .pt checkpoint")
    args = parser.parse_args(argv)

    dev = resolve_device(args.device)
    teacher, has_critic = load_v2_teacher(args.teacher, dev)

    parts: List[DistillDataset] = []
    if args.traj_dir:
        real_ds = load_cvtraj_dataset(args.traj_dir)
        if real_ds is not None:
            print(f"[distill] loaded {len(real_ds)} real steps across {len(real_ds.traj_slices)} trajectories")
            parts.append(real_ds)
    syn_eps = args.synthetic_episodes
    if syn_eps is None:
        syn_eps = 0 if args.traj_dir else 256
    if syn_eps > 0 or not parts:
        n_syn = max(syn_eps, 64) if not parts else syn_eps
        syn_ds = generate_synthetic_dataset(
            num_episodes=n_syn,
            turns_per_episode=args.turns_per_episode,
            seed=args.seed,
        )
        print(f"[distill] generated {len(syn_ds)} synthetic steps across {len(syn_ds.traj_slices)} episodes")
        parts.append(syn_ds)

    dataset = merge_datasets(parts)
    student = CivNeuralPolicyNetV3(use_hl_gauss=True).to(dev)
    res = distill_v2_to_v3(
        teacher=teacher,
        student=student,
        dataset=dataset,
        steps=args.steps,
        batch_episodes=args.batch_episodes,
        max_batch_steps=args.max_batch_steps,
        lr=args.lr,
        temperature=args.temperature,
        logit_mse_weight=args.logit_mse_weight,
        distill_critic=has_critic,
        all_hooks=bool(args.all_hooks and not args.traj_dir),
        device=dev,
        seed=args.seed,
        log_every=max(1, args.steps // 8),
        verbose=True,
    )

    if args.out_cvnn:
        nbytes = export_cvnn_v3(student, args.out_cvnn)
        print(f"[distill] exported CVN3 weights -> {args.out_cvnn} ({nbytes:,} bytes)")
    if args.out_pt:
        out_pt = Path(args.out_pt)
        out_pt.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "version": 3,
                "model": student.state_dict(),
                "distill_result": res.__dict__,
            },
            out_pt,
        )
        print(f"[distill] saved checkpoint -> {out_pt}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
