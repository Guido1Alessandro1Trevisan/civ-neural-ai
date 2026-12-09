"""Shared GPU RL Training Helpers & Real-BNW Preservation Bank (`fc_gpu_rl_trainer.py`).

Retains the actively imported PyTorch helpers used by `fast_gpu_trainer.py`,
`scripts/fc_real_bnw_rl.py`, `scripts/fc_gpu_batch_triage.py`,
`scripts/fc_space_imitation_train.py`, and `scripts/fc_value_guided_search.py`:
  - `_autocast_ctx`
  - `_masked_distill_kl_fp32`
  - `freeze_unused_bc_aux_heads`
  - `WORLD_BACKBONE_ATTRS` / `freeze_world_backbone`
  - `_unpack_rel_2bit_gpu`
  - `RealBNWPreservationBank`
"""
from __future__ import annotations

import os
from contextlib import nullcontext
from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from civ_ai.civ5.models.pure_civformer import PureCivFormer


def _autocast_ctx(device: torch.device, use_bf16: bool):
    if not use_bf16:
        return nullcontext()
    if device.type == "cuda":
        return torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
    if device.type == "mps":
        return torch.amp.autocast(device_type="mps", dtype=torch.bfloat16)
    return nullcontext()


def _masked_distill_kl_fp32(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    cand_mask: torch.Tensor,
    m_valid: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Strict FP32, autograd-NaN-free masked KL(teacher || student) * T^2.

    Computed strictly on valid rows (`m_valid`) with >= 2 legal actions (`cand_mask`).
    When `K == 1` or a row has <= 1 legal action (forced move), contributes exact `0.0`
    loss and `0.0` gradient without ever producing NaNs.
    """
    with torch.amp.autocast(device_type=student_logits.device.type, enabled=False):
        s_f = student_logits.float()
        t_f = teacher_logits.detach().float()
        legal = cand_mask.to(device=s_f.device, dtype=torch.bool)
        valid_row = m_valid.to(device=s_f.device, dtype=torch.bool)

        if s_f.shape[-1] <= 1:
            return s_f.sum() * 0.0

        legal_cnt = legal.sum(dim=-1)
        active_row = valid_row & (legal_cnt >= 2)
        active_legal = legal & active_row.unsqueeze(-1)

        fallback_mask = torch.zeros_like(legal)
        fallback_mask[..., 0] = True
        safe_legal = torch.where(active_row.unsqueeze(-1), active_legal, fallback_mask)

        t = max(float(temperature), 1e-4)
        zeros_s = torch.zeros_like(s_f)
        s_clean = torch.where(active_legal, s_f, zeros_s)
        t_clean = torch.where(
            active_legal,
            torch.nan_to_num(t_f, nan=0.0, posinf=0.0, neginf=0.0),
            zeros_s,
        )

        neg_inf_fill = torch.full_like(s_clean, -1e9)
        s_scaled = torch.where(safe_legal, (s_clean / t).clamp(-1e4, 1e4), neg_inf_fill)
        t_scaled = torch.where(safe_legal, (t_clean / t).clamp(-1e4, 1e4), neg_inf_fill)

        t_probs = F.softmax(t_scaled, dim=-1)
        t_log_probs = F.log_softmax(t_scaled, dim=-1)
        s_log_probs = F.log_softmax(s_scaled, dim=-1)

        t_p_masked = torch.where(active_legal, t_probs, zeros_s)
        diff_lp = torch.where(active_legal, t_log_probs - s_log_probs, zeros_s)
        kl_per_row = (t_p_masked * diff_lp).sum(dim=-1).clamp(min=0.0) * (t * t)
        kl_per_row = torch.where(active_row, kl_per_row, torch.zeros_like(kl_per_row))

        denom = active_row.float().sum().clamp(min=1.0)
        return kl_per_row.sum() / denom


def freeze_unused_bc_aux_heads(model: PureCivFormer) -> None:
    """Freeze BC-only auxiliary heads unused in GPU RL so AdamW and DDP
    (`find_unused_parameters=False`) never track dead BC parameters.
    """
    th = model.training_heads
    for name in (
        "v_shape_head",
        "rank_head",
        "aux_trunk",
        "clock_head",
        "win_type_head",
        "vts_future_head",
        "ent_aux_fc1",
        "ent_aux_fc2",
        "mask_recon_fc1",
        "mask_recon_fc2",
    ):
        mod = getattr(th, name, None)
        if mod is not None:
            for p in mod.parameters():
                p.requires_grad_(False)
    if hasattr(th, "mask_token_emb"):
        th.mask_token_emb.requires_grad_(False)


WORLD_BACKBONE_ATTRS: Tuple[str, ...] = (
    "world_in_fc1",
    "world_in_fc2",
    "world_type_emb",
    "world_in_norm",
    "mem_to_tok",
    "plan_fc1",
    "plan_fc2",
    "plan_basis",
    "world_blocks",
    "world_final_norm",
    "world_pma",
    "mem_gru",
)


def freeze_world_backbone(model: PureCivFormer) -> int:
    """Freeze shared world-encoder backbone (strictly requires_grad=False so AdamW
    applies exact 0.0 momentum & 0.0 weight decay), training only action-scoring + critic heads.
    """
    n_frozen = 0
    for attr in WORLD_BACKBONE_ATTRS:
        obj = getattr(model, attr, None)
        if isinstance(obj, nn.Parameter):
            obj.requires_grad_(False)
            n_frozen += obj.numel()
        elif isinstance(obj, nn.Module):
            for p in obj.parameters():
                p.requires_grad_(False)
                n_frozen += p.numel()
    return n_frozen


def _unpack_rel_2bit_gpu(rel_packed: torch.Tensor) -> torch.Tensor:
    """Unpack `[B, 1024]` uint8 2-bit relation codes -> `[B, 64, 64]` uint8 on device."""
    B = int(rel_packed.shape[0])
    p = rel_packed.to(dtype=torch.uint8)
    b0 = p & 0x03
    b1 = (p >> 2) & 0x03
    b2 = (p >> 4) & 0x03
    b3 = (p >> 6) & 0x03
    return torch.stack((b0, b1, b2, b3), dim=-1).reshape(B, 64, 64)


class RealBNWPreservationBank:
    """GPU-resident real-BNW `.fct1` decision bank with precomputed frozen reference logits
    across all 15 subsystems for zero-forgetting KL preservation during GPU RL.
    """

    def __init__(
        self,
        bank_path: Union[str, os.PathLike[str]],
        ref_model: PureCivFormer,
        device: torch.device,
        use_bf16: bool = True,
    ) -> None:
        p = Path(bank_path)
        if str(p).endswith(".pt"):
            raw = torch.load(p, map_location="cpu", weights_only=False)
            data = {k: (v.numpy() if isinstance(v, torch.Tensor) else np.asarray(v)) for k, v in raw.items()}
        else:
            with np.load(p) as z:
                data = {k: z[k] for k in z.files}

        self.device = device
        self.N = int(data["sub_id"].shape[0])
        self.K = int(data["cand_mask"].shape[1])
        feat_dt = torch.bfloat16 if (use_bf16 and device.type == "cuda") else torch.float32

        self.world_feat = torch.from_numpy(data["world_feat"].astype(np.float32, copy=False)).to(device=device, dtype=feat_dt)
        self.world_type = torch.from_numpy(data["world_type"].astype(np.uint8, copy=False)).to(device=device)
        self.world_mask = torch.from_numpy(data["world_mask"].astype(np.bool_, copy=False)).to(device=device)
        self.world_hex_qr = torch.from_numpy(data["world_hex_qr"].astype(np.int16, copy=False)).to(device=device)
        if "world_rel_packed" in data:
            self.world_rel_packed: Optional[torch.Tensor] = torch.from_numpy(
                data["world_rel_packed"].astype(np.uint8, copy=False)
            ).to(device=device)
            self.world_rel_full: Optional[torch.Tensor] = None
        else:
            self.world_rel_packed = None
            self.world_rel_full = torch.from_numpy(data["world_rel"].astype(np.uint8, copy=False)).to(device=device)
        self.mem_prev = torch.from_numpy(data["mem_prev"].astype(np.float32, copy=False)).to(device=device, dtype=feat_dt)
        self.act_feat = torch.from_numpy(data["act_feat"].astype(np.float32, copy=False)).to(device=device, dtype=feat_dt)
        self.act_qr = torch.from_numpy(data["act_qr"].astype(np.int16, copy=False)).to(device=device)
        self.sub_id = torch.from_numpy(data["sub_id"].astype(np.uint8, copy=False)).to(device=device)
        self.cand_feat = torch.from_numpy(data["cand_feat"].astype(np.float32, copy=False)).to(device=device, dtype=feat_dt)
        self.cand_verb = torch.from_numpy(data["cand_verb"].astype(np.uint8, copy=False)).to(device=device)
        self.cand_ptr = torch.from_numpy(data["cand_ptr"].astype(np.int8, copy=False)).to(device=device)
        self.cand_rel_qr = torch.from_numpy(data["cand_rel_qr"].astype(np.int16, copy=False)).to(device=device)
        self.cand_mask = torch.from_numpy(data["cand_mask"].astype(np.bool_, copy=False)).to(device=device)

        mw_arr = data["map_w"].astype(np.int64) if "map_w" in data else np.full((self.N,), 66, dtype=np.int64)
        uniq_mw = np.unique(mw_arr)
        self.map_w = int(uniq_mw[0]) if len(uniq_mw) == 1 else int(np.bincount(np.maximum(mw_arr, 0)).argmax())

        self.ref_logits = torch.empty((self.N, self.K), dtype=torch.float32, device=device)
        was_train = ref_model.training
        ref_model.eval()
        with torch.no_grad():
            bs = 512
            for s in range(0, self.N, bs):
                e = min(self.N, s + bs)
                wrel = (
                    _unpack_rel_2bit_gpu(self.world_rel_packed[s:e])
                    if self.world_rel_packed is not None
                    else self.world_rel_full[s:e]
                )
                H_w, _, _ = ref_model.encode_world(
                    self.world_feat[s:e].float(),
                    self.world_type[s:e],
                    self.world_mask[s:e],
                    self.world_hex_qr[s:e],
                    world_rel=wrel,
                    mem_prev=self.mem_prev[s:e].float(),
                    map_w=self.map_w,
                    use_sdpa=True,
                )
                lg = ref_model.score_actions(
                    H_w,
                    self.world_mask[s:e],
                    self.world_hex_qr[s:e],
                    self.act_feat[s:e].float(),
                    self.act_qr[s:e],
                    self.sub_id[s:e],
                    self.cand_feat[s:e].float(),
                    self.cand_verb[s:e],
                    self.cand_ptr[s:e],
                    self.cand_rel_qr[s:e],
                    self.cand_mask[s:e],
                    map_w=self.map_w,
                    use_sdpa=True,
                )
                self.ref_logits[s:e] = lg.float()
        if was_train:
            ref_model.train()

    def sample_kl_loss(
        self,
        student_model: PureCivFormer,
        batch_size: int,
        *,
        use_bf16: bool = True,
        freeze_backbone: bool = False,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        b = min(int(batch_size), self.N)
        idx = torch.randint(0, self.N, (b,), device=self.device)
        wrel = (
            _unpack_rel_2bit_gpu(self.world_rel_packed[idx])
            if self.world_rel_packed is not None
            else self.world_rel_full[idx]
        )
        wf = self.world_feat[idx] if use_bf16 else self.world_feat[idx].float()
        mp = self.mem_prev[idx] if use_bf16 else self.mem_prev[idx].float()
        af = self.act_feat[idx] if use_bf16 else self.act_feat[idx].float()
        cf = self.cand_feat[idx] if use_bf16 else self.cand_feat[idx].float()
        with _autocast_ctx(self.device, use_bf16):
            if freeze_backbone:
                with torch.no_grad():
                    H_w, _, _ = student_model.encode_world(
                        wf,
                        self.world_type[idx],
                        self.world_mask[idx],
                        self.world_hex_qr[idx],
                        world_rel=wrel,
                        mem_prev=mp,
                        map_w=self.map_w,
                        use_sdpa=True,
                    )
            else:
                H_w, _, _ = student_model.encode_world(
                    wf,
                    self.world_type[idx],
                    self.world_mask[idx],
                    self.world_hex_qr[idx],
                    world_rel=wrel,
                    mem_prev=mp,
                    map_w=self.map_w,
                    use_sdpa=True,
                )
            s_logits = student_model.score_actions(
                H_w,
                self.world_mask[idx],
                self.world_hex_qr[idx],
                af,
                self.act_qr[idx],
                self.sub_id[idx],
                cf,
                self.cand_verb[idx],
                self.cand_ptr[idx],
                self.cand_rel_qr[idx],
                self.cand_mask[idx],
                map_w=self.map_w,
                use_sdpa=True,
            )
        valid_all = torch.ones((b,), dtype=torch.bool, device=self.device)
        return _masked_distill_kl_fp32(
            s_logits,
            self.ref_logits[idx],
            self.cand_mask[idx],
            valid_all,
            temperature=temperature,
        )


__all__ = [
    "WORLD_BACKBONE_ATTRS",
    "RealBNWPreservationBank",
    "_autocast_ctx",
    "_masked_distill_kl_fp32",
    "_unpack_rel_2bit_gpu",
    "freeze_unused_bc_aux_heads",
    "freeze_world_backbone",
]
