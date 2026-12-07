#!/usr/bin/env python3
"""Deep-128 -> Lite-64 Masked-Logit Distillation (`scripts/fc_distill_lite64.py`).

Tests dollar-matched `Deep-128` vs distilled `Lite-64` (`make_pure_civformer_lite()`)
by distilling a frozen `Deep-128` teacher across the 15-subsystem Real-BNW Preservation Bank,
Real-BNW RL trajectories, and Live V2 Space-Closing Bank, exporting standard `.cvfc v1`.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for p in (str(SRC_ROOT), str(SCRIPTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from civ_ai.civ5.models.pure_civformer import (  # noqa: E402
    PureCivFormer,
    export_cvfc_binary,
    load_cvfc_binary,
    make_pure_civformer_lite,
)
from civ_ai.civ5.training.fc_gpu_rl_trainer import (  # noqa: E402
    RealBNWPreservationBank,
    _autocast_ctx,
    freeze_unused_bc_aux_heads,
)
from fc_space_imitation_train import SpaceDemoTensorBank  # noqa: E402


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Distill Deep-128 teacher into PureCivFormer Lite-64")
    ap.add_argument("--teacher-cvfc", required=True)
    ap.add_argument("--preserve-bank", required=True)
    ap.add_argument("--rl-batch", default="")
    ap.add_argument("--space-train", default="")
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out-cvfc", required=True)
    ap.add_argument("--metrics-json", default="")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    torch.manual_seed(args.seed)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    use_bf16 = dev.type == "cuda"

    teacher = load_cvfc_binary(args.teacher_cvfc, device=dev).eval()
    assert isinstance(teacher, PureCivFormer)
    teacher.use_sdpa = True
    for p in teacher.parameters():
        p.requires_grad_(False)

    student = make_pure_civformer_lite().to(dev)
    student.use_sdpa = True
    freeze_unused_bc_aux_heads(student)
    n_params = student.count_inference_params()
    t_params = teacher.count_inference_params()
    print(f"[distill-lite64] teacher={t_params:,} params -> student Lite-64={n_params:,} params ({t_params/max(1,n_params):.2f}x smaller)", flush=True)

    pres_bank = RealBNWPreservationBank(args.preserve_bank, ref_model=teacher, device=dev, use_bf16=use_bf16)
    rl_bank = RealBNWPreservationBank(args.rl_batch, ref_model=teacher, device=dev, use_bf16=use_bf16) if args.rl_batch else None
    sp_bank = SpaceDemoTensorBank(Path(args.space_train), dev, use_bf16=use_bf16) if args.space_train else None

    trainable = [p for p in student.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4, eps=1e-5, fused=(dev.type == "cuda"))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.steps), eta_min=args.lr * 0.05)

    t0 = time.perf_counter()
    student.train()
    last_kl = 0.0
    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        kl = pres_bank.sample_kl_loss(student, args.batch_size, use_bf16=use_bf16, temperature=1.5)
        loss = kl
        if rl_bank is not None:
            kl_rl = rl_bank.sample_kl_loss(student, args.batch_size, use_bf16=use_bf16, temperature=1.5)
            loss = 0.5 * loss + 0.5 * kl_rl
        if sp_bank is not None:
            sp_idx = torch.randint(0, sp_bank.N, (min(128, sp_bank.N),), device=dev)
            orig_t0 = sp_bank.world_feat[sp_idx, 0, 0].clone()
            aug_t = torch.empty((sp_idx.shape[0],), device=dev, dtype=orig_t0.dtype).uniform_(0.15, 0.98)
            use_aug = torch.rand((sp_idx.shape[0],), device=dev) < 0.70
            sp_bank.world_feat[sp_idx, 0, 0] = torch.where(use_aug, aug_t, orig_t0)
            sp_lg = sp_bank.forward_idx(student, sp_idx, use_bf16=use_bf16)
            sp_bank.world_feat[sp_idx, 0, 0] = orig_t0
            sp_lg = sp_lg.masked_fill(~sp_bank.cand_mask[sp_idx], -1e9)
            loss = loss + 0.20 * F.cross_entropy(sp_lg, sp_bank.chosen_idx[sp_idx])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        sched.step()
        last_kl = float(kl.item())
        if step % 200 == 0 or step == args.steps:
            print(f"[distill-lite64] step {step:4d}/{args.steps} kl={last_kl:.5f} lr={sched.get_last_lr()[0]:.2e}", flush=True)

    wall_s = time.perf_counter() - t0
    out_p = Path(args.out_cvfc)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    export_cvfc_binary(student, out_p)
    rep = {
        "teacher_cvfc": args.teacher_cvfc,
        "out_cvfc": str(out_p),
        "student_params": n_params,
        "teacher_params": t_params,
        "steps": args.steps,
        "wall_s": round(wall_s, 2),
        "final_kl": round(last_kl, 5),
    }
    if args.metrics_json:
        Path(args.metrics_json).write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"[distill-lite64] Exported -> {out_p} ({wall_s:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
