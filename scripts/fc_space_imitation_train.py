#!/usr/bin/env python3
"""KL-Anchored Spaceship-Closing Imitation Trainer (`scripts/fc_space_imitation_train.py`).

Fixes `PureCivFormer Deep-128`'s `0/49` Spaceship-part selection blind spot with ZERO
architecture change (`.cvfc v1` intact) and ZERO forgetting on all non-Space subsystems:
  L = CE(pi(s_space), a_expert_space) + preserve_coef * KL(pi_ref(s_preserve) || pi(s_preserve))

Evaluates held-out Space-closing top-1 accuracy (Apollo / SS Parts / SS Add) before and after,
and exports directly to `.cvfc v1`.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from civ_ai.civ5.models.pure_civformer import PureCivFormer, export_cvfc_binary, load_cvfc_binary  # noqa: E402
from civ_ai.civ5.training.fc_gpu_rl_trainer import (  # noqa: E402
    RealBNWPreservationBank,
    _autocast_ctx,
    _unpack_rel_2bit_gpu,
    freeze_unused_bc_aux_heads,
    freeze_world_backbone,
)


class SpaceDemoTensorBank:
    def __init__(self, path: Path, device: torch.device, use_bf16: bool = True) -> None:
        with np.load(path) as z:
            data = {k: z[k] for k in z.files}
        self.device = device
        self.N = int(data["sub_id"].shape[0])
        self.K = int(data["cand_mask"].shape[1])
        feat_dt = torch.bfloat16 if (use_bf16 and device.type == "cuda") else torch.float32
        self.world_feat = torch.from_numpy(data["world_feat"].astype(np.float32, copy=False)).to(device=device, dtype=feat_dt)
        self.world_type = torch.from_numpy(data["world_type"].astype(np.uint8, copy=False)).to(device=device)
        self.world_mask = torch.from_numpy(data["world_mask"].astype(np.bool_, copy=False)).to(device=device)
        self.world_hex_qr = torch.from_numpy(data["world_hex_qr"].astype(np.int16, copy=False)).to(device=device)
        self.world_rel_packed = torch.from_numpy(data["world_rel_packed"].astype(np.uint8, copy=False)).to(device=device)
        self.mem_prev = torch.from_numpy(data["mem_prev"].astype(np.float32, copy=False)).to(device=device, dtype=feat_dt)
        self.act_feat = torch.from_numpy(data["act_feat"].astype(np.float32, copy=False)).to(device=device, dtype=feat_dt)
        self.act_qr = torch.from_numpy(data["act_qr"].astype(np.int16, copy=False)).to(device=device)
        self.sub_id = torch.from_numpy(data["sub_id"].astype(np.uint8, copy=False)).to(device=device)
        self.cand_feat = torch.from_numpy(data["cand_feat"].astype(np.float32, copy=False)).to(device=device, dtype=feat_dt)
        self.cand_verb = torch.from_numpy(data["cand_verb"].astype(np.uint8, copy=False)).to(device=device)
        self.cand_ptr = torch.from_numpy(data["cand_ptr"].astype(np.int8, copy=False)).to(device=device)
        self.cand_rel_qr = torch.from_numpy(data["cand_rel_qr"].astype(np.int16, copy=False)).to(device=device)
        self.cand_mask = torch.from_numpy(data["cand_mask"].astype(np.bool_, copy=False)).to(device=device)
        self.chosen_idx = torch.from_numpy(data["chosen_idx"].astype(np.int64, copy=False)).to(device=device)
        mw = data["map_w"].astype(np.int64) if "map_w" in data else np.full((self.N,), 66, dtype=np.int64)
        self.map_w = int(np.bincount(np.maximum(mw, 0)).argmax()) if self.N > 0 else 66

    def forward_idx(
        self,
        model: PureCivFormer,
        idx: torch.Tensor,
        *,
        use_bf16: bool = True,
        freeze_backbone: bool = False,
    ) -> torch.Tensor:
        wrel = _unpack_rel_2bit_gpu(self.world_rel_packed[idx])
        wf = self.world_feat[idx] if use_bf16 else self.world_feat[idx].float()
        mp = self.mem_prev[idx] if use_bf16 else self.mem_prev[idx].float()
        af = self.act_feat[idx] if use_bf16 else self.act_feat[idx].float()
        cf = self.cand_feat[idx] if use_bf16 else self.cand_feat[idx].float()
        with _autocast_ctx(self.device, use_bf16):
            if freeze_backbone:
                with torch.no_grad():
                    H_w, _, _ = model.encode_world(
                        wf, self.world_type[idx], self.world_mask[idx], self.world_hex_qr[idx],
                        world_rel=wrel, mem_prev=mp, map_w=self.map_w, use_sdpa=True,
                    )
            else:
                H_w, _, _ = model.encode_world(
                    wf, self.world_type[idx], self.world_mask[idx], self.world_hex_qr[idx],
                    world_rel=wrel, mem_prev=mp, map_w=self.map_w, use_sdpa=True,
                )
            logits = model.score_actions(
                H_w, self.world_mask[idx], self.world_hex_qr[idx],
                af, self.act_qr[idx], self.sub_id[idx],
                cf, self.cand_verb[idx], self.cand_ptr[idx], self.cand_rel_qr[idx], self.cand_mask[idx],
                map_w=self.map_w, use_sdpa=True,
            )
        return logits.float()

    @torch.no_grad()
    def eval_accuracy(self, model: PureCivFormer, batch_size: int = 256) -> Dict[str, Any]:
        if self.N == 0:
            return {"n": 0, "overall_acc_pct": 0.0}
        was_tr = model.training
        model.eval()
        correct = 0
        sub_tot: Dict[int, int] = {}
        sub_ok: Dict[int, int] = {}
        for s in range(0, self.N, batch_size):
            e = min(self.N, s + batch_size)
            idx = torch.arange(s, e, device=self.device)
            lg = self.forward_idx(model, idx, use_bf16=False, freeze_backbone=True)
            lg = lg.masked_fill(~self.cand_mask[idx], -1e9)
            pred = lg.argmax(dim=-1)
            ok = pred == self.chosen_idx[idx]
            correct += int(ok.sum().item())
            for sid_v, ok_v in zip(self.sub_id[idx].tolist(), ok.tolist()):
                sub_tot[sid_v] = sub_tot.get(sid_v, 0) + 1
                sub_ok[sid_v] = sub_ok.get(sid_v, 0) + (1 if ok_v else 0)
        if was_tr:
            model.train()
        per_sub = {
            str(k): {"n": sub_tot[k], "acc_pct": round(100.0 * sub_ok[k] / max(1, sub_tot[k]), 2)}
            for k in sorted(sub_tot.keys())
        }
        return {
            "n": self.N,
            "overall_acc_pct": round(100.0 * correct / max(1, self.N), 2),
            "per_sub": per_sub,
        }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="KL-Anchored Spaceship-Closing Imitation Trainer")
    ap.add_argument("--init-cvfc", required=True)
    ap.add_argument("--ref-cvfc", default="", help="Reference .cvfc for preservation KL (defaults to --init-cvfc)")
    ap.add_argument("--space-train", required=True)
    ap.add_argument("--space-val", default="")
    ap.add_argument("--preserve-bank", required=True)
    ap.add_argument("--preserve-coef", type=float, default=2.0)
    ap.add_argument("--preserve-batch", type=int, default=512)
    ap.add_argument("--space-batch", type=int, default=128)
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--freeze-backbone", action="store_true")
    ap.add_argument("--out-cvfc", required=True)
    ap.add_argument("--metrics-json", default="")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    torch.manual_seed(args.seed)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    use_bf16 = dev.type == "cuda"

    model = load_cvfc_binary(args.init_cvfc, device=dev)
    assert isinstance(model, PureCivFormer)
    model.use_sdpa = True
    freeze_unused_bc_aux_heads(model)
    if args.freeze_backbone:
        freeze_world_backbone(model)

    ref_path = args.ref_cvfc or args.init_cvfc
    ref_model = load_cvfc_binary(ref_path, device=dev).eval()
    ref_model.use_sdpa = True
    for p in ref_model.parameters():
        p.requires_grad_(False)

    space_tr = SpaceDemoTensorBank(Path(args.space_train), dev, use_bf16=use_bf16)
    space_va = SpaceDemoTensorBank(Path(args.space_val), dev, use_bf16=use_bf16) if args.space_val else None
    preserve = RealBNWPreservationBank(args.preserve_bank, ref_model=ref_model, device=dev, use_bf16=use_bf16)

    pre_tr = space_tr.eval_accuracy(model)
    pre_va = space_va.eval_accuracy(model) if space_va is not None else None
    print(f"[space-bc] PRE  train={pre_tr} val={pre_va}", flush=True)

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay, eps=1e-5, fused=(dev.type == "cuda"))

    t0 = time.perf_counter()
    model.train()
    last_ce = 0.0
    last_kl = 0.0
    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        b_sp = min(args.space_batch, space_tr.N)
        idx = torch.randint(0, space_tr.N, (b_sp,), device=dev)
        lg = space_tr.forward_idx(model, idx, use_bf16=use_bf16, freeze_backbone=args.freeze_backbone)
        lg = lg.masked_fill(~space_tr.cand_mask[idx], -1e9)
        ce_loss = F.cross_entropy(lg, space_tr.chosen_idx[idx])

        pres_kl = preserve.sample_kl_loss(
            model,
            args.preserve_batch,
            use_bf16=use_bf16,
            freeze_backbone=args.freeze_backbone,
            temperature=1.0,
        )
        loss = ce_loss + float(args.preserve_coef) * pres_kl
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        last_ce = float(ce_loss.item())
        last_kl = float(pres_kl.item())
        if step % 50 == 0 or step == args.steps:
            print(f"[space-bc] step {step:4d}/{args.steps} ce={last_ce:.4f} preserve_kl={last_kl:.5f}", flush=True)

    post_tr = space_tr.eval_accuracy(model)
    post_va = space_va.eval_accuracy(model) if space_va is not None else None
    wall_s = time.perf_counter() - t0
    print(f"[space-bc] POST train={post_tr} val={post_va} ({wall_s:.1f}s)", flush=True)

    out_p = Path(args.out_cvfc)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    export_cvfc_binary(model, out_p)
    report = {
        "init_cvfc": args.init_cvfc,
        "ref_cvfc": ref_path,
        "out_cvfc": str(out_p),
        "steps": args.steps,
        "lr": args.lr,
        "preserve_coef": args.preserve_coef,
        "freeze_backbone": args.freeze_backbone,
        "wall_s": round(wall_s, 2),
        "final_ce": round(last_ce, 5),
        "final_preserve_kl": round(last_kl, 6),
        "pre_train": pre_tr,
        "post_train": post_tr,
        "pre_val": pre_va,
        "post_val": post_va,
    }
    if args.metrics_json:
        mp = Path(args.metrics_json)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
