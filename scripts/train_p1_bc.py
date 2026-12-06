#!/usr/bin/env python3
"""Production P1 Behavioral Cloning Trainer for PureCivFormer Deep-128 (6W+2A) & DeepSets Control.

Loads merged BCDataset `.fct1` shards from P0, splits train/val by disjoint game_id,
trains in BF16 on A100 with domain-balanced sampling + macro AWBC + temperature calibration,
enforces the Hard Epoch-1 Attention-Wakeup Gate (`world_ablation_flip >= 20%`),
and exports both PyTorch `.pt` checkpoint and C++ `.cvfc` binary weights.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from civ_ai.civ5.models.pure_civformer import (
    DeepSetsPoolNet,
    PureCivFormer,
    export_cvfc_binary,
)
from civ_ai.civ5.training.pure_civformer_bc import (
    BCTrainConfig,
    DecisionRecord,
    PureCivFormerBCDataset,
    PureCivFormerBCTrainer,
    WorldEpochRecord,
    read_fct1_shard,
)


def _log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S", time.gmtime())
    print(f"[{ts}] [p1-bc] {msg}", flush=True)


def build_model(
    arch: str,
    *,
    d_model: int = 128,
    n_heads: int = 4,
    world_layers: int = 6,
    action_layers: int = 2,
    d_ffn: int = 384,
    d_mem: int = 64,
) -> torch.nn.Module:
    if arch == "pure_civformer":
        return PureCivFormer(
            d_model=d_model,
            n_heads=n_heads,
            world_layers=world_layers,
            action_layers=action_layers,
            d_ffn_world=d_ffn,
            d_ffn_action=d_ffn,
            d_mem=d_mem,
        )
    if arch == "deepsets":
        # Parameter-matched control (~2.19M inference params at d=128, 6W+2A)
        ds_ffn = 456 if (d_model == 128 and world_layers == 6 and d_ffn == 384) else d_ffn
        return DeepSetsPoolNet(
            d_model=d_model,
            world_layers=world_layers,
            action_layers=action_layers,
            d_ffn_world=ds_ffn,
            d_ffn_action=ds_ffn,
            d_mem=d_mem,
        )
    raise ValueError(f"Unknown arch: {arch}")


def load_shards_train_val(
    shard_dir: Path,
    val_frac: float = 0.05,
    max_shards: int = 0,
) -> Tuple[PureCivFormerBCDataset, PureCivFormerBCDataset, Dict]:
    paths = sorted(
        p for p in shard_dir.glob("shard_*.fct1*")
        if p.is_file()
    )
    if not paths:
        raise FileNotFoundError(f"No shard_*.fct1* files found in {shard_dir}")
    if max_shards > 0:
        paths = paths[:max_shards]

    t0 = time.perf_counter()
    train_epochs: List[WorldEpochRecord] = []
    train_decs: List[DecisionRecord] = []
    val_epochs: List[WorldEpochRecord] = []
    val_decs: List[DecisionRecord] = []
    global_game_offset = 0

    for idx, p in enumerate(paths):
        eps, decs = read_fct1_shard(p)
        if not eps or not decs:
            continue
        # Partition games cleanly into train vs val deterministically by global game_id
        max_gid = max(e.game_id for e in eps)
        ep_map_train: Dict[int, int] = {}
        ep_map_val: Dict[int, int] = {}
        val_mod = max(2, int(round(1.0 / max(val_frac, 1e-3))))

        for local_e_idx, e in enumerate(eps):
            gid = global_game_offset + int(e.game_id)
            e.game_id = gid
            if (gid % val_mod) == (val_mod - 1):
                ep_map_val[local_e_idx] = len(val_epochs)
                val_epochs.append(e)
            else:
                ep_map_train[local_e_idx] = len(train_epochs)
                train_epochs.append(e)

        for d in decs:
            if d.epoch_idx in ep_map_val:
                d.epoch_idx = ep_map_val[d.epoch_idx]
                val_decs.append(d)
            elif d.epoch_idx in ep_map_train:
                d.epoch_idx = ep_map_train[d.epoch_idx]
                train_decs.append(d)

        global_game_offset += max_gid + 1
        if (idx + 1) % 5 == 0 or (idx + 1) == len(paths):
            _log(
                f"loaded {idx + 1}/{len(paths)} shards in {time.perf_counter() - t0:.1f}s: "
                f"train={len(train_decs):,} decs ({len(train_epochs):,} eps) | "
                f"val={len(val_decs):,} decs ({len(val_epochs):,} eps)"
            )

    if not val_decs:
        # Fallback split if tiny dataset
        cut = max(1, int(len(train_epochs) * (1.0 - val_frac)))
        val_epochs = train_epochs[cut:]
        train_epochs = train_epochs[:cut]
        val_decs = [d for d in train_decs if d.epoch_idx >= cut]
        for d in val_decs:
            d.epoch_idx -= cut
        train_decs = [d for d in train_decs if d.epoch_idx < cut]

    train_ds = PureCivFormerBCDataset(train_epochs, train_decs)
    val_ds = PureCivFormerBCDataset(val_epochs, val_decs)
    stats = {
        "num_shards": len(paths),
        "train_epochs": len(train_epochs),
        "train_decisions": len(train_decs),
        "val_epochs": len(val_epochs),
        "val_decisions": len(val_decs),
        "train_domain_counts": train_ds.domain_counts(),
    }
    return train_ds, val_ds, stats


def main() -> int:
    ap = argparse.ArgumentParser(description="P1 BC Trainer for PureCivFormer Deep-128 & DeepSets")
    ap.add_argument("--shard-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--arch", choices=("pure_civformer", "deepsets"), default="pure_civformer")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--world-layers", type=int, default=6)
    ap.add_argument("--action-layers", type=int, default=2)
    ap.add_argument("--d-ffn", type=int, default=384)
    ap.add_argument("--d-mem", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--steps-per-epoch", type=int, default=0, help="0 = full pass over dataset")
    ap.add_argument("--peak-lr", type=float, default=5e-4)
    ap.add_argument("--min-lr", type=float, default=5e-5)
    ap.add_argument("--warmup-steps", type=int, default=200)
    ap.add_argument("--aux-weight", type=float, default=0.25)
    ap.add_argument("--max-shards", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    train_ds, val_ds, data_stats = load_shards_train_val(args.shard_dir, max_shards=args.max_shards)
    _log(f"dataset ready: {json.dumps(data_stats)}")

    model = build_model(
        args.arch,
        d_model=args.d_model,
        n_heads=args.n_heads,
        world_layers=args.world_layers,
        action_layers=args.action_layers,
        d_ffn=args.d_ffn,
        d_mem=args.d_mem,
    )
    n_params = sum(p.numel() for p in model.parameters())
    _log(
        f"model arch={args.arch} d={args.d_model} {args.world_layers}W+{args.action_layers}A "
        f"params={n_params:,} ({n_params/1e6:.3f}M) device={args.device}"
    )

    # Cap steps per epoch if dataset is massive so 3 epochs finish cleanly in ~20-25 min
    eff_steps = args.steps_per_epoch if args.steps_per_epoch > 0 else max(
        200, min(2000, len(train_ds) // max(1, args.batch_size))
    )
    cfg = BCTrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        steps_per_epoch=eff_steps,
        peak_lr=args.peak_lr,
        min_lr=args.min_lr,
        warmup_steps=min(args.warmup_steps, max(50, eff_steps // 4)),
        aux_weight=args.aux_weight,
        use_bf16=True,
        calibrate_temps=True,
        seed=args.seed,
    )
    _log(f"starting fit: epochs={cfg.epochs} batch_size={cfg.batch_size} steps/epoch={eff_steps}")

    t0 = time.perf_counter()
    trainer = PureCivFormerBCTrainer(model, config=cfg, device=args.device)

    arch_kwargs = {
        "arch": args.arch,
        "d_model": args.d_model,
        "n_heads": args.n_heads,
        "world_layers": args.world_layers,
        "action_layers": args.action_layers,
        "d_ffn": args.d_ffn,
        "d_mem": args.d_mem,
    }

    def _save_epoch_ckpt(ep: int, mdl: torch.nn.Module, ep_rec: Dict, _gate: object) -> None:
        sd_cpu = {k: v.detach().cpu() for k, v in mdl.state_dict().items()}
        ep_pt = args.out_dir / f"bc_{args.arch}_ep{ep}.pt"
        torch.save({"arch": args.arch, "arch_kwargs": arch_kwargs, "state_dict": sd_cpu, "epoch": ep, "metrics": ep_rec}, ep_pt)
        # Also export .cvfc immediately so Spot preemption NEVER loses a trained epoch!
        mdl_tmp = build_model(
            args.arch, d_model=args.d_model, n_heads=args.n_heads,
            world_layers=args.world_layers, action_layers=args.action_layers,
            d_ffn=args.d_ffn, d_mem=args.d_mem,
        )
        mdl_tmp.load_state_dict(sd_cpu, strict=True)
        mdl_tmp.eval()
        export_cvfc_binary(mdl_tmp, args.out_dir / f"bc_{args.arch}_ep{ep}.cvfc")
        _log(f"saved Spot-safe epoch checkpoint: {ep_pt.name} & bc_{args.arch}_ep{ep}.cvfc")

    result = trainer.fit(train_ds, val_ds, on_epoch_end=_save_epoch_ckpt)
    wall_s = time.perf_counter() - t0

    for h in result["history"]:
        _log(
            f"Epoch {h['epoch']}: loss={h['loss_total']:.4f} (pol={h['loss_policy']:.4f} val={h['loss_val']:.4f}) "
            f"train_top1={h['top1']*100:.1f}% val_macro_top1={h['val_macro_top1_pct']:.1f}% "
            f"ablation_flip={h['val_ablation_flip_pct']:.1f}% shuffle_flip={h['val_shuffle_flip_pct']:.1f}% "
            f"wakeup_pass={h['wakeup_passed']} hard_alarm={h['wakeup_hard_alarm']}"
        )

    final_gate = result["final_gate"]
    ep1_gate = result["epoch1_gate"]
    _log(
        f"DONE in {wall_s:.1f}s | final ablation_flip={final_gate.world_ablation_flip_pct:.1f}% "
        f"shuffle_flip={final_gate.world_shuffle_flip_pct:.1f}% "
        f"attn_H={final_gate.attn_entropy_mean} emp_mass={final_gate.max_emp_attn_mass} "
        f"alarms={final_gate.alarms}"
    )

    # Save PyTorch checkpoint + C++ CVFC binary
    model_cpu = model.cpu().eval()
    arch_kwargs = {
        "arch": args.arch,
        "d_model": args.d_model,
        "n_heads": args.n_heads,
        "world_layers": args.world_layers,
        "action_layers": args.action_layers,
        "d_ffn": args.d_ffn,
        "d_mem": args.d_mem,
    }
    pt_path = args.out_dir / f"bc_{args.arch}.pt"
    cvfc_path = args.out_dir / f"bc_{args.arch}.cvfc"
    torch.save(
        {
            "arch": args.arch,
            "arch_kwargs": arch_kwargs,
            "state_dict": model_cpu.state_dict(),
            "history": result["history"],
            "epoch1_gate": ep1_gate.to_dict() if ep1_gate else None,
            "final_gate": final_gate.to_dict() if final_gate else None,
            "data_stats": data_stats,
        },
        pt_path,
    )
    export_cvfc_binary(model_cpu, cvfc_path)

    report = {
        "arch": args.arch,
        "arch_kwargs": arch_kwargs,
        "params": n_params,
        "wall_s": round(wall_s, 1),
        "pt_path": str(pt_path),
        "cvfc_path": str(cvfc_path),
        "cvfc_bytes": cvfc_path.stat().st_size,
        "data_stats": data_stats,
        "history": result["history"],
        "epoch1_gate": ep1_gate.to_dict() if ep1_gate else None,
        "final_gate": final_gate.to_dict() if final_gate else None,
    }
    (args.out_dir / f"bc_{args.arch}_report.json").write_text(json.dumps(report, indent=2))
    _log(f"saved {pt_path} & {cvfc_path} ({cvfc_path.stat().st_size / (1024*1024):.2f} MiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
