#!/usr/bin/env python3
"""Fast A100 supervised schema transfer: distill B_v18_u150_v1 -> pure-factual FEAT_SCHEMA_V2.

Takes .fct1 streams recorded with CIV5_FC_FEAT_SCHEMA=1 + CIV5_FC_RECORD_V2_FEAT=1
(where action selection used u150 on v1 and recorded features are 100% pure raw FEAT_SCHEMA_V2)
and adapts PureCivFormer cleanly in ~60 seconds on A100 without lobotomizing unchanged subsystems.
"""
from __future__ import annotations

import argparse
import glob
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F

from civ_ai.civ5.models.pure_civformer import (
    PureCivFormer,
    export_cvfc_binary,
    load_cvfc_binary,
)
from civ_ai.civ5.training.fct1_stream_reader import read_cpp_fct1_stream


def load_dataset(fct1_glob: str, max_per_sub: int = 120_000) -> Dict[str, np.ndarray]:
    paths = sorted(glob.glob(fct1_glob))
    assert paths, f"No .fct1 files matched {fct1_glob}"

    by_sub: Dict[int, List[tuple]] = defaultdict(list)
    rng = random.Random(42)
    zero_mem = np.zeros((64,), dtype=np.float16)

    for p in paths:
        try:
            st = read_cpp_fct1_stream(p)
        except Exception as exc:
            print(f"[distill] skip {p}: {exc}", flush=True)
            continue
        w_map = {(w.seat, w.world_epoch_id): w for w in st.worlds}
        for d in st.decisions:
            if d.num_cands < 2 or d.chosen_idx < 0 or d.chosen_idx >= d.num_cands:
                continue
            w = w_map.get((d.seat, d.world_epoch_id))
            if w is None:
                continue
            lst = by_sub[int(d.sub_id)]
            mp = w.mem.astype(np.float16) if w.mem is not None else zero_mem
            item = (
                w.type_id,
                w.mask,
                w.feat.astype(np.float16),
                w.hex_qr,
                w.rel_id,
                mp,
                int(d.sub_id),
                d.act_feat.astype(np.float16),
                d.act_qr,
                d.cand_verb,
                d.cand_ptr,
                d.cand_rel_qr,
                d.cand_feat.astype(np.float16),
                int(d.num_cands),
                int(d.chosen_idx),
            )
            if len(lst) < max_per_sub:
                lst.append(item)
            else:
                j = rng.randrange(len(lst) + 1)
                if j < max_per_sub:
                    lst[j] = item

    samples: List[tuple] = []
    sub_counts: Dict[int, int] = {}
    for sub_id, lst in sorted(by_sub.items()):
        sub_counts[sub_id] = len(lst)
        if sub_id == 1:
            # Upweight CITY_PRODUCTION (2x) so v2 building/unit production adaptation is rock-solid
            samples.extend(lst * 2)
        elif sub_id in (11, 2, 9):
            rng.shuffle(lst)
            samples.extend(lst[:80_000])
        else:
            samples.extend(lst)

    rng.shuffle(samples)
    N = len(samples)
    print(f"[distill] loaded {N} balanced decisions from {len(paths)} files | raw sub_counts={sub_counts}", flush=True)

    w_type = np.zeros((N, 64), dtype=np.int64)
    w_mask = np.zeros((N, 64), dtype=np.bool_)
    w_feat = np.zeros((N, 64, 24), dtype=np.float16)
    w_hex = np.zeros((N, 64, 2), dtype=np.int16)
    w_rel = np.zeros((N, 64, 64), dtype=np.uint8)
    mem_prev = np.zeros((N, 64), dtype=np.float16)
    sub_id_arr = np.zeros((N,), dtype=np.int64)
    act_feat = np.zeros((N, 16), dtype=np.float16)
    act_qr = np.zeros((N, 2), dtype=np.int16)
    cand_verb = np.zeros((N, 64), dtype=np.int64)
    cand_ptr = np.zeros((N, 64), dtype=np.int64)
    cand_rel = np.zeros((N, 64, 2), dtype=np.int16)
    cand_feat = np.zeros((N, 64, 16), dtype=np.float16)
    cand_mask = np.zeros((N, 64), dtype=np.bool_)
    chosen = np.zeros((N,), dtype=np.int64)

    for i, s in enumerate(samples):
        wt, wm, wf, wh, wr, mp, sid, af, aqr, cv, cp, cr, cf, nc, ch = s
        w_type[i] = wt
        w_mask[i] = wm
        w_feat[i] = wf
        w_hex[i] = wh
        w_rel[i] = wr
        mem_prev[i] = mp
        sub_id_arr[i] = sid
        act_feat[i] = af
        act_qr[i] = aqr
        cand_verb[i, :nc] = cv[:nc]
        cand_ptr[i, :nc] = cp[:nc]
        cand_rel[i, :nc] = cr[:nc]
        cand_feat[i, :nc] = cf[:nc]
        cand_mask[i, :nc] = True
        chosen[i] = ch

    return {
        "w_type": w_type,
        "w_mask": w_mask,
        "w_feat": w_feat,
        "w_hex": w_hex,
        "w_rel": w_rel,
        "mem_prev": mem_prev,
        "sub_id": sub_id_arr,
        "act_feat": act_feat,
        "act_qr": act_qr,
        "cand_verb": cand_verb,
        "cand_ptr": cand_ptr,
        "cand_rel": cand_rel,
        "cand_feat": cand_feat,
        "cand_mask": cand_mask,
        "chosen": chosen,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-cvfc", required=True)
    ap.add_argument("--fct1-glob", required=True)
    ap.add_argument("--out-cvfc", required=True)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    t0 = time.monotonic()
    ds = load_dataset(args.fct1_glob)
    N = ds["chosen"].shape[0]
    n_val = min(16_384, max(2048, N // 20))
    n_tr = N - n_val

    device = torch.device(args.device)
    model: PureCivFormer = load_cvfc_binary(args.init_cvfc, device="cpu").to(device)
    with torch.no_grad():
        if model.world_type_emb.weight.shape[0] > 11:
            model.world_type_emb.weight[11].zero_()

    # Higher LR on cand_fc1 + action_blocks + logit_out, gentle 0.25x LR on world encoder
    fast_params, slow_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if any(k in name for k in ("cand_", "action_blocks", "logit_out", "sub_emb", "verb_emb", "act_")):
            fast_params.append(p)
        else:
            slow_params.append(p)

    opt = torch.optim.AdamW(
        [
            {"params": fast_params, "lr": args.lr, "weight_decay": 1e-4},
            {"params": slow_params, "lr": args.lr * 0.25, "weight_decay": 1e-4},
        ]
    )
    total_steps = args.epochs * ((n_tr + args.batch_size - 1) // args.batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps), eta_min=args.lr * 0.05)

    def _run_batch(idx: np.ndarray):
        wt = torch.from_numpy(ds["w_type"][idx]).to(device, non_blocking=True)
        wm = torch.from_numpy(ds["w_mask"][idx]).to(device, non_blocking=True)
        wf = torch.from_numpy(ds["w_feat"][idx]).to(device, dtype=torch.float32, non_blocking=True)
        wh = torch.from_numpy(ds["w_hex"][idx]).to(device, dtype=torch.long, non_blocking=True)
        wr = torch.from_numpy(ds["w_rel"][idx]).to(device, dtype=torch.long, non_blocking=True)
        mp = torch.from_numpy(ds["mem_prev"][idx]).to(device, dtype=torch.float32, non_blocking=True)
        sid = torch.from_numpy(ds["sub_id"][idx]).to(device, non_blocking=True)
        af = torch.from_numpy(ds["act_feat"][idx]).to(device, dtype=torch.float32, non_blocking=True)
        aqr = torch.from_numpy(ds["act_qr"][idx]).to(device, dtype=torch.long, non_blocking=True)
        cv = torch.from_numpy(ds["cand_verb"][idx]).to(device, non_blocking=True)
        cp = torch.from_numpy(ds["cand_ptr"][idx]).to(device, non_blocking=True)
        cr = torch.from_numpy(ds["cand_rel"][idx]).to(device, dtype=torch.long, non_blocking=True)
        cf = torch.from_numpy(ds["cand_feat"][idx]).to(device, dtype=torch.float32, non_blocking=True)
        cm = torch.from_numpy(ds["cand_mask"][idx]).to(device, non_blocking=True)
        ch = torch.from_numpy(ds["chosen"][idx]).to(device, non_blocking=True)

        H_world, _, _ = model.encode_world(
            world_feat=wf,
            world_type=wt,
            world_mask=wm,
            world_hex_qr=wh,
            world_rel=wr,
            mem_prev=mp,
        )
        logits = model.score_actions(
            H_world=H_world,
            world_mask=wm,
            world_hex_qr=wh,
            act_feat=af,
            act_qr=aqr,
            sub_id=sid,
            cand_feat=cf,
            cand_verb=cv,
            cand_ptr=cp,
            cand_rel_qr=cr,
            cand_mask=cm,
        )
        logits = logits.masked_fill(~cm, -1e9)
        loss = F.cross_entropy(logits, ch)
        acc = (logits.argmax(dim=-1) == ch).float().mean()
        return loss, acc, sid, (logits.argmax(dim=-1) == ch)

    def _eval(tag: str) -> None:
        model.eval()
        val_idx = np.arange(n_tr, N)
        tot_loss, tot_acc, n_b = 0.0, 0.0, 0
        prod_ok, prod_n = 0, 0
        unit_ok, unit_n = 0, 0
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for s in range(0, len(val_idx), args.batch_size):
                b = val_idx[s : s + args.batch_size]
                l, a, sid, hit = _run_batch(b)
                tot_loss += float(l.item())
                tot_acc += float(a.item())
                n_b += 1
                pm = sid == 1
                if pm.any():
                    prod_ok += int(hit[pm].sum().item())
                    prod_n += int(pm.sum().item())
                um = sid == 11
                if um.any():
                    unit_ok += int(hit[um].sum().item())
                    unit_n += int(um.sum().item())
        print(
            f"[distill] {tag}: val_ce={tot_loss/max(1,n_b):.4f} val_acc={tot_acc/max(1,n_b)*100:.1f}% "
            f"prod_acc={prod_ok/max(1,prod_n)*100:.1f}%({prod_n}) unit_acc={unit_ok/max(1,unit_n)*100:.1f}%({unit_n})",
            flush=True,
        )
        model.train()

    _eval("INIT_BEFORE_DISTILL")

    tr_idx = np.arange(n_tr)
    for ep in range(1, args.epochs + 1):
        np.random.shuffle(tr_idx)
        model.train()
        ep_loss, n_b = 0.0, 0
        for s in range(0, n_tr, args.batch_size):
            b = tr_idx[s : s + args.batch_size]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss, _, _, _ = _run_batch(b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            ep_loss += float(loss.item())
            n_b += 1
        _eval(f"EPOCH_{ep} (tr_ce={ep_loss/max(1,n_b):.4f})")

    out_p = Path(args.out_cvfc)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    export_cvfc_binary(model.cpu(), out_p)
    print(f"[distill] exported {out_p} in {time.monotonic() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
