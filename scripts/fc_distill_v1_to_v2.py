#!/usr/bin/env python3
"""Fast A100 supervised schema transfer: distill B_v18_u150_v1 -> pure-factual FEAT_SCHEMA_V2.

Takes .fct1 streams recorded with CIV5_FC_FEAT_SCHEMA=1 + CIV5_FC_RECORD_V2_FEAT=1
(where action selection used u150 on v1 and recorded features are 100% pure raw FEAT_SCHEMA_V2)
and adapts PureCivFormer cleanly in ~60 seconds on A100 without lobotomizing unchanged subsystems.

Fixes from GPT-6.2-Astra pre-launch audit:
  1. Strict game-level train/val split (zero duplicate leakage across splits).
  2. Exact Algorithm-R reservoir sampling using true `seen_count[sub_id]`.
  3. Strict `origin_code == 1 and not is_teacher` filtering (never trains on fallback/teacher rows).
  4. Passes exact `map_w` (wrapped-map parity) and verifies exported `.cvfc` reload parity (< 1e-5 fp32).
  5. Refuses to export on empty/undersized dataset (`n_tr >= 10_000`).
"""
from __future__ import annotations

import argparse
import glob
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from civ_ai.civ5.models.pure_civformer import (
    PureCivFormer,
    export_cvfc_binary,
    load_cvfc_binary,
)
from civ_ai.civ5.training.fct1_stream_reader import read_cpp_fct1_stream


def _pack_samples(samples: List[tuple]) -> Dict[str, np.ndarray]:
    N = len(samples)
    w_type = np.zeros((N, 64), dtype=np.int64)
    w_mask = np.zeros((N, 64), dtype=np.bool_)
    w_feat = np.zeros((N, 64, 24), dtype=np.float16)
    w_hex = np.zeros((N, 64, 2), dtype=np.int16)
    w_rel = np.zeros((N, 64, 64), dtype=np.uint8)
    w_mapw = np.zeros((N,), dtype=np.int32)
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
        wt, wm, wf, wh, wr, mw, mp, sid, af, aqr, cv, cp, cr, cf, nc, ch = s
        w_type[i] = wt
        w_mask[i] = wm
        w_feat[i] = wf
        w_hex[i] = wh
        w_rel[i] = wr
        w_mapw[i] = mw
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
        "w_mapw": w_mapw,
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


def _collect_from_files(
    paths: List[str],
    max_per_sub: int,
    upsample_prod: bool,
    rng: random.Random,
) -> Tuple[Dict[str, np.ndarray], Dict[int, int]]:
    by_sub: Dict[int, List[tuple]] = defaultdict(list)
    seen_sub: Dict[int, int] = defaultdict(int)
    zero_mem = np.zeros((64,), dtype=np.float16)

    for p in paths:
        try:
            st = read_cpp_fct1_stream(p)
        except Exception as exc:
            print(f"[distill] skip {p}: {exc}", flush=True)
            continue
        w_map = {(w.seat, w.world_epoch_id): w for w in st.worlds}
        for d in st.decisions:
            if d.is_teacher or int(d.origin_code) != 1:
                continue
            if d.num_cands < 2 or d.num_cands > 64 or d.chosen_idx < 0 or d.chosen_idx >= d.num_cands:
                continue
            w = w_map.get((d.seat, d.world_epoch_id))
            if w is None:
                continue
            sid = int(d.sub_id)
            seen_sub[sid] += 1
            mp = w.mem.astype(np.float16) if w.mem is not None else zero_mem
            item = (
                w.type_id,
                w.mask,
                w.feat.astype(np.float16),
                w.hex_qr,
                w.rel_id,
                int(w.effective_map_w),
                mp,
                sid,
                d.act_feat.astype(np.float16),
                d.act_qr,
                d.cand_verb,
                d.cand_ptr,
                d.cand_rel_qr,
                d.cand_feat.astype(np.float16),
                int(d.num_cands),
                int(d.chosen_idx),
            )
            lst = by_sub[sid]
            if len(lst) < max_per_sub:
                lst.append(item)
            else:
                j = rng.randrange(seen_sub[sid])
                if j < max_per_sub:
                    lst[j] = item

    samples: List[tuple] = []
    for sid, lst in sorted(by_sub.items()):
        if upsample_prod and sid == 1:
            samples.extend(lst * 2)
        elif upsample_prod and sid in (11, 2, 9):
            rng.shuffle(lst)
            samples.extend(lst[:80_000])
        else:
            samples.extend(lst)
    rng.shuffle(samples)
    return _pack_samples(samples), dict(seen_sub)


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
    all_paths = sorted(glob.glob(args.fct1_glob))
    assert len(all_paths) >= 10, f"Need >= 10 .fct1 files, got {len(all_paths)}"
    rng = random.Random(42)
    rng.shuffle(all_paths)
    n_val_files = max(4, len(all_paths) // 10)
    val_paths = all_paths[:n_val_files]
    tr_paths = all_paths[n_val_files:]

    tr_ds, tr_seen = _collect_from_files(tr_paths, max_per_sub=120_000, upsample_prod=True, rng=rng)
    va_ds, va_seen = _collect_from_files(val_paths, max_per_sub=4_000, upsample_prod=False, rng=rng)
    n_tr = int(tr_ds["chosen"].shape[0])
    n_va = int(va_ds["chosen"].shape[0])
    assert n_tr >= 10_000 and n_va >= 500, f"Undersized dataset: n_tr={n_tr} n_va={n_va}"
    print(f"[distill] game-split: tr={len(tr_paths)} files ({n_tr} rows, seen={tr_seen}) | va={len(val_paths)} files ({n_va} rows)", flush=True)

    device = torch.device(args.device)
    model: PureCivFormer = load_cvfc_binary(args.init_cvfc, device="cpu").to(device)
    with torch.no_grad():
        if model.world_type_emb.weight.shape[0] > 11:
            model.world_type_emb.weight[11].zero_()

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

    def _run_batch(ds: Dict[str, np.ndarray], idx: np.ndarray, m_ref: PureCivFormer = model):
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
        # All Small games share map_w (typically 66) — pass exact mode map_w for cylindrical wrap parity
        mw_vals = ds["w_mapw"][idx]
        map_w = int(np.median(mw_vals)) if mw_vals.size > 0 else 0

        H_world, _, _ = m_ref.encode_world(
            world_feat=wf,
            world_type=wt,
            world_mask=wm,
            world_hex_qr=wh,
            world_rel=wr,
            mem_prev=mp,
            map_w=map_w,
        )
        logits = m_ref.score_actions(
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
            map_w=map_w,
        )
        logits = logits.masked_fill(~cm, -1e9)
        loss = F.cross_entropy(logits, ch)
        acc = (logits.argmax(dim=-1) == ch).float().mean()
        return loss, acc, sid, (logits.argmax(dim=-1) == ch), logits

    def _eval(tag: str) -> None:
        model.eval()
        val_idx = np.arange(n_va)
        tot_loss, tot_acc, n_b = 0.0, 0.0, 0
        prod_ok, prod_n = 0, 0
        unit_ok, unit_n = 0, 0
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for s in range(0, len(val_idx), args.batch_size):
                b = val_idx[s : s + args.batch_size]
                l, a, sid, hit, _ = _run_batch(va_ds, b)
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
                loss, _, _, _, _ = _run_batch(tr_ds, b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            ep_loss += float(loss.item())
            n_b += 1
        _eval(f"EPOCH_{ep} (tr_ce={ep_loss/max(1,n_b):.4f})")

    out_p = Path(args.out_cvfc)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    model.eval()
    export_cvfc_binary(model.cpu(), out_p)

    # Exact fp32 reload parity check on exported .cvfc
    model.to(device)
    reloaded = load_cvfc_binary(str(out_p), device="cpu").to(device).eval()
    chk_idx = np.arange(min(64, n_va))
    with torch.no_grad():
        _, _, _, _, l1 = _run_batch(va_ds, chk_idx, m_ref=model)
        _, _, _, _, l2 = _run_batch(va_ds, chk_idx, m_ref=reloaded)
        cm = torch.from_numpy(va_ds["cand_mask"][chk_idx]).to(device)
        max_diff = float((l1[cm] - l2[cm]).abs().max().item())
    assert max_diff < 1e-5, f"CVFC export reload mismatch: max_abs_diff={max_diff}"
    print(f"[distill] exported {out_p} (reload fp32 max_abs_diff={max_diff:.2e}) in {time.monotonic() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
