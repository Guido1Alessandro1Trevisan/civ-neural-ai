#!/usr/bin/env python3
"""Surgical Pure-Neural Diplomacy Prior Recalibration.

Fixes the positive-only event-hook BC bias in `SUB_DIPLOMACY_PROACTIVE`
(where `CivFullControlTeacher.h` Hook 9 only recorded war declarations with
label=1 and zero `DIPLO_WAIT` negatives, causing BC models to declare war on
all 5 major civs every 10 turns from Turn 5).

Pure neural weights update (zero C++ heuristics):
  1. Loads real `.fct1` rollout streams and extracts all `SUB_DIPLOMACY_PROACTIVE`
     major-civ proactive frames alongside a stratified sample of all other 13 domains.
  2. Fits a clean, non-suicidal exploration prior on proactive diplomacy frames
     (`DIPLO_WAIT` default, `LUXURY_SWAP` preferred when available, `DECLARE_WAR`
     only explored when clearly stronger & peaceful) while applying a strong
     `10.0 * KL(pi_new || pi_old)` anchor on all other 13 domains so nothing else
     shifts (`KL_other < 0.001`).
  3. Saves the recalibrated `.pt` and `.cvfc` weights so RL can learn optimal
     Deity diplomacy freely (with `kl_bc_coef = 0.0` on `DIPLOMACY_PROACTIVE`).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from civ_ai.civ5.models.pure_civformer import (
    DeepSetsPoolNet,
    PureCivFormer,
    export_cvfc_binary,
)
from civ_ai.civ5.training.fc_rl_learner import FullControlModelAdapter
from civ_ai.civ5.training.fc_rl_ops import DOMAIN_TO_ID
from civ_ai.civ5.training.fct1_stream_reader import cpp_fct1_to_rl_trajectory


SUB_DIPLO = DOMAIN_TO_ID["DIPLOMACY_PROACTIVE"]


def _build_diplo_soft_target(cand_feat: np.ndarray, k: int, turn: int) -> np.ndarray | None:
    """Return soft target probs `[k]` for major-civ proactive diplomacy frames, else None."""
    if k < 2:
        return None
    f0 = cand_feat[0]
    # Exact signature of DIPLO_WAIT from CivFullControlDiplo.h:535-542
    if not (abs(float(f0[0]) - 0.20) < 0.03 and abs(float(f0[3]) - 0.50) < 0.03 and abs(float(f0[4])) < 0.02 and abs(float(f0[5])) < 0.02):
        return None

    probs = np.zeros((k,), dtype=np.float32)
    b_at_war = float(f0[6]) > 0.5
    if b_at_war:
        # At war: check for PROPOSE_PEACE (feat[3]~1.0, feat[4]~0.25)
        peace_idx = -1
        for j in range(1, k):
            if float(cand_feat[j, 3]) > 0.90 and float(cand_feat[j, 4]) > 0.20:
                peace_idx = j
                break
        if peace_idx < 0:
            return None
        f_exhaust_underdog = float(cand_feat[peace_idx, 0])
        if f_exhaust_underdog >= 0.45:
            probs[peace_idx] = 0.72
            probs[0] = 0.28
        else:
            probs[0] = 0.75
            probs[peace_idx] = 0.25
        return probs

    # At peace: identify candidates
    war_idx = -1
    lux_idx = -1
    ob_idx = -1
    den_idx = -1
    for j in range(1, k):
        fj = cand_feat[j]
        if float(fj[3]) > 0.90 and float(fj[4]) >= 0.38:
            lux_idx = j
        elif 0.70 < float(fj[3]) < 0.90 and 0.28 < float(fj[4]) < 0.38:
            ob_idx = j
        elif float(fj[4]) < 0.05 and float(fj[5]) > 0.01:
            war_idx = j
        elif float(fj[4]) < 0.05 and float(fj[5]) <= 0.01 and float(fj[1]) > 0.20:
            den_idx = j

    if war_idx < 0 and lux_idx < 0 and ob_idx < 0 and den_idx < 0:
        return None

    if lux_idx >= 0:
        probs[lux_idx] = 0.70
        probs[0] = 0.28
        if ob_idx >= 0:
            probs[ob_idx] = 0.02
    else:
        # Check whether war is genuinely favorable (CivFullControlDiplo.h:581 conservative bar)
        war_favorable = False
        if war_idx >= 0:
            fw = cand_feat[war_idx]
            mil_ratio = float(fw[8])
            dist_norm = float(fw[10])
            risk = float(fw[1])
            if mil_ratio >= 1.75 and dist_norm <= 0.45 and risk < 0.40 and turn >= 45:
                war_favorable = True
        if war_favorable:
            probs[0] = 0.58
            probs[war_idx] = 0.38
            if ob_idx >= 0:
                probs[ob_idx] = 0.04
        else:
            probs[0] = 0.94
            if war_idx >= 0:
                probs[war_idx] = 0.015
            if ob_idx >= 0:
                probs[ob_idx] = 0.035
            if den_idx >= 0:
                probs[den_idx] = 0.010

    s = float(probs.sum())
    if s <= 0.0:
        return None
    probs /= s
    return probs


def _collate_steps(trajs: List[Dict[str, Any]], indices_list: List[np.ndarray]) -> Dict[str, Any]:
    keys = [
        "world_feat", "world_type", "world_mask", "world_hex_qr", "world_rel",
        "sub_id", "domain_id", "act_feat", "act_qr",
        "cand_feat", "cand_ptr", "cand_verb", "cand_rel_qr", "cand_mask",
        "mem_prev",
    ]
    out: Dict[str, List[np.ndarray]] = {k: [] for k in keys}
    max_k = 0
    for tr, idx in zip(trajs, indices_list):
        if idx.size == 0:
            continue
        max_k = max(max_k, int(np.asarray(tr["cand_feat"]).shape[1]))
    for tr, idx in zip(trajs, indices_list):
        if idx.size == 0:
            continue
        k_tr = int(np.asarray(tr["cand_feat"]).shape[1])
        pad_k = max_k - k_tr
        for k in keys:
            arr = np.asarray(tr[k])[idx]
            if pad_k > 0 and k.startswith("cand_"):
                pad_widths = [(0, 0)] * arr.ndim
                pad_widths[1] = (0, pad_k)
                arr = np.pad(arr, pad_widths, mode="constant", constant_values=0)
            out[k].append(arr)
    res: Dict[str, Any] = {k: torch.from_numpy(np.concatenate(v, axis=0)) for k, v in out.items() if v}
    res["map_w"] = int(trajs[0].get("map_w", 66))
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-ckpt", required=True)
    ap.add_argument("--out-pt", required=True)
    ap.add_argument("--out-cvfc", required=True)
    ap.add_argument("--fct1", nargs="+", required=True)
    ap.add_argument("--steps", type=int, default=90)
    ap.add_argument("--lr", type=float, default=3.0e-4)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.in_ckpt, map_location="cpu", weights_only=False)
    ak = ckpt["arch_kwargs"]
    arch = ckpt.get("arch", ak.get("arch", "pure_civformer"))
    if arch == "pure_civformer":
        model = PureCivFormer(
            d_model=ak["d_model"], n_heads=ak["n_heads"],
            world_layers=ak["world_layers"], action_layers=ak["action_layers"],
            d_ffn_world=ak["d_ffn"], d_ffn_action=ak["d_ffn"], d_mem=ak["d_mem"],
        )
    else:
        ds_ffn = 456 if (ak["d_model"] == 128 and ak["world_layers"] == 6 and ak["d_ffn"] == 384) else ak["d_ffn"]
        model = DeepSetsPoolNet(
            d_model=ak["d_model"], world_layers=ak["world_layers"],
            action_layers=ak["action_layers"], d_ffn_world=ds_ffn,
            d_ffn_action=ds_ffn, d_mem=ak["d_mem"],
        )
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model = model.to(dev)
    adapter = FullControlModelAdapter(model)

    trajs: List[Dict[str, Any]] = []
    diplo_idx_list: List[np.ndarray] = []
    diplo_targets: List[np.ndarray] = []
    other_idx_list: List[np.ndarray] = []
    rng = np.random.default_rng(42)

    for p in args.fct1:
        tr = cpp_fct1_to_rl_trajectory(p, allow_truncated=True)
        trajs.append(tr)
        dom = np.asarray(tr["domain_id"])
        cf = np.asarray(tr["cand_feat"])
        cm = np.asarray(tr["cand_mask"])
        turns = np.asarray(tr.get("turns", tr.get("turn")))
        k_max = cf.shape[1]

        d_idxs = []
        for i in np.flatnonzero(dom == SUB_DIPLO):
            k = int(cm[i].sum())
            tgt = _build_diplo_soft_target(cf[i], k, int(turns[i]))
            if tgt is not None:
                padded = np.zeros((k_max,), dtype=np.float32)
                padded[:k] = tgt
                d_idxs.append(int(i))
                diplo_targets.append(padded)
        diplo_idx_list.append(np.asarray(d_idxs, dtype=np.int64))

        o_all = np.flatnonzero(dom != SUB_DIPLO)
        if o_all.size > 600:
            o_all = rng.choice(o_all, size=600, replace=False)
        other_idx_list.append(o_all.astype(np.int64))

    max_k_all = max(int(np.asarray(tr["cand_feat"]).shape[1]) for tr in trajs)
    padded_targets = []
    for t in diplo_targets:
        if t.shape[0] < max_k_all:
            t = np.pad(t, (0, max_k_all - t.shape[0]), mode="constant", constant_values=0.0)
        padded_targets.append(t)
    diplo_batch = _collate_steps(trajs, diplo_idx_list)
    other_batch = _collate_steps(trajs, other_idx_list)
    tgt_t = torch.from_numpy(np.stack(padded_targets, axis=0)).to(dev)
    n_diplo = tgt_t.shape[0]
    n_other = other_batch["domain_id"].shape[0]
    print(f"[recal-diplo] arch={arch} n_diplo={n_diplo} n_other={n_other}", flush=True)
    assert n_diplo >= 10, f"Too few diplo frames ({n_diplo})"

    for k in diplo_batch:
        if isinstance(diplo_batch[k], torch.Tensor):
            diplo_batch[k] = diplo_batch[k].to(dev)
    for k in other_batch:
        if isinstance(other_batch[k], torch.Tensor):
            other_batch[k] = other_batch[k].to(dev)

    # Snapshot reference logits on non-diplo domains & before-stats on diplo
    model.eval()
    with torch.no_grad():
        ref_other_logits = adapter.forward_batch(other_batch)["logits"].float()
        ref_other_vm = other_batch["cand_mask"].bool()
        ref_other_logits = ref_other_logits.masked_fill(~ref_other_vm, -1e9)
        ref_other_logp = F.log_softmax(ref_other_logits, dim=-1)
        ref_other_p = ref_other_logp.exp()

        d_out0 = adapter.forward_batch(diplo_batch)["logits"].float()
        d_vm = diplo_batch["cand_mask"].bool()
        d_p0 = F.softmax(d_out0.masked_fill(~d_vm, -1e9), dim=-1)
        print(f"[recal-diplo] BEFORE mean P(DIPLO_WAIT)={d_p0[:, 0].mean().item():.4f} (target={tgt_t[:, 0].mean().item():.4f})", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    model.train()
    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        # Mini-batch diplo + anchor other
        di = torch.randint(0, n_diplo, (min(256, n_diplo),), device=dev)
        oi = torch.randint(0, n_other, (min(512, n_other),), device=dev)
        db = {k: (v[di] if isinstance(v, torch.Tensor) else v) for k, v in diplo_batch.items()}
        ob = {k: (v[oi] if isinstance(v, torch.Tensor) else v) for k, v in other_batch.items()}

        d_logits = adapter.forward_batch(db)["logits"].float()
        d_mask = db["cand_mask"].bool()
        d_logp = F.log_softmax(d_logits.masked_fill(~d_mask, -1e9), dim=-1)
        diplo_ce = -(tgt_t[di] * torch.where(d_mask, d_logp, torch.zeros_like(d_logp))).sum(dim=-1).mean()

        o_logits = adapter.forward_batch(ob)["logits"].float()
        o_mask = ob["cand_mask"].bool()
        o_logp = F.log_softmax(o_logits.masked_fill(~o_mask, -1e9), dim=-1)
        other_kl = (ref_other_p[oi] * torch.where(o_mask, ref_other_logp[oi] - o_logp, torch.zeros_like(o_logp))).sum(dim=-1).clamp(min=0.0).mean()

        loss = diplo_ce + 15.0 * other_kl
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 30 == 0 or step == args.steps:
            print(f"[recal-diplo] step={step:3d} diplo_ce={diplo_ce.item():.4f} other_kl={other_kl.item():.6f}", flush=True)

    model.eval()
    with torch.no_grad():
        d_out1 = adapter.forward_batch(diplo_batch)["logits"].float()
        d_p1 = F.softmax(d_out1.masked_fill(~d_vm, -1e9), dim=-1)
        o_out1 = adapter.forward_batch(other_batch)["logits"].float()
        o_logp1 = F.log_softmax(o_out1.masked_fill(~ref_other_vm, -1e9), dim=-1)
        final_other_kl = (ref_other_p * torch.where(ref_other_vm, ref_other_logp - o_logp1, torch.zeros_like(o_logp1))).sum(dim=-1).clamp(min=0.0).mean().item()
        print(f"[recal-diplo] AFTER  mean P(DIPLO_WAIT)={d_p1[:, 0].mean().item():.4f} (target={tgt_t[:, 0].mean().item():.4f}) | other_13_domains_KL={final_other_kl:.6f}", flush=True)

    ckpt["state_dict"] = {k: v.cpu() for k, v in model.state_dict().items()}
    ckpt["diplo_recalibrated"] = True
    torch.save(ckpt, args.out_pt)
    export_cvfc_binary(model.cpu(), Path(args.out_cvfc))
    print(f"[recal-diplo] saved {args.out_pt} & {args.out_cvfc}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
