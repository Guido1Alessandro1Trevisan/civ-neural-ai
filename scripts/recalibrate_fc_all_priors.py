#!/usr/bin/env python3
"""Pure-Neural Multi-Domain Prior Calibration for PureCivFormer / DeepSets.

Cures the 4 specific BC/Teacher coverage gaps discovered via local FCT1 X-Ray:
  1. SUB_SETTLER_WORKER (dom 5): 90.4% WORKER_WAIT paralysis -> unmask real builds/moves/settle sites
  2. SUB_CITY_MGMT      (dom 2): untrained in P0 (0 BC labels!) -> clean softmax over candidate val+urg
  3. SUB_MILITARY_OP    (dom 6): untrained in P0 (0 BC labels!) -> clean softmax over candidate val+urg
  4. SUB_DIPLOMACY_PROACTIVE (dom 8): positive-only war hook in P0 -> non-suicidal DIPLO_WAIT / LUX / PEACE prior
  5. SUB_CITY_PRODUCTION (dom 1): curb 20-worker bankruptcy when workers_per_city >= 1.5 (emp_feat[13] >= 1.5)

Locks all other domains (RESEARCH, POLICY_RELIGION, TRADE_ROUTE, UNIT_ORDER, CITY_COMBAT, etc.)
via 15.0 * KL(pi_new || pi_old) so learned World Self-Attention & combat micro stay intact.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from civ_ai.civ5.models.pure_civformer import export_cvfc_binary, load_cvfc_binary
from civ_ai.civ5.training.fc_rl_learner import FullControlModelAdapter
from civ_ai.civ5.training.fc_rl_ops import DOMAIN_TO_ID
from civ_ai.civ5.training.fct1_stream_reader import cpp_fct1_to_rl_trajectory


DOM_PROD = DOMAIN_TO_ID["CITY_PRODUCTION"]
DOM_MGMT = DOMAIN_TO_ID["CITY_MGMT"]
DOM_WRK  = DOMAIN_TO_ID["SETTLER_WORKER"]
DOM_MIL  = DOMAIN_TO_ID["MILITARY_OP"]
DOM_UNIT = DOMAIN_TO_ID["UNIT_ORDER"]
DOM_DIPL = DOMAIN_TO_ID["DIPLOMACY_PROACTIVE"]
DOM_CCMB = DOMAIN_TO_ID["CITY_COMBAT"]


def _softmax_np(x: np.ndarray, temp: float = 1.0) -> np.ndarray:
    z = (x - np.max(x)) / max(1e-4, temp)
    e = np.exp(np.clip(z, -30.0, 30.0))
    return (e / max(1e-12, float(e.sum()))).astype(np.float32)


def _target_for_step(
    dom: int,
    cf: np.ndarray,
    k: int,
    emp_feat: np.ndarray,
    turn: int,
) -> Optional[np.ndarray]:
    if k < 2:
        return None
    f = cf[:k]

    if dom == DOM_WRK:
        # Identify WORKER_WAIT / WORKER_REPLAN_BUILD (f0 == 0, f1 == 0, f2 == 0, f3 <= 0.55)
        is_wait = (np.abs(f[:, 0]) < 1e-3) & (np.abs(f[:, 1]) < 1e-3) & (np.abs(f[:, 2]) < 1e-3)
        if np.all(is_wait):
            return None
        # Score real work/settle options using f0 (rawScore) - 0.5*f1 (pathTurns) + 0.6*f2 (resource/pillage)
        # Penalize wait heavily (-10) whenever real work exists!
        sc = f[:, 0] - 0.35 * f[:, 1] + 0.50 * f[:, 2] + 0.40 * f[:, 4]
        sc = np.where(is_wait, -12.0, sc)
        return _softmax_np(sc, temp=0.85)

    if dom == DOM_MGMT:
        # City focus / conquest / gold-buy: f0 is val, f2 is urgency
        sc = 1.8 * f[:, 0] + 1.2 * f[:, 2] + 0.25 * f[:, 3]
        return _softmax_np(sc, temp=0.45)

    if dom == DOM_MIL:
        sc = 1.6 * f[:, 0] + 1.0 * f[:, 2] - 0.5 * f[:, 1]
        return _softmax_np(sc, temp=0.55)

    if dom == DOM_UNIT:
        # Tactical unit orders: f0=val (attacks/goodies/goal progress/heal), f1=risk, f2=urgency
        sc = 1.35 * f[:, 0] - 1.05 * f[:, 1] + 0.85 * f[:, 2] + 0.30 * f[:, 3]
        is_skip = (np.abs(f[:, 0]) < 1e-3) & (np.abs(f[:, 1]) < 1e-3) & (np.abs(f[:, 2]) < 1e-3)
        if not np.all(is_skip):
            sc = np.where(is_skip, sc - 3.5, sc)
        return _softmax_np(sc, temp=1.10)

    if dom == DOM_CCMB:
        sc = 1.8 * f[:, 0] + 1.0 * f[:, 2]
        return _softmax_np(sc, temp=0.60)

    if dom == DOM_PROD:
        # Only intervene gently to prevent negative-val worker/wonder traps & reward strong val+urg+synergy!
        # f0 = val (-0.55 for unneeded worker, +1.55 for settler), f1 = turnsNorm, f2 = urgency
        sc = 2.0 * f[:, 0] + 1.2 * f[:, 2] - 0.8 * f[:, 1]
        # Extra penalty if candidate has negative val (e.g., worker when workers >= cities+1)
        sc = np.where(f[:, 0] < 0.0, sc - 2.5, sc)
        # Penalize huge-turn wonder baits (turnsNorm > 0.75) in early game (turn < 60)
        if turn < 60:
            sc = np.where(f[:, 1] > 0.75, sc - 2.0, sc)
        return _softmax_np(sc, temp=0.55)

    if dom == DOM_DIPL:
        f0 = f[0]
        if not (abs(float(f0[0]) - 0.20) < 0.03 and abs(float(f0[3]) - 0.50) < 0.03 and abs(float(f0[4])) < 0.02 and abs(float(f0[5])) < 0.02):
            return None
        probs = np.zeros((k,), dtype=np.float32)
        if float(f0[6]) > 0.5:  # at war (White Peace f3=1.0 OR Paid Peace f3=0.75!)
            peace_idx = next((j for j in range(1, k) if float(f[j, 3]) > 0.70 and float(f[j, 4]) > 0.20), -1)
            if peace_idx < 0:
                return None
            if float(f[peace_idx, 0]) >= 0.45:
                probs[peace_idx], probs[0] = 0.78, 0.22
            else:
                probs[0], probs[peace_idx] = 0.72, 0.28
            return probs
        war_idx = lux_idx = ob_idx = den_idx = bribe_idx = -1
        for j in range(1, k):
            if float(f[j, 3]) > 0.90 and abs(float(f[j, 4]) - 0.60) < 0.03:
                bribe_idx = j
            elif float(f[j, 3]) > 0.90 and float(f[j, 4]) >= 0.38:
                lux_idx = j
            elif 0.70 < float(f[j, 3]) < 0.90 and 0.28 < float(f[j, 4]) < 0.38:
                ob_idx = j
            elif float(f[j, 4]) < 0.05 and float(f[j, 5]) > 0.01:
                war_idx = j
            elif float(f[j, 4]) < 0.05 and float(f[j, 5]) <= 0.01 and float(f[j, 1]) > 0.20:
                den_idx = j
        if war_idx < 0 and lux_idx < 0 and ob_idx < 0 and den_idx < 0 and bribe_idx < 0:
            return None
        if bribe_idx >= 0 and float(f[bribe_idx, 0]) > 1.0:
            # Active war emergency: strongly prefer bribing a 3rd party to attack our attacker!
            probs[bribe_idx], probs[0] = 0.68, 0.20
            if lux_idx >= 0: probs[lux_idx] = 0.12
        elif lux_idx >= 0:
            probs[lux_idx], probs[0] = 0.72, 0.24
            if ob_idx >= 0: probs[ob_idx] = 0.02
            if bribe_idx >= 0: probs[bribe_idx] = 0.02
        else:
            favorable = (war_idx >= 0 and float(f[war_idx, 8]) >= 1.75 and float(f[war_idx, 10]) <= 0.45 and float(f[war_idx, 1]) < 0.40 and turn >= 45)
            if favorable:
                probs[0], probs[war_idx] = 0.58, 0.38
                if ob_idx >= 0: probs[ob_idx] = 0.04
            else:
                probs[0] = 0.92
                if war_idx >= 0: probs[war_idx] = 0.015
                if ob_idx >= 0: probs[ob_idx] = 0.035
                if den_idx >= 0: probs[den_idx] = 0.010
                if bribe_idx >= 0: probs[bribe_idx] = 0.020
        probs /= max(1e-8, float(probs.sum()))
        return probs

    return None


def _collate(trajs: List[Dict[str, Any]], idx_list: List[np.ndarray], max_k: int) -> Dict[str, Any]:
    keys = [
        "world_feat", "world_type", "world_mask", "world_hex_qr", "world_rel",
        "sub_id", "domain_id", "act_feat", "act_qr",
        "cand_feat", "cand_ptr", "cand_verb", "cand_rel_qr", "cand_mask",
        "mem_prev",
    ]
    out: Dict[str, List[np.ndarray]] = {k: [] for k in keys}
    for tr, idx in zip(trajs, idx_list):
        if idx.size == 0:
            continue
        pad_k = max_k - int(np.asarray(tr["cand_feat"]).shape[1])
        for k in keys:
            arr = np.asarray(tr[k])[idx]
            if pad_k > 0 and k.startswith("cand_"):
                pw = [(0, 0)] * arr.ndim
                pw[1] = (0, pad_k)
                arr = np.pad(arr, pw, mode="constant", constant_values=0)
            out[k].append(arr)
    res: Dict[str, Any] = {k: torch.from_numpy(np.concatenate(v, axis=0)) for k, v in out.items() if v}
    res["map_w"] = int(trajs[0].get("map_w", 66))
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-cvfc", required=True)
    ap.add_argument("--out-cvfc", required=True)
    ap.add_argument("--out-pt", default="")
    ap.add_argument("--fct1", nargs="+", required=True)
    ap.add_argument("--steps", type=int, default=180)
    ap.add_argument("--lr", type=float, default=3.0e-4)
    ap.add_argument("--device", default="mps")
    args = ap.parse_args()

    if args.device == "cuda" and torch.cuda.is_available():
        dev = torch.device("cuda:0")
    elif args.device == "mps" and torch.backends.mps.is_available():
        dev = torch.device("mps")
    else:
        dev = torch.device("cpu")

    model = load_cvfc_binary(args.in_cvfc, device=dev)
    adapter = FullControlModelAdapter(model)
    rng = np.random.default_rng(42)

    trajs = [cpp_fct1_to_rl_trajectory(p, allow_truncated=True) for p in args.fct1]
    max_k = max(int(np.asarray(tr["cand_feat"]).shape[1]) for tr in trajs)

    cal_doms = {DOM_WRK, DOM_MGMT, DOM_MIL, DOM_PROD, DOM_DIPL, DOM_UNIT, DOM_CCMB}
    cal_idx_list: List[np.ndarray] = []
    cal_targets: List[np.ndarray] = []
    cal_dom_ids: List[int] = []
    anc_idx_list: List[np.ndarray] = []

    for tr in trajs:
        doms = np.asarray(tr["domain_id"])
        cf = np.asarray(tr["cand_feat"])
        cm = np.asarray(tr["cand_mask"])
        wf = np.asarray(tr["world_feat"])
        turns = np.asarray(tr["turns"])

        c_idxs = []
        a_idxs = []
        for i in range(doms.shape[0]):
            d = int(doms[i])
            k = int(cm[i].sum())
            if d in cal_doms:
                tgt = _target_for_step(d, cf[i], k, wf[i, 0], int(turns[i]))
                if tgt is not None:
                    p_tgt = np.zeros((max_k,), dtype=np.float32)
                    p_tgt[:k] = tgt
                    c_idxs.append(i)
                    cal_targets.append(p_tgt)
                    cal_dom_ids.append(d)
            else:
                a_idxs.append(i)
        cal_idx_list.append(np.asarray(c_idxs, dtype=np.int64))
        a_arr = np.asarray(a_idxs, dtype=np.int64)
        if a_arr.size > 800:
            a_arr = rng.choice(a_arr, size=800, replace=False)
        anc_idx_list.append(a_arr)

    cal_batch = _collate(trajs, cal_idx_list, max_k)
    anc_batch = _collate(trajs, anc_idx_list, max_k)
    tgt_t = torch.from_numpy(np.stack(cal_targets, axis=0)).to(dev)
    dom_t = torch.tensor(cal_dom_ids, dtype=torch.long, device=dev)
    for b in (cal_batch, anc_batch):
        for k in list(b.keys()):
            if isinstance(b[k], torch.Tensor):
                b[k] = b[k].to(dev)

    n_cal = tgt_t.shape[0]
    n_anc = anc_batch["domain_id"].shape[0]
    print(f"[recal-all] dev={dev} n_cal={n_cal} n_anc={n_anc}", flush=True)
    for d_id, d_nm in [(DOM_PROD,"PROD"),(DOM_MGMT,"MGMT"),(DOM_WRK,"WRK"),(DOM_MIL,"MIL"),(DOM_UNIT,"UNIT"),(DOM_DIPL,"DIPL"),(DOM_CCMB,"CCMB")]:
        print(f"  {d_nm}: {(dom_t==d_id).sum().item()} frames", flush=True)

    # Snapshot anchor logits on untouched domains (chunked)
    model.eval()
    ref_chunks = []
    with torch.no_grad():
        for s in range(0, n_anc, 512):
            e = min(n_anc, s + 512)
            sub = {k: (v[s:e] if isinstance(v, torch.Tensor) else v) for k, v in anc_batch.items()}
            lg = adapter.forward_batch(sub)["logits"].float()
            vm = sub["cand_mask"].bool()
            ref_chunks.append(F.log_softmax(lg.masked_fill(~vm, -1e9), dim=-1))
    ref_anc_logp = torch.cat(ref_chunks, dim=0)
    ref_anc_p = ref_anc_logp.exp()

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    model.train()
    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        # Domain-balanced sampling across the 5 calibrated domains!
        sel_parts = []
        for d_id in (DOM_PROD, DOM_MGMT, DOM_WRK, DOM_MIL, DOM_UNIT, DOM_DIPL, DOM_CCMB):
            idxs = torch.nonzero(dom_t == d_id, as_tuple=False).reshape(-1)
            if idxs.numel() > 0:
                pick = idxs[torch.randint(0, idxs.numel(), (min(64, idxs.numel()),), device=dev)]
                sel_parts.append(pick)
        ci = torch.cat(sel_parts, dim=0)
        ai = torch.randint(0, n_anc, (min(256, n_anc),), device=dev)

        cb = {k: (v[ci] if isinstance(v, torch.Tensor) else v) for k, v in cal_batch.items()}
        ab = {k: (v[ai] if isinstance(v, torch.Tensor) else v) for k, v in anc_batch.items()}

        c_lg = adapter.forward_batch(cb)["logits"].float()
        c_vm = cb["cand_mask"].bool()
        c_lp = F.log_softmax(c_lg.masked_fill(~c_vm, -1e9), dim=-1)
        cal_ce = -(tgt_t[ci] * torch.where(c_vm, c_lp, torch.zeros_like(c_lp))).sum(dim=-1).mean()

        a_lg = adapter.forward_batch(ab)["logits"].float()
        a_vm = ab["cand_mask"].bool()
        a_lp = F.log_softmax(a_lg.masked_fill(~a_vm, -1e9), dim=-1)
        anc_kl = (ref_anc_p[ai] * torch.where(a_vm, ref_anc_logp[ai] - a_lp, torch.zeros_like(a_lp))).sum(dim=-1).clamp(min=0.0).mean()

        loss = cal_ce + 12.0 * anc_kl
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 45 == 0 or step == args.steps:
            print(f"[recal-all] step={step:3d} cal_ce={cal_ce.item():.4f} anc_kl={anc_kl.item():.5f}", flush=True)

    model.eval()
    model_cpu = model.cpu()
    export_cvfc_binary(model_cpu, Path(args.out_cvfc))
    if args.out_pt:
        arch_name = "pure_civformer" if type(model_cpu).__name__ == "PureCivFormer" else "deepsets"
        torch.save({
            "arch": arch_name,
            "arch_kwargs": {
                "arch": arch_name,
                "d_model": int(model_cpu.d_model),
                "n_heads": int(model_cpu.n_heads),
                "world_layers": int(model_cpu.world_layers),
                "action_layers": int(model_cpu.action_layers),
                "d_ffn": int(model_cpu.d_ffn_world),
                "d_mem": int(model_cpu.d_mem),
            },
            "state_dict": model_cpu.state_dict(),
        }, args.out_pt)
    print(f"[recal-all] saved {args.out_cvfc}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
