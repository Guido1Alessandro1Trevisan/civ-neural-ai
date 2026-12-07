#!/usr/bin/env python3
"""Held-Out Real-BNW Per-Subsystem Forgetting Probe (`scripts/fc_forgetting_probe.py`).

Evaluates `(baseline.cvfc, candidate.cvfc)` on a disjoint held-out real-BNW decision bank
(`.npz` or `.pt` built from unmodified C++ BNW `.fct1` streams) and reports exact per-subsystem:
  - `KL(baseline || candidate)` (mean, p95, max) in strict FP32 over legal candidates
  - Top-1 action agreement %
  - Sample counts across ALL 15 subsystems (`0..14`)

Usage:
  PYTHONPATH=src python3 scripts/fc_forgetting_probe.py \
      --baseline weights/milestones/pure_civformer_v20_u50/v20_u50.cvfc \
      --candidate runs/phaseB3_tactical_and_6civ/phaseB3_tac.cvfc \
      --bank data/real_bnw_v20_bank/forgetting_probe_820013_820018.npz \
      --json-out runs/phaseB3_tactical_and_6civ/forgetting_tac.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from civ_ai.civ5.models.pure_civformer import N_SUBSYSTEMS, PureCivFormer, load_cvfc_binary  # noqa: E402

SUBSYSTEM_NAMES: Sequence[str] = (
    "0:RESEARCH",
    "1:CITY_PROD",
    "2:CITIZENS",
    "3:PURCHASE",
    "4:CITY_COMBAT",
    "5:CONQUEST",
    "6:POLICY",
    "7:RELIGION",
    "8:TRADE_ROUTE",
    "9:SETTL_WORK",
    "10:MIL_OP",
    "11:UNIT_ORDER",
    "12:DIPLO_PRO",
    "13:ESPION_WC",
    "14:GREAT_PERS",
)


def unpack_rel_2bit_torch(rel_packed: torch.Tensor) -> torch.Tensor:
    """Vectorized GPU/CPU unpack of `[B, 1024]` uint8 -> `[B, 64, 64]` uint8 2-bit relation buckets."""
    B = int(rel_packed.shape[0])
    p = rel_packed.to(dtype=torch.uint8)
    b0 = p & 0x03
    b1 = (p >> 2) & 0x03
    b2 = (p >> 4) & 0x03
    b3 = (p >> 6) & 0x03
    return torch.stack((b0, b1, b2, b3), dim=-1).reshape(B, 64, 64)


def load_bank(path: Path) -> Dict[str, np.ndarray]:
    if str(path).endswith(".pt"):
        raw = torch.load(path, map_location="cpu", weights_only=False)
        return {k: (v.numpy() if isinstance(v, torch.Tensor) else np.asarray(v)) for k, v in raw.items()}
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


@torch.no_grad()
def forward_logits_batched(
    model: PureCivFormer,
    bank: Dict[str, np.ndarray],
    *,
    device: torch.device,
    batch_size: int = 512,
) -> torch.Tensor:
    """Compute exact FP32 policy logits `[N, K]` for every decision in `bank`."""
    N = int(bank["sub_id"].shape[0])
    K = int(bank["cand_mask"].shape[1])
    out = torch.empty((N, K), dtype=torch.float32, device="cpu")
    map_ws = bank["map_w"].astype(np.int64) if "map_w" in bank else np.full((N,), 66, dtype=np.int64)

    # Group by map_w so cylindrical wrap is exact per sample
    for mw in np.unique(map_ws):
        idxs = np.nonzero(map_ws == mw)[0]
        mw_int = int(mw)
        for s in range(0, len(idxs), batch_size):
            sl = idxs[s : s + batch_size]
            wf = torch.from_numpy(bank["world_feat"][sl].astype(np.float32, copy=False)).to(device)
            wt = torch.from_numpy(bank["world_type"][sl].astype(np.int64, copy=False)).to(device)
            wm = torch.from_numpy(bank["world_mask"][sl].astype(np.bool_, copy=False)).to(device)
            wqr = torch.from_numpy(bank["world_hex_qr"][sl].astype(np.int64, copy=False)).to(device)
            if "world_rel_packed" in bank:
                wrel = unpack_rel_2bit_torch(torch.from_numpy(bank["world_rel_packed"][sl]).to(device))
            else:
                wrel = torch.from_numpy(bank["world_rel"][sl].astype(np.uint8, copy=False)).to(device)
            mp = torch.from_numpy(bank["mem_prev"][sl].astype(np.float32, copy=False)).to(device)
            af = torch.from_numpy(bank["act_feat"][sl].astype(np.float32, copy=False)).to(device)
            aqr = torch.from_numpy(bank["act_qr"][sl].astype(np.int64, copy=False)).to(device)
            sid = torch.from_numpy(bank["sub_id"][sl].astype(np.int64, copy=False)).to(device)
            cf = torch.from_numpy(bank["cand_feat"][sl].astype(np.float32, copy=False)).to(device)
            cv = torch.from_numpy(bank["cand_verb"][sl].astype(np.int64, copy=False)).to(device)
            cp = torch.from_numpy(bank["cand_ptr"][sl].astype(np.int64, copy=False)).to(device)
            cr = torch.from_numpy(bank["cand_rel_qr"][sl].astype(np.int64, copy=False)).to(device)
            cm = torch.from_numpy(bank["cand_mask"][sl].astype(np.bool_, copy=False)).to(device)

            H_w, _, _ = model.encode_world(
                wf, wt, wm, wqr, world_rel=wrel, mem_prev=mp, map_w=mw_int, use_sdpa=True
            )
            logits = model.score_actions(
                H_w, wm, wqr, af, aqr, sid, cf, cv, cp, cr, cm, map_w=mw_int, use_sdpa=True
            )
            out[torch.from_numpy(sl)] = logits.float().cpu()
    return out


def compute_forgetting_report(
    base_logits: torch.Tensor,
    cand_logits: torch.Tensor,
    cand_mask: torch.Tensor,
    sub_id: torch.Tensor,
) -> Dict[str, Any]:
    legal = cand_mask.to(dtype=torch.bool)
    legal_cnt = legal.sum(dim=-1)
    active = legal_cnt >= 2

    safe_legal = torch.where(active.unsqueeze(-1), legal, torch.zeros_like(legal))
    safe_legal[~active, 0] = True

    b_masked = base_logits.float().masked_fill(~safe_legal, -1e9)
    c_masked = cand_logits.float().masked_fill(~safe_legal, -1e9)

    b_probs = F.softmax(b_masked, dim=-1)
    b_lp = F.log_softmax(b_masked, dim=-1)
    c_lp = F.log_softmax(c_masked, dim=-1)

    kl_elem = torch.where(legal, b_probs * (b_lp - c_lp), torch.zeros_like(b_probs))
    kl_row = kl_elem.sum(dim=-1).clamp(min=0.0)
    agree_row = (b_masked.argmax(dim=-1) == c_masked.argmax(dim=-1)).float()

    per_sub: Dict[str, Dict[str, Any]] = {}
    tactical_ids = {4, 11}
    non_tac_kls: List[float] = []
    tac_kls: List[float] = []
    non_tac_agrees: List[float] = []
    tac_agrees: List[float] = []

    for sid in range(N_SUBSYSTEMS):
        m = active & (sub_id == sid)
        n = int(m.sum().item())
        if n == 0:
            per_sub[SUBSYSTEM_NAMES[sid]] = {
                "sub_id": sid,
                "n": 0,
                "mean_kl": None,
                "p95_kl": None,
                "max_kl": None,
                "top1_agree_pct": None,
            }
            continue
        kls = kl_row[m]
        ags = agree_row[m]
        m_kl = float(kls.mean().item())
        p95_kl = float(torch.quantile(kls, 0.95).item())
        mx_kl = float(kls.max().item())
        ag_pct = float(ags.mean().item() * 100.0)
        per_sub[SUBSYSTEM_NAMES[sid]] = {
            "sub_id": sid,
            "n": n,
            "mean_kl": round(m_kl, 6),
            "p95_kl": round(p95_kl, 6),
            "max_kl": round(mx_kl, 6),
            "top1_agree_pct": round(ag_pct, 2),
        }
        if sid in tactical_ids:
            tac_kls.append(m_kl)
            tac_agrees.append(ag_pct)
        else:
            non_tac_kls.append(m_kl)
            non_tac_agrees.append(ag_pct)

    m_all = active
    overall_kl = float(kl_row[m_all].mean().item()) if m_all.any() else 0.0
    overall_agree = float(agree_row[m_all].mean().item() * 100.0) if m_all.any() else 100.0
    return {
        "n_total": int(sub_id.numel()),
        "n_nontrivial": int(m_all.sum().item()),
        "overall_mean_kl": round(overall_kl, 6),
        "overall_top1_agree_pct": round(overall_agree, 2),
        "macro_non_tactical_mean_kl": round(float(np.mean(non_tac_kls)), 6) if non_tac_kls else 0.0,
        "macro_non_tactical_agree_pct": round(float(np.mean(non_tac_agrees)), 2) if non_tac_agrees else 100.0,
        "macro_tactical_mean_kl": round(float(np.mean(tac_kls)), 6) if tac_kls else 0.0,
        "macro_tactical_agree_pct": round(float(np.mean(tac_agrees)), 2) if tac_agrees else 100.0,
        "per_subsystem": per_sub,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Held-Out Real-BNW Per-Subsystem Forgetting Probe")
    ap.add_argument("--baseline", required=True, help="Reference .cvfc checkpoint (e.g. v20_u50.cvfc)")
    ap.add_argument("--candidate", required=True, nargs="+", help="One or more candidate .cvfc checkpoints")
    ap.add_argument("--bank", required=True, help="Held-out real-BNW forgetting probe .npz or .pt")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--json-out", default="")
    args = ap.parse_args(argv)

    dev = torch.device("cuda:0" if (args.device == "auto" and torch.cuda.is_available()) else (
        "cpu" if args.device == "auto" else args.device
    ))
    bank = load_bank(Path(args.bank))
    cand_mask = torch.from_numpy(bank["cand_mask"].astype(np.bool_, copy=False))
    sub_id = torch.from_numpy(bank["sub_id"].astype(np.int64, copy=False))

    base_model = load_cvfc_binary(args.baseline, device=dev).eval()
    base_model.use_sdpa = True
    base_logits = forward_logits_batched(base_model, bank, device=dev, batch_size=args.batch_size)

    all_reports: Dict[str, Any] = {
        "baseline": str(args.baseline),
        "bank": str(args.bank),
        "candidates": {},
    }

    for cand_path in args.candidate:
        cand_model = load_cvfc_binary(cand_path, device=dev).eval()
        cand_model.use_sdpa = True
        cand_logits = forward_logits_batched(cand_model, bank, device=dev, batch_size=args.batch_size)
        rep = compute_forgetting_report(base_logits, cand_logits, cand_mask, sub_id)
        cp = Path(cand_path)
        name = cp.name
        if name in all_reports["candidates"] or name == "latest.cvfc":
            parent_tag = cp.parents[1].name if (len(cp.parents) >= 2 and cp.parent.name == "checkpoints") else cp.parent.name
            name = f"{parent_tag}/{cp.name}"
        all_reports["candidates"][name] = rep

        print(f"\n=== FORGETTING PROBE: {name} vs {Path(args.baseline).name} (N={rep['n_nontrivial']}) ===")
        print(
            f"Overall KL={rep['overall_mean_kl']:.5f} (Agree={rep['overall_top1_agree_pct']:.2f}%) | "
            f"Non-Tac Macro KL={rep['macro_non_tactical_mean_kl']:.5f} (Agree={rep['macro_non_tactical_agree_pct']:.2f}%) | "
            f"Tac Macro KL={rep['macro_tactical_mean_kl']:.5f} (Agree={rep['macro_tactical_agree_pct']:.2f}%)"
        )
        print("| Subsystem | N | Mean KL | p95 KL | Max KL | Top-1 Agree |")
        print("|---|---:|---:|---:|---:|---:|")
        for sname, s in rep["per_subsystem"].items():
            if s["n"] == 0:
                print(f"| {sname:14s} | 0 | - | - | - | - |")
            else:
                print(
                    f"| {sname:14s} | {s['n']:5d} | {s['mean_kl']:.5f} | "
                    f"{s['p95_kl']:.5f} | {s['max_kl']:.5f} | {s['top1_agree_pct']:6.2f}% |"
                )

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(all_reports, indent=2), encoding="utf-8")
        print(f"\n[probe] Wrote report -> {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
