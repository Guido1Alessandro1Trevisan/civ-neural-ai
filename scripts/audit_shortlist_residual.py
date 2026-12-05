#!/usr/bin/env python3
"""Audit 16-candidate shortlist coverage and per-hook residual authority (base_score vs beta*delta).

Works on:
  - Raw trajectory files: `traj_v2.cvtraj` / `traj.cvtraj`, `traj_tact.ttraj` / `tact.cvtraj`,
    `diplo.cvtraj`, `civics.cvtraj` (or directories containing them)
  - Packed `COEV1BIN` episode blobs (`coev_trajs*.bin` / `*.bin`)
  - Saved `.cvnn` weights directories (default: `weights/milestones/m12_exp1_armA_vts_king25`)

Runs in <2s on typical eval trace sets.
"""
from __future__ import annotations

import argparse
import os
import struct
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from civ_ai.civ5.models.civics import load_civics_cvnn, load_cfr1_bytes, load_cfr1_records
from civ_ai.civ5.models.diplo import load_diplo_cvnn, load_dtr1_bytes, load_dtr1_records
from civ_ai.civ5.models.major_v3 import (
    BETA_MAX,
    BETA_MIN,
    CivNeuralPolicyNetV3,
    HOOK_NAMES as MAJOR_HOOK_NAMES,
    load_cvnn_v3,
)
from civ_ai.civ5.models.minors_coev import (
    BRNN_MAGIC,
    CSNN_MAGIC,
    CoEvRolePolicyNet,
    load_cvnn_role,
)
from civ_ai.civ5.models.tactical import (
    HOOK_NAMES as TACT_HOOK_NAMES,
    load_tactical_cvnn,
    load_ttr1,
    load_ttr1_bytes,
)
from civ_ai.civ5.training.coev_episode_parser import COEV1_MAGIC, unpack_episode_coev1
from civ_ai.civ5.training.dataset import TrajBatchV2, read_cvtraj_v2


def _audit_weights(weights_dir: Path) -> Dict[str, Any]:
    print("=" * 92)
    print(f"1. SAVED WEIGHTS AUDIT: {weights_dir}")
    print("=" * 92)
    out: Dict[str, Any] = {}

    def _dump(label: str, beta: np.ndarray, hooks, names: Sequence[str], clamp_str: str) -> None:
        print(f"\n[{label}] clamp={clamp_str}")
        for i, h in enumerate(hooks):
            nm = names[i] if i < len(names) else f"H{i}"
            wc = float(np.linalg.norm(h.cand_proj.weight.detach().cpu().numpy()))
            wp = float(np.linalg.norm(h.pair_proj.weight.detach().cpu().numpy()))
            wo_arr = h.out_proj.weight.detach().cpu().numpy()
            wo = float(np.linalg.norm(wo_arr))
            womax = float(np.max(np.abs(wo_arr)))
            bo = float(h.out_proj.bias.detach().cpu().numpy().mean())
            b = float(beta[i]) if i < len(beta) else 0.0
            print(
                f"  [{i}] {nm:24s} beta={b:.4f} | ||W_c||={wc:6.3f} ||W_p||={wp:6.3f} "
                f"||w_out||={wo:5.3f} max|w_out|={womax:5.3f} b_out={bo:+.4f}"
            )

    p_maj = weights_dir / "policy_major_ema.cvnn"
    if p_maj.exists():
        m = CivNeuralPolicyNetV3()
        load_cvnn_v3(m, p_maj)
        m.eval()
        out["major"] = m
        ga = float(m.cand_attn.gamma_attn.item())
        _dump(f"policy_major (CVN3, gamma_attn={ga:.4f})", m.beta.detach().numpy(), m.hooks, MAJOR_HOOK_NAMES, f"[{BETA_MIN}, {BETA_MAX}]")

    p_tact = weights_dir / "policy_tactical_ema.cvnn"
    if p_tact.exists():
        hdr = struct.unpack("<8I", p_tact.read_bytes()[:32])
        t = load_tactical_cvnn(p_tact)
        t.eval()
        out["tactical"] = t
        tnames = [TACT_HOOK_NAMES.get(i, f"TH{i}") for i in range(len(t.hooks))]
        _dump(f"policy_tactical (TMNN v{hdr[1]}, file_hooks={hdr[2]})", t.beta.detach().numpy(), t.hooks, tnames, "[0.0, 0.85] (train_tact: 0.50)")

    p_diplo = weights_dir / "policy_diplo_ema.cvnn"
    if p_diplo.exists():
        hdr = struct.unpack("<8I", p_diplo.read_bytes()[:32])
        d = load_diplo_cvnn(p_diplo)
        d.eval()
        out["diplo"] = d
        dnames = ["DH0_ALLY_PACT", "DH1_COOP_WAR", "DH2_DEAL_EVAL", "DH3_WAR_BRIBE"]
        _dump(f"policy_diplo (DPNN v{hdr[1]}, file_hooks={hdr[2]})", d.beta.detach().numpy(), d.hooks, dnames, "[0.08, 0.80]")

    p_civ = weights_dir / "policy_civics_ema.cvnn"
    if p_civ.exists():
        hdr = struct.unpack("<8I", p_civ.read_bytes()[:32])
        c = load_civics_cvnn(p_civ)
        c.eval()
        out["civics"] = c
        cnames = ["CFH0_PANTHEON_BELIEF", "CFH1_WORLD_CONGRESS"]
        _dump(f"policy_civics (CFNN v{hdr[1]}, file_hooks={hdr[2]})", c.beta.detach().numpy(), c.hooks, cnames, "[0.08, 0.80]")

    p_cs = weights_dir / "policy_citystate_ema.cvnn"
    if p_cs.exists():
        cs = CoEvRolePolicyNet(num_hooks=2, magic=CSNN_MAGIC)
        load_cvnn_role(cs, p_cs)
        cs.eval()
        out["citystate"] = cs
        _dump("policy_citystate (CSNN)", cs.beta.detach().numpy(), cs.hooks, ["CSH0_CITY_PROD", "CSH1_TACT_POSTURE"], "[0.50, 1.50]")

    p_barb = weights_dir / "policy_barbarian_ema.cvnn"
    if p_barb.exists():
        br = CoEvRolePolicyNet(num_hooks=1, magic=BRNN_MAGIC)
        load_cvnn_role(br, p_barb)
        br.eval()
        out["barbarian"] = br
        _dump("policy_barbarian (BRNN)", br.beta.detach().numpy(), br.hooks, ["BH0_BARB_TACTICAL"], "[0.50, 1.50]")

    return out


def _collect_inputs(paths: Sequence[Path], max_files: int) -> Dict[str, List[Path]]:
    found: Dict[str, List[Path]] = {"major": [], "tact": [], "diplo": [], "civics": [], "coev1": []}
    for p in paths:
        if p.is_file():
            raw8 = p.read_bytes()[:8]
            if raw8 == COEV1_MAGIC:
                found["coev1"].append(p)
            elif p.name.endswith(".ttraj") or "tact" in p.name:
                found["tact"].append(p)
            elif "diplo" in p.name:
                found["diplo"].append(p)
            elif "civics" in p.name:
                found["civics"].append(p)
            else:
                found["major"].append(p)
        elif p.is_dir():
            for fp in sorted(p.rglob("*")):
                if not fp.is_file():
                    continue
                if fp.suffix == ".bin":
                    if fp.read_bytes()[:8] == COEV1_MAGIC:
                        found["coev1"].append(fp)
                elif fp.name in ("traj_v2.cvtraj", "traj.cvtraj"):
                    found["major"].append(fp)
                elif fp.name in ("traj_tact.ttraj", "tact.cvtraj"):
                    found["tact"].append(fp)
                elif fp.name in ("diplo.cvtraj", "traj_diplo.dtraj"):
                    found["diplo"].append(fp)
                elif fp.name in ("civics.cvtraj", "traj_civics.ctraj"):
                    found["civics"].append(fp)
    for k in found:
        if max_files > 0 and len(found[k]) > max_files:
            found[k] = found[k][:max_files]
    return found


def _load_major_from_coev1(bin_path: Path) -> Tuple[TrajBatchV2, Dict[str, bytes]]:
    raw = bin_path.read_bytes()
    ep = unpack_episode_coev1(raw)
    arr = ep["arrays"]
    n = int(arr["turn"].shape[0])
    nc = arr["num_cands"].astype(np.int32)
    flat_b = arr["flat_base"].astype(np.float32)
    flat_c = arr["flat_cands"].astype(np.float32)
    base_scores = np.zeros((n, 16), dtype=np.float32)
    cands = np.zeros((n, 16, 24), dtype=np.float32)
    cand_mask = np.zeros((n, 16), dtype=bool)
    off = 0
    for i in range(n):
        k = int(nc[i])
        base_scores[i, :k] = flat_b[off : off + k]
        cands[i, :k] = flat_c[off : off + k]
        cand_mask[i, :k] = True
        off += k
    batch = TrajBatchV2(
        turn=arr["turn"].astype(np.int32),
        player_id=arr["player_id"].astype(np.int32),
        civ_id=arr["civ_id"].astype(np.int64),
        hook_id=arr["hook_id"].astype(np.int64),
        num_cands=nc,
        chosen_idx=arr["chosen_idx"].astype(np.int64),
        temp=arr["temp"].astype(np.float32),
        log_prob=arr["log_prob"].astype(np.float32),
        z=arr["z"].astype(np.float32),
        m=arr["m"].astype(np.float32),
        s=arr["s"].astype(np.float32),
        base_scores=base_scores,
        cands=cands,
        cand_mask=cand_mask,
    )
    minor_streams = {k: bytes(v["bytes"]) for k, v in ep.get("minor_streams", {}).items() if v.get("bytes")}
    return batch, minor_streams


def _row_stats(base: np.ndarray, scaled_delta: np.ndarray, raw_delta: np.ndarray, mask: np.ndarray, floor_val: float, chosen_rec: np.ndarray) -> Dict[str, float]:
    """Compute within-decision std/range/gap/override/swamped statistics over multi-candidate rows."""
    n = base.shape[0]
    if n == 0:
        return {}
    k_arr = mask.sum(axis=1)
    max_k = mask.shape[1]

    # Center base_scores on valid entries
    b_masked = np.where(mask, base, -1e9)
    b_max = b_masked.max(axis=1, keepdims=True)
    b_cen = np.where(mask, np.clip(base - b_max, floor_val, 0.0), 0.0)

    # Top-2 base gap
    b_sorted = np.sort(np.where(mask, b_cen, -1e9), axis=1)
    gap01 = b_sorted[:, -1] - b_sorted[:, -2]
    b_min = np.where(mask, b_cen, 1e9).min(axis=1)
    b_range = -b_min  # since b_max == 0

    # Within-decision std of base_score, raw_delta, scaled_delta
    def _within_std(x: np.ndarray) -> np.ndarray:
        cnt = np.maximum(1, k_arr).astype(np.float64)
        xm = np.where(mask, x, 0.0).astype(np.float64)
        mu = xm.sum(axis=1, keepdims=True) / cnt[:, None]
        var = np.where(mask, (xm - mu) ** 2, 0.0).sum(axis=1) / cnt
        return np.sqrt(np.maximum(0.0, var))

    std_base = _within_std(b_cen)
    std_raw_d = _within_std(raw_delta)
    std_sd = _within_std(scaled_delta)

    sd_max = np.where(mask, scaled_delta, -1e9).max(axis=1)
    sd_min = np.where(mask, scaled_delta, 1e9).min(axis=1)
    sd_range = sd_max - sd_min

    base_arg = np.argmax(np.where(mask, b_cen, -1e9), axis=1)
    delta_arg = np.argmax(np.where(mask, scaled_delta, -1e9), axis=1)
    logit_arg = np.argmax(np.where(mask, b_cen + scaled_delta, -1e9), axis=1)

    rec_override = (chosen_rec != base_arg).mean()
    nn_override = (logit_arg != base_arg).mean()
    delta_disagree = (delta_arg != base_arg).mean()
    swamped = ((delta_arg != base_arg) & (logit_arg == base_arg)).mean()

    # Fraction of non-argmax valid candidates hitting the floor clamp
    non_top_mask = mask.copy()
    non_top_mask[np.arange(n), base_arg] = False
    n_non_top = max(1, int(non_top_mask.sum()))
    floor_hit = float(((b_cen <= floor_val + 1e-4) & non_top_mask).sum()) / n_non_top

    return {
        "N": int(n),
        "mean_K": float(k_arr.mean()),
        "pct_K_max": float((k_arr == max_k).mean() * 100.0),
        "std_base": float(std_base.mean()),
        "gap01": float(gap01.mean()),
        "range_base": float(b_range.mean()),
        "floor_hit_pct": float(floor_hit * 100.0),
        "std_raw_delta": float(std_raw_d.mean()),
        "std_beta_delta": float(std_sd.mean()),
        "range_beta_delta": float(sd_range.mean()),
        "ratio_std": float(std_sd.mean() / max(1e-8, std_base.mean())),
        "rec_override_pct": float(rec_override * 100.0),
        "nn_override_pct": float(nn_override * 100.0),
        "delta_disagree_pct": float(delta_disagree * 100.0),
        "swamped_pct": float(swamped * 100.0),
        "swamp_of_disagree_pct": float((swamped / max(1e-8, delta_disagree)) * 100.0),
    }


def _audit_major(batches: List[Tuple[str, TrajBatchV2]], model: Optional[CivNeuralPolicyNetV3], max_rows_per_file: int) -> None:
    if not batches:
        return
    print("\n" + "=" * 92)
    print(f"2. MAJOR BRAIN (H0..H6) SHORTLIST & RESIDUAL AUDIT ({len(batches)} games)")
    print("=" * 92)

    all_hook, all_turn, all_base, all_cands, all_mask, all_chosen, all_raw_d, all_sd, all_tags = [], [], [], [], [], [], [], [], []
    with torch.no_grad():
        for tag, b in batches:
            n = len(b)
            if n == 0:
                continue
            # Unroll 32D plan memory per (player_id) trajectory on the full episode BEFORE any subsampling
            if model is not None:
                by_p = defaultdict(list)
                for idx, pid in enumerate(b.player_id):
                    by_p[int(pid)].append(idx)
                traj_indices = []
                for pid, idxs in by_p.items():
                    arr = np.asarray(idxs, dtype=np.int64)
                    order = np.argsort(b.turn[arr], kind="stable")
                    traj_indices.append(arr[order])
                m32 = model.unroll_plan_memory(
                    torch.from_numpy(b.s),
                    torch.from_numpy(b.z),
                    torch.from_numpy(b.civ_id),
                    turn=torch.from_numpy(b.turn),
                    traj_indices=traj_indices,
                )
            else:
                m32 = None

            multi = np.flatnonzero(b.num_cands > 1)
            if max_rows_per_file > 0 and len(multi) > max_rows_per_file:
                stride = max(1, len(multi) // max_rows_per_file)
                multi = multi[::stride][:max_rows_per_file]
            if len(multi) == 0:
                continue

            hk = b.hook_id[multi]
            bs = b.base_scores[multi]
            cd = b.cands[multi]
            mk = b.cand_mask[multi]
            ch = b.chosen_idx[multi]
            tn = b.turn[multi]

            if model is not None:
                t_hk = torch.from_numpy(hk)
                t_civ = torch.from_numpy(b.civ_id[multi])
                t_z = torch.from_numpy(b.z[multi])
                t_m = m32[multi]
                t_s = torch.from_numpy(b.s[multi])
                t_bs = torch.from_numpy(bs)
                t_cd = torch.from_numpy(cd)
                t_mk = torch.from_numpy(mk)

                # Compute logits and isolate beta*delta cleanly
                logits, _, _ = model(t_hk, t_civ, t_z, t_m, t_s, t_bs, t_cd, cand_mask=t_mk, sparse_hooks=True, compute_value=False)
                # Recover exact base_centered and beta*delta
                masked_b = t_bs.masked_fill(~t_mk, -1e9)
                max_b = masked_b.max(dim=-1, keepdim=True).values
                base_c = (t_bs - max_b).clamp(-3.5, 0.0)
                sd = (logits - base_c).masked_fill(~t_mk, 0.0).numpy()
                beta_eff = model.beta.clamp(BETA_MIN, BETA_MAX).detach().numpy()
                raw_d = sd / beta_eff[hk][:, None]
            else:
                sd = np.zeros_like(bs)
                raw_d = np.zeros_like(bs)

            all_hook.append(hk)
            all_turn.append(tn)
            all_base.append(bs)
            all_cands.append(cd)
            all_mask.append(mk)
            all_chosen.append(ch)
            all_raw_d.append(raw_d)
            all_sd.append(sd)
            all_tags.extend([tag] * len(multi))

    hook = np.concatenate(all_hook)
    turn = np.concatenate(all_turn)
    base = np.concatenate(all_base)
    cands = np.concatenate(all_cands)
    mask = np.concatenate(all_mask)
    chosen = np.concatenate(all_chosen)
    raw_d = np.concatenate(all_raw_d)
    sd = np.concatenate(all_sd)
    tags = np.array(all_tags)

    hdr = (
        f"{'Hook':20s} {'N':>7s} {'avgK':>5s} {'K=16%':>6s} {'stdB':>6s} {'gap01':>6s} "
        f"{'flr%':>5s} {'stdBD':>6s} {'BD/B':>5s} {'recOv%':>6s} {'M12Ov%':>6s} {'dDis%':>6s} {'Swmp%':>6s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for h_id in range(7):
        idx = np.flatnonzero(hook == h_id)
        if len(idx) == 0:
            continue
        st = _row_stats(base[idx], sd[idx], raw_d[idx], mask[idx], -3.5, chosen[idx])
        nm = f"H{h_id}_{MAJOR_HOOK_NAMES[h_id]}"
        print(
            f"{nm:20s} {st['N']:7d} {st['mean_K']:5.2f} {st['pct_K_max']:5.1f}% "
            f"{st['std_base']:6.3f} {st['gap01']:6.3f} {st['floor_hit_pct']:4.1f}% "
            f"{st['std_beta_delta']:6.3f} {st['ratio_std']:5.2f} "
            f"{st['rec_override_pct']:5.1f}% {st['nn_override_pct']:5.1f}% "
            f"{st['delta_disagree_pct']:5.1f}% {st['swamped_pct']:5.1f}%"
        )

    # Split H4 into Mode 0 (Approach/DoW) vs Mode 1 (Peace Willingness)
    h4 = np.flatnonzero(hook == 4)
    if len(h4) > 0:
        m0 = h4[cands[h4, 0, 0] < 0.5]
        m1 = h4[cands[h4, 0, 0] >= 0.5]
        print("\n  [H4 Sub-mode Split]")
        for sub_nm, sidx in [("H4_Approach/DoW", m0), ("H4_PeaceTreaty", m1)]:
            if len(sidx) == 0:
                continue
            st = _row_stats(base[sidx], sd[sidx], raw_d[sidx], mask[sidx], -3.5, chosen[sidx])
            print(
                f"  {sub_nm:18s} {st['N']:7d} {st['mean_K']:5.2f} {st['pct_K_max']:5.1f}% "
                f"{st['std_base']:6.3f} {st['gap01']:6.3f} {st['floor_hit_pct']:4.1f}% "
                f"{st['std_beta_delta']:6.3f} {st['ratio_std']:5.2f} "
                f"{st['rec_override_pct']:5.1f}% {st['nn_override_pct']:5.1f}% "
                f"{st['delta_disagree_pct']:5.1f}% {st['swamped_pct']:5.1f}%"
            )

    # Detailed H0_CITY_PROD shortlist coverage & residual authority by unit/building category
    h0 = np.flatnonzero(hook == 0)
    if len(h0) > 0:
        print("\n" + "-" * 92)
        print("2B. H0_CITY_PROD SHORTLIST COVERAGE & M12 RESIDUAL AUTHORITY BY CATEGORY")
        print("-" * 92)
        c0 = cands[h0]  # [N0, 16, 24]
        m0 = mask[h0]   # [N0, 16]
        b0 = np.where(m0, np.clip(base[h0] - np.where(m0, base[h0], -1e9).max(axis=1, keepdims=True), -3.5, 0.0), -1e9)
        sd0 = sd[h0]
        lg0 = np.where(m0, b0 + sd0, -1e9)
        d0_only = np.where(m0, sd0, -1e9)
        t0 = turn[h0]

        is_unit = m0 & ((c0[:, :, 1] > 0.5) | (c0[:, :, 4] > 0.5) | (c0[:, :, 5] > 0.5))
        is_bldg = m0 & (c0[:, :, 0] > 0.5)

        cats = [
            ("Settler",        is_unit & (c0[:, :, 8] > 0.5)),
            ("Worker/WkBoat",  is_unit & (c0[:, :, 14] > 0.5)),
            ("TradeUnit",      is_unit & (c0[:, :, 19] > 0.5)),
            ("Ranged(nonSg)",  is_unit & (c0[:, :, 16] > 0.5) & (c0[:, :, 12] < 0.5)),
            ("Siege",          is_unit & (c0[:, :, 12] > 0.5)),
            ("Melee/Combat",   is_unit & (c0[:, :, 10] > 0.5) & (c0[:, :, 16] < 0.5) & (c0[:, :, 12] < 0.5) & (c0[:, :, 9] < 0.5)),
            ("NavalUnit",      is_unit & (c0[:, :, 9] > 0.5)),
            ("WorldWonder",    is_bldg & (c0[:, :, 7] > 0.75)),
            ("NonWonderBldg",  is_bldg & (c0[:, :, 7] < 0.75)),
            ("Proc/Project",   m0 & ((c0[:, :, 2] > 0.5) | (c0[:, :, 3] > 0.5))),
        ]
        base_pick = np.argmax(b0, axis=1)
        m12_pick = np.argmax(lg0, axis=1)
        d_pick = np.argmax(d0_only, axis=1)
        n0 = len(h0)
        print(
            f"{'Category':15s} {'In16%':>6s} {'E<=80%':>7s} {'M81-160':>7s} {'L>160%':>7s} "
            f"{'avgB':>6s} {'B=-3.5%':>7s} {'dBD_v0':>7s} {'VP_pk%':>7s} {'M12pk%':>7s} {'DltPk%':>7s} {'Keep%':>6s}"
        )
        early = t0 <= 80
        mid = (t0 > 80) & (t0 <= 160)
        late = t0 > 160
        for cname, cmask in cats:
            present = cmask.any(axis=1)
            n_pres = int(present.sum())
            if n_pres == 0:
                print(f"{cname:15s}   0.0%    0.0%    0.0%    0.0%     --      --      --     --     --     --     --")
                continue
            p_all = 100.0 * n_pres / n0
            p_e = 100.0 * (present & early).sum() / max(1, early.sum())
            p_m = 100.0 * (present & mid).sum() / max(1, mid.sum())
            p_l = 100.0 * (present & late).sum() / max(1, late.sum())
            # Best candidate of this category per decision where present
            b_cat = np.where(cmask, b0, -1e9).max(axis=1)[present]
            best_cat_idx = np.argmax(np.where(cmask, b0, -1e9), axis=1)[present]
            rows_p = np.flatnonzero(present)
            sd_cat = sd0[rows_p, best_cat_idx]
            sd_top = sd0[rows_p, base_pick[rows_p]]
            dbd_v0 = float((sd_cat - sd_top).mean())
            flr_pct = float((b_cat <= -3.499).mean() * 100.0)

            vp_is = cmask[np.arange(n0), base_pick]
            m12_is = cmask[np.arange(n0), m12_pick]
            d_is = cmask[np.arange(n0), d_pick]
            # Keep rate: when VP picks this category, how often does M12 keep it?
            keep_pct = 100.0 * (vp_is & m12_is).sum() / max(1, vp_is.sum()) if vp_is.sum() > 0 else float("nan")
            print(
                f"{cname:15s} {p_all:5.1f}% {p_e:6.1f}% {p_m:6.1f}% {p_l:6.1f}% "
                f"{b_cat.mean():6.2f} {flr_pct:6.1f}% {dbd_v0:+7.3f} "
                f"{100.0*vp_is.sum()/n_pres:6.1f}% {100.0*m12_is.sum()/n_pres:6.1f}% "
                f"{100.0*d_is.sum()/n_pres:6.1f}% {keep_pct:5.1f}%"
            )

        # Also check how often Settler/Worker/Ranged/Siege sit in slots 11..15 (i.e. rescued by slot-reserve!)
        print("\n  [H0 Slot-Reserve Rescue Check: % of category appearances sitting in slots 11..15 with base=-3.5]")
        for cname, cmask in cats[:6]:
            present = cmask.any(axis=1)
            if not present.any():
                continue
            rows_p = np.flatnonzero(present)
            best_idx = np.argmax(np.where(cmask, b0, -1e9), axis=1)[rows_p]
            in_tail = (best_idx >= 11).mean() * 100.0
            in_tail_flr = ((best_idx >= 11) & (b0[rows_p, best_idx] <= -3.499)).mean() * 100.0
            in_tail_m12_picked = ((best_idx >= 11) & (m12_pick[rows_p] == best_idx)).sum()
            n_tail = int((best_idx >= 11).sum())
            print(
                f"    {cname:15s}: tail(slot>=11)={in_tail:5.1f}% (n={n_tail}), "
                f"tail&floor(-3.5)={in_tail_flr:5.1f}%, M12_picked_from_tail={in_tail_m12_picked}/{n_tail} "
                f"({100.0*in_tail_m12_picked/max(1,n_tail):.1f}%)"
            )

    # Check H1_TECH shortlist saturation and flavor distribution
    h1 = np.flatnonzero(hook == 1)
    if len(h1) > 0:
        print("\n" + "-" * 92)
        print("2C. H1_TECH SHORTLIST SATURATION & RESIDUAL MARGIN")
        print("-" * 92)
        k1 = mask[h1].sum(axis=1)
        print(f"  H1_TECH: N={len(h1)}, K min={k1.min()} med={np.median(k1):.1f} mean={k1.mean():.2f} max={k1.max()} | K==16: {100.0*(k1==16).mean():.1f}% | K>=12: {100.0*(k1>=12).mean():.1f}%")


def _audit_tactical(tact_files: List[Path], extra_blobs: List[bytes], model) -> None:
    recs = []
    for fp in tact_files:
        recs.extend(load_ttr1(fp))
    for blob in extra_blobs:
        recs.extend(load_ttr1_bytes(blob))
    if not recs:
        return
    print("\n" + "=" * 92)
    print(f"3. TACTICAL BRAIN (TH0..TH4) SHORTLIST & RESIDUAL AUDIT ({len(recs)} records)")
    print("=" * 92)
    # Subsample if huge
    if len(recs) > 25000:
        stride = max(1, len(recs) // 25000)
        recs = recs[::stride]

    by_h = defaultdict(list)
    for r in recs:
        if len(r.base_scores) > 1:
            by_h[int(r.hook_id)].append(r)

    hdr = (
        f"{'Hook':24s} {'N':>7s} {'avgK':>5s} {'K=16%':>6s} {'stdB':>6s} {'gap01':>6s} "
        f"{'flr%':>5s} {'stdBD':>6s} {'BD/B':>5s} {'recOv%':>6s} {'M12Ov%':>6s} {'dDis%':>6s} {'Swmp%':>6s}"
    )
    print(hdr)
    print("-" * len(hdr))
    with torch.no_grad():
        for h_id in sorted(by_h.keys()):
            hrecs = by_h[h_id]
            n = len(hrecs)
            s_arr = np.stack([r.s for r in hrecs], axis=0).astype(np.float32)
            base = np.zeros((n, 16), dtype=np.float32)
            cands = np.zeros((n, 16, 16), dtype=np.float32)
            mask = np.zeros((n, 16), dtype=bool)
            chosen = np.zeros((n,), dtype=np.int64)
            for i, r in enumerate(hrecs):
                k = min(16, int(len(r.base_scores)))
                base[i, :k] = r.base_scores[:k]
                cands[i, :k] = r.cands[:k]
                mask[i, :k] = True
                chosen[i] = int(r.chosen_idx)
            if model is not None and h_id < len(model.hooks):
                t_s = torch.from_numpy(s_arr)
                t_c = torch.from_numpy(cands)
                t_b = torch.from_numpy(base)
                t_m = torch.from_numpy(mask)
                _, deltas = model.forward_hook(h_id, t_s, t_c, t_b, mask=t_m)
                sd = deltas.numpy()
                beta_h = float(model.beta[h_id].item())
                raw_d = sd / beta_h if abs(beta_h) > 1e-8 else np.zeros_like(sd)
            else:
                sd = np.zeros_like(base)
                raw_d = np.zeros_like(base)
            st = _row_stats(base, sd, raw_d, mask, -10.0, chosen)
            nm = f"TH{h_id}_{TACT_HOOK_NAMES.get(h_id, str(h_id))}"
            print(
                f"{nm:24s} {st['N']:7d} {st['mean_K']:5.2f} {st['pct_K_max']:5.1f}% "
                f"{st['std_base']:6.3f} {st['gap01']:6.3f} {st['floor_hit_pct']:4.1f}% "
                f"{st['std_beta_delta']:6.3f} {st['ratio_std']:5.2f} "
                f"{st['rec_override_pct']:5.1f}% {st['nn_override_pct']:5.1f}% "
                f"{st['delta_disagree_pct']:5.1f}% {st['swamped_pct']:5.1f}%"
            )


def _audit_diplo(diplo_files: List[Path], extra_blobs: List[bytes], model) -> None:
    recs = []
    for fp in diplo_files:
        recs.extend(load_dtr1_records(fp))
    for blob in extra_blobs:
        recs.extend(load_dtr1_bytes(blob))
    if not recs:
        return
    print("\n" + "=" * 92)
    print(f"4. DIPLO BRAIN (DH0..DH3) SHORTLIST & RESIDUAL AUDIT ({len(recs)} records)")
    print("=" * 92)
    by_h = defaultdict(list)
    for r in recs:
        if r.num_cands > 1:
            by_h[int(r.hook_id)].append(r)
    dnames = {0: "DH0_ALLY_PACT", 1: "DH1_COOP_WAR", 2: "DH2_DEAL_EVAL", 3: "DH3_WAR_BRIBE"}
    hdr = (
        f"{'Hook':20s} {'N':>7s} {'avgK':>5s} {'K=8%':>6s} {'stdB':>6s} {'gap01':>6s} "
        f"{'flr%':>5s} {'stdBD':>6s} {'BD/B':>5s} {'recOv%':>6s} {'M12Ov%':>6s} {'dDis%':>6s} {'Swmp%':>6s}"
    )
    print(hdr)
    print("-" * len(hdr))
    with torch.no_grad():
        for h_id in sorted(by_h.keys()):
            hrecs = by_h[h_id]
            n = len(hrecs)
            s_arr = np.stack([r.s for r in hrecs], axis=0).astype(np.float32)
            z_arr = np.stack([r.z for r in hrecs], axis=0).astype(np.float32)
            base = np.zeros((n, 8), dtype=np.float32)
            cands = np.zeros((n, 8, 16), dtype=np.float32)
            mask = np.zeros((n, 8), dtype=bool)
            chosen = np.zeros((n,), dtype=np.int64)
            for i, r in enumerate(hrecs):
                k = min(8, int(r.num_cands))
                base[i, :k] = r.base_scores[:k]
                cands[i, :k] = r.cands[:k]
                mask[i, :k] = True
                chosen[i] = int(r.chosen_idx)
            if model is not None and h_id < len(model.hooks):
                h_s = model.encode_context(torch.from_numpy(s_arr), torch.from_numpy(z_arr))
                raw_d = model.hooks[h_id](h_s, torch.from_numpy(cands)).numpy()
                sd = float(model.beta[h_id].item()) * raw_d
            else:
                raw_d = np.zeros_like(base)
                sd = np.zeros_like(base)
            st = _row_stats(base, sd, raw_d, mask, -1e6, chosen)
            nm = dnames.get(h_id, f"DH{h_id}")
            print(
                f"{nm:20s} {st['N']:7d} {st['mean_K']:5.2f} {st['pct_K_max']:5.1f}% "
                f"{st['std_base']:6.3f} {st['gap01']:6.3f} {st['floor_hit_pct']:4.1f}% "
                f"{st['std_beta_delta']:6.3f} {st['ratio_std']:5.2f} "
                f"{st['rec_override_pct']:5.1f}% {st['nn_override_pct']:5.1f}% "
                f"{st['delta_disagree_pct']:5.1f}% {st['swamped_pct']:5.1f}%"
            )


def _audit_civics(civics_files: List[Path], extra_blobs: List[bytes], model) -> None:
    recs = []
    for fp in civics_files:
        recs.extend(load_cfr1_records(fp))
    for blob in extra_blobs:
        recs.extend(load_cfr1_bytes(blob))
    if not recs:
        return
    print("\n" + "=" * 92)
    print(f"5. CIVICS/FAITH BRAIN (CFH0..CFH1) SHORTLIST & RESIDUAL AUDIT ({len(recs)} records)")
    print("=" * 92)
    by_h = defaultdict(list)
    for r in recs:
        if r.num_cands > 1:
            by_h[int(r.hook_id)].append(r)
    cnames = {0: "CFH0_PANTHEON_BELIEF", 1: "CFH1_WORLD_CONGRESS"}
    hdr = (
        f"{'Hook':22s} {'N':>7s} {'avgK':>5s} {'K=16%':>6s} {'stdB':>6s} {'gap01':>6s} "
        f"{'flr%':>5s} {'stdBD':>6s} {'BD/B':>5s} {'recOv%':>6s} {'M12Ov%':>6s} {'dDis%':>6s} {'Swmp%':>6s}"
    )
    print(hdr)
    print("-" * len(hdr))
    with torch.no_grad():
        for h_id in sorted(by_h.keys()):
            hrecs = by_h[h_id]
            n = len(hrecs)
            s_arr = np.stack([r.s for r in hrecs], axis=0).astype(np.float32)
            z_arr = np.stack([r.z for r in hrecs], axis=0).astype(np.float32)
            base = np.zeros((n, 16), dtype=np.float32)
            cands = np.zeros((n, 16, 16), dtype=np.float32)
            mask = np.zeros((n, 16), dtype=bool)
            chosen = np.zeros((n,), dtype=np.int64)
            for i, r in enumerate(hrecs):
                k = min(16, int(r.num_cands))
                base[i, :k] = r.base_scores[:k]
                cands[i, :k] = r.cands[:k]
                mask[i, :k] = True
                chosen[i] = int(r.chosen_idx)
            if model is not None and h_id < len(model.hooks):
                h_s = model.encode_context(torch.from_numpy(s_arr), torch.from_numpy(z_arr))
                raw_d = model.hooks[h_id](h_s, torch.from_numpy(cands)).numpy()
                sd = float(model.beta[h_id].item()) * raw_d
            else:
                raw_d = np.zeros_like(base)
                sd = np.zeros_like(base)
            st = _row_stats(base, sd, raw_d, mask, -1e6, chosen)
            nm = cnames.get(h_id, f"CFH{h_id}")
            print(
                f"{nm:22s} {st['N']:7d} {st['mean_K']:5.2f} {st['pct_K_max']:5.1f}% "
                f"{st['std_base']:6.3f} {st['gap01']:6.3f} {st['floor_hit_pct']:4.1f}% "
                f"{st['std_beta_delta']:6.3f} {st['ratio_std']:5.2f} "
                f"{st['rec_override_pct']:5.1f}% {st['nn_override_pct']:5.1f}% "
                f"{st['delta_disagree_pct']:5.1f}% {st['swamped_pct']:5.1f}%"
            )


def main() -> None:
    t0 = time.perf_counter()
    ap = argparse.ArgumentParser(description="Audit 16-candidate shortlist coverage and per-hook residual authority.")
    ap.add_argument(
        "--weights-dir",
        type=Path,
        default=REPO_ROOT / "weights/milestones/m12_exp1_armA_vts_king25",
        help="Directory with policy_*_ema.cvnn weights to audit and forward-score.",
    )
    ap.add_argument(
        "--trajs",
        type=Path,
        nargs="*",
        default=[],
        help="Trajectory files or directories (.cvtraj, .ttraj, COEV1BIN .bin).",
    )
    ap.add_argument("--max-files", type=int, default=12, help="Max files per stream (0=all).")
    ap.add_argument("--max-rows-per-file", type=int, default=4000, help="Subsample major rows per file for <2s speed (0=all).")
    args = ap.parse_args()

    models = _audit_weights(args.weights_dir)

    traj_paths = list(args.trajs)
    if not traj_paths:
        # Sensible local defaults if present
        for cand in [
            REPO_ROOT / "weights/w10a_harvest/eval_out/traces",
            REPO_ROOT / "weights/v3_e8/eval_w8d_6b_cert/sample_only",
        ]:
            if cand.exists():
                traj_paths.append(cand)

    found = _collect_inputs(traj_paths, args.max_files)
    major_batches: List[Tuple[str, TrajBatchV2]] = []
    extra_tact, extra_diplo, extra_civics = [], [], []

    for fp in found["coev1"]:
        b, minors = _load_major_from_coev1(fp)
        major_batches.append((fp.name, b))
        if "tact" in minors:
            extra_tact.append(minors["tact"])
        if "diplo" in minors:
            extra_diplo.append(minors["diplo"])
        if "civics" in minors:
            extra_civics.append(minors["civics"])

    for fp in found["major"]:
        major_batches.append((fp.parent.name, read_cvtraj_v2(fp)))

    _audit_major(major_batches, models.get("major"), args.max_rows_per_file)
    _audit_tactical(found["tact"], extra_tact, models.get("tactical"))
    _audit_diplo(found["diplo"], extra_diplo, models.get("diplo"))
    _audit_civics(found["civics"], extra_civics, models.get("civics"))

    print(f"\n[audit_shortlist_residual] Completed in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
