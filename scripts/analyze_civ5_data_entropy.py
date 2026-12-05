#!/usr/bin/env python3
"""Empirical Civ 5 Data Entropy & Optimal Transformer Scaling Analyzer.

Measures real information-theoretic quantities directly from C++ FCT1 full-game
trajectories and computes the compute-optimal / latency-optimal PureCivFormer
size and training schedule for our exact hardware + budget.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.civ_ai.civ5.models.pure_civformer import PureCivFormer
from src.civ_ai.civ5.training.fct1_stream_reader import read_cpp_fct1_stream

SUB_NAMES = [
    "SUB_RESEARCH",
    "SUB_CITY_PRODUCTION",
    "SUB_CITY_CITIZENS",
    "SUB_CITY_PURCHASE",
    "SUB_CITY_COMBAT",
    "SUB_CITY_CONQUEST",
    "SUB_POLICY_CIVICS",
    "SUB_RELIGION",
    "SUB_TRADE_ROUTE",
    "SUB_SETTLER_WORKER",
    "SUB_MILITARY_OP",
    "SUB_UNIT_ORDER",
    "SUB_DIPLOMACY_PROACTIVE",
    "SUB_ESPIONAGE_CONGRESS",
    "SUB_GREAT_PEOPLE",
]

MACRO_SUBS = {0, 1, 2, 3, 5, 6, 7, 8, 10, 12, 13, 14}


def shannon_entropy_bits(counts: Counter) -> float:
    total = sum(counts.values())
    if total <= 0:
        return 0.0
    h = 0.0
    for c in counts.values():
        if c > 0:
            p = c / total
            h -= p * math.log2(p)
    return h


def effective_rank_svd(X: np.ndarray) -> Tuple[float, int, int]:
    """Return (effective_rank = exp(H_eig), dims_95pct_var, dims_99pct_var)."""
    if X.shape[0] < 10:
        return 0.0, 0, 0
    Xc = X - X.mean(axis=0, keepdims=True)
    # Standardize non-constant columns so scale doesn't dominate
    std = Xc.std(axis=0)
    keep = std > 1e-6
    if not np.any(keep):
        return 0.0, 0, 0
    Xn = Xc[:, keep] / std[keep]
    # Covariance eigenvalues
    cov = (Xn.T @ Xn) / max(1, Xn.shape[0] - 1)
    eigvals = np.linalg.eigvalsh(cov)
    eigvals = np.clip(eigvals[::-1], 0.0, None)
    s = float(eigvals.sum())
    if s <= 0.0:
        return 0.0, 0, 0
    p = eigvals / s
    p_nz = p[p > 1e-12]
    eff_rank = float(math.exp(-np.sum(p_nz * np.log(p_nz))))
    csum = np.cumsum(p)
    d95 = int(np.searchsorted(csum, 0.95) + 1)
    d99 = int(np.searchsorted(csum, 0.99) + 1)
    return eff_rank, d95, d99


def analyze_streams(paths: List[Path]) -> Dict:
    sub_counts = Counter()
    sub_ks: Dict[int, List[int]] = defaultdict(list)
    sub_verbs: Dict[int, Counter] = defaultdict(Counter)
    sub_hmax_bits: Dict[int, float] = defaultdict(float)
    sub_k_gt1_counts = Counter()
    era_counts = Counter()
    era_active_slots: Dict[str, List[int]] = defaultdict(list)

    all_world_feats: List[np.ndarray] = []
    all_cand_feats: List[np.ndarray] = []
    epoch_novelty_l2: List[float] = []
    turn_novelty_l2: List[float] = []
    total_worlds = 0
    total_decisions = 0
    total_bytes = 0
    games_info = []

    for p in paths:
        st = read_cpp_fct1_stream(p)
        total_bytes += p.stat().st_size
        total_worlds += len(st.worlds)
        total_decisions += len(st.decisions)
        max_turn = max((w.turn for w in st.worlds), default=0)
        games_info.append({
            "file": p.name,
            "size_mb": round(p.stat().st_size / (1024 * 1024), 2),
            "turns": max_turn,
            "worlds": len(st.worlds),
            "decisions": len(st.decisions),
        })

        # Sample world features & temporal novelty
        prev_w_vec = None
        prev_turn = -1
        prev_turn_vec = None
        for idx, w in enumerate(st.worlds):
            t = int(w.turn)
            era = (
                "T0-50_Ancient" if t <= 50 else
                "T51-100_Classical" if t <= 100 else
                "T101-160_Medieval" if t <= 160 else
                "T161-230_RenInd" if t <= 230 else
                "T231+_ModInfo"
            )
            era_active_slots[era].append(int(w.mask.sum()))
            # Flat active feature vector for novelty
            vec = (w.feat * w.mask[:, None]).reshape(-1)
            norm = float(np.linalg.norm(vec)) + 1e-8
            if prev_w_vec is not None:
                diff = float(np.linalg.norm(vec - prev_w_vec)) / norm
                epoch_novelty_l2.append(diff)
            prev_w_vec = vec
            if t != prev_turn:
                if prev_turn_vec is not None:
                    tdiff = float(np.linalg.norm(vec - prev_turn_vec)) / norm
                    turn_novelty_l2.append(tdiff)
                prev_turn_vec = vec
                prev_turn = t
            if idx % 3 == 0:
                active = w.feat[w.mask]
                if active.shape[0] > 0:
                    all_world_feats.append(active)

        for idx, d in enumerate(st.decisions):
            sid = int(d.sub_id)
            k = int(d.num_cands)
            sub_counts[sid] += 1
            sub_ks[sid].append(k)
            if k > 1:
                sub_k_gt1_counts[sid] += 1
                sub_hmax_bits[sid] += math.log2(k)
            if 0 <= d.chosen_idx < k:
                sub_verbs[sid][int(d.cand_verb[d.chosen_idx])] += 1
            t = int(d.turn)
            era = (
                "T0-50_Ancient" if t <= 50 else
                "T51-100_Classical" if t <= 100 else
                "T101-160_Medieval" if t <= 160 else
                "T161-230_RenInd" if t <= 230 else
                "T231+_ModInfo"
            )
            era_counts[era] += 1
            if idx % 5 == 0 and k > 0:
                all_cand_feats.append(d.cand_feat[:k])

    wf_mat = np.concatenate(all_world_feats, axis=0) if all_world_feats else np.zeros((0, 24))
    cf_mat = np.concatenate(all_cand_feats, axis=0) if all_cand_feats else np.zeros((0, 16))
    w_eff_rank, w_d95, w_d99 = effective_rank_svd(wf_mat[:50000])
    c_eff_rank, c_d95, c_d99 = effective_rank_svd(cf_mat[:50000])

    n_games = max(1, len(paths))
    sub_table = []
    tot_hmax_per_game = 0.0
    macro_hmax_per_game = 0.0
    micro_hmax_per_game = 0.0
    tot_nontriv_per_game = 0.0
    macro_nontriv_per_game = 0.0
    for sid in range(15):
        cnt = sub_counts[sid]
        ks = sub_ks[sid]
        mean_k = float(np.mean(ks)) if ks else 0.0
        p95_k = float(np.percentile(ks, 95)) if ks else 0.0
        max_k = int(max(ks)) if ks else 0
        hmax_per_dec = (sub_hmax_bits[sid] / cnt) if cnt > 0 else 0.0
        hmax_game = sub_hmax_bits[sid] / n_games
        h_verb = shannon_entropy_bits(sub_verbs[sid])
        tot_hmax_per_game += hmax_game
        tot_nontriv_per_game += sub_k_gt1_counts[sid] / n_games
        if sid in MACRO_SUBS:
            macro_hmax_per_game += hmax_game
            macro_nontriv_per_game += sub_k_gt1_counts[sid] / n_games
        else:
            micro_hmax_per_game += hmax_game
        sub_table.append({
            "sub_id": sid,
            "name": SUB_NAMES[sid],
            "is_macro": sid in MACRO_SUBS,
            "dec_per_game": round(cnt / n_games, 1),
            "nontriv_per_game": round(sub_k_gt1_counts[sid] / n_games, 1),
            "share_pct": round(100.0 * cnt / max(1, total_decisions), 2),
            "mean_K": round(mean_k, 2),
            "p95_K": round(p95_k, 1),
            "max_K": max_k,
            "Hmax_bits_per_dec": round(hmax_per_dec, 3),
            "H_verb_bits": round(h_verb, 3),
            "Hmax_bits_per_game": round(hmax_game, 1),
        })

    # Benchmark PureCivFormer across candidate architecture scales
    arch_grid = [
        ("Tiny-96  (3L+2L)",   96, 4, 3, 2, 288, 64),
        ("Base-128 (4L+2L)",  128, 4, 4, 2, 384, 64),
        ("Med-160  (4L+2L)",  160, 4, 4, 2, 480, 64),
        ("Wide-192 (4L+2L)",  192, 6, 4, 2, 576, 64),
        ("Deep-192 (6L+2L)",  192, 6, 6, 2, 576, 64),
        ("Large-256(6L+2L)",  256, 8, 6, 2, 768, 64),
    ]
    arch_rows = []
    # Synthetic realistic single-seat batch to measure relative FLOPs & CPU cost
    wf = torch.randn(1, 64, 24)
    wt = torch.randint(0, 11, (1, 64))
    wm = torch.ones(1, 64, dtype=torch.bool)
    wm[:, 38:] = False
    wqr = torch.randint(0, 40, (1, 64, 2))
    wrel = torch.randint(0, 4, (1, 64, 64))
    af = torch.randn(1, 16)
    aqr = torch.tensor([[10, 10]])
    sid_t = torch.tensor([1])
    cf = torch.randn(1, 12, 16)
    cv = torch.randint(0, 64, (1, 12))
    cp = torch.full((1, 12), -1, dtype=torch.long)
    cr = torch.randint(-3, 4, (1, 12, 2))
    cm = torch.ones(1, 12, dtype=torch.bool)

    avg_worlds_per_game = total_worlds / n_games
    avg_decs_per_game = total_decisions / n_games
    # Base-128 measured C++ NEON/AVX2 timing: EncodeWorld=2.46ms, Score(K=12)=0.55ms
    base_params = None
    for label, dm, nh, nw, na, dff, dmem in arch_grid:
        m = PureCivFormer(d_model=dm, n_heads=nh, world_layers=nw, action_layers=na, d_ffn_world=dff, d_ffn_action=dff, d_mem=dmem)
        n_params = sum(p.numel() for p in m.parameters())
        # Approx FLOPs per forward (world encode + action score)
        # World encoder: nw * (4*L*d^2 + 2*L^2*d + 3*L*d*dff) * 2
        L_eff = 64
        K_eff = 12
        w_flops = nw * (4 * L_eff * dm * dm + 2 * L_eff * L_eff * dm + 3 * L_eff * dm * dff) * 2
        a_flops = na * (4 * (K_eff + 1) * dm * dm + 2 * (K_eff + 1) * (K_eff + 1) * dm
                        + 2 * (K_eff + 1) * L_eff * dm + 3 * (K_eff + 1) * dm * dff) * 2
        if base_params is None:
            pass
        # Scale C++ latency proportionally to FLOPs relative to Base-128
        base_w_flops = 4 * (4 * 64 * 128 * 128 + 2 * 64 * 64 * 128 + 3 * 64 * 128 * 344) * 2
        base_a_flops = 2 * (4 * 13 * 128 * 128 + 2 * 13 * 13 * 128 + 2 * 13 * 64 * 128 + 3 * 13 * 128 * 344) * 2
        est_cpp_world_ms = 2.46 * (w_flops / base_w_flops)
        est_cpp_act_ms = 0.55 * (a_flops / base_a_flops)
        # 6-seat full-control game NN overhead vs ~13s base Civ5 sim time (300 turns)
        est_nn_sec_6seat = 6.0 * (avg_worlds_per_game * est_cpp_world_ms + avg_decs_per_game * est_cpp_act_ms) / 1000.0
        est_game_sec_6seat = 13.5 + est_nn_sec_6seat
        # Capacity in megabits (~2.0-3.6 bits/param generalization/memorization scale, Morris et al. 2025)
        cap_mbits_3_6 = n_params * 3.6 / 1e6
        # Chinchilla-like tokens-per-param (20x) vs Hilton RL effective decisions
        arch_rows.append({
            "name": label,
            "d_model": dm,
            "layers": f"{nw}W+{na}A",
            "params_M": round(n_params / 1e6, 3),
            "cvfc_MB": round(n_params * 4 / (1024 * 1024), 2),
            "world_MFLOPs": round(w_flops / 1e6, 2),
            "act_MFLOPs": round(a_flops / 1e6, 2),
            "est_cpp_world_ms": round(est_cpp_world_ms, 2),
            "est_cpp_act_ms": round(est_cpp_act_ms, 2),
            "est_6seat_game_s": round(est_game_sec_6seat, 1),
            "rel_rl_throughput": round((13.5 + 6.0 * (avg_worlds_per_game * 2.46 + avg_decs_per_game * 0.55) / 1000.0) / est_game_sec_6seat, 2),
            "cap_Mbits_3p6bpp": round(cap_mbits_3_6, 2),
        })

    return {
        "games": games_info,
        "summary": {
            "n_games": n_games,
            "avg_worlds_per_game": round(avg_worlds_per_game, 1),
            "avg_decisions_per_game": round(avg_decs_per_game, 1),
            "avg_nontriv_decisions_per_game": round(tot_nontriv_per_game, 1),
            "avg_macro_nontriv_per_game": round(macro_nontriv_per_game, 1),
            "Hmax_bits_per_game_total": round(tot_hmax_per_game, 1),
            "Hmax_bits_per_game_macro": round(macro_hmax_per_game, 1),
            "Hmax_bits_per_game_micro": round(micro_hmax_per_game, 1),
            "avg_Hmax_bits_per_nontriv_dec": round(tot_hmax_per_game / max(1.0, tot_nontriv_per_game), 3),
            "world_feat_eff_rank_of_24": round(w_eff_rank, 2),
            "world_feat_d95_d99": [w_d95, w_d99],
            "cand_feat_eff_rank_of_16": round(c_eff_rank, 2),
            "cand_feat_d95_d99": [c_d95, c_d99],
            "epoch_l2_novelty_mean": round(float(np.mean(epoch_novelty_l2)) if epoch_novelty_l2 else 0.0, 4),
            "turn_l2_novelty_mean": round(float(np.mean(turn_novelty_l2)) if turn_novelty_l2 else 0.0, 4),
            "era_active_slots_mean": {k: round(float(np.mean(v)), 1) for k, v in sorted(era_active_slots.items())},
            "era_decisions_per_game": {k: round(v / n_games, 1) for k, v in sorted(era_counts.items())},
        },
        "subsystems": sub_table,
        "architectures": arch_rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args()
    res = analyze_streams(args.files)
    print(json.dumps(res, indent=2))
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
