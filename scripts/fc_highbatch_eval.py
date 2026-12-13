#!/usr/bin/env python3
"""Evaluate Track B (pred_0101_highbatch_rl_causal_1007) real vs permuted RL students on disjoint held-out shards."""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import sys
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT / "scripts"), str(REPO_ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from fc_gpu_shard_merge import official_labels


def validate_student(base: Path, student: Path, epochs: int | None = None) -> str:
    """Require completed, retained non-rolled-back updates across all training chunks before opening the holdout."""
    iter_reports = sorted(student.parent.glob("iter_*/metrics.json"))
    if not iter_reports:
        raise RuntimeError(f"{student}: missing iter_*/metrics.json training evidence")
    matched_final = False
    for rp in iter_reports:
        report = json.loads(rp.read_text())
        last = report.get("last_epoch") or {}
        if last.get("rolled_back_to_epoch") is not None or report.get("rolled_back_to_epoch") is not None:
            raise RuntimeError(f"{student} ({rp.parent.name}): rolled back, causal comparison invalid")
        if (not last.get("epoch") or (epochs is not None and last["epoch"] != epochs)
                or not (report.get("optimizer_samples") or 0) > 0):
            raise RuntimeError(f"{student} ({rp.parent.name}): missing or incomplete training evidence")
        kl = report.get("val_max_sub_kl")
        if kl is None or not 0 <= kl <= 0.15:
            raise RuntimeError(f"{student} ({rp.parent.name}): invalid validation KL {kl}")
        if Path(report.get("out_cvfc") or "").name == student.name:
            matched_final = True
    if not matched_final:
        raise RuntimeError(f"{student}: final metrics.json does not match {student.name}")
    digest = hashlib.sha256(student.read_bytes()).hexdigest()
    if not student.stat().st_size or digest == hashlib.sha256(base.read_bytes()).hexdigest():
        raise RuntimeError(f"{student}: empty or identical to parent")
    return digest


def validate_pair(base: Path, real: Path, perm: Path) -> None:
    parent_digest = hashlib.sha256(base.read_bytes()).hexdigest()
    for student in (real, perm):
        digest = validate_student(base, student)
        receipt = json.loads((student.parent / "train_metrics.json").read_text())
        if (receipt.get("ok") is not True or receipt.get("student_sha256", digest) != digest
                or receipt.get("base_sha256", parent_digest) != parent_digest):
            raise RuntimeError(f"{student}: invalid training receipt")


def passes_causal_screen(raw, stratified, raw_lower, stratified_lower, real_flips) -> bool:
    """Apply pred_0103 to both opening-level contrasts before rounding."""
    for values, lower in ((raw, raw_lower), (stratified, stratified_lower)):
        if (len(values) < 20 or lower is None or not np.isfinite(lower) or lower <= 0
                or not np.isfinite(values).all() or np.mean(np.asarray(values) > 0) < 0.65):
            return False
    return bool(len(real_flips) and np.mean(real_flips) >= 0.04)


def compute_stratified_opening_margins(
    per_ep_strata: dict,
    ep_meta: dict,
) -> dict:
    """Compute within-opening winner-vs-loser margin matched on exact (turn_bin, sub_id) strata.

    Eliminates episode-length and late-game composition artifacts by averaging winner minus loser
    differences ONLY over (turn_bin, sub_id) strata present in both winning and losing episodes
    of the same opening.
    """
    groups = collections.defaultdict(lambda: [[], []])
    for ek, strata_map in per_ep_strata.items():
        meta = ep_meta[ek]
        groups[meta["seed"]][int(meta["win"])].append(strata_map)
    out = {}
    for seed, (losers, winners) in groups.items():
        if not losers or not winners:
            continue
        w_by_stratum = collections.defaultdict(list)
        l_by_stratum = collections.defaultdict(list)
        for sm in winners:
            for st_key, vec in sm.items():
                w_by_stratum[st_key].append(vec)
        for sm in losers:
            for st_key, vec in sm.items():
                l_by_stratum[st_key].append(vec)
        shared = sorted(set(w_by_stratum) & set(l_by_stratum))
        if not shared:
            continue
        diffs = [np.mean(w_by_stratum[k], axis=0) - np.mean(l_by_stratum[k], axis=0) for k in shared]
        out[seed] = np.mean(diffs, axis=0)
    return out


def select_episode_indices(
    e_mask: np.ndarray,
    turns: np.ndarray,
    subs: np.ndarray,
    multi: np.ndarray,
    *,
    mode: str = "early_first16",
) -> List[np.ndarray]:
    """Select holdout decision indices within one episode.

    - `early_first16`: legacy pred_0103 selection (first 16 nontrivial rows <T180 for SUB 1/3/11).
    - `spread_t0_240`: turn-spread selection across T0..240 in 30-turn bins (up to 3 rows per
      (30-turn bin, sub) across SUB 0,1,2,3,9,11,12,14) to prevent T0..30 early-turn crowding.
    """
    chosen: List[np.ndarray] = []
    if mode == "early_first16":
        for h in (1, 3, 11):
            sel = np.flatnonzero(e_mask & (turns < 180) & (subs == h) & multi)[:16]
            if len(sel):
                chosen.append(sel)
        return chosen
    if mode == "spread_t0_240":
        base_m = e_mask & (turns < 240) & multi
        for h in (0, 1, 2, 3, 9, 11, 12, 14):
            hm = base_m & (subs == h)
            if not hm.any():
                continue
            for tb in range(8):
                lo, hi = tb * 30, (tb + 1) * 30
                sel = np.flatnonzero(hm & (turns >= lo) & (turns < hi))
                if len(sel) > 3:
                    pick = np.linspace(0, len(sel) - 1, 3, dtype=np.int64)
                    sel = sel[pick]
                if len(sel):
                    chosen.append(sel)
        return chosen
    raise ValueError(f"Unknown selection mode: {mode}")


def main():
    import torch
    from civ_ai.civ5.models.pure_civformer import load_cvfc_binary
    from fc_tactical_ei_diagnostic import unpack_distill_world_rel

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default="runs/arb1007_hbrl")
    ap.add_argument("--base-checkpoint", default="runs/arb990/train/bc.cvfc")
    ap.add_argument("--real-checkpoint", default="")
    ap.add_argument("--perm-checkpoint", default="")
    ap.add_argument("--selection-mode", choices=("early_first16", "spread_t0_240"), default="early_first16")
    ap.add_argument("--save-name", default="causal_eval.json")
    args = ap.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    root = Path(args.out_dir)
    real_ckpt = args.real_checkpoint or str(root / "gpu_real" / "student_real.cvfc")
    perm_ckpt = args.perm_checkpoint or str(root / "gpu_perm" / "student_perm.cvfc")
    validate_pair(Path(args.base_checkpoint), Path(real_ckpt), Path(perm_ckpt))
    split = json.loads((root / "split.json").read_text())
    holdout_shards = [Path(p) for p in split["holdout_shards"]]

    train_seeds = set()
    for sp in split["train_shards"]:
        with np.load(sp, allow_pickle=False) as z:
            train_seeds.update(map(int, np.unique(z["seed"])))
    seen = set()
    nets = [
        load_cvfc_binary(args.base_checkpoint).eval(),
        load_cvfc_binary(real_ckpt).eval(),
        load_cvfc_binary(perm_ckpt).eval(),
    ]
    names = ["bc", "real", "perm"]

    per_ep_diffs = {}
    per_ep_strata = {}
    ep_meta = {}
    kl_vals = {n: [] for n in names}
    flips_vs_bc = {n: [] for n in names}
    flips_real_vs_perm = []
    turn_samples = []
    total_rows = 0

    for sp in holdout_shards:
        with np.load(str(sp), allow_pickle=False) as z:
            ep = z["episode_id"]
            t = z["turn"]
            sub = z["sub_id"]
            cm = z["cand_mask"]
            multi = cm.sum(axis=1) >= 2
            seeds = z["seed"]
            wins = official_labels(z)
            if (not np.all(z["diff_id"] == 1) or set(seeds) & (train_seeds | seen)):
                raise ValueError("off-difficulty, duplicate or overlapping holdout openings")
            seen.update(map(int, np.unique(seeds)))
            uniq_eps = np.unique(ep)
            chosen_indices = []
            for e in uniq_eps:
                e_mask = (ep == e)
                idx0 = int(np.flatnonzero(e_mask)[0])
                ep_key = (sp.name, int(e))
                if not (np.all(seeds[e_mask] == seeds[idx0]) and np.all(wins[e_mask] == wins[idx0])):
                    raise ValueError("inconsistent episode labels")
                ep_meta[ep_key] = {"seed": int(seeds[idx0]), "win": bool(wins[idx0])}
                chosen_indices.extend(select_episode_indices(e_mask, t, sub, multi, mode=args.selection_mode))
            if not chosen_indices:
                continue
            idx = np.sort(np.unique(np.concatenate(chosen_indices)))
            total_rows += len(idx)
            turn_samples.append(t[idx].astype(np.int32))

            d = {k: z[k][idx] for k in (
                "world_feat", "world_mask", "world_type", "world_hex_qr", "world_rel_packed",
                "world_len", "map_w", "mem_prev", "plan_probs",
                "act_feat", "act_qr", "sub_id", "cand_feat", "cand_verb", "cand_ptr", "cand_rel_qr", "cand_mask",
                "chosen_idx", "episode_id", "turn",
            )}

        ch = d["chosen_idx"].astype(np.int64)
        lp = np.full((len(idx), 3), np.nan)
        am = np.full((len(idx), 3), -1)
        kl = np.full((len(idx), 3), np.nan)
        acts = ["act_feat", "act_qr", "sub_id", "cand_feat", "cand_verb", "cand_ptr", "cand_rel_qr", "cand_mask"]

        with torch.inference_mode():
            for width in np.unique(d["map_w"]):
                for L in (64, 96, 128, 192):
                    inds = np.where((d["world_len"] == L) & (d["map_w"] == width))[0]
                    for st in range(0, len(inds), 32):
                        jj = inds[st:st + 32]
                        val = lambda k: torch.from_numpy(d[k][jj])
                        wf, wm, wt, wq = [val(k)[:, :L] for k in ("world_feat", "world_mask", "world_type", "world_hex_qr")]
                        wr = unpack_distill_world_rel(val("world_rel_packed"), l_stored=d["world_feat"].shape[1], l_trim=L)
                        mask = val("cand_mask").bool()
                        base_l = None
                        for m_i, net in enumerate(nets):
                            H, _, _ = net.encode_world(
                                wf.float(), wt.long(), wm.bool(), wq.long(), wr, val("mem_prev").float(),
                                map_w=int(width), plan_probs_override=val("plan_probs").float(), use_sdpa=False,
                            )
                            kw = {k: val(k).float() if "feat" in k else val(k).bool() if "mask" in k else val(k).long() for k in acts}
                            sc = net.score_actions(H, wm.bool(), wq.long(), **kw, map_w=int(width), use_sdpa=False).double()
                            l = torch.log_softmax(sc.masked_fill(~mask, -1e30), dim=1)
                            if m_i == 0:
                                base_l = l
                            lp[jj, m_i] = l.gather(1, torch.from_numpy(ch[jj])[:, None])[:, 0].numpy()
                            am[jj, m_i] = l.argmax(dim=1).numpy()
                            kl[jj, m_i] = (base_l.exp() * (base_l - l).masked_fill(~mask, 0)).sum(dim=1).numpy()

        if not np.isfinite(lp).all() or not np.isfinite(kl).all():
            raise ValueError("incomplete inference on holdout")
        for m_i, n in enumerate(names):
            kl_vals[n].extend(kl[:, m_i].tolist())
            flips_vs_bc[n].extend((am[:, m_i] != am[:, 0]).tolist())
        flips_real_vs_perm.extend((am[:, 1] != am[:, 2]).tolist())

        E_ = d["episode_id"]
        T_ = d["turn"]
        S_ = d["sub_id"]
        for e in np.unique(E_):
            m_e = (E_ == e)
            ep_key = (sp.name, int(e))
            diff_mat = lp[m_e, 1:] - lp[m_e, :1]
            per_ep_diffs[ep_key] = np.mean(diff_mat, axis=0)
            tb = (T_[m_e] // 30).astype(np.int64)
            sb = S_[m_e].astype(np.int64)
            smap = {}
            for pair_k in set(zip(tb.tolist(), sb.tolist())):
                mk = (tb == pair_k[0]) & (sb == pair_k[1])
                smap[pair_k] = np.mean(diff_mat[mk], axis=0)
            per_ep_strata[ep_key] = smap

    groups = collections.defaultdict(lambda: [[], []])
    for ek, diff_val in per_ep_diffs.items():
        meta = ep_meta[ek]
        groups[meta["seed"]][int(meta["win"])].append(diff_val)

    if len(per_ep_diffs) != len(ep_meta) or not groups or any(
        len(v[0]) + len(v[1]) != 4 for v in groups.values()
    ):
        raise ValueError("missing holdout episode or incomplete K=4 opening")
    margins = {s: np.mean(v[1], axis=0) - np.mean(v[0], axis=0)
               for s, v in groups.items() if v[0] and v[1]}
    D = {s: float(v[0] - v[1]) for s, v in margins.items()}
    d_arr = np.array(list(D.values()), dtype=np.float64)
    ci90 = [None, None]
    if len(d_arr) >= 2:
        rng = np.random.default_rng(1007)
        boots = [float(np.mean(d_arr[rng.integers(0, len(d_arr), size=len(d_arr))])) for _ in range(4000)]
        ci90 = np.percentile(boots, [5, 95]).tolist()

    strat_margins = compute_stratified_opening_margins(per_ep_strata, ep_meta)
    D_strat = {s: float(v[0] - v[1]) for s, v in strat_margins.items()}
    ds_arr = np.array(list(D_strat.values()), dtype=np.float64)
    ci90_strat = [None, None]
    if len(ds_arr) >= 2:
        rng_s = np.random.default_rng(10071)
        boots_s = [float(np.mean(ds_arr[rng_s.integers(0, len(ds_arr), size=len(ds_arr))])) for _ in range(4000)]
        ci90_strat = np.percentile(boots_s, [5, 95]).tolist()

    all_t = np.concatenate(turn_samples) if turn_samples else np.empty((0,), dtype=np.int32)
    out = {
        "selection_mode": args.selection_mode,
        "real_checkpoint": real_ckpt,
        "perm_checkpoint": perm_ckpt,
        "n_rows": int(total_rows),
        "turn_quantiles": (
            {f"p{q}": int(np.percentile(all_t, q)) for q in (10, 25, 50, 75, 90)}
            if len(all_t)
            else {}
        ),
        "n_episodes": len(per_ep_diffs),
        "n_openings_total": len(groups),
        "n_mixed_openings": len(D),
        "n_stratified_mixed_openings": len(D_strat),
        "sufficient_mixed_openings": min(len(D), len(D_strat)) >= 20,
        "mean_winner_margin_vs_bc": dict(zip(names[1:], np.mean(list(margins.values()), axis=0).tolist())) if D else {},
        "mean_winner_margin_vs_bc_stratified": dict(zip(names[1:], np.mean(list(strat_margins.values()), axis=0).tolist())) if D_strat else {},
        "pass_causal_screen": passes_causal_screen(
            d_arr, ds_arr, ci90[0], ci90_strat[0], flips_vs_bc["real"]),
        "frac_pos": round(float(np.mean(d_arr > 0)), 4) if len(d_arr) else None,
        "mean_D": round(float(np.mean(d_arr)), 6) if len(d_arr) else None,
        "mean_D_ci90": ci90,
        "frac_pos_stratified": round(float(np.mean(ds_arr > 0)), 4) if len(ds_arr) else None,
        "mean_D_stratified": round(float(np.mean(ds_arr)), 6) if len(ds_arr) else None,
        "mean_D_stratified_ci90": ci90_strat,
        "kl_bc_to": {n: round(float(np.mean(kl_vals[n])), 6) for n in names},
        "greedy_flip_vs_bc": {n: round(float(np.mean(flips_vs_bc[n])), 4) for n in names},
        "greedy_real_vs_perm": round(float(np.mean(flips_real_vs_perm)), 4),
    }
    (root / args.save_name).write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
