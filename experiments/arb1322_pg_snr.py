#!/usr/bin/env python3
"""arb1322 / H488: how reproducible is the official-outcome policy gradient across openings?

Archive: runs/arb1054_trackb_a100_cispo/shards (864 King games, 216 openings x 4 replicas,
collected by runs/arb1046_lmmes/gen03/es_perm.cvfc at temperature 0.22, v17 inputs).

For each episode e we estimate G_e = mean over a uniform row subsample of
grad_theta log pi_behavior(a_t | s_t) (feed-forward from the stored memory input, the same
scoring path cmd_train uses for its step-0 log-probs).  The stored old_logp is the parity check.
All later statistics need only the Gram matrix K = G G^T, per parameter scope:
  group gradient  g_o = sum_{e in o} (win_e - mean_o win) G_e      (Dr.GRPO, no std division)
  split-half cosine over random opening splits, against within-opening outcome permutations.
Stage 1 (`grads`) writes G as float32 memmaps; stage 2 (`gram`) writes K; stage 3 (`stats`).
"""
from __future__ import annotations
import argparse, glob, json, shutil, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
SHARDS = sorted(glob.glob(str(ROOT / "runs/arb1054_trackb_a100_cispo/shards/shard_*.npz")))
CKPT = ROOT / "runs/arb1046_lmmes/gen03/es_perm.cvfc"
OUT = ROOT / "runs/arb1322"


def official_wins(outcome):
    if not np.isin(outcome, [-1, 0, 1, 2]).all():
        raise ValueError("Invalid official outcome")
    return (outcome > 0).astype(float)


def require_parity(error):
    if not 0 <= error < 5e-5:
        raise ValueError(f"Behavior replay parity failed: {error}")



def scopes(model):
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    sizes = [p.numel() for n, p in model.named_parameters() if p.requires_grad]
    return names, sizes


def episode_rows(z):
    ep = z["episode_id"]
    cut = np.flatnonzero(np.r_[True, ep[1:] != ep[:-1], True])
    return [(int(cut[i]), int(cut[i + 1])) for i in range(len(cut) - 1)]


def cmd_grads(a):
    import torch
    from arb1323_plan_replay import FIELDS, log_probs
    from civ_ai.civ5.models.pure_civformer import load_cvfc_binary
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    model = load_cvfc_binary(str(CKPT), device="cpu").eval()
    params = [p for p in model.parameters() if p.requires_grad]
    names, sizes = scopes(model)
    P = int(sum(sizes))
    OUT.mkdir(exist_ok=True)
    shards = SHARDS[a.shard_lo:a.shard_hi]
    rng = np.random.default_rng(1322)
    meta, parity, par_med, par_p90 = [], [], [], []
    part = OUT / f"G_{a.shard_lo:02d}_{a.shard_hi:02d}.f32"
    n_ep_max = 48 * len(shards) if not a.max_episodes else a.max_episodes
    # Two disjoint interleaved row halves per episode: <G_a, G_b> estimates |G_e|^2 without row-sampling noise.
    if part.exists():
        raise FileExistsError(part)
    if shutil.disk_usage(OUT).free - n_ep_max * 8 * P - 4096 < 40 * 2**30:
        raise OSError("Gradient memmap would breach the controller disk floor")
    G = np.lib.format.open_memmap(part, mode="w+", dtype=np.float32, shape=(n_ep_max, 2, P))
    k = 0
    t0 = time.time()
    for sp in shards:
        z = np.load(sp)
        ep_all = z["episode_id"]
        for lo, hi in episode_rows(z):
            if k >= n_ep_max:
                break
            n = hi - lo
            idx = lo + rng.choice(n, size=min(a.rows, n), replace=False)
            c = cache(z)
            batch = {key: c[key][idx] for key in FIELDS}
            lp = log_probs(model, batch)
            bt = torch.from_numpy(batch["behavior_temp"])
            old = c["old_logp"][idx]
            dpar = np.abs(lp.detach().numpy() - old)
            require_parity(float(dpar.max()))
            parity.append(float(dpar.max())); par_med.append(float(np.median(dpar))); par_p90.append(float(np.quantile(dpar, .9)))
            # Policy-gradient convention of compute_ppo_pg_row: T.detach() * d log pi_T.
            sc = bt * lp
            for h in (0, 1):
                g = torch.autograd.grad(sc[h::2].mean(), params, allow_unused=True, retain_graph=(h == 0))
                G[k, h] = torch.cat([(x if x is not None else torch.zeros_like(p)).reshape(-1)
                                     for x, p in zip(g, params)]).numpy()
            last = hi - 1
            meta.append(dict(shard=Path(sp).name, episode_id=int(ep_all[lo]), n_rows=n, n_used=len(idx),
                             source_seed=int(c["source_seed"][last]), outcome=int(c["official_outcome"][last]),
                             cf_score=float(c["cf_score"][last]), parity=parity[-1], parity_median=par_med[-1], parity_p90=par_p90[-1]))
            k += 1
            if k % 8 == 0:
                print(k, f"{time.time()-t0:.0f}s", "parity_max", max(parity), flush=True)
        _CACHE.clear()
        if k >= n_ep_max:
            break
    G.flush()
    (OUT / f"meta_{a.shard_lo:02d}_{a.shard_hi:02d}.json").write_text(json.dumps(dict(
        part=part.name, n=k, P=P, rows=a.rows, names=names, sizes=sizes, parity_max=max(parity), episodes=meta,
        wall_s=time.time() - t0)))
    print("done", k, "parity_max", max(parity), f"{time.time()-t0:.0f}s")


_CACHE = {}


def cache(z):
    if not _CACHE:
        for key in ("world_feat world_type world_mask world_hex_qr world_rel_packed mem_prev act_feat act_qr sub_id "
                    "cand_feat cand_verb cand_ptr cand_rel_qr cand_mask chosen_idx behavior_temp map_w old_logp "
                    "source_seed official_outcome cf_score plan_probs world_len").split():
            _CACHE[key] = z[key]
    return _CACHE


def load_parts():
    metas = [json.loads(Path(p).read_text()) for p in sorted(glob.glob(str(OUT / "meta_*.json")))]
    if not metas:
        raise ValueError("No complete gradient files")
    parts = []
    for m in metas:
        require_parity(m["parity_max"])
        parts.append(np.load(OUT / m["part"], mmap_mode="r"))
    return metas, parts


def cmd_gram(a):
    metas, parts = load_parts()
    names, sizes = metas[0]["names"], metas[0]["sizes"]
    off = np.r_[0, np.cumsum(sizes)]
    is_world = np.array([n.startswith(a.trunk_prefixes) for n in names])
    col_trunk = np.zeros(off[-1], bool)
    for i, w in enumerate(is_world):
        col_trunk[off[i]:off[i + 1]] = w
    eps = [e for m in metas for e in m["episodes"]]
    n = len(eps)
    Kt = np.zeros((n, n)); Kh = np.zeros((n, n))
    if n != 864 or len({e["episode_id"] for e in eps}) != n:
        raise ValueError("Incomplete or duplicate episodes")
    groups, counts = np.unique([e["source_seed"] for e in eps], return_counts=True)
    if len(groups) != 216 or not (counts == 4).all():
        raise ValueError("Incomplete or duplicate openings")
    step = 200_000
    for c0 in range(0, off[-1], step):
        A, B = (np.concatenate([np.asarray(parts[pi][: metas[pi]["n"], h, c0:c0 + step], dtype=np.float64)
                                for pi in range(len(parts))]) for h in (0, 1))
        m = col_trunk[c0:c0 + step]
        for K, sel in ((Kt, m), (Kh, ~m)):
            if sel.any():
                a_, b_ = A[:, sel], B[:, sel]
                mean = (a_ + b_) / 2
                blkK = mean @ mean.T
                # Diagonal from disjoint row halves: unbiased for the squared norm of the episode mean score.
                np.fill_diagonal(blkK, np.einsum("ij,ij->i", a_, b_))
                K += blkK
    np.savez(OUT / "gram.npz", K_trunk=Kt, K_head=Kh, parity_max=max(m["parity_max"] for m in metas),
             outcome=np.array([e["outcome"] for e in eps]), source_seed=np.array([e["source_seed"] for e in eps]),
             cf_score=np.array([e["cf_score"] for e in eps]), n_rows=np.array([e["n_rows"] for e in eps]),
             n_trunk=int(col_trunk.sum()), n_head=int((~col_trunk).sum()))
    print("gram", n, int(col_trunk.sum()), int((~col_trunk).sum()))


def centred(win, grp):
    c = np.zeros(len(win))
    for g in np.unique(grp):
        m = grp == g
        c[m] = win[m] - win[m].mean()
    return c


def split_cos(K, c, grp, rng, n_split):
    ug = np.unique(grp[c != 0])
    out = []
    for _ in range(n_split):
        half = rng.permutation(ug)[: len(ug) // 2]
        a = np.where(np.isin(grp, half), c, 0.0)
        b = c - a
        aa, bb = a @ K @ a, b @ K @ b
        if aa <= 0 or bb <= 0:
            return None
        den = np.sqrt(aa * bb)
        out.append((a @ K @ b) / den)
    return float(np.mean(out))


def snr(K, c, grp):
    """Unbiased cross-opening signal s2 = mean_{o != o'} <g_o, g_o'> and per-opening power."""
    ug = np.unique(grp[c != 0])
    M = np.stack([np.where(grp == g, c, 0.0) for g in ug])
    GG = M @ K @ M.T
    m = len(ug)
    s2 = (GG.sum() - np.trace(GG)) / (m * (m - 1))
    power = np.trace(GG) / m
    return float(s2), float(power), m


def cmd_stats(a):
    z = np.load(OUT / "gram.npz")
    require_parity(float(z["parity_max"]))
    win = official_wins(z["outcome"])
    grp = z["source_seed"]
    rng = np.random.default_rng(13220)
    res = dict(n_episodes=len(win), wins=int(win.sum()), openings=int(len(np.unique(grp))))
    c = centred(win, grp)
    res["mixed_openings"] = int(len(np.unique(grp[c != 0])))
    for scope, K in (("all", z["K_trunk"] + z["K_head"]), ("trunk", z["K_trunk"]), ("head", z["K_head"])):
        obs = split_cos(K, c, grp, rng, a.splits)
        s2, power, m = snr(K, c, grp)
        null_cos, null_s2 = [], []
        for _ in range(a.perms):
            wp = win.copy()
            for g in np.unique(grp):
                mk = np.flatnonzero(grp == g)
                wp[mk] = win[rng.permutation(mk)]
            cp = centred(wp, grp)
            null_cos.append(split_cos(K, cp, grp, rng, a.splits))
            null_s2.append(snr(K, cp, grp)[0])
        if obs is None or None in null_cos:
            obs = None
            cos_stats = dict(null_cos_mean=None, null_cos_sd=None, perm_tail_cos=None)
        else:
            null_cos = np.asarray(null_cos)
            cos_stats = dict(null_cos_mean=float(null_cos.mean()), null_cos_sd=float(null_cos.std()),
                             perm_tail_cos=float((1 + (null_cos >= obs).sum()) / (1 + len(null_cos))))
        null_s2 = np.asarray(null_s2)
        noise = power - s2
        res[scope] = dict(
            split_half_cos=obs, **cos_stats,
            s2=s2, per_opening_power=power, null_s2_mean=float(null_s2.mean()), null_s2_sd=float(null_s2.std()),
            perm_tail_s2=float((1 + (null_s2 >= s2).sum()) / (1 + len(null_s2))),
            openings_for_cos_half=(float(noise / s2) if s2 > 0 and noise >= 0 else None),
            openings_for_cos_half_at_null_plus_2sd=(float(noise / (null_s2.mean() + 2 * null_s2.std()))
                if noise >= 0 and null_s2.mean() + 2 * null_s2.std() > 0 else None),
        )
    (OUT / "pg_snr.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("grads"); g.add_argument("--shard-lo", type=int, default=0); g.add_argument("--shard-hi", type=int, default=18)
    g.add_argument("--rows", type=int, default=96); g.add_argument("--threads", type=int, default=1); g.add_argument("--max-episodes", type=int, default=0)
    g.set_defaults(fn=cmd_grads)
    k = sub.add_parser("gram"); k.add_argument("--trunk-prefixes", type=lambda s: tuple(s.split(",")), required=True); k.set_defaults(fn=cmd_gram)
    s = sub.add_parser("stats"); s.add_argument("--splits", type=int, default=200); s.add_argument("--perms", type=int, default=999); s.set_defaults(fn=cmd_stats)
    a = ap.parse_args()
    a.fn(a)
