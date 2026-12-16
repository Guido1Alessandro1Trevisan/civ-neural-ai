"""H541. Frozen T50 value replay with historical behavior memory and PLAN.

Run with --extract on the controller. Targets are shaped MC returns at T50.
A post-update readout on saved inputs differs from rolling out a new policy
or regenerating memory via recurrent validation.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

DATA = Path(__file__).with_suffix(".json")


def extract():
    import torch
    import fc_real_bnw_rl as rl
    from civ_ai.civ5.models.pure_civformer import load_cvfc_binary
    from arb1324_transfer import subset

    root = Path("runs/arb1303/rl")
    ck = root / "checkpoints/pi_0001.cvfc"
    side = rl.critic_sidecar_path(ck)
    batch = root / "iter_0001/batch.npz"
    meta = json.loads((root / "manifest.json").read_text())
    rec = json.loads((root / "iterations.jsonl").read_text().splitlines()[0])
    assert rec["telemetry"]["cp_leak"] == 0
    hashes = {}
    for p in (ck, side, batch):
        with p.open("rb") as stream:
            hashes[p.name] = hashlib.file_digest(stream, "sha256").hexdigest()
    assert hashes[ck.name] == json.loads(Path("runs/arb1305/replay.json").read_text())["ck"]
    with np.load(batch) as z:
        ep, s, d, t, y, target = (z[k] for k in (
            "episode_id", "source_seed", "diff_id", "turn", "official_outcome", "returns"))
        assert len(ep) == rec["telemetry"]["decisions"] and np.array_equal(s, z["seed"])
        edges = np.flatnonzero(np.r_[True, ep[1:] != ep[:-1], True])
        ends = edges[1:] - 1
        assert len(ends) == len(np.unique(ep)) == 83 and np.all(z["done"][ends])
        for a in (s, d, y):
            assert np.array_equal(a, np.repeat(a[ends], np.diff(edges)))
        tr, val, _ = rl.build_stratified_seed_val_split(
            s, val_frac=meta["hyperparams"]["val_frac"], rng_seed=42,
            official_outcome=y, returns=target, diff_ids=d)
        valid = set(s[val])
        assert not valid.intersection(s[tr]) and len(tr) + len(val) == len(ep)
        idx = np.array([a + np.flatnonzero(t[a:b] == 50)[0] for a, b in zip(edges, edges[1:])])
        assert np.array_equal(ep[idx], ep[ends]) and np.all(z["map_w"] == 66)

        def tensor(key):
            return torch.from_numpy(subset(z, key, idx))

        length = int(z["world_len"][idx].max())
        mask = tensor("world_mask")[:, :length].bool()
        rel = rl._unpack_rel_2bit_varlen_gpu(tensor("world_rel_packed"), l_trim=length)
        plan = tensor("plan_probs").float()
        assert (plan >= 0).all() and torch.allclose(plan.sum(1), torch.ones(len(idx)), atol=.001)
        model = load_cvfc_binary(ck, device="cpu").eval()
        loaded = rl.load_critic_sidecar(model, side, device="cpu")
        assert not loaded["missing_keys"] and not loaded["unexpected_keys"], loaded
        with torch.no_grad():
            h, mem, _ = model.encode_world(
                tensor("world_feat")[:, :length].float(), tensor("world_type")[:, :length],
                mask, tensor("world_hex_qr")[:, :length], world_rel=rel,
                mem_prev=tensor("mem_prev").float(), map_w=66, use_sdpa=True,
                plan_probs_override=plan / plan.sum(1, keepdim=True))
            out = model.compute_critic_and_aux(h, mask, mem, rl_critic_only=True,
                                               world_summary=model._last_pma_summary)
            pred = out["v_win"].flatten().tolist()
    rows = [dict(seed=int(s[i]), episode=int(ep[i]), diff=int(d[i]), split="val" if s[i] in valid else "train",
                 win=int(y[i] > 0), decisions=int(n), value=v, target=float(target[i]))
            for i, n, v in zip(idx, np.diff(edges), pred, strict=True)]
    return dict(hashes=hashes, rows=rows)


def score(data):
    rows = data["rows"]
    assert len(rows) == len({r["episode"] for r in rows}) == 83
    assert sum(r["decisions"] for r in rows) == 264676
    stats = {}
    for name, level in (("prince", 0), ("deity", 4), ("pooled", None)):
        for part in ("train", "val", "all"):
            g = [r for r in rows if (level is None or r["diff"] == level)
                 and (part == "all" or r["split"] == part)]
            v, y, w = [np.array([r[k] for r in g]) for k in ("value", "target", "win")]
            assert np.isfinite(v).all() and np.isfinite(y).all()
            margin = v[w == 1, None] - v[w == 0]
            stats[name + "_" + part] = dict(
                episodes=len(g), wins=int(w.sum()), decisions=sum(r["decisions"] for r in g),
                positive_rows=sum(r["decisions"] for r in g if r["win"]),
                win_auc=float((1 + np.sign(margin).mean()) / 2) if margin.size else None,
                ev=float(1 - np.var(y - v) / np.var(y)) if np.var(y) else None)
    rng = np.random.default_rng(1346)
    eligible = [r for r in rows if r["diff"] == 4 and r["split"] == "val"]
    ranks = {}
    null = []
    for seed in sorted({r["seed"] for r in eligible}):
        g = [r for r in eligible if r["seed"] == seed]
        if len(g) < 4:
            continue
        v, y = [np.array([r[k] for r in g]) for k in ("value", "target")]
        i, j = np.triu_indices(len(g), 1)
        i, j = i[y[i] != y[j]], j[y[i] != y[j]]
        if not len(i):
            continue
        def rank(x):
            return .5 + .5 * np.sign((v[i] - v[j]) * (x[..., i] - x[..., j])).mean(axis=-1)
        ranks[seed] = float(rank(y))
        null.append(rank(rng.permuted(np.tile(y, (99999, 1)), axis=1)))
    if not ranks:
        raise ValueError("No informative Deity openings")
    mean = float(np.mean(list(ranks.values())))
    draws = np.mean(null, axis=0)
    p = (1 + int((draws >= mean - 1e-12).sum())) / (len(draws) + 1)
    return dict(stats=stats, ranks=ranks, concordance=mean, null_mean=float(draws.mean()), p=p,
                passed=len(ranks) >= 3 and mean > .62 and p < .05 and stats["deity_val"]["ev"] > 0)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable archive assertions")
    parser = argparse.ArgumentParser()
    parser.add_argument("--extract", action="store_true")
    if parser.parse_args().extract:
        data = extract()
        score(data)
        DATA.write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps(score(json.loads(DATA.read_text())), indent=2))
