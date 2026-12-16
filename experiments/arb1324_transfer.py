"""Two frozen retrospective terminal preference screens, H489 and H490.

Use --extract on the controller to reconstruct the adjacent data file. Each
line holds four same-opening replicas in episode ID order. These historical
choices do not certify live inference, make a search policy, or identify
the effect of altering a production order.
"""
import argparse
from collections import Counter
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

DATA = Path(__file__).with_suffix(".jsonl")
ROOT = Path("runs")
MIX = ROOT / "arb1075_iter2_emp_imm_shards_and_2xa100"
SOURCES = [
    (ROOT / "arb1054_trackb_a100_cispo", "king", 18, 12),
    (ROOT / "arb1069_ens2_emp_shards", "emperor", 18, 8),
    (MIX / "emp_shards", "emperor", 24, 8),
    (MIX / "imm_shards", "immortal", 12, 8),
]


def subset(z, key, indices):
    """Stream large padded arrays to keep the controller memory peak bounded."""
    with z.zip.open(key + ".npy") as f:
        if np.lib.format.read_magic(f) != (1, 0):
            raise ValueError("Expected NPY v1")
        shape, fort, dtype = np.lib.format.read_array_header_1_0(f)
        assert not fort and not dtype.hasobject
        out = np.empty((len(indices), *shape[1:]), dtype=dtype)
        stride = dtype.itemsize * int(np.prod(shape[1:]))
        step = max(1, 4194304 // stride)
        for start in range(0, shape[0], step):
            n = min(step, shape[0] - start)
            block = np.frombuffer(f.read(n * stride), dtype=dtype).reshape(n, *shape[1:])
            lo, hi = indices.searchsorted([start, start + n])
            out[lo:hi] = block[indices[lo:hi] - start]
        assert f.read(1) == b""
        return out


def extract_shard(job):
    source, i = job
    base, diff, _, count = SOURCES[source]
    path = base / "shards" / f"shard_{i:02}.npz"
    receipt = json.loads(path.with_suffix(".json").read_text())
    n = count * 4
    assert receipt["cp_leak"] == 0
    assert receipt["games_attempted"] == receipt["games_completed"] == receipt[diff + "_n"] == n
    groups = []
    with np.load(path) as z:
        ep, seed, turn, sub, act, y = (z[k] for k in (
            "episode_id", "source_seed", "turn", "sub_id", "chosen_idx", "official_outcome"))
        assert len(ep) == receipt["decisions"] and np.all(z["diff_id"] == [1, 2, 2, 3][source])
        cuts = np.flatnonzero(np.r_[True, ep[1:] != ep[:-1], True])
        ends = cuts[1:] - 1
        assert len(ends) == len(np.unique(ep)) == n
        assert np.array_equal(seed, np.repeat(seed[ends], np.diff(cuts)))
        assert np.array_equal(z["done"], turn == np.repeat(turn[ends], np.diff(cuts)))
        assert np.isin(y[ends], [-1, 0, 1, 2]).all()
        assert sum(y[ends] > 0) == receipt[diff + "_wins"]
        prod = np.flatnonzero((turn < 50) & (sub == 1))
        prefix = []
        for s in sorted(set(seed[ends])):
            ids = sorted(np.flatnonzero(seed[ends] == s), key=lambda k: ep[ends[k]])
            assert len(ids) == 4 and 2000000 <= s < 2500000
            length = min(int((turn[cuts[k]:cuts[k+1]] < 50).sum()) for k in ids)
            idx = cuts[ids, None] + np.arange(length)
            assert np.all(turn[idx] < 50)
            split = np.flatnonzero(np.ptp(act[idx], axis=0))
            prefix.append(idx[:, :split[0]+1] if split.size else idx[:, :0])
            groups.append(dict(source=source, seed=int(s), outcome=y[ends[ids]].tolist(),
                               episodes=ep[ends[ids]].tolist()))
        assert len(groups) == count
        fork = np.unique(np.concatenate(prefix, axis=1))
        used = np.union1d(fork, prod)
        mask, feat, verb = (subset(z, k, used) for k in ("cand_mask", "cand_feat", "cand_verb"))
        assert mask[np.arange(len(used)), act[used]].all() and np.isfinite(feat).all()
        assert np.all(act[used] >= 0)
        p = used.searchsorted(prod)
        centered = feat[p, act[prod]].astype(float) - (
            np.where(mask[p, :, None], feat[p], 0).sum(axis=1, dtype=float) / mask[p].sum(1)[:, None])
        for row, idx in zip(groups, prefix):
            seq = []
            for eid in row.pop("episodes"):
                order = []
                for a in (0, 25):
                    take = (ep[prod] == eid) & (turn[prod] >= a) & (turn[prod] < a+25)
                    order.extend(centered[take].mean(0).tolist() if take.any() else [0.] * 16)
                seq.append(order)
            row.update(orders=seq, abstain=None if idx.size else "no_split")
        # Check all logged inputs throughout each common prefix, including
        # the split itself. No reconstructed FP16 logits or replay gradients.
        fields = dict(turn=turn[fork], sub=sub[fork], mask=mask[used.searchsorted(fork)],
                      feat=feat[used.searchsorted(fork)], verb=verb[used.searchsorted(fork)])
        for k in [*fields, "behavior_temp", "act_feat", "act_qr", "cand_ptr", "cand_rel_qr",
                  "map_w", "mem_prev", "plan_probs", "world_len", "world_mask", "world_type",
                  "world_hex_qr", "world_feat", "world_rel_packed"]:
            if all(r["abstain"] for r in groups):
                break
            values = fields[k] if k in fields else subset(z, k, fork)
            for row, idx in zip(groups, prefix):
                if not row["abstain"]:
                    block = values[fork.searchsorted(idx)]
                    if not np.all(block == block[:1]):
                        row["abstain"] = k
        for row, idx in zip(groups, prefix):
            if not row["abstain"]:
                a = idx[:, -1]
                pos = used.searchsorted(a)
                row.update(actions=act[a].tolist(), features=feat[pos, act[a]].tolist(),
                           verbs=verb[pos, act[a]].tolist(), turn=int(turn[a[0]]), sub=int(sub[a[0]]))
    return groups


def extract():
    jobs = [(s, i) for s, (_, _, size, _) in enumerate(SOURCES) for i in range(size)]
    with Pool(2) as pool, DATA.with_suffix(".tmp").open("w") as f:
        for job, rows in zip(jobs, pool.imap(extract_shard, jobs)):
            for row in rows:
                print(json.dumps(row, separators=(",", ":"), allow_nan=False), file=f)
            print(job, Counter(r["abstain"] for r in rows), flush=True)
            f.flush()
    DATA.with_suffix(".tmp").replace(DATA)


def load_panel(rows):
    assert Counter(r["source"] for r in rows) == {0: 216, 1: 144, 2: 192, 3: 96}
    assert len({(r["source"], r["seed"]) for r in rows}) == len(rows)
    train = {r["seed"] for r in rows if r["source"] < 2}
    test = {r["seed"] for r in rows if r["source"] >= 2}
    assert len(train) == 360 and len(test) == 192 and train.isdisjoint(test)
    y = np.array([r["outcome"] for r in rows])
    assert y.shape == (648, 4) and np.isin(y, [-1, 0, 1, 2]).all()
    split = np.array([r["source"] for r in rows])
    assert np.all(split[:-1] <= split[1:])
    assert all(2000000 <= r["seed"] < 2500000 for r in rows)
    return split, (y > 0).astype(float)


def design(rows, mode):
    x, control = [], []
    for r in rows:
        if mode == "orders":
            x.append(r["orders"])
            control.append(np.zeros(4))
        elif r["abstain"]:
            x.append(np.zeros((4, 80)))
            control.append(np.zeros(4))
        else:
            assert 0 <= r["turn"] < 50
            x.append(np.column_stack((r["features"], np.eye(64)[r["verbs"]])))
            control.append([r["actions"].count(k) for k in r["actions"]])
    x = np.asarray(x)
    assert np.isfinite(x).all() and x.shape == (648, 4, 32 if mode == "orders" else 80)
    return x - x.mean(axis=1, keepdims=True), np.array(control)


def predict(x, y, train):
    # Four equal-weight replicas per opening, including unanimous outcomes.
    a = x[train].reshape(-1, x.shape[-1])
    scale = np.sqrt(np.mean(a**2, axis=0))
    scale[scale == 0] = 1
    a = a / scale / 2
    b = (y[train] - y[train].mean(axis=1, keepdims=True)).ravel() / 2
    beta = np.linalg.solve(a.T @ a + 10 * np.eye(a.shape[1]), a.T @ b)
    return (x / scale) @ beta


def selection(score):
    top = score >= score.max(axis=1, keepdims=True) - 1e-10
    return top / top.sum(axis=1, keepdims=True)


def concordance(score, y, seeds=None):
    """Average mixed difficulties within seed, then give each seed one vote.

    Jointly permute the four outcome labels in episode order across levels
    sharing a seed. The null assumes exchangeable replica IDs within seed.
    Units of 1/48 represent half ties and both possible pair counts exactly.
    """
    from itertools import permutations
    if seeds is None:
        seeds = np.arange(len(y))
    permutations4 = np.array(list(permutations(range(4))))
    groups = {}
    for seed, s, w in zip(seeds, score, y, strict=True):
        n = int(w.sum())
        if n in (0, 4):
            continue
        diff = s[:, None] - s[None, :]
        ranks = ((diff > 1e-10).astype(int) - (diff < -1e-10)).sum(1)
        # Summing winner ranks cancels all winner-vs-winner comparisons.
        values = 24 + (24 // (n * (4 - n))) * (w[permutations4] @ ranks)
        groups.setdefault(seed, []).append(values)
    dist = np.ones(1)
    observed = 0
    mixed = len(groups)
    for draws in groups.values():
        assert len(draws) <= 2
        values = np.mean(draws, axis=0).astype(int)
        observed += int(values[0])  # Identity permutation
        pmf = np.bincount(values, minlength=49) / 24
        dist = np.convolve(dist, pmf)
    assert abs(dist.sum()-1) < 1e-10
    if not mixed:
        return dict(mixed=0, accuracy=None, p=None)
    return dict(mixed=mixed, accuracy=observed / (48*mixed),
                p=float(dist[observed:].sum()))


def report(scores, baseline, y, seeds=None):
    t, c = selection(scores), selection(baseline)
    delta = ((t-c) * y).sum(1)
    return dict(groups=len(y), distinct_seeds=len(set(seeds)) if seeds is not None else len(y),
                official_wins=int(y.sum()), **concordance(scores, y, seeds),
                control_accuracy=concordance(baseline, y, seeds)["accuracy"],
                selected=float((t*y).sum()), control=float((c*y).sum()),
                net=float(delta.sum()), better=int(sum(delta > 1e-10)),
                worse=int(sum(delta < -1e-10)), tied=int(sum(abs(delta) <= 1e-10)))


def evaluate(rows):
    rows = sorted(rows, key=lambda r: (r["source"], r["seed"]))
    split, y = load_panel(rows)
    seeds = np.array([r["seed"] for r in rows])
    test = split >= 2
    held = [r for r in rows if r["source"] >= 2]
    result = dict(abstentions=Counter(r["abstain"] or "matched" for r in held),
                  forks=Counter(r.get("sub", -1) for r in held))
    for mode in ("fork", "orders"):
        x, control = design(rows, mode)
        pred = predict(x, y, ~test)
        stats = {}
        for name, mask in (("pooled", test), ("emperor", split == 2), ("immortal", split == 3),
                           ("first36", np.flatnonzero(split == 2)[:36])):
            stats[name] = report(pred[mask], control[mask], y[mask], seeds[mask])
        pool = stats["pooled"]
        stats["passed"] = (pool["mixed"] >= 50 and pool["accuracy"] >= .62
                           and pool["p"] < .025 and stats["emperor"]["net"] > 1e-10
                           and stats["immortal"]["net"] > 1e-10)
        result[mode] = stats
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", action="store_true")
    if parser.parse_args().extract:
        extract()
    print(json.dumps(evaluate(list(map(json.loads, DATA.read_text().splitlines()))), indent=2))
