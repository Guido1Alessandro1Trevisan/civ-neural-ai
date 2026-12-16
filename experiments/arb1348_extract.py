"""Recover two own-empire observations per replica for H546 and H547."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from arb1324_transfer import DATA, SOURCES, load_panel, subset

OUT = Path("runs/arb1348/empire.npz")


def shard(job):
    source, i = job
    root, level, _, groups = SOURCES[source]
    path = root / "shards" / f"shard_{i:02}.npz"
    info = json.loads(path.with_suffix(".json").read_text())
    assert info["cp_leak"] == 0 and info["games_completed"] == info["games_attempted"] == groups * 4
    with np.load(path) as z:
        seed, ep, t, y = (z[k] for k in ("source_seed", "episode_id", "turn", "official_outcome"))
        edges = np.flatnonzero(np.r_[True, ep[1:] != ep[:-1], True])
        ends = edges[1:] - 1
        assert len(np.unique(ep)) == len(ends) == 4 * groups
        assert len(ep) == info["decisions"] and np.all(z["diff_id"] == (1, 2, 2, 3)[source])
        assert np.array_equal(seed, np.repeat(seed[ends], np.diff(edges)))
        assert z["done"][ends].all() and int(sum(y[ends] > 0)) == info[level + "_wins"]
        assert np.all((seed >= 2000000) & (seed < 2500000))
        hits = np.flatnonzero(np.isin(t, (100, 200)) & np.r_[True, (t[1:] != t[:-1]) | (ep[1:] != ep[:-1])])
        assert np.all(subset(z, "world_type", hits)[:, 0] == 0)
        assert subset(z, "world_mask", hits)[:, 0].all()
        own = subset(z, "world_feat", hits)[:, 0, :23].astype(float)
        assert np.isfinite(own).all() and np.allclose(own[:, 0], t[hits]/300., atol=.001)
        obs = {}
        for j, x in zip(hits, own, strict=True):
            key = (int(ep[j]), int(t[j]))
            assert key not in obs
            obs[key] = x[1:]
        return [((source, int(seed[j]), int(ep[j])), int(y[j]),
                 [obs.get((int(ep[j]), turn)) for turn in (100, 200)]) for j in ends]


def audit_receipts():
    total = 0
    for source, (root, level, n, groups) in enumerate(SOURCES):
        paths = sorted((root / "shards").glob("shard_??.json"))
        assert len(paths) == n
        for path in paths:
            rec = json.loads(path.read_text())
            assert rec["cp_leak"] == 0 and rec["games_completed"] == rec["games_attempted"] == 4 * groups
            assert rec[level + "_n"] == 4 * groups
            assert rec["engine_profile"] == "v26_space_conv_r6"
            assert rec["engine_sha256"] == "a51ffde0183bd4cf8b8c706fcc6946daccac15eb48459a90da9b07427e5ed040"
            if source:
                assert rec["ensemble_weights_active"] and rec["ensemble_mode"] == "prob"
            total += rec["decisions"]
    return total


def extract():
    if not __debug__:
        raise RuntimeError("Enable archive checks")
    print("Archived decisions", audit_receipts(), flush=True)
    jobs = [(s, i) for s, (_, _, n, _) in enumerate(SOURCES) for i in range(n)]
    rows = sorted(map(json.loads, DATA.read_text().splitlines()), key=lambda r: (r["source"], r["seed"]))
    load_panel(rows)
    samples = []
    with ProcessPoolExecutor(2) as pool:
        for job, records in zip(jobs, pool.map(shard, jobs), strict=True):
            samples.extend(records)
            print(job, len(samples), flush=True)
    samples.sort()
    assert len(samples) == len(set(x[0] for x in samples)) == 4 * len(rows)
    values = np.zeros((len(rows), 4, 2, 22))
    valid = np.zeros(values.shape[:-1], dtype=bool)
    for j, ((source, seed, _), y, obs) in enumerate(samples):
        i, replica = divmod(j, 4)
        row = rows[i]
        assert (source, seed, y) == (row["source"], row["seed"], row["outcome"][replica])
        for h, x in enumerate(obs):
            if x is not None:
                values[i, replica, h] = x
                valid[i, replica, h] = True
    np.savez_compressed(OUT, x=values, valid=valid, keys=[v[0] for v in samples], y=[v[1] for v in samples])


if __name__ == "__main__":
    extract()
