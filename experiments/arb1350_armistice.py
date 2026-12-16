"""H552. Test the reach of a first-offer peace plan on retained Deity menus.

Run with --extract on the controller to regenerate the adjacent compact data.
Events contain turn, action type, chosen flag, and an evaluation-only loss
label (-1 means unknown). Each source seed receives equal weight.
"""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import json
from pathlib import Path

import numpy as np

from arb1324_transfer import subset

DATA = Path(__file__).with_suffix(".jsonl")
WAVES = (1303, 1301, 1275, 1273, 1240)
MAJOR = {"proposal", "incoming"}


def action(f):
    """Decode verb 49 from CivFullControlDiplo.h, allowing FP16 rounding."""
    def near(slot, value):
        return abs(float(f[slot]) - value) < .001

    if near(3, .95) and near(0, 1.15) and near(2, .70) and near(6, 0):
        return "minor"
    if (near(3, .75) or near(3, 1)) and near(4, .25) and near(6, 1):
        return "proposal"
    if (near(3, .60) or near(3, -.80)) and f[6] in (0, 1):
        return "incoming" if f[6] else "trade"
    raise ValueError(f"Unrecognized verb 49 features {f}")


def extract():
    seen = set()
    for wave in WAVES:
        root, = Path("runs").glob(f"arb{wave}*/rl")
        manifest = json.loads((root / "manifest.json").read_text())
        rec = json.loads((root / "iterations.jsonl").read_text().splitlines()[-1])
        assert rec["telemetry"]["cp_leak"] == 0
        with np.load(root / f"iter_{rec['iteration']:04d}/batch.npz") as z:
            ep, seed, diff, t, done, sub, act, valid, label = (z[k] for k in (
                "episode_id", "source_seed", "diff_id", "turn", "done", "sub_id",
                "chosen_idx", "cap_risk_20t_valid", "cap_risk_20t_label"))
            assert len(ep) == rec["telemetry"]["decisions"]
            seeds = sorted(set(seed[diff == 4]) - seen)[:36 - len(seen)]
            seen.update(seeds)
            take = (diff == 4) & np.isin(seed, seeds)
            idx = np.flatnonzero(take & (sub == 12) & (t <= 100))
            mask, verb, feat = (subset(z, k, idx) for k in ("cand_mask", "cand_verb", "cand_feat"))
            assert (act[idx] >= 0).all() and mask[np.arange(len(idx)), act[idx]].all()
            events = defaultdict(list)
            matches = mask.astype(bool) & (verb == 49)
            assert np.all(matches.sum(axis=1) <= 1)
            for i, j in zip(*np.nonzero(matches)):
                k = idx[i]
                assert not valid[k] or label[k] in (0, 1)
                events[ep[k]].append([int(t[k]), action(feat[i, j]), int(act[k] == j),
                                      int(label[k]) if valid[k] else -1])
            for eid in np.unique(ep[take]):
                rows = np.flatnonzero(ep == eid)
                assert take[rows].all() and len(np.unique(seed[rows])) == 1
                assert t[rows[0]] == 0 and done[rows[-1]]
                assert np.array_equal(done[rows].astype(bool), t[rows] == t[rows[-1]])
                assert np.all(np.diff(t[rows].astype(int)) >= 0)
                yield dict(wave=wave, engine=manifest["engine_sha256"], seed=int(seed[rows[0]]),
                           episode=int(eid), events=events[eid])


def first(events, kinds):
    return next((event for event in events if event[1] in kinds), None)


def summarize(rows):
    by_seed = Counter(r["seed"] for r in rows)
    counts = Counter()
    for row in rows:
        for _, kind, pick, _ in row["events"]:
            counts[kind] += 1
            counts[kind + "_picked"] += pick
    out = dict(seeds=len(by_seed), episodes=len(rows), menus=dict(counts))
    for name, kinds in (("major", MAJOR), ("verb49", MAJOR | {"minor", "trade"})):
        offered = declined = unknown = positive = 0
        affected = set()
        share = Fraction()
        for row in rows:
            event = first(row["events"], kinds)
            if event is None:
                continue
            offered += 1
            if event[2]:
                continue
            declined += 1
            unknown += event[3] == -1
            if event[3] == 1:
                positive += 1
                affected.add(row["seed"])
                share += Fraction(1, by_seed[row["seed"]] * len(by_seed))
        out[name] = dict(offered=offered, declined=declined, unknown_declined=unknown,
                         timely=positive, affected_seeds=len(affected), share=float(share))
    return out


def score(rows):
    assert len({(r["wave"], r["episode"]) for r in rows}) == len(rows)
    assert {r["wave"] for r in rows} == set(WAVES)
    for r in rows:
        assert all(0 <= t <= 100 and k in MAJOR | {"minor", "trade"} and p in (0, 1)
                   and y in (-1, 0, 1) for t, k, p, y in r["events"])
        times = [t for t, *_ in r["events"]]
        assert times == sorted(times)
    panel = summarize(rows)
    assert panel["seeds"] == 36
    cohorts = {h: summarize([r for r in rows if r["engine"] == h])
               for h in sorted({r["engine"] for r in rows})}
    assert sum(c["seeds"] for c in cohorts.values()) == 36
    result = panel["major"]
    return dict(panel=panel, by_engine=cohorts,
                passed=result["affected_seeds"] >= 4 and result["share"] >= .10)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable data checks")
    parser = argparse.ArgumentParser()
    parser.add_argument("--extract", action="store_true")
    if parser.parse_args().extract:
        data = list(extract())
        score(data)
        DATA.write_text("".join(json.dumps(row) + "\n" for row in data))
    print(json.dumps(score(list(map(json.loads, DATA.read_text().splitlines()))), indent=2))
