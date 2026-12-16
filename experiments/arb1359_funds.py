"""H577. Compare recurring income and treasury coverage in H552 histories.

Run on the controller with the archived batches. Count every source once,
including openings without an observed war or a complete window.
"""
from collections import Counter
from fractions import Fraction
import json
import math
from pathlib import Path

import numpy as np

from arb1324_transfer import subset
from arb1350_armistice import DATA, WAVES


def extract():
    archive = list(map(json.loads, DATA.read_text().splitlines()))
    assert len(archive) == 192
    for wave in WAVES:
        root, = Path("runs").glob(f"arb{wave}*/rl")
        manifest = json.loads((root / "manifest.json").read_text())
        receipt = json.loads((root / "iterations.jsonl").read_text().splitlines()[-1])
        assert receipt["telemetry"]["cp_leak"] == 0
        path = root / f"iter_{receipt['iteration']:04d}/batch.npz"
        with np.load(path) as z:
            ep, seed, diff, turn = (z[k] for k in ("episode_id", "source_seed", "diff_id", "turn"))
            group = [r for r in archive if r["wave"] == wave]
            use = np.isin(ep, [r["episode"] for r in group]) & (turn <= 100)
            first = np.flatnonzero(use & np.r_[True, (ep[1:] != ep[:-1]) | (turn[1:] != turn[:-1])])
            assert (diff[first] == 4).all()
            assert (subset(z, "world_mask", first)[:, 0] == 1).all()
            assert (subset(z, "world_type", first)[:, 0] == 0).all()
            # SLOT_EMP, EF_GOLD_LOG, EF_GPT_NORM and EF_AT_WAR_COUNT.
            features = subset(z, "world_feat", first)[:, 0, [4, 5, 15]].astype(float)
            assert np.isfinite(features).all() and np.isin(features[:, 2]*4, range(6)).all()
            for r in group:
                assert manifest["engine_sha256"] == r["engine"]
                which = ep[first] == r["episode"]
                idx = first[which]
                assert idx.size and (seed[idx] == r["seed"]).all()
                times = turn[idx].astype(int)
                assert times[0] == 0 and (np.diff(times) > 0).all()
                history = dict(zip(times, features[which], strict=True))
                onset = next((int(t) for t, f in history.items() if f[2] > 0), None)
                complete = onset is not None and all(
                    t in history and history[t][2] > 0 for t in range(onset, onset+12))
                samples = [history[onset+i][:2].tolist() for i in (5, 8, 11)] if complete else []
                yield dict(wave=wave, seed=r["seed"], episode=r["episode"], onset=onset,
                           samples=samples)


def summarize(rows):
    weights = Counter(r["seed"] for r in rows)
    assert len(weights) == 36 and len({(r["wave"], r["episode"]) for r in rows}) == len(rows) == 192
    counts = Counter()
    cover = Counter()
    for r in rows:
        x = r["samples"]
        assert len(x) in (0, 3)
        # Compare to half-integer cutoffs to separate 39/40 and 9/10
        # despite half-precision storage of integer engine quantities.
        cash = bool(x) and all(gold*8 >= math.log1p(39.5) for gold, _ in x)
        income = bool(x) and all(gpt*100 >= 9.5 for _, gpt in x)
        for key, flag in dict(war=r["onset"] is not None, complete=bool(x), cash=cash,
                              income=income, both=cash and income).items():
            counts[key] += int(flag)
            cover[key] += Fraction(int(flag), 36*weights[r["seed"]])
    return dict(sources=len(weights), episodes=len(rows), counts=counts,
                coverage={k: float(v) for k, v in cover.items()},
                passed=cover["income"] >= Fraction(1, 4) and
                cover["income"] + Fraction(1, 20) >= cover["cash"])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable validation")
    rows = list(extract())
    result = summarize(rows)
    Path("runs/arb1359/observations.jsonl").write_text("".join(json.dumps(x)+"\n" for x in rows))
    print(json.dumps(result, indent=2))
