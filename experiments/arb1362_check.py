"""Independent recount and T100 censoring sensitivity for H584 and H585."""
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

from arb1324_transfer import subset

ROOT = Path("runs/arb1362")


def read(path):
    return {(r["wave"], r["episode"]): r for r in map(json.loads, path.read_text().splitlines())}


def main():
    onset = read(Path("runs/arb1361/onset.jsonl"))
    rivals = read(ROOT/"rivals.jsonl")
    decisions = read(ROOT/"choices.jsonl")
    assert len(onset) == 84 and onset.keys() == rivals.keys()
    hits = {100: [], 108: []}
    for wave in sorted({w for w, _ in rivals}):
        folder, = Path("runs").glob(f"arb{wave}*/rl")
        iteration = json.loads((folder/"iterations.jsonl").read_text().splitlines()[-1])["iteration"]
        with np.load(folder/f"iter_{iteration:04d}/batch.npz") as z:
            ep, t, v, y = (z[k] for k in ("episode_id", "turn", "cap_risk_20t_valid", "cap_risk_20t_label"))
            indices = {}
            for k, r in onset.items():
                if k[0] != wave:
                    continue
                row = rivals[k]
                assert (r["turn"], r["seed"], r["label"], r["funded"]) == (
                    row["turn"], row["seed"], row["loss"], row["funded"])
                start = r["turn"]
                positions = np.flatnonzero(ep == k[1])
                history = {int(t[i]): int(i) for i in reversed(positions)}
                if r["label"]:
                    # Locate the transition from no capture to first capture
                    # inside the forward 20-turn label window.
                    first = min(u for u,i in history.items() if u <= start and v[i] and y[i] == 1)
                    assert first > 0 and v[history[first-1]] and y[history[first-1]] == 0
                    assert (first + 20 - (start+8) >= 5) == row["lead"]
                indices[k] = [history.get(u) for u in range(start, start+9)]
            ix = np.array(sorted(i for window in indices.values() for i in window if i is not None))
            frames = dict(zip(ix, zip(*(subset(z, key, ix) for key in
                          ("world_feat", "world_mask", "world_type"))), strict=True))
            for k, window in indices.items():
                sets = []
                for j in window:
                    if j is None:
                        break
                    feat, mask, kind = frames[j]
                    if not feat[0, 15]:
                        break
                    sets.append({round(16*float(f[11])) for f in feat[(kind == 5) & (mask != 0)] if f[1]})
                row = rivals[k]
                before = row["turn"] <= 92
                stable = len(sets) == 9 and len(set.union(*sets)) == len(set.intersection(*sets)) == 1
                funds = round(np.expm1(float(feat[0,4])*8)) >= 40 or round(float(feat[0,5])*100) > 0
                assert (before and stable and funds) == (k in decisions)
                if stable and funds and row["loss"] and row["lead"]:
                    hits[108].append(row["seed"])
                    if before:
                        hits[100].append(row["seed"])
    rates = defaultdict(list)
    for k, r in decisions.items():
        assert r["seed"] == onset[k]["seed"]
        assert r["base"] == 1 and r["native"] == [1]*10 and r["learned"] == [1,2]
        rates[r["seed"]].append(r["null"] == [1,2])
    print(json.dumps(dict(menus=len(decisions), sources=len(rates),
                          null=mean(mean(v) for v in rates.values()),
                          timely={t: [len(v),len(set(v))] for t,v in hits.items()}), indent=2))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable independent checks")
    main()
