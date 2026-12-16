"""H538. Retrospective test of separate survival and conditional victory models.

Run from the controller root. Only the seat's own snapshots enter the fits.
Seed, difficulty, policy identity, and terminal outcomes never enter features.
A score ranks completed alternatives from T0, not a switch applied at T100.
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.special import expit

from arb1310_paired_credit import FEATURES, TRAIN, TEST, intact
from arb1344_conversion import matched, read


def extract():
    seen = set()
    for wave in TRAIN + TEST:
        groups = defaultdict(dict)
        for path in sorted(Path("runs").glob(f"arb{wave}*/*/eval_receipt.json")):
            with path.with_name("eval_games.jsonl").open() as f:
                level = json.loads(next(f))["difficulty"]
            if level == "deity":
                continue
            assert level in ("immortal", "emperor")
            _, games = read(path.parent, level)
            for g in games:
                arms = groups[g["seed"]]
                assert path.parent.name not in arms
                arms[path.parent.name] = g
        assert groups and seen.isdisjoint(groups)
        seen.update(groups)
        if wave == 1292:
            assert sum(next(iter(group.values()))["difficulty"] == "immortal"
                       for group in groups.values()) == 36
        for seed, arms in sorted(groups.items()):
            base, = [k for k in arms if k.endswith(("_tight_awr_perm", "_champ")) or "_control" in k]
            a = arms.pop(base)
            assert arms
            for i, g in enumerate([a, *(arms[k] for k in sorted(arms))]):
                matched(a, g)
                flags, other = a["engine_env"], g["engine_env"]
                diff = {k for k in flags.keys() | other.keys() if flags.get(k) != other.get(k)}
                assert diff in (set(), {"CIV5_FC_ENSEMBLE_MODE", "CIV5_FC_ENSEMBLE_SHA256"},
                                {"CIV5_FC_V24_PLAN_INTERVAL", "CIV5_FC_V24_PLAN_EMA"})
                if not (intact(a) and intact(g)):
                    continue
                snapshots = [g["snapshots"][f"t{t}"] for t in (50, 100)]
                assert [s["turn"] for s in snapshots] == [50, 100]
                yield (wave, seed, a["difficulty"], i, [s[k] for s in snapshots for k in FEATURES],
                       int(not g["cap_lost"]), int(g["official_win"]))


def logistic(x, y, weights, test):
    # Penalize slopes only. Jeffreys-smoothed constant for an empty class.
    if len(np.unique(y)) < 2:
        return np.full(len(test), (weights @ y + .5) / (weights.sum() + 1))
    beta = np.zeros(x.shape[1])
    reg = np.diag([0.] + [1.] * (len(beta) - 1))
    for _ in range(80):
        p = expit(x @ beta)
        grad = x.T @ (weights * (p - y)) + reg @ beta
        hess = (x.T * (weights * p * (1 - p))) @ x + reg
        step = np.linalg.solve(hess, grad)
        beta -= step
        if abs(step).max() < 1e-8:
            return expit(test @ beta)
    raise ArithmeticError("Unconverged logistic model")


def models(rows):
    wave, seed, _, _, x, keep, win = map(np.asarray, zip(*rows))
    train, test = np.isin(wave, TRAIN), np.isin(wave, TEST)
    assert np.isfinite(x).all() and np.all(train ^ test)
    assert not set(seed[train]).intersection(seed[test])
    science = x[test, len(FEATURES) + FEATURES.index("sci")]
    z = (x - x[train].mean(0)) / np.maximum(x[train].std(0), 1e-8)
    z = np.column_stack([np.ones(len(z)), z])
    _, idx, n = np.unique(seed[train], return_inverse=True, return_counts=True)
    weights = 1. / n[idx]
    inputs, targets = z[train], z[test]

    def mix(alive, victory):
        prob = logistic(inputs, alive, weights, targets)
        def conditional(flag):
            mask = alive == flag
            return logistic(inputs[mask], victory[mask], weights[mask], targets)
        return prob * conditional(1) + (1 - prob) * conditional(0)

    k, w = keep[train], win[train]
    shuffle = np.random.default_rng(1344).permutation(len(w))
    return dict(mixture=mix(k, w), direct=logistic(inputs, w, weights, targets),
                shuffled=mix(k[shuffle], w[shuffle]), science=science)


def score(test, predictions):
    by_seed = defaultdict(list)
    for (wave, seed, level, arm, _, _, win), value in zip(test, predictions, strict=True):
        by_seed[seed].append((arm, value, win))
    margins, gains, losses, ties = [], 0, 0, 0
    for group in by_seed.values():
        (control, score0, w0), *others = group
        assert control == 0 and others
        selected = max(group, key=lambda a: a[1])
        gains += int(selected[2] > w0)
        losses += int(selected[2] < w0)
        ties += int(selected[0] == 0)
        signs = [np.sign(v - score0) * (w - w0) for _, v, w in others if w != w0]
        if signs:
            margins.append(float(np.mean(signs)))
    return dict(starts=len(by_seed), informative=len(margins), control_selected=ties,
                gains=gains, losses=losses, lift_pp=100*(gains-losses)/len(by_seed),
                accuracy=(1+float(np.mean(margins)))/2 if margins else None)


def evaluate(rows):
    peers = {r[1] for r in rows if r[3]}
    rows = [r for r in rows if r[1] in peers]
    test = [r for r in rows if r[0] in TEST]
    scores = models(rows)
    assert all(np.isfinite(v).all() for v in scores.values())
    results = {}
    for name, filt in (("all", lambda r: True), ("emperor", lambda r: r[2] == "emperor"),
                       ("immortal", lambda r: r[2] == "immortal"),
                       ("imm1292", lambda r: r[0] == 1292 and r[2] == "immortal")):
        ix = [i for i, r in enumerate(test) if filt(r)]
        results[name] = {key: score([test[i] for i in ix], values[ix]) for key, values in scores.items()}
    results["imm1292_abstentions"] = 36 - results["imm1292"]["mixture"]["starts"]
    a = results["all"]["mixture"]
    results["passed"] = (a["informative"] >= 100 and a["accuracy"] > .62 and a["lift_pp"] >= 5
                         and all(a["accuracy"] > results["all"][k]["accuracy"]
                                 for k in ("science", "direct", "shuffled"))
                         and all(results[k]["mixture"]["accuracy"] > .5 for k in ("emperor", "immortal")))
    results["train_starts"] = len({r[1] for r in rows if r[0] in TRAIN})
    return results


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable archive assertions")
    print(json.dumps(evaluate(list(extract())), indent=2))
