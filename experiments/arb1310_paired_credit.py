"""Offline credit diagnostics H474–H477. No actor, reward or fleet changes.

Run with --extract on the controller to rebuild compact paired differences.
Without arguments, read the adjacent JSONL and reproduce all four tests.

Each row contains wave, seed, difficulty, map, alphabetical alternative index,
official win difference, two T100 capital retention flags (control first),
T50 and T100 differences, exact environment match flag and T150 differences
when both capitals survive. Differences are alternative minus control. The
last feature after FEATURES is the indicator of an incoming declaration by
that turn. No seed, map, strategy identity or later observation enters a fit.
The early records are historical diagnostics only. They cannot certify a
current executable or establish that switching strategy midgame would work.
"""
import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

TRAIN = (1103, 1110, 1114, 1117, 1121, 1124)
TEST = (1136, 1143, 1155, 1167, 1285, 1292)
FEATURES = "cities pop sci prod gpt treasury happiness techs military_units workers improved_plots wonders".split()
DATA = Path(__file__).with_suffix(".jsonl")


def features(row, turn):
    snap = row["snapshots"][f"t{turn}"]
    if snap["turn"] != turn:
        return None
    incoming = any(t <= turn and target == 0 and kind == "declared"
                   for t, _, target, kind in row["war_trace"]["dows"])
    return [snap[k] for k in FEATURES] + [int(incoming)]


def difference(control, alternative, turn):
    a, b = (features(row, turn) for row in (control, alternative))
    if a is None or b is None:
        return None
    return [v - u for u, v in zip(a, b)]


def intact(row, turn=100):
    return int(not row["cap_lost"] or row["cap_loss_turn"] > turn)


def extract(root):
    seen = set()
    for wave in TRAIN + TEST:
        groups = defaultdict(dict)
        for path in sorted(root.glob(f"arb{wave}*/*/eval_receipt.json")):
            rec = json.loads(path.read_text())
            assert rec["ok"] and rec["failed_games"] == rec["cp_leak"] == 0
            assert len(rec["checkpoint_sha256"]) == 64
            start = rec["seed_start"]
            assert start >= 1044001
            folder = path.parent
            rows = [json.loads(line) for line in (folder / "eval_games.jsonl").read_text().splitlines()]
            assert len(rows) == rec["total_games"] == rec["n_seeds"]
            assert sorted(r["seed"] for r in rows) == list(range(start, start + len(rows)))
            assert Counter(r["map"] for r in rows) == rec["map_counts"]
            for r in rows:
                assert r["engine_hash"] == rec["engine_sha256"]
                assert r["rc"] == r["cp_leak"] == r["seat"] == r["unhandled"] == 0
                assert r["summary_valid"] and not r["missing_audit"]
                assert r["difficulty"] in ("deity", "immortal", "emperor")
                if wave in TRAIN and r["difficulty"] == "deity":
                    continue
                assert folder.name not in groups[r["seed"]]
                groups[r["seed"]][folder.name] = r
        assert groups and not seen.intersection(groups)
        seen.update(groups)
        for seed, arms in sorted(groups.items()):
            name, = [k for k in arms if k.endswith(("_tight_awr_perm", "_champ")) or "_control" in k]
            a = arms.pop(name)
            assert arms
            for rank, (label, b) in enumerate(sorted(arms.items())):
                for key in ("difficulty", "map", "engine_hash", "db_hash", "lua_hash",
                            "major_civs", "major_leaders", "seat_civ", "seat_leader"):
                    assert a[key] == b[key], (wave, seed, key)
                # Only the policy treatment can vary. Also report exact flag matches alone.
                left, right = a["engine_env"], b["engine_env"]
                changed = {k for k in left.keys() | right.keys() if left.get(k) != right.get(k)}
                assert changed in (set(), {"CIV5_FC_ENSEMBLE_MODE", "CIV5_FC_ENSEMBLE_SHA256"},
                                   {"CIV5_FC_V24_PLAN_INTERVAL", "CIV5_FC_V24_PLAN_EMA"}), (wave, seed, label, changed)
                yield [wave, seed, a["difficulty"], a["map"], rank,
                       int(b["official_win"]) - int(a["official_win"]), intact(a), intact(b),
                       difference(a, b, 50), difference(a, b, 100), int(not changed),
                       difference(a, b, 150) if intact(a, 150) and intact(b, 150) else None]


def load(rows, turn):
    panel = []
    for wave, seed, difficulty, terrain, label, win, base, alt, x50, x100, _, _ in rows:
        if turn == 100 and not (base and alt):
            continue
        x = x50 if turn == 50 else x100
        if x is None:
            continue
        y = alt - base if difficulty == "deity" else win
        panel.append((wave, seed, difficulty, terrain, y, x))
    wave, seed, diff, terrain, y, x = map(np.asarray, zip(*panel))
    assert np.isfinite(x).all() and x.shape[1] == len(FEATURES) + 1
    return wave, seed, diff, terrain, y, x


def opening_weights(seed):
    _, inverse, n = np.unique(seed, return_inverse=True, return_counts=True)
    return 1 / n[inverse]


def fit(seed, x, y):
    # Equal total weight per opening. Fit only terminal discordances.
    w = opening_weights(seed)
    scale = np.sqrt(np.average(x**2, axis=0, weights=w))
    scale[scale == 0] = 1
    design = (x / scale) * np.sqrt(w[:, None])
    target = y * np.sqrt(w)
    reg = 10 * np.eye(x.shape[1])
    beta = np.linalg.solve(design.T @ design + reg, design.T @ target)
    oracle = np.linalg.lstsq(np.vstack((design, np.sqrt(reg))),
                             np.r_[target, np.zeros(x.shape[1])], rcond=None)[0]
    np.testing.assert_allclose(beta, oracle, atol=1e-10)
    return beta / scale


def score(seed, delta, y):
    # A single sign flip moves every alternative sharing a control together.
    ids, idx = np.unique(seed, return_inverse=True)
    assert len(ids) and np.all(abs(y) == 1)
    signed = np.sign(delta) * y
    margins = np.bincount(idx, signed) / np.bincount(idx)
    rng = np.random.default_rng(1310)
    tail = 1
    for start in range(0, 9999, 250):
        flips = rng.choice([-1, 1], (min(250, 9999 - start), len(ids)))
        tail += int(np.count_nonzero(flips @ margins >= margins.sum() - 1e-9))
    return dict(openings=len(ids), pairs=len(y), tied_pairs=int(sum(delta == 0)),
                accuracy=float((1 + margins.mean()) / 2), p=tail / 10000)


def evaluate(rows, turn):
    wave, seed, diff, terrain, y, x = load(rows, turn)
    fit_mask = np.isin(wave, TRAIN) & (diff != "deity") & (y != 0)
    test = np.isin(wave, TEST) & (diff != "deity")
    assert not set(seed[fit_mask]).intersection(seed[test])
    beta = fit(seed[fit_mask], x[fit_mask], y[fit_mask])
    delta = x @ beta

    def report(mask):
        valid = mask & (y != 0)
        return score(seed[valid], delta[valid], y[valid]) if valid.any() else None

    mixed = test & (y != 0)
    model = report(test)
    science = score(seed[mixed], x[mixed, FEATURES.index("sci")], y[mixed])
    by_diff = {k: report(test & (diff == k)) for k in ("emperor", "immortal")}
    passed = (model["openings"] >= 100 and model["accuracy"] > .62
              and model["accuracy"] > science["accuracy"] and model["p"] < .025
              and all(v and v["accuracy"] > .5 for v in by_diff.values()))
    result = dict(turn=turn, passed=passed, train_openings=len(set(seed[fit_mask])),
                  test_pairs=int(test.sum()), test_starts=len(set(seed[test])),
                  model=model, science=science, by_diff=by_diff,
                  by_map={k: report(test & (terrain == k)) for k in sorted(set(terrain))},
                  later_engines=report(test & (wave >= 1285)))
    if turn == 50:
        result["deity_capital"] = report((diff == "deity") & np.isin(wave, TEST))
    else:
        panel = [r for r in rows if r[0] == 1292 and r[2] == "immortal"]
        mask = (wave == 1292) & (diff == "immortal")
        assert len(panel) == len({r[1] for r in panel}) == 36
        result["imm1292"] = dict(total=len(panel), concordant=sum(r[5] == 0 for r in panel),
                                 identical_features=sum(r[9] == [0] * x.shape[1] for r in panel),
                                 eligible=int(mask.sum()), model=report(mask))
    return result


def portfolio(rows):
    """H476 retrospective upper screen using completed T0 branches, never a live router."""

    wave, seed, diff, _, y, x = load(rows, 50)
    train = np.isin(wave, TRAIN) & (diff != "deity") & (y != 0)
    beta = fit(seed[train], x[train], y[train])
    groups = defaultdict(list)
    for wave, seed, diff, _, arm, win, base, alt, x50, _, _, _ in rows:
        if wave in TEST:
            margin = float(beta @ x50) if x50 is not None else 0.
            groups[diff, seed].append((margin, arm, alt - base if diff == "deity" else win))
    totals = defaultdict(Counter)
    for (diff, _), options in groups.items():
        best = min(options, key=lambda z: (-z[0], z[1]))
        gain = best[2] if best[0] > 0 else 0
        totals[diff].update(n=1, switches=int(best[0] > 0), gains=int(gain > 0),
                            losses=int(gain < 0), possible=int(any(z[2] > 0 for z in options)))
    pooled = totals["emperor"] + totals["immortal"]
    n = pooled["gains"] + pooled["losses"]
    p = sum(math.comb(n, i) for i in range(pooled["gains"], n + 1)) / 2**n
    lift = (pooled["gains"] - pooled["losses"]) / pooled["n"]
    passed = lift >= .05 and p < .05 and all(z["gains"] >= z["losses"] for z in totals.values())
    return dict(passed=passed, results=dict(totals), pooled_lift=lift, one_sided_p=p)


def segment(rows):
    """H477: compare changes in predicted win margin on common intact openings."""
    panel = [(r[0], r[1], r[2], r[5], r[9], r[11]) for r in rows
             if r[2] != "deity" and r[5] and r[9] is not None and r[11] is not None]
    wave, seed, diff, y, early, late = map(np.asarray, zip(*panel))
    train, test = np.isin(wave, TRAIN), np.isin(wave, TEST)
    assert not set(seed[train]).intersection(seed[test])

    def predict(x):
        return x @ fit(seed[train], x[train], y[train])

    def report(values, mask=test):
        return score(seed[mask], values[mask], y[mask])

    a, b = predict(early), predict(late)
    gain = report(b - a)
    initial, final = report(a), report(b)
    science = report(late[:, FEATURES.index("sci")])
    by_diff = {k: report(b - a, test & (diff == k)) for k in ("emperor", "immortal")}
    passed = (gain["openings"] >= 100 and gain["accuracy"] > .62 and gain["p"] < .025
              and gain["accuracy"] > initial["accuracy"] + .05
              and gain["accuracy"] > science["accuracy"]
              and all(v["accuracy"] > .55 for v in by_diff.values()))
    return dict(passed=passed, change=gain, initial=initial, final=final, science=science,
                by_diff=by_diff, train_openings=len(set(seed[train])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", type=Path, metavar="RUNS")
    args = parser.parse_args()
    if args.extract:
        data = list(extract(args.extract))
        DATA.write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in data))
    data = [json.loads(line) for line in DATA.read_text().splitlines()]
    assert len(data) == len({(r[1], r[4]) for r in data}) == 7986
    assert len({r[1] for r in data}) == 3726
    assert {r[0] for r in data} == set(TRAIN + TEST)
    assert all(r[8] is not None and r[9] is not None for r in data)
    results = [evaluate(data, t) for t in (50, 100)]
    for result in results:
        result["identical_flags_only"] = evaluate([r for r in data if r[10]], result["turn"])["model"]
    results.append(portfolio(data))
    results.append(segment(data))
    print(json.dumps(results, indent=2))
