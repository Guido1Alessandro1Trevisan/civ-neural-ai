"""H555. Can time-to-event supervision teach a neural PLAN value function?

Run --extract on the controller, then run without flags to reproduce the fit.
Redirect stdout to runs/arb1351/result.json before running arb1351_null.py.
Each observation is the player's own empire at T100 and T150. Nothing after
T150 reaches the predictor. Alternative trajectories are for offline training
diagnostics only and cannot be compared by an agent during play.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from arb1310_paired_credit import FEATURES, TRAIN, TEST
from arb1344_conversion import matched, read

DATA = Path("runs/arb1351/race.jsonl")
LEVELS = ("emperor", "immortal")
BINS = 6  # (150,180], ..., (300,330]
CONTINUE, WIN, CAPTURE, OTHER = range(4)


def record(g):
    loss = g["cap_loss_turn"] if g["cap_lost"] else None
    end = g["end_turn"]
    assert type(end) is int and end > 0
    assert loss is None or (type(loss) is int and 0 < loss <= end)
    assert not g["official_win"] or g["official_ended"]
    snapshots = [g["snapshots"][f"t{t}"] for t in (100, 150)]
    observed = (loss is None or loss > 150) and end > 150 and all(
        s["turn"] == t and s["alive"] for s, t in zip(snapshots, (100, 150), strict=True))
    x = [s[k] for s in snapshots for k in FEATURES] if observed else None
    return [x, loss, end, int(g["official_ended"]), int(g["official_win"])]


def extract():
    seen = set()
    for wave in TRAIN + TEST:
        groups = defaultdict(dict)
        for path in sorted(Path("runs").glob(f"arb{wave}*/*/eval_receipt.json")):
            with path.with_name("eval_games.jsonl").open() as stream:
                level = json.loads(next(stream))["difficulty"]
            if level == "deity":
                continue
            assert level in LEVELS
            _, games = read(path.parent, level)
            for g in games:
                arms = groups[g["seed"]]
                assert path.parent.name not in arms
                arms[path.parent.name] = g
        assert groups and seen.isdisjoint(groups)
        seen.update(groups)
        for seed, arms in sorted(groups.items()):
            base, = [k for k in arms if k.endswith(("_tight_awr_perm", "_champ")) or "_control" in k]
            a = arms.pop(base)
            assert arms
            for g in arms.values():
                matched(a, g)
                first, second = a["engine_env"], g["engine_env"]
                changes = {k for k in first.keys() | second.keys() if first.get(k) != second.get(k)}
                assert changes in (set(), {"CIV5_FC_ENSEMBLE_MODE", "CIV5_FC_ENSEMBLE_SHA256"},
                                   {"CIV5_FC_V24_PLAN_INTERVAL", "CIV5_FC_V24_PLAN_EMA"})
            yield [wave, seed, a["difficulty"], [record(a), *(record(arms[k]) for k in sorted(arms))]]


def target(loss, end, ended, win):
    """Censor incomplete bins. Once a capital falls the race ends for this loss."""
    t = loss if loss is not None else end
    assert 150 < t <= 330
    event = CAPTURE if loss is not None else WIN if win else OTHER if ended else None
    out = [-100] * BINS
    for j in range(BINS):
        boundary = 180 + 30*j
        if t > boundary:
            out[j] = CONTINUE
        else:
            if event is not None:
                out[j] = event
            elif t == boundary:
                out[j] = CONTINUE
            break
    return out


def cumulative(p):
    """Win first in bin j requires no event through j-1."""
    survival = p[:, :, CONTINUE].cumprod(dim=1)
    return p[:, 0, WIN] + (survival[:, :-1] * p[:, 1:, WIN]).sum(dim=1)


def fit(train, inputs, null_seed=None):
    import torch
    from torch import nn

    torch.set_num_threads(1)
    rng = np.random.default_rng(1351 if null_seed is None else null_seed)
    x, y, actual, weights, perm = [], [], [], [], []
    for wave, _, _, arms in train:
        assert wave in TRAIN
        available = [r for r in arms if r[0] is not None]
        perm.extend(rng.permutation(len(available)) + len(x))
        for obs, loss, t, ended, win in available:
            assert ended
            x.append(obs)
            y.append(target(loss, t, ended, win))
            actual.append(win)
            weights.append(1 / len(available))
    x = torch.tensor(x, dtype=torch.float32)
    mu, scale = x.mean(0), x.std(0).clamp(min=1e-5)
    x, query = (x-mu)/scale, (torch.tensor(inputs, dtype=x.dtype)-mu)/scale
    assert x.shape[1] == query.shape[1] == len(FEATURES)*2
    assert x.isfinite().all() and query.isfinite().all()
    w = torch.tensor(weights)
    labels = torch.tensor(y)
    hits = torch.tensor(actual)
    assert np.array_equal(np.sort(perm), np.arange(len(x)))

    def predict(binary=False, shuffle=False):
        torch.manual_seed(1351)
        model = nn.Sequential(nn.Linear(x.shape[1], 32), nn.Tanh(), nn.Linear(32, 2 if binary else BINS*4))
        opt = torch.optim.AdamW(model.parameters(), lr=.01)
        gold = hits if binary else labels[perm] if shuffle else labels
        for _ in range(100):
            opt.zero_grad()
            logits = model(x).reshape(-1, 2 if binary else 4)
            terms = nn.functional.cross_entropy(logits, gold.flatten(), reduction="none")
            loss = terms.view(len(x), -1).sum(1) @ w / w.sum()
            assert loss.isfinite()
            loss.backward()
            opt.step()
        with torch.no_grad():
            z = model(query)
            score = z.softmax(1)[:, 1] if binary else cumulative(z.view(-1, BINS, 4).softmax(2))
            assert torch.all((0 <= score) & (score <= 1))
            return score.tolist()

    if null_seed is not None:
        return dict(shuffled=predict(shuffle=True))
    return dict(race=predict(), binary=predict(binary=True), shuffled=predict(shuffle=True))


def compare(arms, values):
    """Abstain on the entire opening if any branch is missing."""
    base = arms[0][-1]
    pick = 0
    ranks = []
    if values is not None:
        assert len(arms) == len(values)
        pick = int(np.argmax(values))
        for i, (_, loss, _, _, win) in enumerate(arms[1:], 1):
            if win != base and arms[0][1] is None and loss is None:
                ranks.append(.5 + .5 * np.sign(values[i]-values[0]) * (win-base))
    return [int(values is not None), base, arms[pick][-1], pick, float(np.mean(ranks)) if ranks else None]


def summary(rows):
    eligible, base, wins, pick, ranks = zip(*rows, strict=True)
    measures = [r for r in ranks if r is not None]
    return dict(starts=len(rows), eligible=sum(eligible), switches=sum(i != 0 for i in pick),
                control=sum(base), selected=sum(wins), lift_pp=100*(sum(wins)-sum(base))/len(rows),
                gains=sum(v > u for u, v in zip(base, wins)), losses=sum(v < u for u, v in zip(base, wins)),
                informative=len(measures), accuracy=sum(measures)/len(measures) if measures else None)


def evaluate(rows, output=None, null_seed=None):
    assert len(rows) == len({r[1] for r in rows}) == 3564
    train = [r for r in rows if r[0] in TRAIN]
    test = sorted((r for r in rows if r[0] in TEST), key=lambda r: r[1])
    assert len(train) == 2160 and len(test) == 1404
    assert all(a[3] == 1 and a[4] in (0, 1) for *_, group in rows for a in group)
    spans, inputs = [], []
    for *_, group in test:
        if all(r[0] is not None for r in group):
            spans.append(slice(len(inputs), len(inputs) + len(group)))
            inputs.extend(r[0] for r in group)
        else:
            spans.append(None)
    predictions = fit(train, inputs, null_seed)
    results, logs = {}, []
    for (wave, seed, level, arms), span in zip(test, spans, strict=True):
        scores = {k: v[span] if span else None for k, v in predictions.items()}
        logs.append(dict(wave=wave, seed=seed, level=level, scores=scores,
                         results={k: compare(arms, v) for k, v in scores.items()}))
    for key in predictions:
        result = dict(all=summary([r["results"][key] for r in logs]))
        for level in LEVELS:
            values = [r["results"][key] for r in logs if r["level"] == level]
            assert len(values) == 702
            result[level] = summary(values)
            result[level+"_first36"] = summary(values[:36])
        results[key] = result
    if output:
        output.write_text("".join(json.dumps(r, allow_nan=False)+"\n" for r in logs))
    if null_seed is not None:
        return results["shuffled"]["all"]
    race = results["race"]
    a = race["all"]
    results["passed"] = (a["informative"] >= 100 and a["accuracy"] > .62 and a["lift_pp"] >= 5
                         and all(a["accuracy"] > results[k]["all"]["accuracy"] for k in ("binary", "shuffled"))
                         and all((race[k]["accuracy"] or 0) > .5 and race[k]["lift_pp"] > 0 for k in LEVELS))
    return results


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", action="store_true")
    args = parser.parse_args()
    if args.extract:
        rows = list(extract())
        DATA.parent.mkdir(parents=True, exist_ok=True)
        DATA.write_text("".join(json.dumps(row, separators=(",", ":"))+"\n" for row in rows))
    print(json.dumps(evaluate(list(map(json.loads, DATA.read_text().splitlines())),
                              DATA.with_name("scores.jsonl")), indent=2))
