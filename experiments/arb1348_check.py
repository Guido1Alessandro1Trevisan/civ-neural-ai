"""Independent least-squares and rank calculations on H546 and H547."""
from collections import defaultdict
from itertools import permutations
import json

import numpy as np

from arb1348_credit import evaluate, load, models


def fit(features, labels, mask):
    # Augmented system with ridge penalty 10 and weight 1/4 per replica.
    x = features[mask].reshape(-1, 22)
    y = labels[mask] - labels[mask].mean(1, keepdims=True)
    scales = np.linalg.norm(x, axis=0) / np.sqrt(len(x))
    scales[scales == 0] = 1
    a = np.vstack([x / scales, np.eye(22) * np.sqrt(40)])
    beta = np.linalg.lstsq(a, np.r_[y.ravel(), np.zeros(22)], rcond=None)[0]
    return (features / scales) @ beta


def ranking(score, labels, seeds):
    # Enumerate every win vs loss pair directly. Apply the same permutation
    # to all levels of one seed, then convolve seed distributions.
    by_seed = defaultdict(list)
    for s, w, seed in zip(score, labels, seeds, strict=True):
        if 0 < sum(w) < 4:
            values = []
            for p in permutations(w):
                votes = [int(u > v + 1e-10) - int(v > u + 1e-10)
                         for u, a in zip(s, p) for v, b in zip(s, p) if a > b]
                values.append(sum(votes)/len(votes))
            by_seed[seed].append(values)
    pmf = [1.]
    observed = 0
    for arrays in by_seed.values():
        raw = (np.mean(arrays, axis=0) + 1) * 24
        bins = np.rint(raw).astype(int)
        np.testing.assert_allclose(raw, bins, atol=1e-10)
        pmf = np.convolve(pmf, np.bincount(bins)/24)
        observed += bins[0]
    return observed / (48 * len(by_seed)), float(sum(pmf[observed:]))


def main():
    source, seeds, y, x, ok = load()
    train = source < 2
    test = ~train
    pred = models(source, seeds, y, x)
    altered = y.copy()
    altered[test] = 1 - altered[test]
    blind = models(source, seeds, altered, x)
    hidden = x.copy()
    hidden[test, :, 1, :] = 0
    early = models(source, seeds, y, hidden)
    for name in pred:
        np.testing.assert_array_equal(blind[name], pred[name])
        if name in ("student", "direct", "early_null"):
            np.testing.assert_array_equal(early[name], pred[name])

    targets = np.zeros_like(y)
    for fold in range(5):
        val = (seeds % 5 == fold) & train
        targets[val] = fit(x[:, :, 1], y, train & ~val)[val]
    independent = dict(teacher=fit(x[:, :, 1], y, train),
                       student=fit(x[:, :, 0], targets, train),
                       direct=fit(x[:, :, 0], y, train))
    report = evaluate()
    for name, v in independent.items():
        np.testing.assert_allclose(v, pred[name], atol=1e-10)
        acc, p = ranking(v[test], y[test], seeds[test])
        net = sum(np.mean(w[s >= s.max()-1e-10]) - np.mean(w)
                  for s, w in zip(v[test], y[test], strict=True))
        m = report[name]["all"]
        np.testing.assert_allclose([acc, p, net], [m["accuracy"], m["p"], m["net"]], atol=1e-10)
        complete = test & ok[:, int(name == "teacher")]
        print(name, "all", acc, p, net, "complete only", ranking(v[complete], y[complete], seeds[complete]))
    print("Independent fits, votes, nulls, label inversion and T200 removal passed")
    print(json.dumps({"train": int(train.sum()), "test": int(test.sum()),
                      "distinct_test": len(set(seeds[test])),
                      "eligible_train": ok[train].sum(0).tolist(),
                      "eligible_test": ok[test].sum(0).tolist()}))


def sensitivity():
    """Post hoc comparisons with a cheap baseline and a separate fork recount."""
    from itertools import combinations
    from arb1348_credit import DATA, selection
    import arb1348_replica

    source, seeds, y, x, ok = load()
    test = source >= 2
    predictions = models(source, seeds, y, x)
    scores = predictions["teacher"]
    delta = ((selection(scores) - selection(predictions["late_science"])) * y).sum(1)
    # Resample whole seed clusters within each availability pattern, keeping
    # the numbers of Emperor-only and dual-difficulty seeds fixed.
    ids, inv, size = np.unique(seeds[test], return_inverse=True, return_counts=True)
    assert len(ids) == 192 and sorted(set(size)) == [1, 2]
    net = np.bincount(inv, weights=delta[test])
    rng = np.random.default_rng(1348)
    samples = sum(rng.choice(net[size == k], size=(20000, int(sum(size == k)))).sum(1)
                  for k in (1, 2))
    print("Teacher minus science pp", delta[test].mean()*100,
          "cluster bootstrap 95%", np.percentile(samples*100/test.sum(), [2.5, 97.5]))

    rows = sorted(map(json.loads, DATA.read_text().splitlines()), key=lambda r: (r["source"], r["seed"]))
    counts = np.zeros((2, 2), dtype=int)
    groups = 0
    informative = set()
    for i in np.flatnonzero(test & ok[:, 1]):
        r = rows[i]
        if r["abstain"] is not None:
            continue
        a = r["actions"]
        options = set(a)
        if len(options) != 2 or any(a.count(k) != 2 for k in options):
            continue
        groups += 1
        for pair in combinations(range(4), 2):
            if a[pair[0]] == a[pair[1]] or abs(scores[i, pair[0]] - scores[i, pair[1]]) <= 1e-10:
                continue
            choice = a[max(pair, key=lambda j: scores[i, j])]
            for col, draw in enumerate((pair, set(range(4)).difference(pair))):
                wins = {a[j]: y[i, j] for j in draw}
                if sum(wins.values()) == 1:
                    counts[col, int(not wins[choice])] += 1
                    informative.add(int(seeds[i]))
    report = arb1348_replica.evaluate()["all"]
    assert groups == report["supported"]
    assert counts.tolist() == [[report[k]["correct"], report[k]["wrong"]] for k in ("same", "retest")]
    print("Fork groups, informative seeds and counts", groups, len(informative), counts.tolist())


if __name__ == "__main__":
    main()
    sensitivity()
