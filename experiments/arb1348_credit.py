"""H546–547. Score training-only continuations and distill an earlier readout.

Run arb1348_extract.py first on the controller, then run this file. The four
historical trajectories of one start cannot be observed together in play.
The fitted readouts have no access to map, seat identity or difficulty.
"""
import json

import numpy as np

from arb1324_transfer import DATA, concordance, load_panel, predict, selection
from arb1348_extract import OUT


def load():
    rows = sorted(map(json.loads, DATA.read_text().splitlines()), key=lambda r: (r["source"], r["seed"]))
    source, y = load_panel(rows)
    seeds = np.array([r["seed"] for r in rows])
    with np.load(OUT) as data:
        x, valid = data["x"], data["valid"]
        assert np.array_equal(data["keys"][:, :2], np.repeat(np.c_[source, seeds], 4, axis=0))
        assert np.array_equal(data["y"].reshape(y.shape), [r["outcome"] for r in rows])
    if x.shape != (648, 4, 2, 22) or valid.shape != x.shape[:3] or valid.dtype != bool:
        raise ValueError("Expected four replicas, two turns and 22 own features")
    if not np.isfinite(x).all() or np.any(x[~valid]):
        raise ValueError("Bad observations or padding")
    # Center each fully observed opening. A missing arm forces uniform choice.
    ok = valid.all(axis=1)
    return source, seeds, y, (x - x.mean(axis=1, keepdims=True)) * ok[:, None, :, None], ok


def models(source, seeds, y, x):
    train = source < 2
    if set(seeds[train]) & set(seeds[~train]):
        raise ValueError("Repeated opening across splits")
    early, late = x[:, :, 0], x[:, :, 1]

    def fit(labels):
        teacher = predict(late, labels, train)
        # A seed always belongs to a single fold, including shared difficulties.
        targets = np.zeros_like(teacher)
        for k in range(5):
            held = train & (seeds % 5 == k)
            targets[held] = predict(late, labels, train & ~held)[held]
        return teacher, predict(early, targets, train)

    shuffled = y.copy()
    shuffled[train] = np.random.default_rng(1348).permuted(y[train], axis=1)
    teacher, student = fit(y)
    null_late, null_early = fit(shuffled)
    # EF_SCIENCE_LOG occupies column 5 after excluding EF_TURN_NORM.
    return dict(teacher=teacher, student=student, direct=predict(early, y, train),
                late_science=late[:, :, 5], early_science=early[:, :, 5],
                late_null=null_late, early_null=null_early)


def metrics(scores, y, seeds, valid):
    if not np.isfinite(scores).all() or np.any(scores[~valid]):
        raise ValueError("Invalid score or non-neutral abstention")
    gain = ((selection(scores) - .25) * y).sum(axis=1)
    oracle = (y.max(axis=1) - y.mean(axis=1)) * valid
    return dict(groups=len(y), eligible=int(valid.sum()), net=float(gain.sum()),
                lift_pp=float(gain.mean()*100), oracle_pp=float(oracle.mean()*100),
                **concordance(scores, y, seeds))


def paired(scores, y):
    # Compare top of the first two replicas to the first, keep control on ties.
    assert len(y) == 36
    switch = scores[:, 1] > scores[:, 0] + 1e-10
    base = y[:, 0]
    chosen = np.where(switch, y[:, 1], base)
    return dict(control=int(base.sum()), selected=int(chosen.sum()), switches=int(switch.sum()),
                gains=int(sum(chosen > base)), losses=int(sum(chosen < base)))


def evaluate():
    source, seeds, y, x, ok = load()
    scores = models(source, seeds, y, x)
    test = source >= 2
    first = np.flatnonzero(source == 2)[:36]
    report = {}
    for name, values in scores.items():
        late = name.startswith("late") or name == "teacher"
        valid = ok[:, int(late)]
        report[name] = {level: metrics(values[m], y[m], seeds[m], valid[m]) for level, m in
                        (("all", test), ("emperor", source == 2), ("immortal", source == 3))}
        report[name]["first36"] = paired(values[first], y[first])
    for name, horizon in (("teacher", "late"), ("student", "early")):
        entry = report[name]
        a = entry["all"]
        rivals = [report[horizon + suffix]["all"] for suffix in ("_science", "_null")]
        entry["passed"] = bool(a["mixed"] >= 100 and a["accuracy"] > .62 and a["p"] < .05
                               and a["lift_pp"] > 5 and min(entry[k]["net"] for k in ("emperor", "immortal")) > 0
                               and all(a["accuracy"] > b["accuracy"] for b in rivals))
    direct = report["direct"]["all"]
    student = report["student"]
    student["passed"] &= all(student["all"][k] > direct[k] for k in ("accuracy", "net"))
    return report


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable archive checks")
    print(json.dumps(evaluate(), indent=2, allow_nan=False))
