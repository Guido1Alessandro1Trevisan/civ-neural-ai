"""H527. Planning sensitivity for terminal *paired* screens.

Historical discordance calibrates a hypothetical iid pooled pair model.
This is neither stratified-trial power nor the probability of promotion.
The CI, integrity and Deity requirements still apply. No protected panels.
"""
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.stats import binom

import arb1310_paired_credit as archive
import arb1324_transfer as draws
import arb1339_uplift as defense

LEVELS = ("emperor", "immortal")


def read(path):
    return list(map(json.loads, Path(path).read_text().splitlines()))


def rates():
    groups = defaultdict(list)
    rows = read(archive.DATA)
    if len(rows) != 7986:
        raise ValueError("Incomplete calibration data")
    for wave, seed, diff, _, _, win, _, _, _, _, matched, _ in rows:
        if wave in archive.TEST and diff in LEVELS and matched:
            if win not in (-1, 0, 1):
                raise ValueError("Invalid difference")
            groups[diff, seed].append(abs(win))
    if len(groups) != 1152:
        raise ValueError("Incomplete matched panel")
    panel = {}
    for diff in LEVELS:
        rates = [np.mean(v) for (k, s), v in groups.items() if k == diff]
        panel[diff] = dict(n=len(rates), discordance=float(np.mean(rates)))
    q = sum(x["discordance"] for x in panel.values())/2

    s, y = draws.load_panel(read(draws.DATA))
    # k successful draws out of four give k*(4-k) discordant pairs of six.
    k = y.sum(1)
    within = [float(np.mean(k[s == i]*(4-k[s == i])/6)) for i in range(4)]
    pairs = read(defense.DATA)
    defense.evaluate(pairs)
    by_level = [np.mean([r["win"][0] != r["win"][1] for r in pairs if r["level"] == level])
                for level in LEVELS]
    return panel, dict(primary=q, defense=float(np.mean(by_level)),
                       **{f"source_{i}": v for i, v in enumerate(within)})


def rejection_probability(n, q, delta, hypotheses=1):
    """Integrate the exact two-sided rejection region over discordant counts."""
    if not 0 < q <= 1 or abs(delta) > q or hypotheses < 1:
        raise ValueError("Invalid discordance, effect or multiplicity")
    m = np.arange(n+1)
    p = (1 + delta/q)/2
    # With K=1 or 4, no binomial tail at p=.5 equals .025/K exactly.
    last = binom.isf(.025/hypotheses, m, .5)
    prob = binom.sf(last, m, p) + binom.sf(last, m, 1-p)
    return float(binom.pmf(m, n, q) @ prob)


def evaluate():
    panel, levels = rates()
    out = {}
    for key, q in levels.items():
        out[key] = {"discordance": q}
        for n in (90, 180, 360, 540, 1080):
            out[key][n] = dict(null=rejection_probability(n, q, 0),
                               lift5=rejection_probability(n, q, .05),
                               lift5_K4=rejection_probability(n, q, .05, 4))
    return dict(panel=panel, sensitivity=out, passed=out["primary"][180]["lift5"] >= .8)


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2, allow_nan=False))
