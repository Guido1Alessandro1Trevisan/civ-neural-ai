"""Regression checks for the two historical screens. No fleet resources."""
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

import arb1344_conversion as conversion
import arb1344_value as value


def check(rows):
    # A gain in one branch and a save in another do not count together.
    split = [[1, "immortal", [0, 1], [1, 1], [0, 0]]]
    assert conversion.count(split)["converted"] == 0
    joint = [[1, "immortal", [0, 1], [1, 0], [1, 0]]]
    assert conversion.count(joint)["converted"] == 1
    banks = json.loads(Path(conversion.__file__).with_suffix(".json").read_text())
    assert [conversion.evaluate(banks[k])["pooled"]["converted"] for k in ("1093", "1097")] == [39, 24]
    # Subset intact through T100, keeping one control per matched opening.
    peers = {r[1] for r in rows if r[3]}
    panel = [r for r in rows if r[1] in peers]
    pred = value.models(panel)
    flip = [(*r[:5], 1 - r[5], 1 - r[6]) if r[0] in value.TEST else r for r in panel]
    for name, scores in value.models(flip).items():
        np.testing.assert_array_equal(scores, pred[name])
    outcome = value.evaluate(rows)
    a = outcome["all"]["mixture"]
    assert (a["starts"], a["gains"], a["losses"], a["informative"]) == (1282, 105, 86, 369)
    assert outcome["imm1292_abstentions"] == 6 and not outcome["passed"]
    print("Historical screens reproduced. Held-out label inversion preserved every score.")
    print("Descriptive exact two-sided p", binomtest(a["gains"], a["gains"] + a["losses"]).pvalue)


if __name__ == "__main__":
    import sys
    if not __debug__:
        raise RuntimeError("Enable assertions")
    check(json.loads(Path(sys.argv[1]).read_text()) if len(sys.argv) > 1 else list(value.extract()))
