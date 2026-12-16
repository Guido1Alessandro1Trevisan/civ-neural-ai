"""Independent small exact checks for the two retrospective arb1340 calculations."""
from collections import Counter
from itertools import product
from math import comb, isclose

import arb1340_power as power
import arb1340_repeat as repeat


def check_branch():
    # A decisive retest is only possible with two winning continuations.
    # If both chose the same action every allocation agrees. Otherwise
    # half the splits are ties and half reverse.
    for labels in product((0, 1), repeat=4):
        for actions in product((0, 1), repeat=4):
            if sum(actions) != 2:
                expected = (0, 0, 0)
            elif sum(labels) != 2:
                expected = (1, 0, 0)
            elif len({a for a, w in zip(actions, labels) if w}) == 1:
                expected = (1, 4, 0)
            else:
                expected = (1, 0, 2)
            assert repeat.compare(actions, labels) == expected
    assert repeat.compare([0, 1, 2, 2], [1, 1, 0, 0]) == (0, 0, 0)
    pair = ([0, 0, 1, 1], [1, 1, 0, 0])
    assert isclose(repeat.null_tail({1: [pair, pair]}, 8), 1/3)
    assert isclose(repeat.null_tail({1: [pair], 2: [pair]}, 8), 1/9)


def check_thresholds():
    # Enumerate the joint mass of gain/loss counts, then compare the
    # two-sided exact p-value with alpha using integer arithmetic.
    for effect in (0, .05):
        joint = {(0, 0): 1.}
        for n in range(1, 21):
            updated = Counter()
            for (w, l), p in joint.items():
                updated[w+1, l] += p*(.2+effect)/2
                updated[w, l+1] += p*(.2-effect)/2
                updated[w, l] += p*.8
            joint = updated
            for k in (1, 4):
                exact = sum(p for (w, l), p in joint.items()
                            if 40*k*sum(comb(w+l, j) for j in range(min(w, l)+1)) < 2**(w+l))
                assert isclose(exact, power.rejection_probability(n, .2, effect, k), abs_tol=1e-14)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    check_branch()
    check_thresholds()
    print("All binary four-draw cases, shared permutations and 80 exact rejection checks passed.")
