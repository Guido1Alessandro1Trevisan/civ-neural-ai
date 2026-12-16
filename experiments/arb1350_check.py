"""Independent counts and negative controls for the two archive screens."""
from collections import Counter
import json
from pathlib import Path

import numpy as np

from arb1350_armistice import DATA, MAJOR, action, first, summarize
from arb1350_runway import summarize as deadlines


def recount_offers():
    counts = Counter()
    rows = list(map(json.loads, DATA.read_text().splitlines()))
    for wave in {r["wave"] for r in rows}:
        path, = Path("runs").glob(f"arb{wave}*/rl/iter_*/batch.npz")
        with np.load(path) as z:
            ep, seed, turn, sub, verb, mask, pick, risk, valid = (z[key] for key in (
                "episode_id", "source_seed", "turn", "sub_id", "cand_verb", "cand_mask",
                "chosen_idx", "cap_risk_20t_label", "cap_risk_20t_valid"))
            flags = z["cand_feat"][:, :, 6].copy()
            for r in rows:
                if wave != r["wave"]:
                    continue
                i, j = np.where((sub[:, None] == 12) & (ep[:, None] == r["episode"])
                                & (turn[:, None] <= 100) & (verb == 49) & mask)
                assert all(seed[i] == r["seed"])
                for b, h, (t, kind, chosen, label) in zip(i, j, r["events"], strict=True):
                    assert turn[b] == t and int(pick[b] == h) == chosen
                    assert label == (int(risk[b]) if valid[b] else -1)
                    wait, = np.where((verb[b] == 48) & mask[b])[0]
                    # Read the war/peace flag from the opposite action.
                    assert (flags[b, wait] == 1) == (kind in MAJOR)
                    counts[int(flags[b, wait]), chosen] += 1
    assert counts == {(0, 0): 220, (0, 1): 1065, (1, 1): 10}
    print(counts)


def recount_deadlines():
    root, = Path("runs").glob("arb1093_v17*")
    def read(arm):
        with (root / ("deity_ens2_logit_" + arm) / "eval_games.jsonl").open() as stream:
            return {row["seed"]: row for row in map(json.loads, stream)}
    base = read("base")
    treatment = [read(name) for name in ("buy_def_t40_220", "buy_repos_t40_220")]
    for n, expected in [(36, [6, 4, 3, 2, 2, 0]), (180, [29, 16, 9, 6, 4, 0])]:
        lost = {s for s in sorted(base)[:n] if base[s]["cap_lost"]}
        saved = [(s, arm[s]) for arm in treatment for s in lost if not arm[s]["cap_lost"]]
        counts = [len({s for s, _ in saved})]
        for t in (0, 10, 20, 30, 40):
            counts.append(len({s for s, r in saved if r["apollo_done_turn"] is not None
                               and r["apollo_done_turn"] + t < r["end_turn"]}))
        assert counts == expected
        print(n, counts)


def boundaries():
    offer = [30, "incoming", 1, 0]
    later = [40, "proposal", 0, 1]
    assert first([[15, "trade", 0, 1], offer, later], MAJOR) == offer
    assert action([0, 0, 0, -.8, 0, 0, 1]) == "incoming"
    assert action([0, 0, 0, .75, .25, 0, 1]) == "proposal"
    assert action([1.15, 0, .70, .95, 0, 0, 0]) == "minor"
    try:
        action([0] * 16)
    except ValueError:
        pass
    else:
        raise AssertionError("Unknown action accepted")
    scores = summarize([dict(seed=1, events=[later]), dict(seed=1, events=[offer]),
                        dict(seed=2, events=[[10, "proposal", 0, -1]])])
    assert scores["major"]["share"] == .25 and scores["major"]["unknown_declined"] == 1
    base = [True, None, 190, False]
    exact = [False, 180, 200, True]
    late = [False, 180, 201, True]
    wrong = [True, 130, 200, True]
    assert deadlines([dict(arms=[base, exact, wrong])])["confirmed"][20] == 0
    assert deadlines([dict(arms=[base, late, late])])["confirmed"][20] == 1


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    boundaries()
    recount_deadlines()
    recount_offers()
