"""H561. Conditional test for repeatable policy identity across two RNG draws.

Use --extract on the controller. Exact reference distribution assumes policy
labels on the second draw are exchangeable independently within each opening.
This tests identity, including fixed policy strength. It cannot establish the
value of a state-dependent selector or remove selection on historical losses.
"""
import argparse
from fractions import Fraction
import json
from math import comb
from pathlib import Path

DATA = Path(__file__).with_suffix(".jsonl")
KING = ("base_tight", "pr_ndd_from_tight", "ased_from_tight")
SIBLINGS = ("base_tight", "cppo_bh_c54_real", "poe3_distill_bh_ep1",
            "tight_buy_repos_60t", "tight_temp025")


def extract():
    for wave, start, count in ((1148, 1608001, 45), (1105, 1603001, 48), (1106, 1603049, 48)):
        path, = Path("runs").glob(f"arb{wave}_*/all_results.json")
        games = sorted(json.loads(path.read_text()), key=lambda g: g["seed"])
        assert [g["seed"] for g in games] == list(range(start, start+count))
        king = wave == 1148
        arms = KING if king else SIBLINGS
        for g in games:
            base = g["baseline"]
            assert base["ok"] and base["official_ended"] and base["rc"] == base["cp_leak"] == 0
            if king:
                assert g["difficulty"] == "king" and g["fork_turn"] == 80
                assert g["prefix"]["ok"] and g["prefix"]["cp_leak"] == 0
            else:
                assert g["difficulty"] in ("emperor", "immortal") and base["mask_ok"]
                assert g["forked"] == (not base["official_win"])
                if not g["forked"]:
                    assert not g["branches"]
                    continue
            by = {}
            for b in g["branches"]:
                assert all(g[k] == b[k] for k in ("seed", "map", "opening_key", "difficulty", "fork_turn"))
                assert b["ok"] and b["official_ended"] and b["cp_leak"] == b["rc"] == 0
                assert king or b["mask_ok"]
                assert type(b["official_win"]) is bool and b["official_win"] == (b["winner"] == 0)
                key = b["reseed"], b["arm"]
                assert key not in by
                by[key] = b
            assert set(by) == {(s, a) for s in (101, 202) for a in arms}
            if king:
                for s in (101, 202):
                    assert len({by[s, a]["root"] for a in arms}) == 1
            yield dict(seed=g["seed"], level=g["difficulty"], terrain=g["map"],
                       wins=[[int(by[s, a]["official_win"]) for a in arms] for s in (101, 202)])


def overlap(m, a, b):
    """Number of ways to put b wins among m policies and overlap a wins."""
    return [comb(a, i)*comb(m-a, b-i) for i in range(min(a, b)+1)]


def summarize(rows, m):
    ways = [1]
    mixed = observed = 0
    expected = selected = Fraction(0)
    control = 0
    for row in rows:
        x, y = row["wins"]
        if any(len(v) != m or any(type(z) is not int or z not in (0, 1) for z in v) for v in (x, y)):
            raise ValueError("Invalid outcome vector")
        a, b = sum(x), sum(y)
        mixed += 0 < a < m and 0 < b < m
        k = sum(i*j for i, j in zip(x, y))
        observed += k
        expected += Fraction(a*b, m)
        selected += Fraction(k, a) if a else y[0]
        control += y[0]
        counts = overlap(m, a, b)
        assert sum(counts) == comb(m, b)
        new = [0]*(len(ways)+len(counts)-1)
        for i, u in enumerate(ways):
            for j, v in enumerate(counts):
                new[i+j] += u*v
        ways = new
    assert sum(i*n for i, n in enumerate(ways)) == expected * sum(ways)
    return dict(n=len(rows), doubly_mixed=mixed, common=observed, expected=float(expected),
                p=sum(ways[observed:])/sum(ways), champion=control, selected=float(selected),
                lift_pp=float(100*(selected-control)/len(rows)))


def evaluate(rows):
    if len(rows) != 120 or len({r["seed"] for r in rows}) != 120:
        raise ValueError("Expected 45 King and 75 loss-conditioned forks")
    king = [r for r in rows if r["level"] == "king"]
    if [r["seed"] for r in king] != list(range(1608001, 1608046)):
        raise ValueError("Incomplete King archive")
    other = [r for r in rows if r["level"] in ("emperor", "immortal")]
    if len(other) != 75 or not all(1603001 <= r["seed"] <= 1603096 for r in other):
        raise ValueError("Unexpected fork panel")
    first, all45 = summarize(king[:36], 3), summarize(king, 3)
    return dict(first36=first, king=all45, conditional=summarize(other, 5),
                by_level={k: summarize([r for r in other if r["level"] == k], 5)
                          for k in ("emperor", "immortal")},
                passed=(all45["doubly_mixed"] >= 10 and all45["p"] < .05
                        and all45["lift_pp"] >= 5 and first["lift_pp"] >= 0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", action="store_true")
    if parser.parse_args().extract:
        if not __debug__:
            raise RuntimeError("Enable archive checks")
        panel = list(extract())
        evaluate(panel)
        DATA.write_text("".join(json.dumps(r)+"\n" for r in panel))
    print(json.dumps(evaluate(list(map(json.loads, DATA.read_text().splitlines()))), indent=2))
