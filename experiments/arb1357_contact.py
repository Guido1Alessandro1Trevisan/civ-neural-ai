"""H570. Paired opponent ranking on archived development starts.

Use --extract with PYTHONPATH=scripts:src on the controller. Only public
meeting times enter the selector. The event trace supplies evaluation labels.
These histories predate the diplomacy repairs and cannot certify a policy.
"""
import argparse
from fractions import Fraction
import json
from pathlib import Path

from arb1352_library import MAPS, ROOT, SEEDS, inspect, read

DATA = Path(__file__).with_suffix(".jsonl")


def contacts(choices):
    met = {}
    for x in choices:
        if x["turn"] > 30:
            break
        if x["sub_id"] != 12:
            continue
        wait = x["candidates"][0]
        if wait["tag"] != "diplo_wait" or wait["feat"][6]:
            continue
        if not any(c["tag"] == "diplo_declare_war" for c in x["candidates"]):
            continue
        rival = x["actor_id"]
        assert wait["sub_id"] == rival and 1 <= rival <= 5
        age = wait["feat"][15] * 50
        assert abs(age-round(age)) < .001
        turn = x["turn"] - round(age)
        assert met.setdefault(rival, turn) == turn
    return sorted([t, a] for a, t in met.items())


def extract(game):
    assert game["difficulty"] == "deity" and game["seat"] == game["cp_leak"] == 0
    assert game["xray_events_present"] and game["official_ended"] and game["summary_valid"]
    choices, *_ = inspect(ROOT / f"base_{game['seed']}", game, False)
    rivals = contacts(choices)
    # Same-turn declarations share credit for first. Include defensive pacts.
    incoming = [(t, a) for t, a, b, _ in game["war_trace"]["dows"] if b == 0]
    first = min((t for t, _ in incoming), default=None)
    return dict(seed=game["seed"], map=game["map"], met=rivals, first=first,
                attackers=sorted({a for t, a in incoming if t == first}))


def summarize(rows):
    assert [r["seed"] for r in rows] == list(SEEDS)
    dist = [Fraction(1)]
    hits = reachable = timely = calls = multi = 0
    for i, r in enumerate(rows):
        assert r["map"] == MAPS[i % 3]
        rivals = [a for t, a in r["met"]]
        assert len(rivals) == len(set(rivals)) and r["met"] == sorted(r["met"])
        assert all(0 <= t <= 30 and 1 <= a <= 5 for t, a in r["met"])
        assert bool(r["attackers"]) == (r["first"] is not None)
        assert all(1 <= a <= 5 for a in r["attackers"])
        calls += bool(rivals)
        multi += len(rivals) > 1
        if r["first"] is None or not 50 <= r["first"] <= 100:
            continue
        timely += 1
        targets = set(rivals).intersection(r["attackers"])
        if not targets:
            continue
        reachable += 1
        hits += rivals[0] in targets
        p = Fraction(len(targets), len(rivals))
        dist = [x*(1-p)+y*p for x, y in zip(dist+[0], [0]+dist)]
    assert sum(dist) == 1
    expected = sum(i*q for i, q in enumerate(dist))
    tail = sum(dist[hits:])
    return dict(starts=len(rows), calls=calls, multiple_contacts=multi,
                timely=timely, reachable=reachable, hits=hits,
                uniform_expected=float(expected), p_upper=float(tail),
                passed=hits >= 8 and hits - expected >= 4 and tail < Fraction(1, 20))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Keep verification enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", action="store_true")
    if parser.parse_args().extract:
        path, = Path("runs/arb1349").glob("screen_*/eval_games.jsonl")
        rows = [extract(x) for x in sorted(read(path), key=lambda x: x["seed"])]
        summarize(rows)
        DATA.write_text("".join(json.dumps(x)+"\n" for x in rows))
    print(json.dumps(summarize(read(DATA)), indent=2))
