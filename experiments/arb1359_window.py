"""H576. How much time was there for a three-quote negotiation?

All windows are hypothetical. No archived executable runs. No rival reply,
offered terms, trading permission, or capital rescue can be inferred.
"""
from collections import Counter
import json
from pathlib import Path

from arb1349_declarations import compare

WAVES = (1349, 1312, 1328, 1335, 1342)


def window(game):
    trace = game["war_trace"]
    incoming = [(t, i) for t, i, j, _ in trace["dows"] if j == 0]
    if not incoming:
        return None, None
    # Break simultaneous declarations by seat, before looking at outcomes.
    turn, rival = min(incoming)
    stop = min(101, game["end_turn"] + 1)
    if game["cap_lost"]:
        stop = min(stop, game["cap_loss_turn"])
    for t, i, j in trace["peaces"]:
        if {i, j} == {0, rival} and t >= turn:
            stop = min(stop, t)
    return turn, stop


def score(games, delay):
    counts = Counter(early_losses=0, control=0, treatment=0, one_or_more=0)
    for g in games:
        if not g["cap_lost"] or g["cap_loss_turn"] > 100:
            continue
        counts["early_losses"] += 1
        start, stop = window(g)
        if start is None:
            continue
        opportunities = range(start+5+delay, stop, 3)
        counts["one_or_more"] += bool(opportunities)
        counts["control"] += len({t % 3 for t in opportunities}) == 3
        counts["treatment"] += len({(t//3 + t%3) % 3 for t in opportunities}) == 3
    return dict(counts)


def panel(wave):
    path, = Path(f"runs/arb{wave}").glob("screen_*/eval_games.jsonl")
    rows = list(map(json.loads, path.read_text().splitlines()))
    compare(rows)  # Validate declaration times, seats and original capital flags.
    start = (wave+100)*1000 + 1
    assert sorted(x["seed"] for x in rows) == list(range(start, start+36))
    assert Counter(x["map"] for x in rows) == dict(Continents=12, Pangaea=12, Archipelago=12)
    assert len({x["engine_hash"] for x in rows}) == 1
    assert all(x["official_ended"] and x["summary_valid"] and not x["missing_audit"]
               and x["cp_leak"] == x["unhandled"] == x["rc"] == 0 for x in rows)
    return dict(immediate=score(rows, 0), delayed=score(rows, 1))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable validation")
    panels = {wave: panel(wave) for wave in WAVES}
    passed = all(x["treatment"] - x["control"] >= 4 for x in panels[1349].values())
    print(json.dumps(dict(panels=panels, passed=passed), indent=2))
