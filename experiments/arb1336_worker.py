"""H515. Count reachable worker commitments on matched Deity prefixes.

Use --extract to regenerate the observations from H508. The recovery window
is for retrospective scoring only. The option can see only two decisions.
"""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

from arb1329_recovery import MAPS, SEEDS, read

DATA = Path(__file__).with_suffix(".jsonl")
MOVE = "WORKER_MOVE_TO_WORK"
BUILD = "WORKER_BUILD_HERE"
KEEP = "WORKER_CONTINUE_BUILD"


def job(c):
    return c["x"], c["y"], c["sub_id"]


def opportunities(actions):
    """Yield (stage, result) once per matching offer for one actor."""
    prev = None
    for i, (turn, selected, offered) in enumerate(actions):
        if turn > 47:
            break
        for candidate in offered:
            if candidate["tag"] == KEEP:
                stage = "continue"
            elif (candidate["tag"] == BUILD and prev is not None
                  and prev[1]["tag"] == MOVE and job(prev[1]) == job(candidate)
                  and turn - prev[0] in (0, 1)):
                stage = "arrival"
            else:
                continue
            if selected == candidate:
                yield stage, "accepted"
            elif any(t <= turn + 3 and choice["tag"] in (BUILD, KEEP)
                     and job(choice) == job(candidate) for t, choice, _ in actions[i + 1:]):
                yield stage, "recovered"
            elif actions[-1][0] < turn + 3:
                yield stage, "censored"
            else:
                yield stage, "missed"
        prev = turn, selected


def extract(seed, map_name):
    base = Path("/dev/shm/arb1333") / f"base_{seed}"
    audit = json.loads((base / "audit.json").read_text())
    assert audit["seat"] == 0 and audit["final_turn"] == 51
    assert audit["totals"]["orders_cp_leak"] == audit["totals"]["unhandled_events"] == 0
    assert "NN=HANDICAP_PRINCE (mask=0x1) vs opponent=HANDICAP_DEITY" in (base / "game.log").read_text()
    actors = defaultdict(list)
    for x in read(base / "choices.jsonl"):
        assert x["origin"] == "neural" and x["seat"] == 0
        if x["subsystem"] != "SUB_SETTLER_WORKER" or x["turn"] > 50:
            continue
        menu = x["candidates"]
        assert 0 <= x["chosen_idx"] < len(menu)
        actor = actors[x["actor_id"]]
        assert not actor or x["turn"] >= actor[-1][0]
        actor.append((x["turn"], menu[x["chosen_idx"]], menu))
    counts = Counter(f"{stage}_{result}" for items in actors.values()
                     for stage, result in opportunities(items))
    return dict(seed=seed, map=map_name, counts=dict(sorted(counts.items())))


def summarize(rows):
    if [x["seed"] for x in rows] != list(SEEDS) or any(
            x["map"] != MAPS[i % 3] for i, x in enumerate(rows)):
        raise ValueError("Expected 36 ordered H508 control starts")
    total = Counter()
    for row in rows:
        if not all(type(n) is int and n > 0 for n in row["counts"].values()):
            raise ValueError("Invalid offer count")
        total.update(row["counts"])
    control = {r["seed"] for r in rows if r["counts"].get("continue_missed")}
    arrival = {r["seed"] for r in rows if r["counts"].get("arrival_missed")}
    reach = len(control | arrival)
    increment = len(arrival - control)
    return dict(offers=dict(total), control=len(control), staged=reach, increment=increment,
                verdict="PASS" if increment >= 6 and reach >= 9 else "FALSIFIED")


def self_test():
    def make(tag, build=2):
        return dict(x=1, y=2, sub_id=build, tag=tag)

    move, start, keep, wait = map(make, (MOVE, BUILD, KEEP, "WORKER_WAIT"))
    a = [(10, move, [move]), (11, wait, [start, wait])]
    assert list(opportunities(a)) == [("arrival", "censored")]
    assert list(opportunities(a + [(14, start, [start])])) == [("arrival", "recovered")]
    assert list(opportunities(a + [(15, start, [start])])) == [("arrival", "missed")]
    assert not list(opportunities([a[0], (12, wait, [start, wait])]))
    assert not list(opportunities([a[0], (11, wait, [make(BUILD, 3), wait])]))
    assert list(opportunities([(47, wait, [keep, wait]), (50, wait, [wait])])) == [
        ("continue", "missed")]
    assert not list(opportunities([(48, wait, [keep, wait])]))


if __name__ == "__main__":
    self_test()
    if sys.argv[1:] == ["--extract"]:
        rows = [extract(seed, MAPS[i % 3]) for i, seed in enumerate(SEEDS)]
        summarize(rows)
        DATA.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(json.dumps(summarize(read(DATA)), indent=2))
