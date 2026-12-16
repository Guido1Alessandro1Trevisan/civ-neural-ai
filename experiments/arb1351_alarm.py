"""Replay a T80 defense decision on archived, paired terminal continuations.

The only inputs to the selector are the player's own declarations received
and first capital loss through T79. The compact data retain the two outcomes
in control, defense order. No archived gameplay state is loaded for play.
"""
import argparse
import json
from pathlib import Path

from arb1344_conversion import matched, read
from arb1339_uplift import FLAGS, LEVELS

DATA = Path(__file__).with_suffix(".jsonl")


def history(row):
    assert row["xray_events_present"]
    wars = sorted([t, i, reason] for t, i, j, reason in row["war_trace"]["dows"]
                  if t < 80 and j == 0 and 1 <= i <= 5)
    loss = row["cap_loss_turn"] if row["cap_lost"] else None
    if loss is not None:
        assert type(loss) is int and loss > 0
    return wars, loss if loss is not None and loss < 80 else None


def extract():
    root, = Path("runs").glob("arb1097_bm2*")
    for level in LEVELS:
        prefix = f"eval_{level}_tight_awr_perm"
        ca, control = read(root / prefix, level)
        cb, defense = read(root / (prefix + "_buy_repos_t80_220"), level)
        assert ca == cb == "2b36aedb354528d2d0f966e79dba03676ec5468eae389fd5a8af6319eaaa1925"
        for a, b in zip(control, defense, strict=True):
            matched(a, b)
            assert not FLAGS.keys() & a["engine_env"].keys()
            assert b["engine_env"] == a["engine_env"] | FLAGS
            assert a["snapshots"]["t50"] == b["snapshots"]["t50"]
            assert history(a) == history(b)
            wars, lost = history(a)
            yield dict(seed=a["seed"], level=level, wars=wars, lost=lost,
                       win=[int(g["official_win"]) for g in (a, b)],
                       kept=[int(not g["cap_lost"]) for g in (a, b)])


def select(wars, lost):
    if any(not (0 <= t < 80 and 1 <= i <= 5) for t, i, _ in wars):
        raise ValueError("Invalid pre-decision history")
    if lost is not None and not 0 < lost < 80:
        raise ValueError("Invalid capital history")
    return int(bool(wars) and lost is None)


def score(rows, force=False):
    n = len(rows)
    switches = gains = losses = saved = dropped = 0
    for row in rows:
        if not force and not select(row["wars"], row["lost"]):
            continue
        switches += 1
        w, v = row["win"]
        a, b = row["kept"]
        gains += v > w
        losses += v < w
        saved += b > a
        dropped += b < a
    base = sum(r["win"][0] for r in rows)
    return dict(n=n, switches=switches, control=base, wins=base+gains-losses, gains=gains,
                losses=losses, saved=saved, dropped=dropped, lift_pp=100*(gains-losses)/n,
                oracle_pp=100*gains/n, net_saves_per_switch=(saved-dropped)/switches if switches else None)


def evaluate(rows):
    assert len(rows) == len({r["seed"] for r in rows}) == 540
    for r in rows:
        for k in ("win", "kept"):
            assert len(r[k]) == 2 and all(type(x) is int and x in (0, 1) for x in r[k])
    result = dict(trigger=score(rows), always=score(rows, True))
    for level, n in zip(LEVELS, (360, 180), strict=True):
        panel = sorted((r for r in rows if r["level"] == level), key=lambda r: r["seed"])
        assert len(panel) == n
        result[level] = dict(trigger=score(panel), first36=score(panel[:36]), always=score(panel, True))
    z = result["trigger"]
    result["passed"] = (z["lift_pp"] >= 5 and z["net_saves_per_switch"] >= .1
                        and all(result[k]["trigger"]["lift_pp"] > 0 for k in LEVELS))
    return result


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable archive checks")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", action="store_true")
    if parser.parse_args().extract:
        records = list(extract())
        evaluate(records)
        DATA.write_text("".join(json.dumps(row, separators=(",", ":"))+"\n" for row in records))
    print(json.dumps(evaluate(list(map(json.loads, DATA.read_text().splitlines()))), indent=2))
