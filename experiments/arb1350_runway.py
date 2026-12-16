"""H553. How many T40 capital rescues also leave time after confirmed Apollo?

This is a hindsight count on recorded paths. A different strategy may change
the end turn. Keep an explicit upper bound for missing milestone telemetry.
"""
import json
from pathlib import Path

from arb1344_conversion import matched, read

DATA = Path(__file__).with_suffix(".jsonl")


def extract():
    root, = Path("runs").glob("arb1093_v17*")
    names = ["base", "buy_def_t40_220", "buy_repos_t40_220"]
    hashes, groups = zip(*(read(root / ("deity_ens2_logit_" + name), "deity") for name in names))
    assert len(set(hashes)) == 1

    def prefix(game):
        trace = game["war_trace"]
        return ([trace["grid"][str(t)]["0"] for t in range(0, 40, 10)],
                [d for d in trace["dows"] if d[0] < 40 and 0 in d[1:3]])

    for base, buy, both in zip(*groups, strict=True):
        for arm, bias in ((buy, "buy_defender"), (both, "buy_and_reposition")):
            matched(base, arm)
            assert prefix(base) == prefix(arm)
            assert arm["engine_env"] == dict(
                base["engine_env"], CIV5_FC_PLAN_BIAS=bias, CIV5_FC_PLAN_BIAS_STRENGTH="4.0",
                CIV5_FC_PLAN_START_TURN="40", CIV5_FC_PLAN_END_TURN="220")
        arms = []
        for game in (base, buy, both):
            assert game["xray_events_present"] and game["official_ended"] and not game["official_win"]
            arms.append([game[k] for k in ("cap_lost", "apollo_done_turn", "end_turn",
                                           "space_telemetry_available")])
        yield dict(seed=base["seed"], arms=arms)


def summarize(rows):
    rescued = 0
    missing = 0
    margins = []
    for row in rows:
        base, buy, both = row["arms"]
        for lost, apollo, end, space in row["arms"]:
            assert type(lost) is bool and type(space) is bool and type(end) is int
            assert apollo is None or (space and type(apollo) is int and 0 <= apollo <= end)
        choices = [a for a in (buy, both) if base[0] and not a[0]]
        if not choices:
            continue
        rescued += 1
        gaps = [end - apollo for _, apollo, end, _ in choices if apollo is not None]
        # A timestamp on a non-rescuing arm cannot help this opening.
        margins.append((max(gaps, default=-1), any(a[1] is None for a in choices)))
        missing += any(not a[3] for a in choices)
    return dict(n=len(rows), rescued=rescued, no_space_flag=missing,
                apollo=sum(g >= 0 for g, _ in margins),
                confirmed={t: sum(g > t for g, _ in margins) for t in range(0, 41, 10)},
                upper20_if_all_undated_qualify=sum(g > 20 or missing for g, missing in margins))


if __name__ == "__main__":
    import sys
    if not __debug__:
        raise RuntimeError("Enable archive checks")
    if sys.argv[1:] == ["--extract"]:
        records = list(extract())
        DATA.write_text("".join(json.dumps(row) + "\n" for row in records))
    rows = list(map(json.loads, DATA.read_text().splitlines()))
    assert len(rows) == len({r["seed"] for r in rows}) == 180
    assert rows == sorted(rows, key=lambda r: r["seed"])
    full = summarize(rows)
    print(json.dumps(dict(first36=summarize(rows[:36]), full=full,
                          passed=full["confirmed"][20] >= 9), indent=2))
