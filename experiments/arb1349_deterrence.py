"""Compare two T40 defense commitments on a previously examined Deity panel."""
import json
from collections import Counter
from pathlib import Path

from arb1344_conversion import matched, read


def extract():
    root, = Path("runs").glob("arb1093_v17*")
    arms = []
    for key in ("buy_def", "buy_repos"):
        folder = root / f"deity_ens2_logit_{key}_t40_220"
        arms.append(read(folder, "deity"))
    (ca, control), (cb, treatment) = arms
    assert ca == cb and len(control) == 180
    for a, b in zip(control, treatment, strict=True):
        matched(a, b)
        env = a["engine_env"]
        assert env["CIV5_FC_PLAN_BIAS"] == "buy_defender"
        assert (env["CIV5_FC_PLAN_START_TURN"], env["CIV5_FC_PLAN_END_TURN"]) == ("40", "220")
        assert b["engine_env"] == dict(env, CIV5_FC_PLAN_BIAS="buy_and_reposition")
        pair = []
        for row in (a, b):
            assert row["xray_events_present"]
            incoming = sorted((t, i) for t, i, j, _ in row["war_trace"]["dows"] if j == 0)
            first = incoming[0][0] if incoming else None
            pair.append(dict(before=[x for x in incoming if x[0] < 40],
                             first=[x for x in incoming if x[0] == first],
                             lost=row["cap_loss_turn"] if row["cap_lost"] else None,
                             win=int(row["official_win"])))
        assert pair[0]["before"] == pair[1]["before"]
        yield [a["seed"], *pair]


def summarize(pairs):
    totals = Counter()
    for _, a, b in pairs:
        for name, metric in (
            ("peace90", lambda r: not r["first"] or r["first"][0][0] > 90),
            ("intact100", lambda r: r["lost"] is None or r["lost"] > 100),
            ("intact_end", lambda r: r["lost"] is None),
            ("win", lambda r: r["win"]),
        ):
            before, after = metric(a), metric(b)
            totals[name + "_gain"] += after > before
            totals[name + "_loss"] += after < before
            totals[name + "_net"] += after - before
            if name == "intact100" and a["first"] and a["first"] == b["first"]:
                totals["same_incoming"] += 1
                totals["same_gain"] += after > before
                totals["same_loss"] += after < before
    return dict(n=len(pairs), **totals)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable archive validation")
    pairs = list(extract())
    assert len(set(row[0] for row in pairs)) == 180
    result = summarize(pairs)
    passed = min(result["peace90_net"], result["intact100_net"]) >= 18 and result["win_net"] >= 0
    print(json.dumps(dict(first36=summarize(pairs[:36]), full=result, passed=passed), indent=2))
