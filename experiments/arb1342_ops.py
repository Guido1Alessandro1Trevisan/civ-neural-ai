"""Recount capital-target operation choices on the 36 H508 opening traces."""
import csv
import json
from pathlib import Path


def inspect(folder):
    audit = json.loads((folder / "audit.json").read_text())
    assert audit["seat"] == 0 and audit["final_turn"] == 51
    assert audit["totals"]["orders_cp_leak"] == audit["totals"]["unhandled_events"] == 0
    assert audit["neural_ownership_pct"] == 100
    assert "NN=HANDICAP_PRINCE (mask=0x1) vs opponent=HANDICAP_DEITY" in (folder / "game.log").read_text()
    with (folder / "events.csv").open() as stream:
        war = min((int(e["turn"]) for e in csv.DictReader(stream)
                   if e["type"] == "dow" and e["b"] == "0" and 0 < int(e["a"]) < 6
                   and int(e["turn"]) <= 49), default=None)
    menus = []
    with (folder / "choices.jsonl").open() as stream:
        for row in map(json.loads, stream):
            if war is None or not war < row["turn"] <= min(49, war + 10) or row["sub_id"] != 10:
                continue
            assert row["seat"] == 0 and row["origin"] == "neural"
            candidates = row["candidates"]
            capital = [i for i, c in enumerate(candidates)
                       if c["tag"] == "OP_DEFEND_CITY" and c["feat"][9] == 1]
            assert len(capital) <= 1 and 0 <= row["chosen_idx"] < len(candidates)
            picked = candidates[row["chosen_idx"]]
            menus.append(dict(turn=row["turn"], offered=bool(capital), chosen=row["chosen_idx"] in capital,
                              operation=picked["tag"]))
    return dict(seed=int(folder.name.split("_")[-1]), war=war, menus=menus)


def summarize(rows):
    assert [x["seed"] for x in rows] == list(range(1392001, 1392037))
    triggers = [x for x in rows if x["war"] is not None]
    offered = [m for row in rows for m in row["menus"] if m["offered"]]
    switches = [x["seed"] for x in rows if any(m["offered"] and not m["chosen"] for m in x["menus"])]
    return dict(wars=len(triggers), censored=sum(x["war"] > 39 for x in triggers),
                offered=len(offered), chosen=sum(x["chosen"] for x in offered),
                eligible=sum(any(m["offered"] for m in x["menus"]) for x in rows),
                switches=switches, passed=len(switches) >= 4)


if __name__ == "__main__":
    import sys
    if not __debug__:
        raise RuntimeError("Enable assertions")
    path = Path(__file__).with_suffix(".jsonl")
    if sys.argv[1:] == ["--extract"]:
        data = [inspect(Path(f"/dev/shm/arb1333/base_{s}")) for s in range(1392001, 1392037)]
        path.write_text("".join(json.dumps(row) + "\n" for row in data))
    print(json.dumps(summarize(list(map(json.loads, path.read_text().splitlines())))))
