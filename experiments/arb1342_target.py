"""Check the first changed city-defense target against a sham replay."""
import json
import sys
from pathlib import Path

DATA = Path(__file__).with_suffix(".jsonl")


def read(path, turn):
    audit = json.loads((path / "audit.json").read_text())
    assert audit["seat"] == 0 and audit["final_turn"] >= turn + 1
    assert audit["totals"]["orders_cp_leak"] == audit["totals"]["unhandled_events"] == 0
    assert "NN=HANDICAP_PRINCE (mask=0x1) vs opponent=HANDICAP_DEITY" in (path / "game.log").read_text()
    return [x for x in map(json.loads, (path / "choices.jsonl").read_text().splitlines())
            if x["turn"] <= turn]


def pick(x):
    assert 0 <= x["chosen_idx"] < len(x["candidates"])
    return x["candidates"][x["chosen_idx"]]


def command(x):
    c = pick(x)
    return [x["turn"], x["seat"], x["sub_id"], x["actor_id"],
            c["tag"], c["id"], c["sub_id"], c["x"], c["y"]]


def extract(panel):
    seed = panel["seed"]
    turn = next((m["turn"] for m in panel["menus"] if m["offered"] and not m["chosen"]), None)
    if turn is None:
        return dict(seed=seed, turn=None)
    base = read(Path(f"/dev/shm/arb1333/base_{seed}"), turn)
    index, = [i for i, x in enumerate(base) if x["turn"] == turn and x["sub_id"] == 10]
    record = dict(seed=seed, turn=turn, prefix=index)
    for arm in ("sham", "cap"):
        rows = read(Path(f"/dev/shm/arb1342/{arm}_{seed}"), turn)
        assert rows[:index] == base[:index]
        fork = rows[index]
        for key in ("turn", "seat", "sub_id", "actor_id", "state_summary", "candidates"):
            assert fork[key] == base[index][key], (seed, arm, key)
        assert [i for i, x in enumerate(rows) if x["origin"] != "neural"] == [index]
        assert fork["origin"] == "replay_script"
        assert pick(fork)["tag"] == "OP_DEFEND_CITY"
        assert pick(fork)["feat"][9] == int(arm == "cap")
        if arm == "sham":
            assert list(map(command, rows)) == list(map(command, base))
        record[arm] = dict(target=command(fork),
                           orders=[command(r) for r in rows[index+1:] if r["sub_id"] == 11])
    return record


def summarize(rows):
    assert [x["seed"] for x in rows] == list(range(1392001, 1392037))
    eligible = [x for x in rows if x["turn"] is not None]
    assert len(eligible) == 7
    switches = [x["seed"] for x in eligible if x["cap"]["orders"] != x["sham"]["orders"]]
    return dict(panel=len(rows), replayed=len(eligible), switches=switches, passed=len(switches) >= 4)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    if sys.argv[1:] == ["--extract"]:
        panel = DATA.with_name("arb1342_ops.jsonl")
        rows = [extract(row) for row in map(json.loads, panel.read_text().splitlines())]
        DATA.write_text("".join(json.dumps(x) + "\n" for x in rows))
    print(json.dumps(summarize(list(map(json.loads, DATA.read_text().splitlines())))))
