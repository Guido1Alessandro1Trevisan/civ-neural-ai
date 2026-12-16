"""A short post-declaration garrison commitment for the H508 development panel."""
import json
from pathlib import Path


def orders(rows, war):
    """Return first eligible fork and the actor-specific legal orders to request."""
    if war is None:
        return None, []
    capital = None
    for i, row in enumerate(rows):
        turn = row["turn"]
        if turn > min(war + 10, 49):
            break
        options = row["candidates"]
        if row["sub_id"] == 10:
            for c in options:
                if c["tag"] == "OP_DEFEND_CITY" and c["feat"][9] == 1:
                    capital = (c["x"], c["y"])
        if turn <= war or row["sub_id"] != 11 or options[row["chosen_idx"]]["id"] != 6:
            continue
        for c in options:
            if c["tag"] == "UNIT_FORTIFY" and (c["x"], c["y"]) == capital:
                assert c["sub_id"] == row["actor_id"] and c["id"] == 10
                return i, [dict(turn=t, seat=0, actor_id=row["actor_id"], sub_id=11,
                                tag=c["tag"], id=c["id"], cand_sub_id=c["sub_id"],
                                x=c["x"], y=c["y"]) for t in range(turn, war+11)]
    return None, []


def read_rows(path):
    return list(map(json.loads, path.read_text().splitlines()))


def occupied(path, order):
    """First recorded decision next turn, any garrison at the original capital."""
    from civ_ai.civ5.training.fct1_stream_reader import read_cpp_fct1_stream

    stream = read_cpp_fct1_stream(path / "g.fct1", allow_truncated=False)
    decision = next((d for d in stream.decisions if d.turn == order["turn"] + 1), None)
    if decision is None:
        return None
    world = stream.worlds[stream.world_index_by_seat_epoch[0, decision.world_epoch_id]]
    y = order["y"]
    for j, kind in enumerate(world.type_id):
        if kind == 3 and tuple(world.hex_qr[j]) == (order["x"] - y // 2, y):
            assert world.feat[j, 11] == 1
            return int(world.feat[j, 18])
    return None


def check_orders(rows, plan, index):
    issued = []
    for i, row in enumerate(rows):
        expected = False
        for spec in plan:
            if row["turn"] in issued or any(row[k] != spec[k] for k in ("turn", "sub_id", "seat", "actor_id")):
                continue
            matches = [j for j, c in enumerate(row["candidates"])
                       if c["sub_id"] == spec["cand_sub_id"]
                       and all(c[k] == spec[k] for k in ("tag", "id", "x", "y"))]
            if matches:
                if not issued:
                    assert i == index
                assert matches == [row["chosen_idx"]]
                expected = True
                issued.append(row["turn"])
        assert row["origin"] == ("replay_script" if expected else "neural")
    assert issued and issued[0] == plan[0]["turn"]
    return issued


def pair(seed, root):
    import csv
    import fc_eval
    from arb1342_ops import inspect

    base = Path(f"/dev/shm/arb1333/base_{seed}")
    war = inspect(base)["war"]
    original = read_rows(base / "choices.jsonl")
    i, plan = orders(original, war)
    cities = fc_eval.parse_summary_csv(base / "summary.csv")["snapshots"]["t50"]["cities"]
    result = dict(seed=seed, war=war, cities=[cities, cities], net_saved=0, trigger=bool(plan))
    if not plan:
        # This option expires at T49. Both policies are identical thereafter.
        return result
    fork = original[i]
    assert fork["candidates"][fork["chosen_idx"]]["tag"] == "MOVE_TACTICAL"
    first = plan[0]
    assert any(x["turn"] == first["turn"] and x["sub_id"] == 10 and any(
        c["tag"] == "OP_DEFEND_CITY" and c["feat"][9] == 1 and
        (c["x"], c["y"]) == (first["x"], first["y"]) for c in x["candidates"])
        for x in original[:i])
    result.update(fork=first["turn"], actor=first["actor_id"], loss=[], occupied_next=[])
    for arm in ("control", "guard"):
        path = root / f"{arm}_{seed}"
        audit = json.loads((path / "audit.json").read_text())
        assert audit["final_turn"] == 101 and audit["seat"] == 0
        assert audit["totals"]["orders_cp_leak"] == audit["totals"]["unhandled_events"] == 0
        log = (path / "game.log").read_text()
        assert "NN=HANDICAP_PRINCE (mask=0x1) vs opponent=HANDICAP_DEITY" in log
        rows = read_rows(path / "choices.jsonl")
        assert rows[:i] == original[:i]
        for k in ("turn", "actor_id", "seat", "sub_id", "state_summary", "candidates"):
            assert rows[i][k] == fork[k]
        if arm == "control":
            assert [r for r in rows if r["turn"] < 50] == [r for r in original if r["turn"] < 50]
            assert all(x["origin"] == "neural" for x in rows)
            scores = [x for x in log.splitlines() if x.startswith("[fc_scores]")]
        else:
            assert read_rows(path / "override.jsonl") == plan
            result["issued"] = check_orders(rows, plan, i)
            other = [x for x in log.splitlines() if x.startswith("[fc_scores]")]
            assert len(scores) >= i and scores[:i] == other[:i]
        snap = fc_eval.parse_summary_csv(path / "summary.csv")["snapshots"]["t50"]
        assert snap["turn"] == 50
        if arm == "control":
            assert cities == snap["cities"]
        else:
            result["cities"][1] = snap["cities"]
        loss = fc_eval.parse_events_csv(path / "events.csv", seat=0).get("first_capital_loss_turn")
        with (path / "events.csv").open() as stream:
            events = list(csv.DictReader(stream))
        assert min(int(x["turn"]) for x in events if x["type"] == "dow" and x["b"] == "0"
                   and 0 < int(x["a"]) < 6) == war
        # Independent recount by original seat and original capital flag.
        captures = [int(x["turn"]) for x in events if x["type"] == "capture" and x["b"] == "0"
                    and {"orig_owner=0", "orig_cap=1"} <= set(x["detail"].split("|"))]
        assert min(captures, default=None) == loss
        result["loss"].append(loss)
        result["occupied_next"].append(occupied(path, first))
    result["net_saved"] = int(result["loss"][0] is not None and result["loss"][0] <= 100) - int(
        result["loss"][1] is not None and result["loss"][1] <= 100)
    return result


def summarize(rows):
    assert [x["seed"] for x in rows] == list(range(1392001, 1392037))
    active = [x for x in rows if x["trigger"]]
    assert len(active) == 9
    saved = sum(x["net_saved"] == 1 for x in active)
    reversed_ = sum(x["net_saved"] == -1 for x in active)
    cities = list(map(sum, zip(*(x["cities"] for x in rows))))
    occupancy = [[col.count(1), len(col) - col.count(None)]
                 for col in zip(*(x["occupied_next"] for x in active))]
    return dict(starts=len(rows), replayed=len(active), saves=saved, additional_losses=reversed_,
                orders=sum(len(x["issued"]) for x in active), occupied_next=occupancy,
                t50_cities=cities, passed=saved-reversed_ >= 4 and cities[1] >= cities[0])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    data = [pair(s, Path("/dev/shm/arb1343")) for s in range(1392001, 1392037)]
    print(json.dumps(dict(summary=summarize(data), rows=data), indent=2))
