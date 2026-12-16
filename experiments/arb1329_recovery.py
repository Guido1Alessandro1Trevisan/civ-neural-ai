"""Paired prefix screen for the single-order opening. No terminal win inference.

Run with --extract on the controller to rebuild the observations from native logs.
Without flags the calculation requires only the companion JSONL file.
"""
import csv
import json
from pathlib import Path
import sys

MAPS = ("Pangaea", "Continents", "Archipelago")
FIELDS = ("policies", "cities", "population", "workers", "improved_plots",
          "science", "military_units", "capital_lost")
SEEDS = range(1392001, 1392037)
DATA = Path(__file__).with_suffix(".jsonl")


def read(path):
    return list(map(json.loads, path.read_text().splitlines()))


def snapshot(path, turn):
    from fc_eval import capital_event_direction

    with (path / "summary.csv").open() as f:
        row, = [r for r in csv.DictReader(f) if r["player"] == "0" and int(r["turn"]) == turn]
    values = {k: int(row[k]) for k in FIELDS[:-1]}
    with (path / "events.csv").open() as f:
        values["capital_lost"] = int(any(int(r["turn"]) <= turn and
                                         capital_event_direction(r, 0) == -1 for r in csv.DictReader(f)))
    return values


def extract():
    source = Path("runs/arb1292/screen_arb1292_control_deity")
    receipt = json.loads((source / "eval_receipt.json").read_text())
    cert = json.loads(Path("runs/arb1292/cert/control/cand_cert.json").read_text())
    assert receipt["ok"] and cert["passed"] and receipt["failed_games"] == receipt["cp_leak"] == 0
    assert all(receipt[k] == cert[k] for k in ("engine_sha256", "checkpoint_sha256"))
    games = sorted(read(source / "eval_games.jsonl"), key=lambda x: x["seed"])
    plan = read(Path("experiments/arb1326_opening.jsonl"))
    for s, game in zip(SEEDS, games, strict=True):
        assert game["seed"] == s and game["difficulty"] == "deity"
        base = Path(f"/dev/shm/arb1309/base_{s}")
        culture = Path(f"/dev/shm/arb1329/culture_{s}")
        assert read(culture / "override.jsonl") == plan
        for path in (base, culture):
            audit = json.loads((path / "audit.json").read_text())
            assert audit["final_turn"] == 51 and audit["seat"] == 0
            assert audit["totals"]["orders_cp_leak"] == audit["totals"]["unhandled_events"] == 0
            log = (path / "game.log").read_text()
            assert "NN=HANDICAP_PRINCE (mask=0x1) vs opponent=HANDICAP_DEITY" in log
            assert all(f"slot={k} civ={c} leader={game['major_leaders'][k]}" in log
                       for k, c in game["major_civs"].items())
        a, b = (read(p / "choices.jsonl") for p in (base, culture))
        i, = [j for j, x in enumerate(b) if x["origin"] != "neural"]
        assert all(x["origin"] == "neural" for x in a) and a[:i] == b[:i]
        assert b[i]["origin"] == "replay_script" and b[i]["turn"] == b[i]["seat"] == 0
        assert b[i]["sub_id"] == 1
        assert all(a[i][k] == b[i][k] for k in ("turn", "seat", "sub_id", "actor_id",
                                                "state_summary", "candidates"))
        original, tag = (x["candidates"][x["chosen_idx"]]["tag"] for x in (a[i], b[i]))
        assert original == "UNIT_WORKER"
        for p, order in ((base, original), (culture, tag)):
            order_event = read(p / "trace.jsonl")[0]
            assert order_event["turn"] == 0 and order_event["executed"]
            assert order_event["prod_queue"].startswith(order + "(")
        yield dict(seed=s, map=game["map"], tag=tag,
                   **{str(t): [snapshot(p, t) for p in (base, culture)] for t in (20, 50)})


def summarize(rows):
    if [x["seed"] for x in rows] != list(SEEDS):
        raise ValueError("Expected all 36 matched pairs in order")
    for i, row in enumerate(rows):
        if row["map"] != MAPS[i % 3] or row["tag"] not in ("BUILDING_MONUMENT", "BUILDING_STELE"):
            raise ValueError("Wrong map or intervention")
        for t in ("20", "50"):
            control, treatment = row[t]
            for arm in (control, treatment):
                if any(type(arm[k]) is not int or arm[k] < 0 for k in FIELDS) or arm["capital_lost"] > 1:
                    raise ValueError("Invalid snapshot")

    def stats(group, t):
        result = {}
        for k in FIELDS:
            pairs = [(r[t][0][k], r[t][1][k]) for r in group]
            result[k] = dict(control=sum(a for a, _ in pairs), culture=sum(b for _, b in pairs),
                             higher=sum(b > a for a, b in pairs), lower=sum(b < a for a, b in pairs))
        return result

    out = {t: stats(rows, t) for t in ("20", "50")}
    out["by_map"] = {m: {t: stats([r for r in rows if r["map"] == m], t)
                         for t in ("20", "50")} for m in MAPS}
    z = out["50"]
    out["passed"] = (z["policies"]["higher"] - z["policies"]["lower"] >= 4
                     and all(z[k]["culture"] >= z[k]["control"] for k in ("cities", "science"))
                     and z["improved_plots"]["control"] > 0
                     and 20*z["improved_plots"]["culture"] >= 19*z["improved_plots"]["control"]
                     and z["capital_lost"]["culture"] <= z["capital_lost"]["control"])
    return out


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    if sys.argv[1:] == ["--extract"]:
        records = list(extract())
        summarize(records)
        DATA.write_text("".join(json.dumps(r) + "\n" for r in records))
    print(json.dumps(summarize(read(DATA)), indent=2))
