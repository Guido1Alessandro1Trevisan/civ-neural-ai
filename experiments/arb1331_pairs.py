"""Recompute the T50 Liberty screen from the companion file or --extract from native logs."""
import csv
import json
from pathlib import Path
import sys

from arb1329_recovery import FIELDS, MAPS, SEEDS, read, snapshot
from arb1330_pairs import policy_choices

DATA = Path(__file__).with_suffix(".jsonl")
ORDERS = ["POLICY_BRANCH_LIBERTY", "POLICY_REPUBLIC", "POLICY_COLLECTIVE_RULE", "POLICY_CITIZENSHIP"]


def state(folder):
    values = snapshot(folder, 50)
    with (folder / "summary.csv").open() as stream:
        row, = [x for x in csv.DictReader(stream) if x["player"] == "0" and x["turn"] == "50"]
    values["unhappy"] = int(int(row["happiness"]) < 0)
    with (folder / "events.csv").open() as stream:
        values["founded"] = [int(x["turn"]) for x in csv.DictReader(stream)
                             if x["type"] == "city_found" and x["a"] == "0" and int(x["turn"]) <= 50]
    return values


def extract():
    folder = Path("runs/arb1292/screen_arb1292_control_deity")
    receipt = json.loads((folder / "eval_receipt.json").read_text())
    cert = json.loads(Path("runs/arb1292/cert/control/cand_cert.json").read_text())
    assert receipt["ok"] and cert["passed"] and receipt["failed_games"] == receipt["cp_leak"] == 0
    assert all(receipt[k] == cert[k] for k in ("engine_sha256", "checkpoint_sha256"))
    games = sorted(read(folder / "eval_games.jsonl"), key=lambda x: x["seed"])
    plan = read(DATA.with_name("arb1331_liberty.jsonl"))
    assert plan == [dict(seat=0, sub_id=6, max_turn=50, tag=k) for k in ORDERS]
    for s, game in zip(SEEDS, games, strict=True):
        assert game["seed"] == s and game["difficulty"] == "deity" and game["cp_leak"] == 0
        paths = [Path(f"/dev/shm/arb1309/base_{s}"), Path(f"/dev/shm/arb1331/liberty_{s}")]
        assert read(paths[1] / "override.jsonl") == plan
        for p in paths:
            audit = json.loads((p / "audit.json").read_text())
            assert audit["final_turn"] == 51 and audit["seat"] == 0
            assert audit["totals"]["orders_cp_leak"] == audit["totals"]["unhandled_events"] == 0
            log = (p / "game.log").read_text()
            assert "NN=HANDICAP_PRINCE (mask=0x1) vs opponent=HANDICAP_DEITY" in log
            assert all(f"slot={k} civ={c} leader={game['major_leaders'][k]}" in log
                       for k, c in game["major_civs"].items())
        a, b = (read(p / "choices.jsonl") for p in paths)
        assert all(x["origin"] == "neural" for x in a)
        orders = [i for i, x in enumerate(b) if x["origin"] != "neural"]
        i = orders[0]
        assert a[:i] == b[:i]
        assert all(a[i][k] == b[i][k] for k in ("turn", "seat", "sub_id", "actor_id",
                                                "state_summary", "candidates"))
        for j, tag in zip(orders, ORDERS[:len(orders)], strict=True):
            x = b[j]
            assert x["origin"] == "replay_script" and x["sub_id"] == 6 and x["seat"] == 0
            assert x["candidates"][x["chosen_idx"]]["tag"] == tag
        control, treatment = [state(p) for p in paths]
        for k in FIELDS:
            if k == "capital_lost":
                assert control[k] == int(0 < (game["cap_loss_turn"] or 999) <= 50)
            elif k != "policies":
                assert control[k] == game["snapshots"]["t50"][{"population": "pop", "science": "sci"}.get(k, k)]
        yield dict(seed=s, map=game["map"], control=control, treatment=treatment,
                   choices=[policy_choices(a), policy_choices(b)], overrides=len(orders))


def summarize(rows):
    if [r["seed"] for r in rows] != list(SEEDS):
        raise ValueError("All 36 development pairs required")
    for i, r in enumerate(rows):
        n = r["overrides"]
        if r["map"] != MAPS[i % 3] or not 1 <= n <= len(ORDERS):
            raise ValueError("Invalid map or order count")
        if [tag for _, tag in r["choices"][1][:n]] != ORDERS[:n]:
            raise ValueError("Wrong policy sequence")
        for arm in ("control", "treatment"):
            if any(type(r[arm][k]) is not int or r[arm][k] < 0 for k in FIELDS) or r[arm]["capital_lost"] > 1:
                raise ValueError("Invalid T50 state")

    def totals(group):
        out = {}
        for k in (*FIELDS, "unhappy", "founded"):
            pairs = [(r["control"][k], r["treatment"][k]) for r in group]
            if k == "founded":
                pairs = [(len(a), len(b)) for a, b in pairs]
            out[k] = dict(control=sum(a for a, _ in pairs), treatment=sum(b for _, b in pairs),
                          higher=sum(b > a for a, b in pairs), lower=sum(b < a for a, b in pairs))
        return out

    adopted = [sum(any(t <= 50 and tag == ORDERS[2] for t, tag in r["choices"][i])
                   for r in rows) for i in range(2)]
    z = totals(rows)
    passed = (adopted[1] >= 24 and z["cities"]["treatment"] >= z["cities"]["control"] + 9
              and all(20*z[k]["treatment"] >= 19*z[k]["control"] for k in ("science", "improved_plots"))
              and z["capital_lost"]["treatment"] <= z["capital_lost"]["control"])
    return dict(passed=passed, collective_rule=adopted, overrides=sum(r["overrides"] for r in rows), t50=z,
                by_map={m: totals([r for r in rows if r["map"] == m]) for m in MAPS})


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    if sys.argv[1:] == ["--extract"]:
        records = list(extract())
        summarize(records)
        DATA.write_text("".join(json.dumps(r) + "\n" for r in records))
    print(json.dumps(summarize(read(DATA)), indent=2))
