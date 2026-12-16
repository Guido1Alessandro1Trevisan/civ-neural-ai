"""Count first contact opportunities independently from the archived JSONL."""
from collections import Counter
import json
from pathlib import Path


def check():
    d = Path("runs/arb1355")
    rows = list(map(json.loads, (d/"choices.jsonl").read_text().splitlines()))
    recorded = {(x["seed"], x["actor"]): (x["turn"], x["before"]) for x in rows}
    assert len(recorded) == len(rows)
    eligible = {}
    for seed in range(1449001, 1449037):
        folder = Path("/dev/shm/arb1352") / f"base_{seed}"
        menus = list(map(json.loads, (folder/"choices.jsonl").read_text().splitlines()))
        for rival in range(1, 6):
            for x in menus:
                c = x["candidates"]
                if x["turn"] > 50 or x["sub_id"] != 12 or x["actor_id"] != rival or c[0]["id"] != 0:
                    continue
                if not c[0]["tag"].startswith("diplo_"):
                    continue
                f = c[0]["feat"]
                if f[6] or f[13] or any(a["id"] == 7 for a in c):
                    break
                if not any(f[11:13]):
                    eligible[seed, rival] = x["turn"], c[x["chosen_idx"]]["tag"]
                    break
    assert eligible == recorded
    z = json.loads((d/"choice.json").read_text())
    assert z["starts"] == len({k[0] for k in eligible})
    assert z["before"] == Counter(v[1] for v in eligible.values())
    assert z["after"] == Counter(x["after"] for x in rows)
    assert all((r["after"] == "diplo_propose_dof") == bool(r["asks"][0]) for r in rows)
    assert z["asks"] == [sum(r["asks"][j] for r in rows) for j in range(11)]
    assert z["all_plans"] == sum(sum(r["asks"]) == 11 for r in rows)
    print(Counter((x["before"], x["after"]) for x in rows))


if __name__ == "__main__":
    check()
