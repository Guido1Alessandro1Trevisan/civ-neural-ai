"""Audit legal recovery choices on all 36 H508 development openings."""
import json
from pathlib import Path


def audit(seed):
    folder = Path(f"/dev/shm/arb1333/base_{seed}")
    audit_log = json.loads((folder / "audit.json").read_text())
    assert audit_log["final_turn"] > 49 and audit_log["seat"] == 0
    assert audit_log["totals"]["orders_cp_leak"] == audit_log["totals"]["unhandled_events"] == 0
    offers = selected = 0
    switches = []
    with (folder / "choices.jsonl").open() as stream:
        for x in map(json.loads, stream):
            assert x["origin"] == "neural"
            if x["turn"] >= 50 or x["sub_id"] != 11:
                continue
            menu = x["candidates"]
            for option in menu:
                if option["tag"] != "UNIT_HEAL":
                    continue
                missing, threat, _, hp = option["feat"][:4]
                assert abs(missing + hp - 1) < 1e-4 and 0 <= hp <= 1
                if hp >= .65 or threat != 0:
                    continue
                offers += 1
                pick = menu[x["chosen_idx"]]["tag"]
                selected += int(pick == "UNIT_HEAL")
                if pick == "MOVE_EXPLORE":
                    switches.append([x["turn"], x["actor_id"], hp])
    return dict(seed=seed, offers=offers, selected=selected, switches=switches)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    rows = [audit(s) for s in range(1392001, 1392037)]
    count = sum(bool(x["switches"]) for x in rows)
    print(json.dumps(dict(rows=rows, starts=count, passed=count >= 6)))
