"""Island 5 production coverage on a frozen Dev-Deity panel, never a policy input."""
import json
from pathlib import Path
import sys


def compare(rows):
    if len(rows) != 36 or len({x["seed"] for x in rows}) != 36:
        raise ValueError("Expected 36 distinct starts")
    parts_only = staged = 0
    for row in rows:
        if not row["fct1_recorded"] or row["cp_leak"] != 0 or row["rc"] != 0:
            raise ValueError("Unusable game")
        for stage in ("apollo", "ss_parts"):
            offered, picked = (row[f"{stage}_{k}"] for k in ("offered", "picked"))
            if not (type(offered) is int and type(picked) is int and 0 <= picked <= offered):
                raise ValueError(f"Invalid {stage} menu counts")
        if row["official_win"]:
            continue
        missed_part = row["ss_parts_offered"] > 0 and row["ss_parts_picked"] == 0
        missed_apollo = (
            row["apollo_offered"] > 0 and row["apollo_picked"] == 0
            and row["apollo_done_turn"] is None
        )
        parts_only += missed_part
        staged += missed_part or missed_apollo
    increment = staged - parts_only
    return dict(parts_only=parts_only, staged=staged, increment=increment,
                verdict="PASS" if increment >= 4 and staged >= 6 else "FALSIFIED")


def self_test():
    rows = [dict(seed=i, rc=0, cp_leak=0, fct1_recorded=True, official_win=i == 6,
                 apollo_done_turn=210 if i < 2 else None, apollo_offered=8,
                 apollo_picked=int(i >= 7), ss_parts_offered=int(i < 2), ss_parts_picked=0)
            for i in range(36)]
    assert compare(rows) == dict(parts_only=2, staged=6, increment=4, verdict="PASS")
    rows[2]["apollo_done_turn"] = 215
    assert compare(rows)["verdict"] == "FALSIFIED"
    for change in (dict(fct1_recorded=False), dict(ss_parts_picked=None),
                   dict(cp_leak=1), dict(seed=1), dict(apollo_picked=9)):
        try:
            compare([rows[0] | change, *rows[1:]])
        except ValueError:
            continue
        raise AssertionError(change)


if __name__ == "__main__":
    self_test()
    if sys.argv[1:]:
        print(json.dumps(compare(list(map(json.loads, Path(sys.argv[1]).read_text().splitlines())))))
