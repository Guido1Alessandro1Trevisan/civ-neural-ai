"""Audit a fixed legal turn-zero order against the prior per-opening replays.

Run after the game jobs finish. A pass establishes trace equivalence only.
"""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def audit(actual, previous):
    script = Path(__file__).with_suffix(".jsonl")
    orders = read_rows(script)
    tags = ("BUILDING_MONUMENT", "BUILDING_STELE")
    if orders != [dict(turn=0, seat=0, sub_id=1, tag=tag) for tag in tags]:
        raise ValueError("Unexpected order specification")
    counts = Counter()
    decisions = 0
    for seed in range(1412001, 1412037):
        game = actual / f"generic_{seed}"
        ref = previous / f"culture_{seed}"
        if read_rows(game / "override.jsonl") != orders:
            raise ValueError(f"{seed} received different orders")
        info = json.loads((game / "audit.json").read_text())
        totals = info["totals"]
        if info["final_turn"] != 21 or totals["orders_cp_leak"] or totals["unhandled_events"]:
            raise ValueError(f"{seed} invalid T20 audit")
        choices = read_rows(game / "choices.jsonl")
        decisions += len(choices)
        first = next(row for row in choices if row["sub_id"] == 1)
        edits = [row for row in choices if row["origin"] != "neural"]
        if edits != [first] or first["origin"] != "replay_script" or first["turn"] or first["seat"]:
            raise ValueError(f"{seed} expected exactly one turn-zero opening")
        menu = first["candidates"]
        offered = [i for i, c in enumerate(menu) if c["tag"] in tags]
        if offered != [first["chosen_idx"]]:
            raise ValueError(f"{seed} ambiguous or unmatched culture order")
        tag = menu[offered[0]]["tag"]
        trace = read_rows(game / "trace.jsonl")[0]
        if trace["turn"] or not trace["executed"] or not trace["prod_queue"].startswith(tag + "("):
            raise ValueError(f"{seed} order failed to enter the production queue")
        for filename in ("choices.jsonl", "summary.csv"):
            if (game / filename).read_bytes() != (ref / filename).read_bytes():
                raise ValueError(f"{seed} differs in {filename}")
        counts[tag] += 1
    return dict(orders=counts, decisions=decisions, cp_leak=0, pairs=sum(counts.values()),
                script_sha256=hashlib.sha256(script.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("actual", type=Path)
    parser.add_argument("previous", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.actual, args.previous), indent=2))
