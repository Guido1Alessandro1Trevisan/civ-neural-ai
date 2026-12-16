"""Descriptive check. Did either policy start work on the bought plot?

Use --extract to pair the worker choices by map coordinates. A build order
does not identify the improvement, its completion or its happiness effect.
"""
from collections import Counter
import json
from pathlib import Path
import sys

from arb1341_pairs import DATA, SEEDS, chosen, read

OUT = Path(__file__).with_suffix(".jsonl")


def starts(rows, tile):
    return min((r["turn"] for r in rows if r["turn"] <= 50 and r["sub_id"] == 9
                and chosen(r)["tag"] == "WORKER_BUILD_HERE"
                and (chosen(r)["x"], chosen(r)["y"]) == tile), default=None)


def extract():
    for row in read(DATA):
        if row["turn"] is None:
            continue
        s = row["seed"]
        a, b = (read(Path("/dev/shm") / f"{folder}{s}/choices.jsonl")
                for folder in ("arb1333/base_", "arb1341/lux_"))
        buy, = [r for r in b if r["origin"] == "replay_script"]
        c = chosen(buy)
        if c["tag"] != "BUY_LUX_PLOT" or buy["turn"] != row["turn"]:
            raise ValueError("Unmatched purchase")
        xy = c["x"], c["y"]
        yield dict(seed=s, control=starts(a, xy), treatment=starts(b, xy))


if __name__ == "__main__":
    if sys.argv[1:] == ["--extract"]:
        OUT.write_text("".join(json.dumps(r) + "\n" for r in extract()))
    rows = read(OUT)
    pairs = read(DATA)
    if ([r["seed"] for r in pairs] != list(SEEDS) or
            [r["seed"] for r in rows] != [r["seed"] for r in pairs if r["turn"] is not None]):
        raise ValueError("Unexpected openings")
    counts = Counter()
    for row in rows:
        a, b = row["control"], row["treatment"]
        if a is None or b is None:
            counts["neither" if a == b else "control_only" if b is None else "treatment_only"] += 1
        else:
            counts["earlier" if b < a else "later" if b > a else "same_turn"] += 1
    print(json.dumps(counts, sort_keys=True))
